"""
main.py — FastAPI Application Entry Point
==========================================
Wires together the video pipeline, PPE logic engine, metrics,
alerts, and exposes:

  GET  /status   → system health and metrics snapshot
  WS   /ws       → real-time JSON stream of detection results
  GET  /stream   → MJPEG live video feed

Architecture
------------
A single shared background asyncio task (_ppe_loop) continuously:
  1. Pulls frames from the VideoProcessor queue
  2. Runs PPE / fall / zone validation
  3. Updates shared global state (_latest_worker_statuses, metrics, alerts)
  4. Annotates the frame and stores it as _latest_annotated_frame

Both /stream and /status read from this shared state — they do NOT
re-run inference themselves. This eliminates the queue-starvation race.

Start with:
    uvicorn main:app --host 0.0.0.0 --port 8000 --reload
"""

import asyncio
import base64
import json
import logging
import os
import time
from contextlib import asynccontextmanager
from typing import Any, Optional

import cv2
import numpy as np
from fastapi import FastAPI, WebSocket, WebSocketDisconnect, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel

# ── Internal modules ──────────────────────────────────────────────────────────
from detection import VideoProcessor, encode_frame_as_jpeg
from logic import PPEValidator, WorkerStatus, partition_detections
from metrics import MetricsEngine
from alerts import AlertHistory, generate_violation_alerts

# ── Logging setup ─────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    datefmt="%Y-%m-%dT%H:%M:%S",
)
logger = logging.getLogger("PPE.main")


# ── Global singletons (initialised in lifespan) ───────────────────────────────
video_processor:  VideoProcessor
ppe_validator:    PPEValidator
metrics_engine:   MetricsEngine
alert_history:    AlertHistory

# ── Configuration (override via environment variables) ────────────────────────
MODEL_PATH        = os.getenv("PPE_MODEL_PATH",    "yolov8n.pt")
CAMERA_INDEX      = int(os.getenv("PPE_CAMERA",    "0"))
CONF_THRESHOLD    = float(os.getenv("PPE_CONF",    "0.40"))
PROCESS_EVERY     = int(os.getenv("PPE_SKIP",      "2"))
SNAPSHOT_DIR      = os.getenv("PPE_SNAPSHOT_DIR",  "snapshots")
WS_BROADCAST_HZ   = float(os.getenv("PPE_WS_HZ",  "15"))

_APP_START_TIME   = time.time()

# ── Shift Management Global State ─────────────────────────────────────────────
ROSTER_DATA = [
    {"ID": "W-01", "Name": "Alex",  "Zone": "Area A (Hazardous)"},
    {"ID": "W-02", "Name": "John",  "Zone": "Area B (Loading)"},
    {"ID": "W-03", "Name": "Sarah", "Zone": "Area A (Hazardous)"},
    {"ID": "W-04", "Name": "Mike",  "Zone": "Area C (Assembly)"},
    {"ID": "W-05", "Name": "David", "Zone": "Area B (Loading)"},
]
ACTIVE_ZONE = "Area A (Hazardous)"

class ZoneUpdateRequest(BaseModel):
    zone: str

# ── Shared Pipeline State (written by _ppe_loop, read by endpoints) ───────────
_latest_worker_statuses: list[WorkerStatus]  = []
_latest_annotated_frame: Optional[np.ndarray] = None
_latest_frame_id: int = 0


# ── Background PPE Processing Task ────────────────────────────────────────────

async def _ppe_loop() -> None:
    """
    Shared background task that continuously:
      1. Pulls frames from VideoProcessor queue
      2. Runs PPE / fall / zone validation
      3. Annotates fallen-worker bboxes onto the frame
      4. Updates all shared global state (worker statuses, metrics, alerts)

    Both /stream and /status read from this shared state.
    """
    global _latest_worker_statuses, _latest_annotated_frame, _latest_frame_id
    loop = asyncio.get_event_loop()

    logger.info("PPE background processing loop started.")

    while True:
        try:
            result = await loop.run_in_executor(
                None, video_processor.get_latest_result, 0.5
            )

            if result is None:
                await asyncio.sleep(0.05)
                continue

            # ── 1. PPE + Fall + Zone validation ──────────────────────────
            persons, helmets, vests = partition_detections(result.detections)
            worker_statuses = ppe_validator.evaluate(
                persons, helmets, vests,
                roster_data=ROSTER_DATA,
                active_zone=ACTIVE_ZONE,
            )

            # ── 2. Unified Worker Annotation ─────────────────────────────
            frame = result.annotated_frame.copy() if result.annotated_frame is not None else None
            if frame is not None:
                for ws in worker_statuses:
                    x1, y1 = int(ws.bbox.x1), int(ws.bbox.y1)
                    x2, y2 = int(ws.bbox.x2), int(ws.bbox.y2)
                    
                    # Determine color: Green if compliant, Red if violation, Bright Red if falling
                    if ws.is_falling:
                        color = (0, 0, 255) # Bright Red
                        status_label = "🆘 FALLEN!"
                    elif not ws.is_compliant:
                        color = (50, 50, 255) # Red-ish
                        status_label = f"⚠️ {ws.worker_name} (MISSING PPE)"
                    else:
                        color = (0, 255, 0) # Green
                        status_label = f"✅ {ws.worker_name}"

                    # Draw Box
                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                    
                    # Draw Label Background
                    (w, h), _ = cv2.getTextSize(status_label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
                    cv2.rectangle(frame, (x1, y1 - h - 10), (x1 + w + 10, y1), color, -1)
                    cv2.putText(frame, status_label, (x1 + 5, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

            # ── 3. Compute violations + generate alerts ───────────────────
            frame_alerts: list[dict] = []
            violation_count = 0

            for ws_info in worker_statuses:
                if not ws_info.is_compliant:
                    violation_count += 1
                    new_alerts = generate_violation_alerts(
                        worker_id=ws_info.worker_id,
                        has_helmet=ws_info.has_helmet,
                        has_vest=ws_info.has_vest,
                        is_falling=ws_info.is_falling,
                        risk_score=ws_info.risk_score,
                        wrong_zone=ws_info.wrong_zone,
                        worker_name=ws_info.worker_name,
                        assigned_zone=ws_info.assigned_zone,
                    )
                    frame_alerts.extend(new_alerts)

            # ── 4. Update shared global state ────────────────────────────
            _latest_worker_statuses = worker_statuses
            _latest_annotated_frame = frame
            _latest_frame_id        = result.frame_id

            metrics_engine.update(
                total_workers=len(persons),
                violation_count=violation_count,
            )

            if frame_alerts:
                alert_history.push_many(frame_alerts)

        except Exception as exc:
            logger.error("PPE loop error: %s", exc, exc_info=True)
            await asyncio.sleep(0.1)


# ── Lifespan manager ──────────────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    global video_processor, ppe_validator, metrics_engine, alert_history

    logger.info("═══════════════════════════════════════════════")
    logger.info("  PPE Safety Monitoring System — Starting Up  ")
    logger.info("═══════════════════════════════════════════════")

    metrics_engine = MetricsEngine()
    alert_history  = AlertHistory(max_size=20)
    ppe_validator  = PPEValidator()

    video_processor = VideoProcessor(
        model_path=MODEL_PATH,
        camera_index=CAMERA_INDEX,
        conf_threshold=CONF_THRESHOLD,
        process_every=PROCESS_EVERY,
        snapshot_dir=SNAPSHOT_DIR,
    )
    video_processor.load_model()
    video_processor.start()

    # Start the single shared PPE processing task
    ppe_task = asyncio.create_task(_ppe_loop(), name="PPE-Loop")

    logger.info("System ready.")
    logger.info("═══════════════════════════════════════════════")

    yield

    logger.info("Shutting down PPE system …")
    ppe_task.cancel()
    try:
        await ppe_task
    except asyncio.CancelledError:
        pass
    video_processor.stop()
    logger.info("Shutdown complete.")


# ── FastAPI app ───────────────────────────────────────────────────────────────

app = FastAPI(
    title="AI PPE Safety Monitoring API",
    version="1.0.0",
    description=(
        "Real-time PPE detection and compliance monitoring powered by YOLOv8. "
        "Exposes WebSocket streaming and REST status endpoints."
    ),
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── REST Endpoints ────────────────────────────────────────────────────────────

@app.get(
    "/status",
    summary="System Status",
    tags=["Health"],
    response_class=JSONResponse,
)
async def get_status() -> dict[str, Any]:
    """
    Return current system health, metrics snapshot, recent alerts,
    and per-worker PPE detail.
    """
    uptime_seconds = round(time.time() - _APP_START_TIME, 1)
    snap           = metrics_engine.snapshot()

    # Count falling workers from latest statuses
    falling_count = sum(1 for ws in _latest_worker_statuses if ws.is_falling)

    return {
        "status":          "running" if video_processor.is_running else "degraded",
        "camera_open":     video_processor.camera_open,
        "model":           MODEL_PATH,
        "uptime_seconds":  uptime_seconds,
        "metrics":         snap,
        "falling_workers": falling_count,
        "recent_alerts":   alert_history.get_recent(),
        "workers_detail":  [ws.to_dict() for ws in _latest_worker_statuses],
        "shift": {
            "active_zone": ACTIVE_ZONE,
            "roster":      ROSTER_DATA,
        },
        "config": {
            "camera_index":    CAMERA_INDEX,
            "conf_threshold":  CONF_THRESHOLD,
            "process_every_n": PROCESS_EVERY,
            "ws_broadcast_hz": WS_BROADCAST_HZ,
        },
    }


@app.get(
    "/alerts",
    summary="Recent Alerts",
    tags=["Alerts"],
    response_class=JSONResponse,
)
async def get_alerts() -> dict[str, Any]:
    """Return the last N alerts generated by the system."""
    return {
        "count":  len(alert_history),
        "alerts": alert_history.get_recent(),
    }


@app.post(
    "/metrics/reset",
    summary="Reset Session Metrics",
    tags=["Metrics"],
    response_class=JSONResponse,
)
async def reset_metrics() -> dict[str, str]:
    """Flush cumulative session counters back to zero."""
    metrics_engine.reset_session()
    alert_history.clear()
    logger.info("Session metrics reset via API.")
    return {"message": "Session metrics reset successfully."}


@app.get("/health", include_in_schema=False)
async def health_check() -> dict[str, str]:
    if not video_processor.is_running:
        raise HTTPException(status_code=503, detail="Video processor not running.")
    return {"status": "ok"}


@app.post(
    "/config/zone",
    summary="Update Active Camera Zone",
    tags=["Config"],
    response_class=JSONResponse,
)
async def update_zone(req: ZoneUpdateRequest) -> dict[str, str]:
    global ACTIVE_ZONE
    ACTIVE_ZONE = req.zone
    logger.info("Active camera zone updated to: %s", ACTIVE_ZONE)
    return {"status": "success", "active_zone": ACTIVE_ZONE}


@app.get(
    "/config/roster",
    summary="Get Shift Roster",
    tags=["Config"],
    response_class=JSONResponse,
)
async def get_roster() -> dict[str, Any]:
    return {"roster": ROSTER_DATA, "active_zone": ACTIVE_ZONE}


# ── MJPEG Stream ──────────────────────────────────────────────────────────────

@app.get("/stream", summary="MJPEG Video Stream", tags=["Stream"])
async def mjpeg_stream() -> StreamingResponse:
    """
    Serves a live MJPEG stream of annotated frames.
    Reads from _latest_annotated_frame (set by the shared _ppe_loop task).
    """
    async def frame_generator():
        boundary = b"--frame\r\nContent-Type: image/jpeg\r\n\r\n"
        loop = asyncio.get_event_loop()
        last_frame_id = -1

        while True:
            frame = _latest_annotated_frame
            fid   = _latest_frame_id

            if frame is None or fid == last_frame_id:
                await asyncio.sleep(0.033)   # ~30fps max
                continue

            last_frame_id = fid

            try:
                jpeg = await loop.run_in_executor(None, encode_frame_as_jpeg, frame)
                yield boundary + jpeg + b"\r\n"
            except Exception as enc_err:
                logger.warning("MJPEG encode error: %s", enc_err)

            await asyncio.sleep(0)

    return StreamingResponse(
        frame_generator(),
        media_type="multipart/x-mixed-replace; boundary=frame",
    )


# ── WebSocket Streaming Endpoint ──────────────────────────────────────────────

@app.websocket("/ws")
async def websocket_stream(websocket: WebSocket) -> None:
    """
    Real-time WebSocket endpoint. Reads from shared state (no extra inference).
    """
    await websocket.accept()
    client_host = websocket.client.host if websocket.client else "unknown"
    logger.info("WebSocket client connected: %s", client_host)

    frame_interval = 1.0 / WS_BROADCAST_HZ
    loop           = asyncio.get_event_loop()
    last_frame_id  = -1

    try:
        while True:
            tick_start = loop.time()

            # Read from shared state (no queue drain)
            worker_statuses = _latest_worker_statuses
            frame           = _latest_annotated_frame
            fid             = _latest_frame_id

            if fid == last_frame_id or frame is None:
                await websocket.send_json({"heartbeat": True, "timestamp": time.time()})
                await asyncio.sleep(frame_interval)
                continue

            last_frame_id = fid

            snap = metrics_engine.snapshot()

            # Encode frame
            frame_b64 = None
            try:
                jpeg_bytes = await loop.run_in_executor(None, encode_frame_as_jpeg, frame)
                frame_b64  = base64.b64encode(jpeg_bytes).decode("utf-8")
            except Exception as enc_err:
                logger.warning("WS frame encode error: %s", enc_err)

            payload = {
                "workers":        snap["workers"],
                "violations":     snap["violations"],
                "safe_workers":   snap["safe_workers"],
                "compliance":     snap["compliance"],
                "fps":            snap["fps"],
                "frame_id":       fid,
                "timestamp":      time.time(),
                "recent_alerts":  alert_history.get_recent(),
                "workers_detail": [ws.to_dict() for ws in worker_statuses],
                "frame":          frame_b64,
            }

            await websocket.send_text(json.dumps(payload, default=str))

            elapsed = loop.time() - tick_start
            sleep   = max(0.0, frame_interval - elapsed)
            if sleep > 0:
                await asyncio.sleep(sleep)

    except WebSocketDisconnect:
        logger.info("WebSocket client disconnected: %s", client_host)
    except Exception as exc:
        logger.error("WebSocket error for %s: %s", client_host, exc, exc_info=True)
        try:
            await websocket.close(code=1011, reason="Internal server error.")
        except Exception:
            pass


# ── Dev entrypoint ────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8000,
        reload=False,
        log_level="info",
        access_log=True,
    )
