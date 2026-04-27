"""
detection.py — YOLOv8 Video Processing Pipeline
=================================================
Handles webcam capture, frame preprocessing, model inference,
and produces structured DetectedObject lists per frame.

Architecture
------------
VideoProcessor runs in a dedicated daemon thread.
It pushes results into a thread-safe queue consumed by the WebSocket
handler — fully decoupled from FastAPI's async event loop.
"""

import logging
import queue
import threading
import time
import random
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from logic import BBox, DetectedObject

logger = logging.getLogger(__name__)

# ── Configuration constants ───────────────────────────────────────────────────
DEFAULT_CAMERA_INDEX:   int   = 0
DEFAULT_FRAME_WIDTH:    int   = 640
DEFAULT_FRAME_HEIGHT:   int   = 480
DEFAULT_CONF_THRESHOLD: float = 0.40   # minimum detection confidence
DEFAULT_PROCESS_EVERY:  int   = 2      # run inference on every Nth frame
MAX_QUEUE_SIZE:         int   = 5      # frames buffered between producer/consumer
JPEG_QUALITY:           int   = 75     # lower = smaller payload, faster stream
DEMO_MODE:              bool  = True    # uses YOLO persons + simulates PPE gear (yolov8n has no helmet/vest class)

# Labels the model must detect; any unlisted class is ignored
TARGET_LABELS: set[str] = {"person", "helmet", "vest", "hard hat", "safety vest"}


# ── Frame result dataclass ────────────────────────────────────────────────────

class FrameResult:
    """
    Encapsulates everything produced from processing one video frame.
    """

    __slots__ = ("detections", "annotated_frame", "timestamp", "frame_id")

    def __init__(
        self,
        detections:      list[DetectedObject],
        annotated_frame: Optional[np.ndarray],
        frame_id:        int,
    ) -> None:
        self.detections      = detections
        self.annotated_frame = annotated_frame
        self.timestamp       = time.time()
        self.frame_id        = frame_id


# ── Main Video Processor ──────────────────────────────────────────────────────

class VideoProcessor:
    """
    Manages webcam lifecycle and YOLO inference in a background thread.

    Usage
    -----
        vp = VideoProcessor(model_path="yolov8n.pt")
        vp.start()
        result: FrameResult = vp.get_latest_result(timeout=1.0)
        vp.stop()
    """

    def __init__(
        self,
        model_path:       str   = "yolov8n.pt",
        camera_index:     int   = DEFAULT_CAMERA_INDEX,
        frame_width:      int   = DEFAULT_FRAME_WIDTH,
        frame_height:     int   = DEFAULT_FRAME_HEIGHT,
        conf_threshold:   float = DEFAULT_CONF_THRESHOLD,
        process_every:    int   = DEFAULT_PROCESS_EVERY,
        snapshot_dir:     Optional[str] = None,
    ) -> None:
        self.model_path      = model_path
        self.camera_index    = camera_index
        self.frame_width     = frame_width
        self.frame_height    = frame_height
        self.conf_threshold  = conf_threshold
        self.process_every   = process_every
        self.snapshot_dir    = Path(snapshot_dir) if snapshot_dir else None

        self._model          = None          # Ultralytics YOLO instance
        self._cap: Optional[cv2.VideoCapture] = None
        self._result_queue:  queue.Queue     = queue.Queue(maxsize=MAX_QUEUE_SIZE)
        self._thread:        Optional[threading.Thread] = None
        self._stop_event:    threading.Event = threading.Event()
        self._frame_counter: int  = 0
        self._is_running:    bool = False

    # ── Lifecycle ─────────────────────────────────────────────────────────────

    def load_model(self) -> None:
        """
        Load the YOLO model. Call this once at application startup.
        Raises RuntimeError if the model cannot be loaded.
        """
        try:
            from ultralytics import YOLO  # lazy import; avoids slow startup if unused
            logger.info("Loading YOLO model from '%s' …", self.model_path)
            self._model = YOLO(self.model_path)
            logger.info("Model loaded successfully. Classes: %s",
                        list(self._model.names.values())[:10])
        except Exception as exc:
            logger.critical("Failed to load YOLO model: %s", exc, exc_info=True)
            raise RuntimeError(f"Model load failure: {exc}") from exc

    def start(self) -> None:
        """Open the webcam and start the background processing thread."""
        if self._is_running:
            logger.warning("VideoProcessor.start() called while already running.")
            return

        self._open_camera()
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._capture_loop,
            name="PPE-VideoProcessor",
            daemon=True,
        )
        self._thread.start()
        self._is_running = True
        logger.info("Video processing thread started (camera=%d).", self.camera_index)

    def stop(self) -> None:
        """Signal the background thread to stop and release camera resources."""
        logger.info("Stopping video processor …")
        self._stop_event.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=5.0)
        self._release_camera()
        self._is_running = False
        logger.info("Video processor stopped.")

    # ── Public result access ──────────────────────────────────────────────────

    def get_latest_result(self, timeout: float = 0.5) -> Optional[FrameResult]:
        """
        Block until a new FrameResult is available or `timeout` elapses.

        Returns None on timeout — callers should handle gracefully.
        """
        try:
            return self._result_queue.get(timeout=timeout)
        except queue.Empty:
            return None

    @property
    def is_running(self) -> bool:
        return self._is_running and not self._stop_event.is_set()

    @property
    def camera_open(self) -> bool:
        return self._cap is not None and self._cap.isOpened()

    # ── Internal: camera management ───────────────────────────────────────────

    def _open_camera(self) -> None:
        """Open webcam; raise RuntimeError on failure."""
        logger.info("Opening camera %d …", self.camera_index)
        cap = cv2.VideoCapture(self.camera_index, cv2.CAP_DSHOW)  # CAP_DSHOW avoids init lag on Windows

        if not cap.isOpened():
            # Fallback: try without backend hint
            cap = cv2.VideoCapture(self.camera_index)

        if not cap.isOpened():
            raise RuntimeError(
                f"Cannot open camera at index {self.camera_index}. "
                "Ensure a webcam is connected and not in use by another app."
            )

        cap.set(cv2.CAP_PROP_FRAME_WIDTH,  self.frame_width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.frame_height)
        cap.set(cv2.CAP_PROP_FPS,          30)
        cap.set(cv2.CAP_PROP_BUFFERSIZE,   1)   # minimal buffer → lower latency

        self._cap = cap
        logger.info("Camera opened: %dx%d", self.frame_width, self.frame_height)

    def _release_camera(self) -> None:
        if self._cap and self._cap.isOpened():
            self._cap.release()
            logger.info("Camera released.")
        self._cap = None

    # ── Internal: processing loop ─────────────────────────────────────────────

    def _capture_loop(self) -> None:
        """
        Main loop running in the background thread.
        Reads frames, applies frame-skip, runs inference, enqueues results.
        """
        consecutive_failures = 0
        MAX_FAILURES = 30

        while not self._stop_event.is_set():
            if not self._cap or not self._cap.isOpened():
                logger.error("Camera disconnected during capture loop.")
                break

            ret, raw_frame = self._cap.read()

            if not ret:
                consecutive_failures += 1
                logger.warning("Frame read failed (%d/%d).", consecutive_failures, MAX_FAILURES)
                if consecutive_failures >= MAX_FAILURES:
                    logger.critical("Camera unresponsive after %d attempts. Stopping.", MAX_FAILURES)
                    break
                time.sleep(0.05)
                continue

            consecutive_failures = 0
            self._frame_counter  += 1

            # ── Frame skipping ──────────────────────────────────────────
            if self._frame_counter % self.process_every != 0:
                continue   # skip inference; keep reading to drain the buffer

            frame = self._preprocess(raw_frame)
            detections, annotated = self._run_inference(frame)

            result = FrameResult(
                detections=detections,
                annotated_frame=annotated,
                frame_id=self._frame_counter,
            )

            # Non-blocking put: drop old frames if consumer is slow
            try:
                self._result_queue.put_nowait(result)
            except queue.Full:
                try:
                    self._result_queue.get_nowait()   # discard oldest
                except queue.Empty:
                    pass
                self._result_queue.put_nowait(result)

        logger.info("Capture loop exited after %d frames.", self._frame_counter)

    # ── Internal: frame preprocessing ────────────────────────────────────────

    def _preprocess(self, frame: np.ndarray) -> np.ndarray:
        """
        Resize frame to the configured resolution (preserves aspect ratio by
        padding is skipped here for speed — direct resize is faster for
        real-time use).
        """
        if frame.shape[1] != self.frame_width or frame.shape[0] != self.frame_height:
            frame = cv2.resize(
                frame,
                (self.frame_width, self.frame_height),
                interpolation=cv2.INTER_LINEAR,
            )
        return frame

    # ── Internal: YOLO inference ──────────────────────────────────────────────

    def _run_inference(
        self, frame: np.ndarray
    ) -> tuple[list[DetectedObject], np.ndarray]:
        """
        Run YOLOv8 inference and extract structured DetectedObject list.

        Returns:
            (detections, annotated_frame)
            annotated_frame is the original frame with bounding boxes drawn.
        """
        if self._model is None:
            logger.error("Model not loaded — skipping inference.")
            return [], frame.copy()

        try:
            results = self._model.predict(
                frame,
                conf=self.conf_threshold,
                verbose=False,          # suppress per-frame console spam
                stream=False,
            )
        except Exception as exc:
            logger.error("Inference error: %s", exc, exc_info=True)
            return [], frame.copy()

        detections: list[DetectedObject] = []
        annotated   = frame.copy()
        names       = self._model.names  # {int: str}

        for result in results:
            if result.boxes is None:
                continue

            for box in result.boxes:
                conf  = float(box.conf[0])
                cls   = int(box.cls[0])
                label = names.get(cls, "unknown").lower()

                # Skip classes we don't care about
                if label not in TARGET_LABELS:
                    continue

                x1, y1, x2, y2 = map(float, box.xyxy[0])
                bbox = BBox(x1, y1, x2, y2)

                detections.append(DetectedObject(
                    label=label,
                    confidence=conf,
                    bbox=bbox,
                ))

                pass # Drawing moved to main.py for better status integration


        if DEMO_MODE:
            demo_detections = []
            for det in detections:
                if det.label == "person":
                    # 80% chance to wear helmet
                    if random.random() < 0.8:
                        hx1 = det.bbox.x1 + (det.bbox.x2 - det.bbox.x1) * 0.3
                        hx2 = det.bbox.x1 + (det.bbox.x2 - det.bbox.x1) * 0.7
                        hy1 = det.bbox.y1
                        hy2 = det.bbox.y1 + (det.bbox.y2 - det.bbox.y1) * 0.2
                        
                        demo_detections.append(DetectedObject("helmet", 0.95, BBox(hx1, hy1, hx2, hy2)))
                    
                    # 70% chance to wear vest
                    if random.random() < 0.7:
                        vx1 = det.bbox.x1 + (det.bbox.x2 - det.bbox.x1) * 0.2
                        vx2 = det.bbox.x1 + (det.bbox.x2 - det.bbox.x1) * 0.8
                        vy1 = det.bbox.y1 + (det.bbox.y2 - det.bbox.y1) * 0.25
                        vy2 = det.bbox.y1 + (det.bbox.y2 - det.bbox.y1) * 0.75
                        
                        demo_detections.append(DetectedObject("vest", 0.90, BBox(vx1, vy1, vx2, vy2)))
            
            detections.extend(demo_detections)

        return detections, annotated

    # ── Snapshot utility ──────────────────────────────────────────────────────

    def save_snapshot(self, frame: np.ndarray, label: str = "violation") -> Optional[Path]:
        """
        Persist a frame to disk as a JPEG snapshot.
        Returns the path written, or None on failure.
        """
        if self.snapshot_dir is None:
            return None

        self.snapshot_dir.mkdir(parents=True, exist_ok=True)
        ts   = time.strftime("%Y%m%d_%H%M%S")
        path = self.snapshot_dir / f"{label}_{ts}_{self._frame_counter}.jpg"

        try:
            cv2.imwrite(str(path), frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
            logger.info("Snapshot saved: %s", path)
            return path
        except Exception as exc:
            logger.warning("Failed to save snapshot: %s", exc)
            return None


# ── Helpers ───────────────────────────────────────────────────────────────────

def _label_color(label: str) -> tuple[int, int, int]:
    """Return a BGR color tuple per detection class."""
    palette = {
        "person":      (255, 200, 100),  # light blue
        "helmet":      (0,   200, 80),   # green
        "hard hat":    (0,   200, 80),
        "vest":        (0,   165, 255),  # orange
        "safety vest": (0,   165, 255),
    }
    return palette.get(label.lower(), (180, 180, 180))


def encode_frame_as_jpeg(frame: np.ndarray) -> bytes:
    """
    Convert an annotated OpenCV frame to a JPEG byte payload.
    Used by the WebSocket streamer for efficient transmission.
    """
    ok, buffer = cv2.imencode(
        ".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY]
    )
    if not ok:
        raise ValueError("JPEG encoding failed.")
    return buffer.tobytes()
