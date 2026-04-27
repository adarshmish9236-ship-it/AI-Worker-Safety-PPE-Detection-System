# AI-Powered Multi-PPE Safety Monitoring System — Backend

## Project Structure

```
backend/
├── main.py          # FastAPI app + WebSocket + REST endpoints
├── detection.py     # YOLOv8 model + OpenCV video pipeline
├── logic.py         # PPE spatial association & violation engine
├── metrics.py       # Real-time compliance statistics
├── alerts.py        # Structured alert generation & history
├── requirements.txt # Python dependencies
└── .env.example     # Environment variable reference
```

---

## Setup Instructions

### 1. Create & activate a virtual environment

```bash
# Windows
python -m venv .venv
.venv\Scripts\activate

# Linux / macOS
python -m venv .venv
source .venv/bin/activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

> **Note:** `ultralytics` will automatically download `yolov8n.pt` (~6 MB) on the first run if it is not present locally.

### 3. (Optional) Configure environment variables

Copy `.env.example` to `.env` and adjust values:

```bash
copy .env.example .env   # Windows
cp  .env.example .env    # Linux/macOS
```

Key settings:

| Variable          | Default       | Description                              |
|-------------------|---------------|------------------------------------------|
| `PPE_MODEL_PATH`  | `yolov8n.pt`  | YOLO weights file path                   |
| `PPE_CAMERA`      | `0`           | Webcam device index                      |
| `PPE_CONF`        | `0.40`        | Minimum detection confidence             |
| `PPE_SKIP`        | `2`           | Inference runs every Nth frame           |
| `PPE_SNAPSHOT_DIR`| `snapshots`   | Directory for violation JPEG snapshots   |
| `PPE_WS_HZ`       | `15`          | WebSocket broadcast rate (fps)           |

---

## Run Command

```bash
# From inside the backend/ directory:
uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```

Or directly via Python:

```bash
python main.py
```

---

## API Reference

### `GET /status`

Returns system health and a live metrics snapshot.

**Response example:**
```json
{
  "status": "running",
  "camera_open": true,
  "model": "yolov8n.pt",
  "uptime_seconds": 42.1,
  "metrics": {
    "workers": 3,
    "violations": 1,
    "safe_workers": 2,
    "compliance": 66.67,
    "fps": 14.8,
    "frames_processed": 312,
    "session_stats": {
      "total_workers_seen": 900,
      "total_violations_seen": 300,
      "session_compliance": 66.67
    }
  },
  "recent_alerts": [...]
}
```

### `GET /alerts`

Returns the last 10 alerts.

### `POST /metrics/reset`

Resets session counters to zero.

### `GET /stream`

MJPEG live video stream for browser/VLC debugging.

### `WebSocket /ws`

Real-time JSON stream at the configured Hz rate.

**Payload per frame:**
```json
{
  "workers":        3,
  "violations":     1,
  "safe_workers":   2,
  "compliance":     66.67,
  "fps":            14.8,
  "frame_id":       312,
  "timestamp":      1714000000.0,
  "alerts":         [
    {
      "id":         "helmet_missing_2024-...",
      "type":       "helmet_missing",
      "message":    "Helmet Missing — Worker exposed to head injury risk",
      "severity":   "high",
      "timestamp":  "2024-04-23T08:00:00+00:00",
      "worker_id":  2
    }
  ],
  "recent_alerts":  [...],
  "workers_detail": [
    {
      "worker_id":   0,
      "compliant":   true,
      "has_helmet":  true,
      "has_vest":    true,
      "missing_ppe": [],
      "confidence":  0.91,
      "bbox":        {"x1": 120, "y1": 80, "x2": 240, "y2": 420}
    }
  ],
  "frame": "<base64-JPEG>"
}
```

---

## Architecture Notes

### Threading model

```
┌─────────────────────────────────┐
│  Background Thread              │
│  VideoProcessor._capture_loop() │
│  - Reads webcam frames          │
│  - Runs YOLO inference          │
│  - Pushes FrameResult → Queue   │
└───────────────┬─────────────────┘
                │  thread-safe Queue (max 5 frames)
┌───────────────▼─────────────────┐
│  asyncio Event Loop (FastAPI)   │
│  /ws WebSocket handler          │
│  - Polls queue via executor     │
│  - Runs PPE logic               │
│  - Updates metrics & alerts     │
│  - Sends JSON to client         │
└─────────────────────────────────┘
```

### Frame skipping

`PPE_SKIP=2` means the capture loop reads every frame (to drain the camera buffer and avoid lag) but only runs YOLO inference on every 2nd frame. Increase this value on slower hardware.

### PPE association

Helmet and vest detections are spatially matched to person bounding boxes:
- **Helmet** centroid must fall in the **top 45%** of the person bbox (head region).
- **Vest** centroid must fall between **15%–85%** vertically (torso region).

This avoids false associations from overlapping workers in dense scenes.

---

## Requirements

- Python 3.10+
- A connected webcam
- CUDA-capable GPU recommended (CPU inference works but is slower)
