# AI-Powered Multi-PPE Safety Monitoring Dashboard

This is the frontend component for the AI-Powered Multi-PPE Safety Monitoring Dashboard. It provides a clean, premium, enterprise-grade UI using Streamlit.

## Features

- **Live Webcam Feed**: Seamless integration with OpenCV and YOLOv8 for real-time monitoring.
- **Dynamic Metric Cards**: Tracks Active Workers, Current Violations, and Compliance Level automatically.
- **Pitch-Perfect Demo Mode (USP)**: Simulates PPE violations based on bounding box coordinates. Perfect for hackathon pitches without the need to bring actual hard hats or safety vests to the demo!
- **Evidence Auto-Capture (USP)**: Automatically snapshots frames where violations occur and saves them locally for auditing.
- **Incident Logs & Export**: Real-time logging of violations with an easy 1-click CSV export feature.

## Setup Instructions

1. Ensure you have Python 3.8+ installed.
2. Navigate to this directory (`frontend`).
3. Install the dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Running the Application

To start the dashboard, run the following command from this directory:

```bash
streamlit run app.py
```

## Configuration

- Use the sidebar on the left to start the camera feed.
- Adjust the YOLOv8 model path if you have trained a custom weights file for PPE detection.
- By default, it will download and use `yolov8n.pt` and utilize the Demo Mode to simulate PPE violations on detected persons.
