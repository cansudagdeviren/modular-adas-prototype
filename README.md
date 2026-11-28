# Modular ADAS Prototype (Lane Detection, Vehicle Detection & Proximity Warning)

A modular Python-based Advanced Driver Assistance Systems (ADAS) prototype combining classical computer vision (OpenCV/NumPy) for lane tracking with YOLOv8 for real-time vehicle detection, multi-vehicle proximity scoring, and HUD visualization.

## Architecture

- **`main.py`**: Orchestrates video capture, FPS tracking, module execution, and real-time display.
- **`config.py`**: Centralizes tunable thresholds and runtime parameters (`AppConfig`).
- **`lane_detector.py`**: Extracts ROI edges/lines, filters lane boundaries, applies EMA smoothing, and computes lane departure offset (`LaneResult`).
- **`vehicle_detector.py`**: Runs YOLOv8 inference and maps detections into standardized `VehicleBox` data structures.
- **`collision_estimator.py`**: Selects the forward/target vehicle, computes per-vehicle proximity scores (`0.65 * height_ratio + 0.35 * width_ratio`), and assigns alert levels (`NONE`, `CAUTION`, `CRITICAL`).
- **`hud_renderer.py`**: Renders the lane corridor, all detected vehicle boxes with proximity scores, highlighted target vehicle, telemetry overlay, and warning banners.

## Demo

[Watch the ADAS Demo Video](demo.mp4)

## Setup & Usage

```bash
pip install opencv-python numpy ultralytics

