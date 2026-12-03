<p align="center">
  <img src="banner.png" alt="DeepShield Edge Banner" width="100%">
</p>

<h1 align="center">DeepShield Edge</h1>

<p align="center">
  <strong>A portable, real-time deepfake scanner for Raspberry Pi 5</strong>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Platform-Raspberry%20Pi%205-%23C51A4A?logo=raspberrypi&logoColor=white" alt="Platform">
  <img src="https://img.shields.io/badge/Runtime-ONNX%20Runtime-%23005CED?logo=onnx&logoColor=white" alt="Runtime">
  <img src="https://img.shields.io/badge/Model-4.8%20MB%20(MobileNetV3--Small%2BFFT)-%2300D4AA" alt="Model">
  <img src="https://img.shields.io/badge/Inference-Real--time%20(~30%20FPS)-%23F9A825" alt="Inference">
  <img src="https://img.shields.io/badge/Offline-Capable-%23238636" alt="Offline">
  <img src="https://img.shields.io/badge/License-MIT-%234C1" alt="License">
</p>

---

## Overview

**DeepShield Edge** brings deepfake detection to the edge. A Raspberry Pi 5 runs a knowledge-distilled MobileNetV3-Small + FFT model (4.8 MB) via ONNX Runtime—entirely on CPU, no PyTorch, no cloud. The Pi camera captures a face, the model scores it in real time, and a touch-friendly web UI displays the verdict on the Pi's own screen or any device on the local network.

| Feature | Details |
|---------|---------|
| **Hardware** | Raspberry Pi 5 (4 GB+), 27 W PSU, active cooler, Pi Camera Module 3 |
| **Backend** | Python 3.11, FastAPI, ONNX Runtime (CPU) |
| **Model** | `student_kd.onnx` — MobileNetV3-Small + FFT branch, 4.8 MB |
| **Face Detection** | OpenCV Haar cascade (bundled, offline) |
| **Frontend** | Vanilla HTML/CSS/JS, fonts bundled, works offline |
| **Camera** | `picamera2` (native), USB webcam fallback, simulated feed for testing |

---

## Screenshots

<p align="center">
  <img src="demo_screen_shot.jpeg" alt="DeepShield Edge on Raspberry Pi 7\" Touchscreen" width="80%">
  <br>
  <em>DeepShield Edge running on Raspberry Pi 5 with 7" touchscreen — live camera feed, real-time verdict, confidence ruler, and attribution map</em>
</p>

---

## Quick Start

### On Raspberry Pi (Raspberry Pi OS Bookworm, 64-bit)

```bash
# 1. Unzip and enter the project
unzip deepshield-pi.zip && cd deepshield-pi

# 2. Verify the camera works
rpicam-hello -t 3000

# 3. Install dependencies & systemd service
bash deploy/install.sh

# 4. Start the server
./run.sh
# Open http://<pi-ip>:8000 in a browser
```

### Installation Options

| Command | Effect |
|---------|--------|
| `bash deploy/install.sh` | Install dependencies only |
| `bash deploy/install.sh --service` | Install + enable systemd service (auto-start on boot) |
| `bash deploy/install.sh --kiosk` | Install + service + Chromium kiosk mode on Pi display |

---

## Usage

1. **Position** — Point the camera at a single face, 30–100 cm away, in even lighting.
2. **Scan** — The model needs ~4 readings before showing a verdict: **Authentic**, **Synthetic**, or **Unsure**.
3. **Threshold** — Drag the black notch on the ruler to adjust strictness.
4. **Capture** — "Save snapshot" stores the frame + score in `data/captures/`.
5. **Whole Frame** — Bypasses face detection; scores the image center. Use for tricky angles.

---

## Configuration

Copy `.env.example` to `.env` and adjust:

```bash
CAMERA_FLIP=both          # Rotate camera 180° if mounted upside-down
SCAN_FPS=15               # Lower = cooler, less frequent inference
CAMERA_BACKEND=picamera2  # Options: picamera2, opencv (USB), sim
ORT_THREADS=4             # ONNX Runtime intra-op threads
THRESHOLD=0.5             # Decision boundary (0.0–1.0)
```

---

## API Reference

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/api/stream` | MJPEG live video stream |
| `GET` | `/api/state` | Current verdict, score, face box, 20 s history |
| `GET` | `/api/status` | Camera health, CPU temp, memory, throttling |
| `POST` | `/api/settings` | Update `{threshold, scanning, face_mode}` |
| `POST` | `/api/captures` | Save current frame + score |
| `GET` | `/api/captures` | List saved captures |
| `DELETE` | `/api/captures/{id}` | Delete a capture |
| `POST` | `/api/predict` | Upload an image (DeepShield-compatible response + `face_found`) |

---

## Testing Without a Pi

```bash
# Install Python dependencies
pip install -r requirements.txt

# Run with simulated camera
CAMERA_BACKEND=sim FACE_MODE=frame ./run.sh

# Run smoke test
python tests/smoke_test.py
```

Optional: `SIM_SOURCE=/path/to/video.mp4` to replay a video as the camera feed.

---

## Project Structure

```
deepshield-pi/
├── app/           # Backend: camera, detector, pipeline, FastAPI routes
├── frontend/      # UI: index.html, styles, scripts, bundled fonts
├── models/        # ONNX model + Haar cascade XML
├── deploy/        # install.sh, systemd unit, kiosk launcher
├── tools/         # PyTorch training + ONNX export scripts (requires torch)
├── tests/         # Smoke test
├── data/          # Captures (created at runtime)
├── .env.example   # Configuration template
├── run.sh         # Entry point
└── requirements.txt
```

---

## Known Limitations

- **Domain gap**: The model was trained on dataset images. Live camera input adds lighting variation, motion blur, and compression artifacts it never saw. Scores can swing—treat results as **indicative, not proof**.
- **Attribution map**: The "Where the model looks" overlay is a last-conv-layer activation map, not gradient-based Grad-CAM++.
- **Face detection**: Haar cascades work best on frontal faces. Use **Whole Frame** mode for profiles or occluded faces.
- **No authentication**: Run on a trusted network only.
- **CPU only**: No GPU/NPU acceleration; ONNX Runtime uses CPU threads.

---

## Roadmap

- [ ] Model quantization (INT8) for faster inference
- [ ] Support for Pi AI Kit (Hailo-8L) acceleration
- [ ] Multi-face tracking with per-face verdicts
- [ ] WebRTC streaming for lower-latency remote viewing
- [ ] Signed capture logs for audit trails

---

## License

MIT License — see [LICENSE](LICENSE) for details.

---

## Acknowledgments

- Original DeepShield research & PyTorch model
- ONNX Runtime team for edge inference
- Raspberry Pi Foundation for `picamera2` and Pi 5 hardware
- OpenCV for Haar cascade face detection

---

<p align="center">
  <sub>Built for the edge. Runs anywhere a Pi 5 fits.</sub>
</p>