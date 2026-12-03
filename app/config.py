"""Runtime configuration. Every value can be overridden with an environment
variable (or a `.env` file loaded by run.sh / the systemd unit)."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _get(name: str, default, cast=str):
    raw = os.getenv(name)
    if raw is None or raw == "":
        return default
    if cast is bool:
        return raw.strip().lower() in ("1", "true", "yes", "on")
    return cast(raw)


# --- model -----------------------------------------------------------------
MODEL_PATH = Path(_get("MODEL_PATH", str(ROOT / "models" / "student_kd.onnx")))
ORT_THREADS = _get("ORT_THREADS", 3, int)          # Pi 5 has 4 cores; leave one for camera + web

# --- camera ----------------------------------------------------------------
# auto -> picamera2, then OpenCV (USB / V4L2), then simulated feed
CAMERA_BACKEND = _get("CAMERA_BACKEND", "auto")     # auto | picamera2 | opencv | sim
CAMERA_INDEX = _get("CAMERA_INDEX", "0")            # index, device path or video file for opencv
CAMERA_WIDTH = _get("CAMERA_WIDTH", 1280, int)
CAMERA_HEIGHT = _get("CAMERA_HEIGHT", 720, int)
CAMERA_FPS = _get("CAMERA_FPS", 30, int)
CAMERA_FLIP = _get("CAMERA_FLIP", "none")           # none | h | v | both  (mirror/rotate mounting)
SIM_SOURCE = _get("SIM_SOURCE", "")                 # optional image/video used by the sim camera

# --- scanning --------------------------------------------------------------
SCAN_FPS = _get("SCAN_FPS", 6.0, float)             # max inferences per second
FACE_MODE = _get("FACE_MODE", "auto")               # auto (find face) | frame (whole frame)
THRESHOLD = _get("THRESHOLD", 0.5, float)           # fake-probability decision point
UNCERTAIN_BAND = _get("UNCERTAIN_BAND", 0.08, float)
SMOOTHING = _get("SMOOTHING", 0.35, float)          # EMA weight of the newest reading
WARMUP_READINGS = _get("WARMUP_READINGS", 4, int)
FACE_MARGIN = _get("FACE_MARGIN", 0.25, float)

# --- streaming & storage ---------------------------------------------------
STREAM_FPS = _get("STREAM_FPS", 15, int)
STREAM_WIDTH = _get("STREAM_WIDTH", 960, int)
STREAM_QUALITY = _get("STREAM_QUALITY", 72, int)
CAPTURE_DIR = Path(_get("CAPTURE_DIR", str(ROOT / "data" / "captures")))
MAX_CAPTURES = _get("MAX_CAPTURES", 200, int)
MAX_UPLOAD_MB = _get("MAX_UPLOAD_MB", 8, int)

HOST = _get("HOST", "0.0.0.0")
PORT = _get("PORT", 8000, int)
