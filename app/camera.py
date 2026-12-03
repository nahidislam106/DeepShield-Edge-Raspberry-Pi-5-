"""Camera backends. One capture thread keeps the newest frame in memory;
readers (scanner + MJPEG stream) never block the camera."""
import logging
import threading
import time

import cv2
import numpy as np

from . import config

log = logging.getLogger("deepshield.camera")


class CameraError(RuntimeError):
    pass


# --------------------------------------------------------------------------
# backends: each exposes open(), read() -> BGR ndarray, close(), name
# --------------------------------------------------------------------------
class PiCamera2Backend:
    name = "Pi camera (libcamera)"

    def open(self):
        try:
            from picamera2 import Picamera2  # installed via apt: python3-picamera2
        except Exception as exc:
            raise CameraError(f"picamera2 not available: {exc}")
        try:
            self.cam = Picamera2()
            cfg = self.cam.create_video_configuration(
                main={"size": (config.CAMERA_WIDTH, config.CAMERA_HEIGHT), "format": "RGB888"},
                controls={"FrameRate": float(config.CAMERA_FPS)},
            )
            self.cam.configure(cfg)
            self.cam.start()
        except Exception as exc:
            raise CameraError(f"Pi camera did not start: {exc}")

    def read(self):
        # "RGB888" in libcamera is stored B,G,R in memory, which is what OpenCV expects.
        return self.cam.capture_array("main")

    def close(self):
        try:
            self.cam.stop()
            self.cam.close()
        except Exception:
            pass


class OpenCVBackend:
    name = "USB / V4L2 camera"

    def open(self):
        src = config.CAMERA_INDEX
        src = int(src) if str(src).isdigit() else src
        self.cap = cv2.VideoCapture(src)
        if not self.cap.isOpened():
            raise CameraError(f"OpenCV could not open camera '{src}'")
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.CAMERA_WIDTH)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.CAMERA_HEIGHT)
        self.cap.set(cv2.CAP_PROP_FPS, config.CAMERA_FPS)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    def read(self):
        ok, frame = self.cap.read()
        if not ok:
            raise CameraError("camera returned no frame")
        return frame

    def close(self):
        self.cap.release()


class SimBackend:
    """No hardware needed: loops SIM_SOURCE (image or video) or draws a test card."""
    name = "Simulated camera"

    def open(self):
        self.t0 = time.time()
        self.cap = None
        self.img = None
        src = config.SIM_SOURCE
        if src:
            img = cv2.imread(src)
            if img is not None:
                self.img = img
            else:
                self.cap = cv2.VideoCapture(src)
                if not self.cap.isOpened():
                    raise CameraError(f"cannot open SIM_SOURCE '{src}'")

    def read(self):
        time.sleep(1.0 / config.CAMERA_FPS)
        w, h = config.CAMERA_WIDTH, config.CAMERA_HEIGHT
        if self.img is not None:
            return cv2.resize(self.img, (w, h))
        if self.cap is not None:
            ok, frame = self.cap.read()
            if not ok:
                self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ok, frame = self.cap.read()
            return cv2.resize(frame, (w, h))
        t = time.time() - self.t0
        x = np.linspace(0, 255, w, dtype=np.uint8)[None, :].repeat(h, 0)
        frame = np.dstack([x, np.full_like(x, 70), x[:, ::-1]])
        cx = int((0.5 + 0.35 * np.sin(t)) * w)
        cv2.circle(frame, (cx, h // 2), 110, (230, 230, 230), -1)
        cv2.putText(frame, "SIMULATED CAMERA", (40, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 3)
        return frame

    def close(self):
        if self.cap is not None:
            self.cap.release()


BACKENDS = {"picamera2": PiCamera2Backend, "opencv": OpenCVBackend, "sim": SimBackend}


# --------------------------------------------------------------------------
class Camera:
    def __init__(self):
        self._lock = threading.Condition()
        self._frame = None
        self._seq = 0
        self._jpeg = (0, b"")
        self._stop = threading.Event()
        self._thread = None
        self.backend = None
        self.error = None
        self.size = (config.CAMERA_WIDTH, config.CAMERA_HEIGHT)
        self.fps = 0.0

    # ---- lifecycle ----
    def start(self):
        order = [config.CAMERA_BACKEND] if config.CAMERA_BACKEND != "auto" else ["picamera2", "opencv", "sim"]
        errors = []
        for key in order:
            backend = BACKENDS[key]()
            try:
                backend.open()
                self.backend = backend
                break
            except CameraError as exc:
                errors.append(f"{key}: {exc}")
                log.warning("camera backend failed - %s", exc)
        if self.backend is None:
            self.error = "; ".join(errors)
            raise CameraError(self.error)
        if self.backend.name == SimBackend.name and config.CAMERA_BACKEND == "auto":
            self.error = "No camera found, showing a simulated feed. " + "; ".join(errors)
        log.info("camera: %s", self.backend.name)
        self._thread = threading.Thread(target=self._loop, daemon=True, name="camera")
        self._thread.start()

    def stop(self):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=2)
        if self.backend:
            self.backend.close()

    def _loop(self):
        flip = {"h": 1, "v": 0, "both": -1}.get(config.CAMERA_FLIP)
        n, t0 = 0, time.time()
        while not self._stop.is_set():
            try:
                frame = self.backend.read()
            except CameraError as exc:
                self.error = str(exc)
                time.sleep(0.5)
                continue
            if flip is not None:
                frame = cv2.flip(frame, flip)
            with self._lock:
                self._frame = frame
                self._seq += 1
                self.size = (frame.shape[1], frame.shape[0])
                self._lock.notify_all()
            n += 1
            if time.time() - t0 >= 2:
                self.fps = n / (time.time() - t0)
                n, t0 = 0, time.time()

    # ---- readers ----
    def latest(self):
        """-> (frame_bgr | None, seq). Frame must be treated as read-only."""
        with self._lock:
            return self._frame, self._seq

    def wait_newer(self, seq, timeout=1.0):
        with self._lock:
            self._lock.wait_for(lambda: self._seq != seq, timeout=timeout)
            return self._frame, self._seq

    def jpeg(self):
        """Newest frame as JPEG, encoded once per frame and shared by all viewers."""
        frame, seq = self.latest()
        if frame is None:
            return 0, b""
        if self._jpeg[0] != seq:
            w = config.STREAM_WIDTH
            if frame.shape[1] > w:
                frame = cv2.resize(frame, (w, int(frame.shape[0] * w / frame.shape[1])), interpolation=cv2.INTER_AREA)
            ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, config.STREAM_QUALITY])
            if ok:
                self._jpeg = (seq, buf.tobytes())
        return self._jpeg
