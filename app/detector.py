"""Face finding + ONNX deepfake classifier (CPU only, no PyTorch)."""
import base64
import logging

import cv2
import numpy as np
import onnxruntime as ort

from . import config

log = logging.getLogger("deepshield.detector")

_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def b64_jpeg(img_bgr, quality=82) -> str:
    ok, buf = cv2.imencode(".jpg", img_bgr, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return base64.b64encode(buf).decode() if ok else ""


class FaceFinder:
    """OpenCV Haar cascade (bundled in models/): no download, runs in a few ms."""

    def __init__(self):
        # bundled copy first, so it works with any OpenCV build (apt, pip 4.x, pip 5.x)
        path = str(config.ROOT / "models" / "haarcascade_frontalface_default.xml")
        self.cascade = cv2.CascadeClassifier(path)
        if self.cascade.empty():
            raise RuntimeError(f"could not load face cascade at {path}")
        self._prev = None

    def reset(self):
        self._prev = None

    def find(self, frame):
        """Largest face as (x, y, w, h) in frame pixels, smoothed over time, or None."""
        h, w = frame.shape[:2]
        scale = 320.0 / w if w > 320 else 1.0
        small = cv2.resize(frame, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA) if scale != 1 else frame
        gray = cv2.equalizeHist(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY))
        faces = self.cascade.detectMultiScale(gray, scaleFactor=1.15, minNeighbors=5, minSize=(30, 30))
        if len(faces) == 0:
            self._prev = None
            return None
        x, y, fw, fh = max(faces, key=lambda f: f[2] * f[3])
        box = np.array([x, y, fw, fh], dtype=np.float32) / scale
        if self._prev is not None and np.abs((box[:2] + box[2:] / 2) - (self._prev[:2] + self._prev[2:] / 2)).max() < box[2] * 0.5:
            box = 0.5 * box + 0.5 * self._prev      # damp jitter while the face stays put
        self._prev = box
        return tuple(int(v) for v in box)


def expand_square(box, shape, margin):
    """Grow a face box by `margin`, make it square, clip to the frame."""
    x, y, w, h = box
    side = max(w, h) * (1 + 2 * margin)
    cx, cy = x + w / 2, y + h / 2
    x0, y0 = int(max(0, cx - side / 2)), int(max(0, cy - side / 2))
    x1, y1 = int(min(shape[1], cx + side / 2)), int(min(shape[0], cy + side / 2))
    return x0, y0, x1 - x0, y1 - y0


class Classifier:
    def __init__(self, model_path=config.MODEL_PATH):
        if not model_path.exists():
            raise FileNotFoundError(f"ONNX model not found at {model_path}")
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = config.ORT_THREADS
        opts.inter_op_num_threads = 1
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(str(model_path), opts, providers=["CPUExecutionProvider"])
        self.model_name = model_path.name
        # warm-up so the first live reading is not slow
        dummy = np.zeros((224, 224, 3), np.uint8)
        self.predict(dummy)
        log.info("model loaded: %s", model_path)

    @staticmethod
    def _prepare(face_bgr):
        """Same transform as training: resize 256 -> centre crop 224 -> ImageNet normalise."""
        rgb = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2RGB)
        interp = cv2.INTER_AREA if min(rgb.shape[:2]) > 256 else cv2.INTER_LINEAR
        rgb = cv2.resize(rgb, (256, 256), interpolation=interp)
        crop = rgb[16:240, 16:240]
        arr = ((crop.astype(np.float32) / 255.0) - _MEAN) / _STD
        return crop, arr.transpose(2, 0, 1)

    @staticmethod
    def _fft(chw):
        f = np.fft.fftshift(np.fft.fft2(chw, axes=(-2, -1)), axes=(-2, -1))
        return np.log(np.abs(f) + 1e-6).astype(np.float32)

    def predict(self, face_bgr, want_heatmap=False):
        crop_rgb, chw = self._prepare(face_bgr)
        logit, spatial = self.session.run(
            None, {"input": chw[None], "input_freq": self._fft(chw)[None]}
        )
        prob = float(1.0 / (1.0 + np.exp(-float(logit[0, 0]))))
        heat = self._heatmap(spatial[0], crop_rgb) if want_heatmap else None
        return prob, heat

    @staticmethod
    def _heatmap(fmap, crop_rgb):
        """Activation map of the last conv block (channel-weighted, normalised).
        It shows where the backbone responds most; it is not gradient-based Grad-CAM++."""
        weights = np.abs(fmap).mean(axis=(1, 2))
        cam = np.maximum((fmap * weights[:, None, None]).sum(0), 0)
        rng = cam.max() - cam.min()
        cam = (cam - cam.min()) / rng if rng > 0 else np.zeros_like(cam)
        cam = cv2.resize(cam.astype(np.float32), (224, 224), interpolation=cv2.INTER_CUBIC)
        color = cv2.applyColorMap((np.clip(cam, 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
        base = cv2.cvtColor(crop_rgb, cv2.COLOR_RGB2BGR)
        return cv2.addWeighted(color, 0.5, base, 0.5, 0)
