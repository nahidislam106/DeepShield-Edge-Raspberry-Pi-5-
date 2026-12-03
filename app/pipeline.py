"""Background scanner: newest frame -> face -> ONNX -> smoothed verdict."""
import json
import logging
import threading
import time
from collections import deque

import cv2

from . import config
from .detector import Classifier, FaceFinder, b64_jpeg, expand_square

log = logging.getLogger("deepshield.pipeline")


class Pipeline:
    def __init__(self, camera, classifier: Classifier):
        self.camera = camera
        self.clf = classifier
        self.finder = FaceFinder()
        self.settings = {
            "scanning": True,
            "threshold": config.THRESHOLD,
            "face_mode": config.FACE_MODE,
        }
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = None
        self._history = deque(maxlen=120)      # (unix time, raw, smoothed)
        self._smooth = None
        self._readings = 0
        self._misses = 0
        self._state = self._blank("idle")
        self.infer_fps = 0.0
        self.latency_ms = 0.0

    # ---- control ----
    def start(self):
        self._thread = threading.Thread(target=self._run, daemon=True, name="scanner")
        self._thread.start()

    def stop(self):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=2)

    def update_settings(self, **kw):
        with self._lock:
            if "threshold" in kw:
                self.settings["threshold"] = min(0.95, max(0.05, float(kw["threshold"])))
            if "scanning" in kw:
                self.settings["scanning"] = bool(kw["scanning"])
            if kw.get("face_mode") in ("auto", "frame"):
                self.settings["face_mode"] = kw["face_mode"]
                self._reset_reading()
            return dict(self.settings)

    # ---- state ----
    @staticmethod
    def _blank(phase):
        return {"phase": phase, "face": None, "raw": None, "score": None,
                "verdict": phase, "face_img": None, "heat_img": None, "reading_id": 0}

    def _reset_reading(self):
        self._smooth, self._readings, self._misses = None, 0, 0
        self._history.clear()
        self.finder.reset()

    def _verdict(self, score):
        t, band = self.settings["threshold"], config.UNCERTAIN_BAND
        if self._readings < config.WARMUP_READINGS:
            return "warming"
        if score >= t + band:
            return "synthetic"
        if score <= t - band:
            return "authentic"
        return "uncertain"

    def get_state(self):
        with self._lock:
            st = dict(self._state)
            st["settings"] = dict(self.settings)
            st["history"] = [[round(t, 2), round(r, 4), round(s, 4)] for t, r, s in self._history]
            st["frame"] = {"w": self.camera.size[0], "h": self.camera.size[1]}
            st["infer_fps"] = round(self.infer_fps, 1)
            st["latency_ms"] = round(self.latency_ms, 1)
            st["now"] = round(time.time(), 2)
            return st

    # ---- loop ----
    def _run(self):
        last_seq, period = -1, 1.0 / config.SCAN_FPS
        times = deque(maxlen=20)
        while not self._stop.is_set():
            t0 = time.perf_counter()
            frame, seq = self.camera.latest()
            if frame is None or seq == last_seq:
                time.sleep(0.01)
                continue
            last_seq = seq
            try:
                if not self.settings["scanning"]:
                    with self._lock:
                        self._state = self._blank("paused")
                    time.sleep(0.15)
                    continue
                self._scan(frame)
            except Exception:
                log.exception("scan failed")
                time.sleep(0.5)
            dt = time.perf_counter() - t0
            self.latency_ms = dt * 1000
            times.append(time.time())
            if len(times) > 1:
                self.infer_fps = (len(times) - 1) / (times[-1] - times[0])
            time.sleep(max(0.0, period - dt))

    def _scan(self, frame):
        h, w = frame.shape[:2]
        if self.settings["face_mode"] == "frame":
            side = min(h, w)
            box = ((w - side) // 2, (h - side) // 2, side, side)
        else:
            face = self.finder.find(frame)
            box = expand_square(face, frame.shape, config.FACE_MARGIN) if face else None

        if box is None:
            self._misses += 1
            if self._misses >= 5:                        # face really gone: forget the old reading
                with self._lock:
                    self._reset_reading()
                    self._state = self._blank("no_face")
            return

        self._misses = 0
        x, y, bw, bh = box
        crop = frame[y:y + bh, x:x + bw]
        raw, heat = self.clf.predict(crop, want_heatmap=True)
        a = config.SMOOTHING
        self._smooth = raw if self._smooth is None else a * raw + (1 - a) * self._smooth
        self._readings += 1
        thumb = cv2.resize(crop, (160, 160), interpolation=cv2.INTER_AREA)
        with self._lock:
            verdict = self._verdict(self._smooth)
            self._history.append((time.time(), raw, self._smooth))
            self._state = {
                "phase": "scanning",
                "verdict": verdict,
                "face": [x / w, y / h, bw / w, bh / h],
                "raw": round(raw, 4),
                "score": round(self._smooth, 4),
                "face_img": b64_jpeg(thumb, 80),
                "heat_img": b64_jpeg(heat, 80),
                "reading_id": self._state.get("reading_id", 0) + 1,
            }


# --------------------------------------------------------------------------
class CaptureStore:
    """Saves evidence snapshots (annotated frame + attention map + JSON result)."""

    def __init__(self, directory=config.CAPTURE_DIR):
        self.dir = directory
        self.dir.mkdir(parents=True, exist_ok=True)

    def save(self, frame, state):
        stamp = time.strftime("%Y%m%d-%H%M%S")
        cid = f"{stamp}-{int(time.time() * 1000) % 1000:03d}"
        img = frame.copy()
        if state.get("face"):
            h, w = img.shape[:2]
            fx, fy, fw, fh = state["face"]
            cv2.rectangle(img, (int(fx * w), int(fy * h)), (int((fx + fw) * w), int((fy + fh) * h)), (74, 26, 197), 3)
        cv2.imwrite(str(self.dir / f"{cid}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 88])
        meta = {
            "id": cid,
            "time": time.strftime("%Y-%m-%d %H:%M:%S"),
            "verdict": state.get("verdict"),
            "score": state.get("score"),
            "threshold": state["settings"]["threshold"],
            "has_face": bool(state.get("face")),
        }
        (self.dir / f"{cid}.json").write_text(json.dumps(meta))
        self._prune()
        return meta

    def list(self):
        items = []
        for p in sorted(self.dir.glob("*.json"), reverse=True):
            try:
                items.append(json.loads(p.read_text()))
            except (OSError, ValueError):
                continue
        return items

    def path(self, cid):
        if not cid.replace("-", "").isdigit():             # ids are digits and dashes only
            return None
        p = self.dir / f"{cid}.jpg"
        return p if p.exists() else None

    def delete(self, cid):
        if not cid.replace("-", "").isdigit():
            return False
        found = False
        for ext in ("jpg", "json"):
            p = self.dir / f"{cid}.{ext}"
            if p.exists():
                p.unlink()
                found = True
        return found

    def _prune(self):
        metas = sorted(self.dir.glob("*.json"))
        for old in metas[: max(0, len(metas) - config.MAX_CAPTURES)]:
            self.delete(old.stem)
