"""DeepShield Edge - FastAPI app: live camera stream, scanner state, snapshots."""
import asyncio
import logging
import time
from contextlib import asynccontextmanager

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from . import config, system
from .camera import Camera, CameraError
from .detector import Classifier, FaceFinder, b64_jpeg, expand_square
from .pipeline import CaptureStore, Pipeline

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s: %(message)s")
log = logging.getLogger("deepshield")

camera = Camera()
classifier: Classifier | None = None
pipeline: Pipeline | None = None
captures = CaptureStore()
upload_lock = asyncio.Lock()
_upload_finder: FaceFinder | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global classifier, pipeline
    classifier = Classifier()
    try:
        camera.start()
        pipeline = Pipeline(camera, classifier)
        pipeline.start()
    except CameraError as exc:
        log.error("camera unavailable: %s", exc)       # UI still loads and explains the problem
    yield
    if pipeline:
        pipeline.stop()
    camera.stop()


app = FastAPI(title="DeepShield Edge", version="2.0", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=config.ROOT / "frontend"), name="static")


@app.get("/")
def index():
    return FileResponse(config.ROOT / "frontend" / "index.html", headers={"Cache-Control": "no-cache"})


# ---- live data -----------------------------------------------------------
@app.get("/api/health")
@app.get("/health")
def health():
    return {"status": "ok", "model": classifier.model_name if classifier else None,
            "camera": camera.backend.name if camera.backend else None}


@app.get("/api/status")
def status():
    return {
        "camera": {
            "name": camera.backend.name if camera.backend else None,
            "ok": camera.backend is not None,
            "message": camera.error,
            "fps": round(camera.fps, 1),
            "width": camera.size[0], "height": camera.size[1],
        },
        "model": classifier.model_name if classifier else None,
        "system": system.snapshot(),
    }


@app.get("/api/state")
def state():
    if pipeline is None:
        return JSONResponse({"phase": "no_camera", "verdict": "no_camera", "history": [],
                             "settings": {"scanning": False, "threshold": config.THRESHOLD, "face_mode": config.FACE_MODE},
                             "frame": {"w": camera.size[0], "h": camera.size[1]}})
    return pipeline.get_state()


class Settings(BaseModel):
    threshold: float | None = None
    scanning: bool | None = None
    face_mode: str | None = None


@app.post("/api/settings")
def settings(body: Settings):
    if pipeline is None:
        raise HTTPException(503, "Scanner is not running because no camera was found.")
    return pipeline.update_settings(**body.model_dump(exclude_none=True))


async def _mjpeg():
    seq, delay = -1, 1.0 / config.STREAM_FPS
    while True:
        _, seq = await asyncio.to_thread(camera.wait_newer, seq, 1.0)
        _, jpg = await asyncio.to_thread(camera.jpeg)
        if jpg:
            yield b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: " + str(len(jpg)).encode() + b"\r\n\r\n" + jpg + b"\r\n"
        await asyncio.sleep(delay)


@app.get("/api/stream")
def stream():
    if camera.backend is None:
        raise HTTPException(503, "No camera available.")
    return StreamingResponse(_mjpeg(), media_type="multipart/x-mixed-replace; boundary=frame",
                             headers={"Cache-Control": "no-store"})


# ---- snapshots -----------------------------------------------------------
@app.post("/api/captures")
def save_capture():
    frame, _ = camera.latest()
    if frame is None or pipeline is None:
        raise HTTPException(503, "No camera frame to save yet.")
    return captures.save(frame, pipeline.get_state())


@app.get("/api/captures")
def list_captures():
    return captures.list()


@app.get("/api/captures/{cid}.jpg")
def get_capture(cid: str):
    p = captures.path(cid)
    if not p:
        raise HTTPException(404, "Snapshot not found.")
    return FileResponse(p, media_type="image/jpeg", filename=f"deepshield-{cid}.jpg")


@app.delete("/api/captures/{cid}")
def delete_capture(cid: str):
    if not captures.delete(cid):
        raise HTTPException(404, "Snapshot not found.")
    return {"deleted": cid}


# ---- one-off image check (same response shape as the original API) ------
@app.post("/api/predict")
@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    global _upload_finder
    data = await file.read()
    if not data:
        raise HTTPException(400, "The uploaded file is empty.")
    if len(data) > config.MAX_UPLOAD_MB * 1024 * 1024:
        raise HTTPException(413, f"Image is larger than {config.MAX_UPLOAD_MB} MB.")
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(400, "That file is not a readable image (use JPG or PNG).")

    def work():
        global _upload_finder
        _upload_finder = _upload_finder or FaceFinder()
        _upload_finder.reset()
        face = _upload_finder.find(img)
        crop = img
        if face:
            x, y, w, h = expand_square(face, img.shape, config.FACE_MARGIN)
            crop = img[y:y + h, x:x + w]
        return (face is not None, *classifier.predict(crop, want_heatmap=True))

    t0 = time.perf_counter()
    async with upload_lock:
        found, prob, heat = await asyncio.to_thread(work)

    return {
        "label": "FAKE" if prob >= 0.5 else "REAL",
        "probability": round(prob, 4),
        "confidence": round(max(prob, 1 - prob) * 100, 2),
        "face_found": found,
        "gradcam_overlay": b64_jpeg(heat),
        "processing_time_ms": round((time.perf_counter() - t0) * 1000, 2),
    }
