"""End-to-end check with the simulated camera (no hardware needed):
    python tests/smoke_test.py
"""
import os, sys, time
os.environ.update(CAMERA_BACKEND="sim", FACE_MODE="frame", CAPTURE_DIR="/tmp/deepshield-test-captures")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from fastapi.testclient import TestClient
from app.main import app

with TestClient(app) as c:
    assert c.get("/api/health").json()["status"] == "ok"
    time.sleep(3)
    st = c.get("/api/state").json()
    assert st["phase"] == "scanning" and 0 <= st["score"] <= 1, st["phase"]
    assert c.post("/api/settings", json={"threshold": 0.7}).json()["threshold"] == 0.7
    snap = c.post("/api/captures").json()
    assert c.get(f"/api/captures/{snap['id']}.jpg").status_code == 200
    assert c.delete(f"/api/captures/{snap['id']}").status_code == 200
    assert c.get("/api/captures/../../etc/passwd.jpg").status_code in (404, 422)
    assert c.get("/").status_code == 200
    print("OK  scan latency %.0f ms, %.1f readings/s" % (st["latency_ms"], st["infer_fps"]))
