"""Full flow on real (rendered) video: upload -> MotionDetector -> SORT ->
rules / anomaly model -> rows in the events table."""

import numpy as np

from ai_models.sim import anomalous_trajectory, make_dataset
from backend.tests.conftest import render_scene

DOOR = [[470, 380], [620, 380], [620, 470], [470, 470]]


def _upload(client, headers, cam_id, path, kind):
    with open(path, "rb") as f:
        r = client.post(f"/api/cameras/{cam_id}/{kind}", files={"video": ("clip.mp4", f, "video/mp4")}, headers=headers)
    assert r.status_code == 202, r.text
    # TestClient runs background tasks before returning, so the job is finished
    return client.get(f"/api/jobs/{r.json()['id']}", headers=headers).json()


def test_intrusion_is_reported_without_calibration(client, admin, tmp_path):
    cam = client.post("/api/cameras", json={"name": "yard", "fps": 10}, headers=admin).json()
    client.post(f"/api/cameras/{cam['id']}/zones", json={"name": "service_door", "polygon": DOOR}, headers=admin)

    rng = np.random.default_rng(4)
    trajs = make_dataset(3, 0, seed=4) + [anomalous_trajectory("intrusion", rng)]
    video = render_scene(tmp_path / "clip.mp4", trajs, 400)

    job = _upload(client, admin, cam["id"], video, "analyze")
    assert job["status"] == "done", job
    assert "not calibrated" in job["message"]
    evs = client.get(f"/api/events?camera_id={cam['id']}&kind=zone_intrusion", headers=admin).json()
    assert len(evs) >= 1
    assert evs[0]["details"]["zone"] == "service_door"


def test_calibration_then_anomaly_detection(client, admin, tmp_path):
    cam = client.post("/api/cameras", json={"name": "plaza", "fps": 10}, headers=admin).json()

    normal = render_scene(tmp_path / "normal.mp4", make_dataset(130, 0, seed=8), 3000, seed=8)
    job = _upload(client, admin, cam["id"], normal, "calibrate")
    assert job["status"] == "done", job["message"]
    assert client.get(f"/api/cameras/{cam['id']}", headers=admin).json()["calibrated"]

    # this test is about the plumbing, not about accuracy (that is what
    # experiments/ is for), so use a looser threshold than the default
    from backend.app.config import get_settings

    get_settings().anomaly_threshold = 0.95

    rng = np.random.default_rng(9)
    trajs = make_dataset(6, 0, seed=9) + [anomalous_trajectory("running", rng), anomalous_trajectory("wrong_way", rng)]
    test = render_scene(tmp_path / "test.mp4", trajs, 700, seed=9)
    job = _upload(client, admin, cam["id"], test, "analyze")
    assert job["status"] == "done"
    anomalies = client.get(f"/api/events?camera_id={cam['id']}&kind=anomaly", headers=admin).json()
    assert anomalies, "expected the runner or the wrong-way walker to be flagged"
    assert all(0.95 <= e["score"] <= 1.0 for e in anomalies)
    assert len(anomalies) <= 4  # 8 people in the clip, 2 of them odd
    assert anomalies[0]["details"]["why"]


def test_too_little_normal_footage_fails_cleanly(client, admin, tmp_path):
    cam = client.post("/api/cameras", json={"name": "short", "fps": 10}, headers=admin).json()
    video = render_scene(tmp_path / "short.mp4", make_dataset(4, 0, seed=1), 200)
    job = _upload(client, admin, cam["id"], video, "calibrate")
    assert job["status"] == "failed"
    assert "need at least 40" in job["message"]
