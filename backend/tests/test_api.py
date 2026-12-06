from backend.tests.conftest import login

DOOR = [[470, 380], [620, 380], [620, 470], [470, 470]]


def test_health(client):
    assert client.get("/api/health").json() == {"ok": True}


def test_first_user_is_admin_then_registration_is_closed(client, admin):
    assert client.get("/api/auth/me", headers=admin).json()["role"] == "admin"
    # anonymous registration is no longer allowed
    r = client.post("/api/auth/register", json={"username": "eve", "password": "password123"})
    assert r.status_code == 401
    # admin can add an operator
    r = client.post("/api/auth/register", json={"username": "guard1", "password": "password123"}, headers=admin)
    assert r.status_code == 201 and r.json()["role"] == "operator"


def test_wrong_password_and_bad_token(client, admin):
    r = client.post("/api/auth/token", data={"username": "admin", "password": "nope-nope"})
    assert r.status_code == 401
    assert client.get("/api/cameras", headers={"Authorization": "Bearer garbage"}).status_code == 401
    assert client.get("/api/cameras").status_code == 401


def test_operator_cannot_change_cameras(client, admin):
    client.post("/api/auth/register", json={"username": "guard1", "password": "password123"}, headers=admin)
    op = login(client, "guard1", "password123")
    assert client.post("/api/cameras", json={"name": "x"}, headers=op).status_code == 403
    assert client.get("/api/cameras", headers=op).status_code == 200


def test_camera_and_zone_crud(client, admin):
    cam = client.post("/api/cameras", json={"name": "Lobby", "fps": 10}, headers=admin).json()
    r = client.post(f"/api/cameras/{cam['id']}/zones", json={"name": "door", "polygon": DOOR}, headers=admin)
    assert r.status_code == 201
    got = client.get(f"/api/cameras/{cam['id']}", headers=admin).json()
    assert got["zones"][0]["name"] == "door" and got["calibrated"] is False

    bad = client.post(
        f"/api/cameras/{cam['id']}/zones", json={"name": "line", "polygon": [[0, 0], [1, 1]]}, headers=admin
    )
    assert bad.status_code == 422

    assert client.delete(f"/api/cameras/{cam['id']}/zones/{r.json()['id']}", headers=admin).status_code == 204
    assert client.delete(f"/api/cameras/{cam['id']}", headers=admin).status_code == 204
    assert client.get(f"/api/cameras/{cam['id']}", headers=admin).status_code == 404


def test_rejects_non_video_upload(client, admin):
    cam = client.post("/api/cameras", json={"name": "c"}, headers=admin).json()
    r = client.post(
        f"/api/cameras/{cam['id']}/analyze",
        files={"video": ("x.exe", b"MZ...", "application/octet-stream")},
        headers=admin,
    )
    assert r.status_code == 400


def test_event_review_and_stats(client, admin):
    from backend.app.db import SessionLocal
    from backend.app.models import Event

    cam = client.post("/api/cameras", json={"name": "c"}, headers=admin).json()
    with SessionLocal() as db:
        for k in ("anomaly", "loitering", "anomaly"):
            db.add(Event(camera_id=cam["id"], kind=k, track_id=1, frame_idx=0, video_time_s=0, score=0.995, details={}))
        db.commit()

    evs = client.get("/api/events?kind=anomaly", headers=admin).json()
    assert len(evs) == 2
    client.patch(f"/api/events/{evs[0]['id']}", json={"status": "confirmed"}, headers=admin)
    client.patch(f"/api/events/{evs[1]['id']}", json={"status": "dismissed", "note": "cleaner"}, headers=admin)
    assert client.patch(f"/api/events/{evs[1]['id']}", json={"status": "maybe"}, headers=admin).status_code == 422

    s = client.get("/api/stats", headers=admin).json()
    assert s["by_kind"] == {"anomaly": 2, "loitering": 1}
    assert s["reviewed_precision"] == 0.5
    assert len(client.get("/api/events?status=new", headers=admin).json()) == 1
