import os

import numpy as np
import pytest
from fastapi.testclient import TestClient


@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("JWT_SECRET_KEY", "test-secret-key-that-is-long-enough-1234")
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path / 'test.db'}")
    monkeypatch.setenv("SAT_DATA_DIR", str(tmp_path / "data"))
    from backend.app import config

    config._settings = None  # fresh settings for each test
    from backend.app.main import app

    with TestClient(app) as c:
        yield c
    config._settings = None


def login(client, username="admin", password="admin-pass-123"):
    r = client.post("/api/auth/token", data={"username": username, "password": password})
    assert r.status_code == 200, r.text
    return {"Authorization": f"Bearer {r.json()['access_token']}"}


@pytest.fixture()
def admin(client):
    r = client.post("/api/auth/register", json={"username": "admin", "password": "admin-pass-123"})
    assert r.status_code == 201
    return login(client)


def render_scene(path, trajs, n_frames, seed=0):
    from ai_models.sim import compose_scene
    from ai_models.sim.render import write_video

    gt, _ = compose_scene(trajs, n_frames, np.random.default_rng(seed))
    write_video(str(path), gt)
    return path


# keep these out of the test ids
os.environ.setdefault("SAT_DETECTOR", "motion")
