import json
import time

import pytest
from fastapi.testclient import TestClient

from sackcount import api as api_mod
from sackcount.synth import Scene, write_video
from sackcount.webhooks import sign, verify
from tests.test_pipeline import TruthTracker

SCENE = Scene(n_sacks=5, speed=11.0, seed=21)


@pytest.fixture()
def client(tmp_path):
    store = api_mod.JobStore(tmp_path / "runs", make_tracker=lambda det: TruthTracker(SCENE))
    with TestClient(api_mod.create_app(store)) as c:
        yield c


def wait(client, job_id, timeout=60):
    end = time.time() + timeout
    while time.time() < end:
        job = client.get(f"/api/jobs/{job_id}").json()
        if job["status"] in ("done", "failed", "stopped"):
            return job
        time.sleep(0.1)
    raise AssertionError("job did not finish")


def test_upload_count_and_download(client, tmp_path):
    clip = tmp_path / "dock.mp4"
    write_video(clip, SCENE)
    with clip.open("rb") as f:
        r = client.post(
            "/api/jobs",
            files={"file": ("dock.mp4", f, "video/mp4")},
            data={"line": "0.55,0.05,0.55,0.95", "expected": "6"},
        )
    assert r.status_code == 202
    job = wait(client, r.json()["id"])
    assert job["status"] == "done", job["error"]
    assert job["counts"]["net"] == 5
    assert job["report"]["reconciliation"]["status"] == "short"
    csv = client.get(f"/api/jobs/{job['id']}/files/events.csv")
    assert csv.status_code == 200 and csv.text.startswith("track_id,direction")
    assert client.get(f"/api/jobs/{job['id']}/preview.jpg").headers["content-type"] == "image/jpeg"
    assert client.get("/api/jobs").json()[0]["id"] == job["id"]


def test_rejects_bad_input(client):
    assert client.post("/api/jobs", data={"line": "1,2,3"}).status_code == 422
    assert client.post("/api/jobs", data={"source": "http://example.com/x"}).status_code == 422
    r = client.post("/api/jobs", data={"source": "rtsp://cam/1", "line": "0.5,0.5,0.5,0.5"})
    assert r.status_code == 422
    assert client.get("/api/jobs/nope").status_code == 404
    assert client.get("/api/jobs/nope/files/../../etc/passwd").status_code == 404


def test_api_key(monkeypatch, client):
    monkeypatch.setattr(api_mod, "settings", api_mod.settings.__class__(api_key="k"))
    store = api_mod.JobStore(api_mod.settings.runs_dir, make_tracker=lambda det: TruthTracker(SCENE))
    with TestClient(api_mod.create_app(store)) as c:
        assert c.post("/api/demo").status_code == 401


def test_webhook_signature_roundtrip():
    body = json.dumps({"type": "count"}).encode()
    header = sign("s3cret", body)
    assert verify("s3cret", body, header)
    assert not verify("other", body, header)
    assert not verify("s3cret", body + b" ", header)
    assert not verify("s3cret", body, sign("s3cret", body, ts=int(time.time()) - 3600))
