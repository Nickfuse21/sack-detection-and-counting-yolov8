"""Live cameras that drop, come back, or stay away."""

import numpy as np
import pytest

from sackcount import pipeline
from sackcount.api import Job, JobStore
from sackcount.counter import LineCounter, Track
from sackcount.detectors import DetectorConfig
from sackcount.geometry import CountLine
from sackcount.pipeline import CountingRun, Outage, RunConfig, hide_password, summarize

URL = "rtsp://user:secret@cam/bay"
LINE = CountLine((0.5, 0.0), (0.5, 1.0))


class FakeCamera:
    """Sends n frames, then stops like a dropped stream."""

    def __init__(self, n, size=(100, 200)):
        self.left, self.size = n, size

    def get(self, prop):
        h, w = self.size
        return {
            pipeline.cv2.CAP_PROP_FPS: 90_000.0,
            pipeline.cv2.CAP_PROP_FRAME_COUNT: -9.2e18,
            pipeline.cv2.CAP_PROP_FRAME_WIDTH: w,
            pipeline.cv2.CAP_PROP_FRAME_HEIGHT: h,
        }[prop]

    def read(self):
        if self.left == 0:
            return False, None
        self.left -= 1
        clock.t += 1.0
        return True, np.zeros((*self.size, 3), np.uint8)

    def release(self):
        pass


class Clock:
    t = 0.0

    def monotonic(self):
        return self.t

    def sleep(self, s):
        self.t += s


clock = Clock()


@pytest.fixture()
def cameras(monkeypatch):
    """Each entry is one connection attempt: a camera, or None when it cannot be reached."""
    clock.t = 0.0
    plan = []
    monkeypatch.setattr(pipeline, "time", clock)

    def open_source(_):
        cam = plan.pop(0) if plan else None
        if cam is None:
            raise ValueError("cannot open")
        return cam

    monkeypatch.setattr(pipeline, "open_source", open_source)
    return plan


def moving_bags():
    """One bag crosses in every ten frames."""
    seen = {"i": 0}

    def track(frame):
        assert frame.shape[:2] == (100, 200)
        n, step = divmod(seen["i"], 10)
        seen["i"] += 1
        x = 20 + step * 18
        return [Track(n, (x - 5, 40, x + 5, 60), 0.9)]

    return track


def test_counting_goes_on_after_a_drop(cameras):
    cameras += [FakeCamera(15), None, FakeCamera(0), FakeCamera(15, size=(50, 100)), None]
    run = CountingRun(URL, moving_bags(), RunConfig(line=LINE, expected=3, reconnect_max_s=30))
    progress = list(run)
    rep = run.report()
    assert rep["counts"]["net"] == 3
    assert not all(p.connected for p in progress) and progress[0].connected
    # waits of 1, 2 and 4 s, then the frame that ends the outage
    assert rep["outages"][0] == {"from_s": 15.0, "to_s": 23.0, "length_s": 8.0}
    assert rep["camera_lost"] and rep["outages"][1]["from_s"] == 37.0
    assert rep["reconciliation"]["status"] == "matched" and rep["reconciliation"]["complete"] is False
    assert rep["events"][-1]["time_s"] > 23, "times follow the clock, not the frame number"
    assert rep["video"]["fps"] == 25.0 and progress[0].total_frames is None


def test_stop_works_while_the_camera_is_away(cameras):
    cameras += [FakeCamera(5)]
    run = CountingRun(URL, moving_bags(), RunConfig(line=LINE))
    for p in run:
        if not p.connected:
            break
    rep = run.report()
    assert clock.t < 6 and not rep["camera_lost"]
    assert len(rep["outages"]) == 1


def test_camera_that_never_opens_is_an_error(cameras):
    with pytest.raises(ValueError):
        CountingRun(URL, moving_bags(), RunConfig(line=LINE))


def test_job_reports_the_lost_camera_and_hides_the_password(cameras, tmp_path):
    cameras += [FakeCamera(5), FakeCamera(5)]
    store = JobStore(tmp_path, make_tracker=lambda det: moving_bags())
    sent = []
    store.webhook = type("Hook", (), {"send": lambda self, payload: sent.append(payload["type"])})()
    job = Job("j1", name=hide_password(URL))
    store._work(job, URL, RunConfig(line=LINE, reconnect_max_s=20), DetectorConfig())
    assert job.status == "stopped" and "did not come back within 20 s" in job.error
    assert sent[0] == "camera.lost" and sent[-1] == "job.finished"
    assert sent.count("camera.lost") == 2 and sent.count("camera.back") == 1
    assert "secret" not in str(job.public())


def test_open_error_hides_the_password():
    assert hide_password("rtsp://admin:p@ss@10.0.0.5:554/s1") == "rtsp://10.0.0.5:554/s1"
    assert hide_password("rtsp://10.0.0.5/s1?at=a@b") == "rtsp://10.0.0.5/s1?at=a@b"


def test_an_outage_is_not_a_pause_and_does_not_slow_the_pace():
    c = LineCounter(CountLine((100, 0), (100, 200)))
    from sackcount.counter import CountEvent

    c.events = [CountEvent(i, "in", 0, t, 0.9, "sack") for i, t in enumerate([5, 10, 100, 115])]
    rep = summarize(c, RunConfig(), 25, 1500, 120, duration_s=120, outages=[Outage(12, 72)])
    assert rep["idle_gaps"] == [{"from_s": 72, "to_s": 100, "length_s": 28}]
    assert rep["unwatched_s"] == 60 and rep["rate_per_min"] == 4.0
