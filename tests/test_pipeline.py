from pathlib import Path

import numpy as np
import pytest

from sackcount.bench import centroid_count
from sackcount.counter import LineCounter
from sackcount.detectors import DetectionsTracker
from sackcount.geometry import CountLine
from sackcount.pipeline import CountingRun, RunConfig, summarize
from sackcount.synth import Scene, render, write_dataset, write_video


class TruthTracker(DetectionsTracker):
    """Feeds the ground-truth boxes of a generated scene, frame by frame."""

    def __init__(self, scene: Scene, drop_every: int = 0):
        boxes = [b for _, b in render(scene)]
        self.i = 0

        def detect(_frame):
            out = boxes[self.i] if self.i < len(boxes) else []
            self.i += 1
            if drop_every and self.i % drop_every == 0:
                return []  # missed detection, like a real model now and then
            return [((x0, y0, x1, y1), 0.9, "sack") for x0, y0, x1, y1, _ in out]

        super().__init__(detect)


@pytest.fixture(scope="module")
def clip(tmp_path_factory) -> tuple[Path, Scene]:
    scene = Scene(n_sacks=7, speed=9.0, seed=11)
    path = tmp_path_factory.mktemp("clip") / "conveyor.mp4"
    write_video(path, scene)
    return path, scene


def test_generated_frames_have_boxes_for_every_sack():
    scene = Scene(n_sacks=5, speed=10, seed=2)
    seen = set()
    for frame, boxes in render(scene):
        assert frame.dtype == np.uint8 and frame.shape == (540, 960, 3)
        seen |= {b[4] for b in boxes}
    assert seen == set(range(5))


def test_counting_run_matches_truth(clip, tmp_path):
    path, scene = clip
    cfg = RunConfig(line=CountLine((0.55, 0.05), (0.55, 0.95)), expected=7)
    run = CountingRun(str(path), TruthTracker(scene), cfg, out_dir=tmp_path)
    report = run.finish()
    assert report["counts"]["net"] == 7
    assert report["reconciliation"]["status"] == "matched"
    assert (tmp_path / "events.csv").read_text().count("\n") == 8
    assert (tmp_path / "annotated.mp4").stat().st_size > 10_000


def test_missed_detections_do_not_change_the_count(clip):
    path, scene = clip
    cfg = RunConfig(line=CountLine((0.55, 0.05), (0.55, 0.95)))
    report = CountingRun(str(path), TruthTracker(scene, drop_every=4), cfg).finish()
    assert report["counts"]["net"] == 7


def test_short_dispatch_is_flagged(clip):
    path, scene = clip
    cfg = RunConfig(line=CountLine((0.55, 0.05), (0.55, 0.95)), expected=9)
    rec = CountingRun(str(path), TruthTracker(scene), cfg).finish()["reconciliation"]
    assert rec == {"expected": 9, "counted": 7, "difference": -2, "status": "short", "complete": True}


def test_old_centroid_method_overcounts_moving_sacks():
    scene = Scene(n_sacks=6, speed=8, seed=4)
    frames = [[b[:4] for b in boxes] for _, boxes in render(scene)]
    assert centroid_count(frames) > 3 * scene.n_sacks


def test_summary_reports_idle_gaps_and_pace():
    c = LineCounter(CountLine((100, 0), (100, 200)))
    from sackcount.counter import CountEvent

    c.events = [CountEvent(i, "in", 0, t, 0.9, "sack") for i, t in enumerate([1, 2, 3, 50, 51])]
    rep = summarize(c, RunConfig(idle_gap_s=20), fps=10, frames=900, elapsed_s=3)
    assert rep["idle_gaps"] == [
        {"from_s": 3, "to_s": 50, "length_s": 47},
        {"from_s": 51, "to_s": 90.0, "length_s": 39.0},
    ]
    assert rep["pace"] == {"bucket_s": 10, "counts": [3, 0, 0, 0, 0, 2, 0, 0, 0, 0]}
    assert rep["rate_per_min"] == pytest.approx(3.3)


def test_dataset_writer(tmp_path):
    yaml = write_dataset(tmp_path, clips=2, every=20, val_share=0.5)
    assert "names" in yaml.read_text()
    labels = list((tmp_path / "labels").rglob("*.txt"))
    assert labels and all(len(line.split()) == 5 for f in labels for line in f.read_text().splitlines())
