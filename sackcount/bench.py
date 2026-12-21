"""Counting benchmark on synthetic clips with a known number of sacks.

Every clip is rendered from a seed, so the true count is exact. The benchmark
runs the same detector through two counting methods:

* ``line``: ByteTrack + line crossing (this project),
* ``centroid``: the original approach, counting a detection whenever its centre
  is more than 25 px from every centre seen before.

It reports exact-count rate and mean absolute error per clip. The detector is
the same for both, so the difference is the counting logic alone.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from sackcount.counter import LineCounter
from sackcount.detectors import DetectorConfig, YoloTracker
from sackcount.geometry import CountLine
from sackcount.synth import H, Scene, W, render


@dataclass
class ClipResult:
    seed: int
    speed: float
    truth: int
    line: int
    centroid: int


def centroid_count(frames_boxes: list[list[tuple]], radius: float = 25.0) -> int:
    seen: list[tuple[float, float]] = []
    count = 0
    for boxes in frames_boxes:
        for x1, y1, x2, y2 in boxes:
            c = ((x1 + x2) / 2, (y1 + y2) / 2)
            if all((c[0] - p[0]) ** 2 + (c[1] - p[1]) ** 2 >= radius**2 for p in seen):
                count += 1
                seen.append(c)
    return count


def scenes(n: int, seed: int = 7) -> list[Scene]:
    rng = np.random.default_rng(seed)
    return [
        Scene(
            n_sacks=int(rng.integers(5, 13)),
            speed=float(rng.uniform(4, 13)),
            spacing=(110, 300),
            seed=5000 + i,  # outside the training seeds (1000+)
            belt_angle=float(rng.uniform(-6, 6)),
            light=float(rng.uniform(0.7, 1.25)),
        )
        for i in range(n)
    ]


def run_bench(weights: str, n_clips: int = 12, conf: float = 0.35) -> dict:
    line = CountLine((W * 0.55, 40), (W * 0.55, H - 40))
    results = []
    started = time.perf_counter()
    for sc in scenes(n_clips):
        tracker = YoloTracker(DetectorConfig(weights=weights, conf=conf, imgsz=640))
        counter = LineCounter(line)
        per_frame = []
        for i, (frame, _) in enumerate(render(sc)):
            tracks = tracker(frame)
            counter.update(i, i / 15, tracks)
            per_frame.append([t.box for t in tracks])
        net = counter.counts["net"]
        results.append(ClipResult(sc.seed, round(sc.speed, 1), sc.n_sacks, net, centroid_count(per_frame)))

    def score(key: str) -> dict:
        errs = [abs(getattr(r, key) - r.truth) for r in results]
        return {
            "exact": round(sum(e == 0 for e in errs) / len(errs), 3),
            "mae": round(float(np.mean(errs)), 2),
            "total_counted": sum(getattr(r, key) for r in results),
        }

    return {
        "clips": len(results),
        "true_total": sum(r.truth for r in results),
        "line_crossing": score("line"),
        "centroid_dedupe": score("centroid"),
        "seconds": round(time.perf_counter() - started, 1),
        "per_clip": [asdict(r) for r in results],
    }


def main(weights: str, n_clips: int, out: Path | None) -> None:
    res = run_bench(weights, n_clips)
    print(json.dumps({k: v for k, v in res.items() if k != "per_clip"}, indent=2))
    if out:
        out.write_text(json.dumps(res, indent=2))
