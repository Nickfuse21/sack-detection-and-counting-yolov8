"""Run a video or camera stream through detection, tracking and line counting."""

from __future__ import annotations

import csv
import json
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from itertools import pairwise
from pathlib import Path

import cv2
import numpy as np

from sackcount.counter import CountEvent, LineCounter, Track
from sackcount.draw import annotate
from sackcount.geometry import CountLine

Tracker = Callable[[np.ndarray], list[Track]]


@dataclass
class RunConfig:
    line: CountLine = field(default_factory=lambda: CountLine((0.5, 0.05), (0.5, 0.95)))
    margin: float = 6.0
    min_hits: int = 3
    anchor_mode: str = "center"
    expected: int | None = None  # bags on the dispatch note, if known
    stride: int = 1  # process every n-th frame (fast belts need 1)
    max_frames: int | None = None
    idle_gap_s: float = 20.0  # report pauses longer than this


@dataclass
class Progress:
    frame: int
    total_frames: int | None
    counts: dict[str, int]
    new_events: list[CountEvent]
    preview: np.ndarray | None


def open_source(source: str | int) -> cv2.VideoCapture:
    src = int(source) if isinstance(source, str) and source.isdigit() else source
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        raise ValueError(f"cannot open video source: {source}")
    return cap


class CountingRun:
    """One pass over a video or stream.

    Iterate it for progress (the API uses this for live previews), or call
    :meth:`finish` to run to the end and get the report.
    """

    def __init__(
        self,
        source: str | int,
        tracker: Tracker,
        cfg: RunConfig,
        out_dir: Path | None = None,
        preview_every: int = 5,
    ) -> None:
        self.cap = open_source(source)
        self.tracker = tracker
        self.cfg = cfg
        self.out_dir = out_dir
        self.preview_every = preview_every
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 25.0
        self.total_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT)) or None
        self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.line = cfg.line.to_pixels(self.width, self.height)
        self.counter = LineCounter(self.line, margin=cfg.margin, min_hits=cfg.min_hits, anchor_mode=cfg.anchor_mode)
        self.frames = 0
        self._started = time.perf_counter()

    def __iter__(self) -> Iterator[Progress]:
        cfg = self.cfg
        writer = None
        if self.out_dir:
            self.out_dir.mkdir(parents=True, exist_ok=True)
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(
                str(self.out_dir / "annotated.mp4"), fourcc, self.fps / cfg.stride, (self.width, self.height)
            )
        idx = -1
        try:
            while True:
                ok, frame = self.cap.read()
                if not ok:
                    break
                idx += 1
                if cfg.max_frames and idx >= cfg.max_frames:
                    break
                self.frames = idx + 1
                if idx % cfg.stride:
                    continue
                tracks = self.tracker(frame)
                new = self.counter.update(idx, idx / self.fps, tracks)
                img = None
                if writer is not None or new or idx % self.preview_every == 0:
                    img = annotate(
                        frame, self.line, tracks, self.counter.counts, self.counter.events[-5:], idx, cfg.expected
                    )
                if writer is not None:
                    writer.write(img)
                yield Progress(idx, self.total_frames, self.counter.counts, new, img)
        finally:
            self.cap.release()
            if writer is not None:
                writer.release()

    def report(self) -> dict:
        elapsed = time.perf_counter() - self._started
        report = summarize(self.counter, self.cfg, self.fps, self.frames, elapsed)
        if self.out_dir:
            self.out_dir.mkdir(parents=True, exist_ok=True)
            (self.out_dir / "report.json").write_text(json.dumps(report, indent=2))
            write_events_csv(self.counter.events, self.out_dir / "events.csv")
        return report

    def finish(self, on_progress: Callable[[Progress], None] | None = None) -> dict:
        for p in self:
            if on_progress:
                on_progress(p)
        return self.report()


def write_events_csv(events: list[CountEvent], path: Path) -> None:
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["track_id", "direction", "frame", "time_s", "conf", "label"])
        for e in events:
            w.writerow([e.track_id, e.direction, e.frame, e.time_s, e.conf, e.label])


def summarize(counter: LineCounter, cfg: RunConfig, fps: float, frames: int, elapsed_s: float) -> dict:
    """The shift report: counts, pace, pauses, doubtful counts and the dispatch check."""
    events = counter.events
    duration = frames / fps if fps else 0.0
    counts = counter.counts
    gaps = []
    times = [0.0] + [e.time_s for e in events] + [duration]
    for prev, nxt in pairwise(times):
        if nxt - prev >= cfg.idle_gap_s:
            gaps.append({"from_s": round(prev, 1), "to_s": round(nxt, 1), "length_s": round(nxt - prev, 1)})
    # pace in buckets: 10 s for short clips, a minute for a shift
    bucket = 10 if duration <= 300 else 60
    pace = [0] * (int(duration // bucket) + 1) if duration else []
    for e in events:
        pace[min(int(e.time_s // bucket), len(pace) - 1)] += 1 if e.direction == "in" else -1
    report = {
        "counts": counts,
        "video": {"frames": frames, "fps": round(fps, 2), "duration_s": round(duration, 1)},
        "processing": {"seconds": round(elapsed_s, 1), "fps": round(frames / elapsed_s, 1) if elapsed_s else None},
        "rate_per_min": round(counts["net"] / (duration / 60), 1) if duration >= 1 else None,
        "pace": {"bucket_s": bucket, "counts": pace},
        "idle_gaps": gaps,
        "low_confidence": [e.to_dict() for e in events if e.conf < 0.5],
        "events": [e.to_dict() for e in events],
    }
    if cfg.expected is not None:
        diff = counts["net"] - cfg.expected
        report["reconciliation"] = {
            "expected": cfg.expected,
            "counted": counts["net"],
            "difference": diff,
            "status": "matched" if diff == 0 else ("short" if diff < 0 else "over"),
        }
    return report
