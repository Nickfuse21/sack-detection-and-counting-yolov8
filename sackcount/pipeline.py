"""Run a video or camera stream through detection, tracking and line counting."""

from __future__ import annotations

import csv
import json
import logging
import re
import time
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

from sackcount.counter import CountEvent, LineCounter, Track
from sackcount.draw import annotate
from sackcount.geometry import CountLine

log = logging.getLogger(__name__)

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
    reconnect_max_s: float = 600.0  # keep trying a lost camera for this long
    reconnect_wait_s: float = 1.0  # first wait between tries; doubles up to 10 s


@dataclass
class Progress:
    frame: int
    total_frames: int | None
    counts: dict[str, int]
    new_events: list[CountEvent]
    preview: np.ndarray | None
    connected: bool = True  # False while a lost camera is being reconnected


@dataclass
class Outage:
    """A stretch of a live stream that nobody watched."""

    from_s: float
    to_s: float

    def to_dict(self) -> dict:
        return {
            "from_s": round(self.from_s, 1),
            "to_s": round(self.to_s, 1),
            "length_s": round(self.to_s - self.from_s, 1),
        }


def is_live(source: str | int) -> bool:
    return isinstance(source, int) or source.isdigit() or source.lower().startswith(("rtsp://", "rtsps://"))


def hide_password(text: str) -> str:
    """Camera URLs often carry a login. Keep it out of names, errors and logs."""
    return re.sub(r"(rtsps?://)[^/\s]*@", r"\1", text, flags=re.IGNORECASE)


def open_source(source: str | int) -> cv2.VideoCapture:
    src = int(source) if isinstance(source, str) and source.isdigit() else source
    if isinstance(src, str) and is_live(src):
        # Without these a camera that goes silent blocks for 30 s before anyone notices.
        limits = [cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 10_000, cv2.CAP_PROP_READ_TIMEOUT_MSEC, 5_000]
        cap = cv2.VideoCapture(src, cv2.CAP_FFMPEG, limits)
    else:
        cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        raise ValueError(f"cannot open video source: {hide_password(str(source))}")
    return cap


class CountingRun:
    """One pass over a video or stream.

    Iterate it for progress (the API uses this for live previews), or call
    :meth:`finish` to run to the end and get the report.

    A live source (RTSP or a local camera) that stops sending frames is reopened
    and counting goes on. The time nobody was watching is kept in ``outages``, and
    event times follow the clock instead of the frame number.
    """

    def __init__(
        self,
        source: str | int,
        tracker: Tracker,
        cfg: RunConfig,
        out_dir: Path | None = None,
        preview_every: int = 5,
    ) -> None:
        self.source = source
        self.live = is_live(source)
        self.cap = open_source(source)
        self.tracker = tracker
        self.cfg = cfg
        self.out_dir = out_dir
        self.preview_every = preview_every
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 25.0
        if self.live and not 1 <= self.fps <= 120:
            self.fps = 25.0  # some cameras announce their 90 kHz clock as the frame rate
        frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.total_frames = frames if frames > 0 and not self.live else None
        self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.line = cfg.line.to_pixels(self.width, self.height)
        self.counter = LineCounter(self.line, margin=cfg.margin, min_hits=cfg.min_hits, anchor_mode=cfg.anchor_mode)
        self.frames = 0
        self.outages: list[Outage] = []
        self.camera_lost = False  # the camera went away and did not come back in time
        self.started_at = datetime.now(timezone.utc)
        self._started = time.monotonic()
        self._last_frame_s = 0.0
        self._down_since: float | None = None

    def _now(self) -> float:
        return time.monotonic() - self._started

    def _reconnect(self) -> Iterator[np.ndarray | None]:
        """Yield None while waiting for the camera, then its first new frame.
        Ends without a frame when the camera stays away for too long."""
        cfg = self.cfg
        self._down_since = self._last_frame_s
        log.warning("camera lost at %.1f s, reconnecting", self._down_since)
        wait = cfg.reconnect_wait_s
        while self._now() - self._down_since < cfg.reconnect_max_s:
            self.cap.release()
            retry_at = self._now() + wait
            while (left := retry_at - self._now()) > 0:
                yield None  # often, so that a stop request does not wait for the camera
                time.sleep(min(0.25, left))
            wait = min(wait * 2, 10.0)
            try:
                self.cap = open_source(self.source)
            except ValueError:
                continue
            ok, frame = self.cap.read()
            if ok:
                self._close_outage()
                log.warning("camera back after %.1f s", self.outages[-1].to_s - self.outages[-1].from_s)
                yield frame
                return
        self.camera_lost = True

    def _close_outage(self) -> None:
        if self._down_since is not None:
            self.outages.append(Outage(self._down_since, self._now()))
            self._down_since = None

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
                    if not self.live:
                        break
                    for frame in self._reconnect():
                        if frame is None:
                            yield Progress(max(idx, 0), None, self.counter.counts, [], None, connected=False)
                    if self.camera_lost:
                        break
                if self.live and frame.shape[:2] != (self.height, self.width):
                    # the camera came back in another profile; the line is in the first one's pixels
                    frame = cv2.resize(frame, (self.width, self.height))
                idx += 1
                self._last_frame_s = self._now() if self.live else idx / self.fps
                if cfg.max_frames and idx >= cfg.max_frames:
                    break
                self.frames = idx + 1
                if idx % cfg.stride:
                    continue
                tracks = self.tracker(frame)
                new = self.counter.update(idx, self._last_frame_s, tracks)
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
        elapsed = self._now()
        self._close_outage()  # stopped or given up while the camera was away
        report = summarize(
            self.counter,
            self.cfg,
            self.fps,
            self.frames,
            elapsed,
            duration_s=elapsed if self.live else None,
            outages=self.outages,
        )
        if self.live:
            report["started_at"] = self.started_at.isoformat(timespec="seconds")
            report["camera_lost"] = self.camera_lost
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


def summarize(
    counter: LineCounter,
    cfg: RunConfig,
    fps: float,
    frames: int,
    elapsed_s: float,
    duration_s: float | None = None,
    outages: Sequence[Outage] = (),
) -> dict:
    """The shift report: counts, pace, pauses, camera outages, doubtful counts and the dispatch check."""
    events = counter.events
    duration = duration_s if duration_s is not None else (frames / fps if fps else 0.0)
    unwatched = sum(o.to_s - o.from_s for o in outages)
    watched = duration - unwatched
    counts = counter.counts
    gaps = []
    # A pause is time the camera watched and saw no bag, so an outage ends it like a bag does.
    prev = 0.0
    for start, end in sorted([(e.time_s, e.time_s) for e in events] + [(o.from_s, o.to_s) for o in outages]) + [
        (duration, duration)
    ]:
        if start - prev >= cfg.idle_gap_s:
            gaps.append({"from_s": round(prev, 1), "to_s": round(start, 1), "length_s": round(start - prev, 1)})
        prev = max(prev, end)
    # pace in buckets: 10 s for short clips, a minute for a shift
    bucket = 10 if duration <= 300 else 60
    pace = [0] * (int(duration // bucket) + 1) if duration else []
    for e in events:
        pace[min(int(e.time_s // bucket), len(pace) - 1)] += 1 if e.direction == "in" else -1
    report = {
        "counts": counts,
        "video": {"frames": frames, "fps": round(fps, 2), "duration_s": round(duration, 1)},
        "processing": {"seconds": round(elapsed_s, 1), "fps": round(frames / elapsed_s, 1) if elapsed_s else None},
        "rate_per_min": round(counts["net"] / (watched / 60), 1) if watched >= 1 else None,
        "pace": {"bucket_s": bucket, "counts": pace},
        "idle_gaps": gaps,
        "outages": [o.to_dict() for o in outages],
        "unwatched_s": round(unwatched, 1),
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
            # Bags may have passed while the camera was away, so the difference is not proof.
            "complete": not outages,
        }
    return report
