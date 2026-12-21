"""Line-crossing counter that counts each tracked object once.

Why not "count a new centroid"? A moving sack has a new centroid every frame, so
centroid de-duplication either counts it many times or, with a big radius, merges
neighbouring sacks. Counting the moment a tracked object crosses a line gives one
count per object, a direction (loading vs unloading) and a time stamp.

Two guards keep the count honest on real footage:

* Hysteresis: a track must be clearly on one side (``margin`` pixels) before and
  after; jitter on the line does not count.
* Track age: a track must have been seen ``min_hits`` times, which filters
  one-frame false detections.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

from sackcount.geometry import Box, CountLine, anchor


@dataclass
class Track:
    id: int
    box: Box
    conf: float = 1.0
    label: str = "sack"


@dataclass
class CountEvent:
    track_id: int
    direction: str  # "in" or "out"
    frame: int
    time_s: float
    conf: float
    label: str

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class _State:
    hits: int = 0
    side: int = 0  # last side the track was clearly on: -1, +1, or 0 for unknown
    last_frame: int = 0
    counted: list[str] = field(default_factory=list)
    conf_sum: float = 0.0


class LineCounter:
    def __init__(
        self,
        line: CountLine,
        margin: float = 6.0,
        min_hits: int = 3,
        anchor_mode: str = "center",
        max_age: int = 60,
        extend: float = 0.05,
    ) -> None:
        self.line = line
        self.margin = margin
        self.min_hits = min_hits
        self.anchor_mode = anchor_mode
        self.max_age = max_age
        self.extend = extend
        self.tracks: dict[int, _State] = {}
        self.events: list[CountEvent] = []

    @property
    def counts(self) -> dict[str, int]:
        n_in = sum(1 for e in self.events if e.direction == "in")
        n_out = sum(1 for e in self.events if e.direction == "out")
        return {"in": n_in, "out": n_out, "net": n_in - n_out, "total": n_in + n_out}

    def update(self, frame: int, time_s: float, tracks: list[Track]) -> list[CountEvent]:
        new: list[CountEvent] = []
        for t in tracks:
            st = self.tracks.setdefault(t.id, _State())
            st.hits += 1
            st.conf_sum += t.conf
            st.last_frame = frame
            p = anchor(t.box, self.anchor_mode)
            along = self.line.projection(p)
            if not -self.extend <= along <= 1 + self.extend:
                continue  # beside the line segment, not across it
            d = self.line.signed_distance(p)
            if abs(d) < self.margin:
                continue  # on the line: wait until it is clearly through
            side = 1 if d > 0 else -1
            if st.side == 0:
                st.side = side
                continue
            if side != st.side:
                direction = "in" if st.side > 0 else "out"
                st.side = side
                if st.hits < self.min_hits:
                    continue
                # A sack that goes in and comes back out is recorded both ways,
                # so the net count stays right; the same direction twice is not.
                if st.counted and st.counted[-1] == direction:
                    continue
                st.counted.append(direction)
                event = CountEvent(t.id, direction, frame, round(time_s, 3), round(st.conf_sum / st.hits, 3), t.label)
                self.events.append(event)
                new.append(event)
        stale = [tid for tid, st in self.tracks.items() if frame - st.last_frame > self.max_age]
        for tid in stale:
            del self.tracks[tid]
        return new


class SimpleTracker:
    """Greedy IoU tracker for detectors that do not track by themselves.

    The video pipeline uses ByteTrack through Ultralytics; this one exists so the
    counter can also be fed plain detections (another model, an API, tests).
    """

    def __init__(self, iou_threshold: float = 0.3, max_missed: int = 10) -> None:
        self.iou_threshold = iou_threshold
        self.max_missed = max_missed
        self._next = 1
        self._live: dict[int, tuple[Box, int]] = {}

    def update(self, detections: list[tuple[Box, float, str]]) -> list[Track]:
        from sackcount.geometry import iou

        pairs = sorted(
            ((iou(box, d[0]), tid, j) for tid, (box, _) in self._live.items() for j, d in enumerate(detections)),
            reverse=True,
        )
        used_t, used_d, out = set(), set(), []
        for score, tid, j in pairs:
            if score < self.iou_threshold or tid in used_t or j in used_d:
                continue
            used_t.add(tid)
            used_d.add(j)
            box, conf, label = detections[j]
            self._live[tid] = (box, 0)
            out.append(Track(tid, box, conf, label))
        for j, (box, conf, label) in enumerate(detections):
            if j not in used_d:
                tid = self._next
                self._next += 1
                self._live[tid] = (box, 0)
                out.append(Track(tid, box, conf, label))
        for tid in list(self._live):
            if tid not in used_t and all(t.id != tid for t in out):
                box, missed = self._live[tid]
                if missed + 1 > self.max_missed:
                    del self._live[tid]
                else:
                    self._live[tid] = (box, missed + 1)
        return out
