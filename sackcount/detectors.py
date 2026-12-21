"""Detectors that turn a frame into tracked boxes.

Two ways to find sacks:

* ``weights=path/to/best.pt``: a YOLO model trained on your own footage. This is
  what you run in production; see ``python -m sackcount train``.
* ``weights=yoloe-11s-seg.pt`` plus ``prompts=["sack", "bag"]``: an
  open-vocabulary model that needs no training. Good for a first look at a new
  site, weaker on unusual packaging.

Tracking uses ByteTrack through Ultralytics, so every sack keeps one id while it
moves through the frame.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from sackcount.counter import SimpleTracker, Track


@dataclass
class DetectorConfig:
    weights: str = "models/sack-demo.pt"
    prompts: list[str] = field(default_factory=list)
    classes: list[str] = field(default_factory=list)  # keep only these labels (empty: all)
    conf: float = 0.35
    iou: float = 0.5
    imgsz: int = 640
    tracker: str = "bytetrack.yaml"
    device: str | None = None


class YoloTracker:
    def __init__(self, cfg: DetectorConfig) -> None:
        from ultralytics import YOLO, YOLOE

        self.cfg = cfg
        is_open_vocab = "yoloe" in Path(cfg.weights).name.lower()
        if is_open_vocab:
            self.model = YOLOE(cfg.weights)
            self.model.set_classes(cfg.prompts or ["sack", "bag"])
        else:
            if cfg.prompts:
                raise ValueError("prompts need an open-vocabulary model such as yoloe-11s-seg.pt")
            self.model = YOLO(cfg.weights)
        self.names: dict[int, str] = self.model.names
        self._keep = {i for i, n in self.names.items() if not cfg.classes or n in cfg.classes}

    def __call__(self, frame: np.ndarray) -> list[Track]:
        res = self.model.track(
            frame,
            persist=True,
            tracker=self.cfg.tracker,
            conf=self.cfg.conf,
            iou=self.cfg.iou,
            imgsz=self.cfg.imgsz,
            device=self.cfg.device,
            verbose=False,
        )[0]
        boxes = res.boxes
        if boxes is None or boxes.id is None:
            return []
        out = []
        for xyxy, tid, conf, cls in zip(
            boxes.xyxy.tolist(),
            boxes.id.int().tolist(),
            boxes.conf.tolist(),
            boxes.cls.int().tolist(),
            strict=True,
        ):
            if cls in self._keep:
                out.append(Track(tid, tuple(xyxy), float(conf), self.names[cls]))
        return out


class DetectionsTracker:
    """Wraps any ``frame -> [(box, conf, label)]`` function with the IoU tracker."""

    def __init__(self, detect, iou_threshold: float = 0.3, max_missed: int = 10) -> None:
        self.detect = detect
        self.tracker = SimpleTracker(iou_threshold, max_missed)

    def __call__(self, frame: np.ndarray) -> list[Track]:
        return self.tracker.update(self.detect(frame))
