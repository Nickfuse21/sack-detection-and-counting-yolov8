"""Draft labels for a new site, so training starts from corrections, not blank frames.

Samples frames from your own footage, runs a detector (open-vocabulary YOLOE by
default, or weights you already have) and writes a YOLO-format dataset. Open it
in CVAT or Label Studio, fix the misses, then ``python -m sackcount train``.
"""

from __future__ import annotations

from pathlib import Path

import cv2


def autolabel(
    videos: list[str],
    out: Path,
    every: int = 15,
    weights: str = "yoloe-11s-seg.pt",
    prompts: list[str] | None = None,
    conf: float = 0.25,
    val_share: float = 0.15,
) -> dict:
    from ultralytics import YOLO, YOLOE

    if "yoloe" in Path(weights).name.lower():
        model = YOLOE(weights)
        model.set_classes(prompts or ["sack", "bag"])
    else:
        model = YOLO(weights)
    for split in ("train", "val"):
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        (out / "labels" / split).mkdir(parents=True, exist_ok=True)
    stats = {"frames": 0, "boxes": 0, "empty": 0}
    val_every = max(2, round(1 / val_share)) if val_share > 0 else 0
    for vi, video in enumerate(videos):
        cap = cv2.VideoCapture(video)
        idx = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if idx % every == 0:
                h, w = frame.shape[:2]
                res = model.predict(frame, conf=conf, verbose=False)[0]
                split = "val" if val_every and stats["frames"] % val_every == 0 else "train"
                name = f"v{vi:02d}_{idx:06d}"
                cv2.imwrite(str(out / "images" / split / f"{name}.jpg"), frame)
                lines = []
                for x1, y1, x2, y2 in res.boxes.xyxy.tolist():
                    cx, cy, bw, bh = (x1 + x2) / 2 / w, (y1 + y2) / 2 / h, (x2 - x1) / w, (y2 - y1) / h
                    lines.append(f"0 {cx:.5f} {cy:.5f} {bw:.5f} {bh:.5f}")
                (out / "labels" / split / f"{name}.txt").write_text("\n".join(lines))
                stats["frames"] += 1
                stats["boxes"] += len(lines)
                stats["empty"] += not lines
            idx += 1
        cap.release()
    (out / "data.yaml").write_text(f"path: {out.resolve()}\ntrain: images/train\nval: images/val\nnames:\n  0: sack\n")
    return stats
