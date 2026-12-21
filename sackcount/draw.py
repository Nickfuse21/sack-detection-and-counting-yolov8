from __future__ import annotations

import cv2
import numpy as np

from sackcount.counter import CountEvent, Track
from sackcount.geometry import CountLine, anchor

INK = (24, 24, 24)
PAPER = (236, 240, 242)
ACCENT = (40, 80, 230)  # BGR vermilion
MUTED = (170, 170, 170)
FONT = cv2.FONT_HERSHEY_DUPLEX


def annotate(
    frame: np.ndarray,
    line: CountLine,
    tracks: list[Track],
    counts: dict[str, int],
    recent: list[CountEvent],
    frame_idx: int,
    expected: int | None = None,
) -> np.ndarray:
    img = frame.copy()
    flash = {e.track_id for e in recent if frame_idx - e.frame < 8}
    a = tuple(int(v) for v in line.a)
    b = tuple(int(v) for v in line.b)
    cv2.line(img, a, b, ACCENT if flash else PAPER, 2, cv2.LINE_AA)
    for t in tracks:
        x1, y1, x2, y2 = (int(v) for v in t.box)
        hot = t.id in flash
        color = ACCENT if hot else PAPER
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2 if hot else 1, cv2.LINE_AA)
        label = f"{t.id}"
        (tw, th), _ = cv2.getTextSize(label, FONT, 0.45, 1)
        cv2.rectangle(img, (x1, y1 - th - 8), (x1 + tw + 8, y1), color, -1)
        cv2.putText(img, label, (x1 + 4, y1 - 5), FONT, 0.45, INK, 1, cv2.LINE_AA)
        cx, cy = (int(v) for v in anchor(t.box))
        cv2.circle(img, (cx, cy), 3, color, -1, cv2.LINE_AA)

    panel_w = 230 if expected is None else 300
    overlay = img.copy()
    cv2.rectangle(overlay, (16, 16), (16 + panel_w, 92), INK, -1)
    img = cv2.addWeighted(overlay, 0.82, img, 0.18, 0)
    cv2.putText(img, f"{counts['net']}", (30, 74), FONT, 1.6, PAPER, 2, cv2.LINE_AA)
    cv2.putText(img, f"in {counts['in']}   out {counts['out']}", (118, 50), FONT, 0.5, MUTED, 1, cv2.LINE_AA)
    if expected is not None:
        gap = counts["net"] - expected
        cv2.putText(img, f"of {expected}  ({gap:+d})", (118, 76), FONT, 0.5, MUTED, 1, cv2.LINE_AA)
    else:
        cv2.putText(img, "net count", (118, 76), FONT, 0.5, MUTED, 1, cv2.LINE_AA)
    return img
