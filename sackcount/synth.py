"""Synthetic conveyor footage with exact ground truth.

Used for three things: the tests, the counting benchmark (known number of sacks
per clip), and a small demo detector so the project runs end to end without
private footage. It is not a substitute for labelled frames from a real site.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

W, H = 960, 540
PALETTE = [  # BGR: jute, white woven PP, green PP, cement grey, brown paper
    (95, 150, 185),
    (215, 220, 222),
    (95, 150, 90),
    (165, 165, 160),
    (70, 115, 160),
]


@dataclass
class Scene:
    n_sacks: int = 8
    speed: float = 7.0  # px per frame
    spacing: tuple[int, int] = (150, 320)
    jitter: float = 1.5  # px of vertical wobble
    seed: int = 0
    belt_angle: float = 0.0  # degrees
    light: float = 1.0


def _texture(rng, h: int, w: int, color) -> np.ndarray:
    noise = rng.normal(0, 12, (h, w, 1)).astype(np.float32)
    weave = (np.sin(np.arange(w)[None, :] * rng.uniform(1.2, 2.2)) + np.sin(np.arange(h)[:, None] * 1.7))[..., None] * 5
    img = np.array(color, np.float32)[None, None, :] + noise + weave
    return np.clip(img, 0, 255)


def make_sack(rng) -> tuple[np.ndarray, np.ndarray]:
    w, h = int(rng.uniform(130, 210)), int(rng.uniform(85, 135))
    color = PALETTE[rng.integers(len(PALETTE))]
    tex = _texture(rng, h, w, color)
    mask = np.zeros((h, w), np.uint8)
    pinch = rng.uniform(0.02, 0.1)
    pts = np.array(
        [
            [w * (0.06 + pinch), h * 0.08],
            [w * 0.5, h * rng.uniform(0.0, 0.08)],
            [w * (0.94 - pinch), h * 0.08],
            [w * 0.99, h * 0.5],
            [w * 0.93, h * 0.95],
            [w * 0.5, h * 0.99],
            [w * 0.07, h * 0.94],
            [w * 0.01, h * 0.5],
        ],
        np.int32,
    )
    cv2.fillPoly(mask, [pts], 255)
    mask = cv2.GaussianBlur(mask, (9, 9), 0)
    yy, xx = np.mgrid[0:h, 0:w]
    shade = 1.05 - 0.5 * (((xx - w * 0.45) / w) ** 2 + ((yy - h * 0.35) / h) ** 2) * 2
    tex *= shade[..., None]
    for _ in range(rng.integers(1, 3)):  # folds
        y = int(rng.uniform(0.25, 0.8) * h)
        cv2.line(tex, (int(w * 0.1), y), (int(w * 0.9), y + int(rng.uniform(-8, 8))), tuple(c * 0.75 for c in color), 2)
    cv2.line(tex, (int(w * 0.12), int(h * 0.13)), (int(w * 0.88), int(h * 0.13)), (60, 60, 60), 2)  # stitching
    tex = np.clip(tex, 0, 255).astype(np.uint8)
    if rng.random() < 0.7:
        cv2.putText(
            tex,
            rng.choice(["50 KG", "25 KG", "UREA", "RICE", "OPC 53"]),
            (int(w * 0.22), int(h * 0.62)),
            cv2.FONT_HERSHEY_DUPLEX,
            w / 240,
            (40, 50, 130),
            2,
        )
    return tex, mask


def background(rng, light: float = 1.0) -> np.ndarray:
    bg = np.full((H, W, 3), int(rng.integers(55, 85)), np.float32)
    belt = int(rng.integers(30, 50))
    bg[170:420] = belt
    for x in range(int(rng.integers(0, 40)), W, 40):
        cv2.line(bg, (x, 170), (x, 420), (belt - 6,) * 3, 1)
    bg[160:172] = 125
    bg[418:430] = 125
    bg += rng.normal(0, 5, bg.shape)
    return np.clip(bg * light, 0, 255)


def render(scene: Scene, frames: int | None = None):
    """Yield (frame, boxes) where boxes are [(x1, y1, x2, y2, sack_index)]."""
    rng = np.random.default_rng(scene.seed)
    bg = background(rng, scene.light)
    sacks = [make_sack(rng) for _ in range(scene.n_sacks)]
    starts, x = [], -40.0
    for _ in range(scene.n_sacks):
        x -= rng.uniform(*scene.spacing)
        starts.append(x)
    lanes = [int(rng.uniform(180, 410 - s[1].shape[0])) for s in sacks]
    total = frames or int((W - min(starts) + 60) / scene.speed)
    angle = np.deg2rad(scene.belt_angle)
    for t in range(total):
        frame = bg.copy()
        boxes = []
        for i, (tex, mask) in enumerate(sacks):
            h, w = mask.shape
            x = int(starts[i] + t * scene.speed)
            y = int(lanes[i] + x * np.tan(angle) + rng.normal(0, scene.jitter))
            x0, x1, y0, y1 = max(x, 0), min(x + w, W), max(y, 0), min(y + h, H)
            if x1 - x0 < 4 or y1 - y0 < 4:
                continue
            sx, sy = x0 - x, y0 - y
            a = (mask[sy : sy + y1 - y0, sx : sx + x1 - x0] / 255.0)[..., None]
            roi = frame[y0:y1, x0:x1]
            shadow = np.clip(a * 1.4, 0, 1) * 0.35
            frame[y0:y1, x0:x1] = roi * (1 - shadow) * (1 - a) + tex[sy : sy + y1 - y0, sx : sx + x1 - x0] * a
            if (x1 - x0) > w * 0.35:
                boxes.append((x0, y0, x1, y1, i))
        if scene.speed > 9:
            k = int(scene.speed // 3)
            frame = cv2.blur(frame, (k, 1))
        yield np.clip(frame, 0, 255).astype(np.uint8), boxes


def write_video(path: Path, scene: Scene, fps: int = 15) -> int:
    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    n = 0
    for frame, _ in render(scene):
        out.write(frame)
        n += 1
    out.release()
    return n


def write_dataset(root: Path, clips: int = 30, every: int = 6, val_share: float = 0.15) -> Path:
    """YOLO-format dataset (images/ labels/ data.yaml) from random scenes."""
    rng = np.random.default_rng(1234)
    for split in ("train", "val"):
        (root / "images" / split).mkdir(parents=True, exist_ok=True)
        (root / "labels" / split).mkdir(parents=True, exist_ok=True)
    k = 0
    for c in range(clips):
        scene = Scene(
            n_sacks=int(rng.integers(4, 9)),
            speed=float(rng.uniform(4, 12)),
            spacing=(120, 300),
            seed=1000 + c,
            belt_angle=float(rng.uniform(-6, 6)),
            light=float(rng.uniform(0.7, 1.25)),
        )
        split = "val" if c < clips * val_share else "train"
        for t, (frame, boxes) in enumerate(render(scene)):
            if t % every:
                continue
            name = f"c{c:03d}_{t:04d}"
            cv2.imwrite(str(root / "images" / split / f"{name}.jpg"), frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
            lines = [
                f"0 {(x0 + x1) / 2 / W:.5f} {(y0 + y1) / 2 / H:.5f} {(x1 - x0) / W:.5f} {(y1 - y0) / H:.5f}"
                for x0, y0, x1, y1, _ in boxes
            ]
            (root / "labels" / split / f"{name}.txt").write_text("\n".join(lines))
            k += 1
    yaml = root / "data.yaml"
    yaml.write_text(f"path: {root.resolve()}\ntrain: images/train\nval: images/val\nnames:\n  0: sack\n")
    return yaml
