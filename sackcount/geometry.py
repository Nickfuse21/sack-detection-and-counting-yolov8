from __future__ import annotations

from dataclasses import dataclass

Point = tuple[float, float]
Box = tuple[float, float, float, float]  # x1, y1, x2, y2


@dataclass(frozen=True)
class CountLine:
    """A counting line from ``a`` to ``b``.

    "In" is a crossing toward the line's arrow, which points to the left of a->b
    as you walk from a to b on screen: for a line drawn top to bottom, left to
    right is "in". The reverse is "out". Coordinates may be pixels or fractions of the frame (0..1), see
    :meth:`to_pixels`.
    """

    a: Point
    b: Point

    def to_pixels(self, width: int, height: int) -> CountLine:
        if all(0 <= v <= 1 for v in (*self.a, *self.b)):
            return CountLine((self.a[0] * width, self.a[1] * height), (self.b[0] * width, self.b[1] * height))
        return self

    def signed_distance(self, p: Point) -> float:
        """Positive on the right of a->b (in image coordinates, y down), negative on the left."""
        (ax, ay), (bx, by) = self.a, self.b
        length = ((bx - ax) ** 2 + (by - ay) ** 2) ** 0.5 or 1.0
        return ((bx - ax) * (p[1] - ay) - (by - ay) * (p[0] - ax)) / length

    def projection(self, p: Point) -> float:
        """Where p falls along the line: 0 at a, 1 at b."""
        (ax, ay), (bx, by) = self.a, self.b
        dx, dy = bx - ax, by - ay
        denom = dx * dx + dy * dy or 1.0
        return ((p[0] - ax) * dx + (p[1] - ay) * dy) / denom


def anchor(box: Box, mode: str = "center") -> Point:
    x1, y1, x2, y2 = box
    if mode == "bottom":
        return ((x1 + x2) / 2, y2)
    return ((x1 + x2) / 2, (y1 + y2) / 2)


def iou(a: Box, b: Box) -> float:
    ix1, iy1, ix2, iy2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter == 0:
        return 0.0
    area = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / area if area > 0 else 0.0
