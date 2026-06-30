"""Shared helpers for tuner-style StationarityFilter overlays.

Used by both `yolo_scene_tuner.py` (offline tuning UI) and
`videoPipeline.py` (live yolo-only display mode triggered via 'u'). Keeping
them in one place ensures both call sites render slots with identical color
scheme and collision-avoidance rules.
"""

from typing import List, Tuple

import cv2 as cv
import numpy as np


def _generate_palette(n: int) -> List[Tuple[int, int, int]]:
    """n visually distinct BGR colors via golden-angle hue spacing in HSV."""
    palette: List[Tuple[int, int, int]] = []
    hue = 0.0
    for i in range(n):
        hue = (hue + 68.75) % 180.0          # golden angle in OpenCV hue units (0..180)
        sat = 200 + (i * 17) % 56            # 200..255
        val = 220 + (i * 11) % 36            # 220..255
        hsv = np.uint8([[[int(hue), sat, val]]])
        bgr = cv.cvtColor(hsv, cv.COLOR_HSV2BGR)
        palette.append(tuple(int(c) for c in bgr[0, 0]))
    return palette


SLOT_COLOR_PALETTE: List[Tuple[int, int, int]] = _generate_palette(50)


def color_for_sid(sid: int) -> Tuple[int, int, int]:
    return SLOT_COLOR_PALETTE[(sid - 1) % len(SLOT_COLOR_PALETTE)]


def rects_overlap(a: Tuple[int, int, int, int],
                  b: Tuple[int, int, int, int]) -> bool:
    return not (a[2] <= b[0] or b[2] <= a[0] or a[3] <= b[1] or b[3] <= a[1])


_LABEL_COLLISION_MAX_ITERS = 20


def place_labels(frame, labels, max_iters: int = _LABEL_COLLISION_MAX_ITERS):
    """Draw text labels with collision-avoidance: each new label snaps flush
    above the topmost overlapping previously-placed rect, so stacked labels
    don't leave vertical gaps.

    `labels` is an iterable of (px, py, text, color) tuples where (px, py) is
    the anchor bottom-left in the same coord space as `frame`.
    """
    placed: List[Tuple[int, int, int, int]] = []
    for px, py, text, color in labels:
        (tw, th), bl = cv.getTextSize(text, cv.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        lw = tw + 4
        lh = th + bl + 4
        cx, cy = px, py - lh
        rect = (cx, cy, cx + lw, cy + lh)
        for _ in range(max_iters):
            overlapping = [r for r in placed if rects_overlap(rect, r)]
            if not overlapping:
                break
            cy = min(r[1] for r in overlapping) - lh
            rect = (cx, cy, cx + lw, cy + lh)
        placed.append(rect)
        cv.rectangle(frame, (cx, cy), (cx + lw, cy + lh), color, -1)
        cv.putText(frame, text, (cx + 2, cy + lh - bl - 2),
                   cv.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv.LINE_AA)
