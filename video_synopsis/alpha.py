"""Alpha masks for tube compositing.

Two paths:
  - rect_feather: cosine-feathered rectangular alpha (always available).
  - silhouette_alpha: alpha derived from a saved binary fgmask PNG. Uses the
    object's actual silhouette so the bbox halo doesn't paste onto bg.
"""

from __future__ import annotations

from functools import lru_cache

import cv2
import numpy as np


@lru_cache(maxsize=256)
def rect_feather(h: int, w: int, feather_px: int) -> np.ndarray:
    """Return HxW float32 alpha in [0,1] with cosine falloff in the `feather_px` border.

    Cached by (h, w, feather_px). Callers MUST NOT mutate the returned array.
    """
    if feather_px <= 0 or h <= 2 or w <= 2:
        return np.ones((h, w), dtype=np.float32)
    fy = min(feather_px, h // 2)
    fx = min(feather_px, w // 2)

    # Per-axis ramp: 1 in the interior, 0 at the edge, cosine-smoothed
    ry = np.ones(h, dtype=np.float32)
    if fy > 0:
        edge = 0.5 - 0.5 * np.cos(np.linspace(0, np.pi, fy, dtype=np.float32))
        ry[:fy] = edge
        ry[-fy:] = edge[::-1]

    rx = np.ones(w, dtype=np.float32)
    if fx > 0:
        edge = 0.5 - 0.5 * np.cos(np.linspace(0, np.pi, fx, dtype=np.float32))
        rx[:fx] = edge
        rx[-fx:] = edge[::-1]

    return np.outer(ry, rx).astype(np.float32)


def silhouette_alpha(mask_uint8: np.ndarray, feather_px: int = 0) -> np.ndarray:
    """Return float32 alpha in [0,1] from a binary mask.

    `mask_uint8` is a single-channel uint8 array (typically 0/255). When
    `feather_px > 0`, the mask edges are softened by a Gaussian blur with
    kernel `2*feather_px + 1` so the silhouette pastes without a hard pixel
    step. The output preserves `mask_uint8.shape`.
    """
    if mask_uint8.dtype != np.uint8:
        mask_uint8 = mask_uint8.astype(np.uint8)
    if feather_px > 0:
        k = int(feather_px) * 2 + 1
        soft = cv2.GaussianBlur(mask_uint8, (k, k), 0)
    else:
        soft = mask_uint8
    return soft.astype(np.float32) * (1.0 / 255.0)
