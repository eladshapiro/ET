"""Compositor: render each synopsis frame as background + alpha-blended tubes."""

from __future__ import annotations

import colorsys
import os
from collections import OrderedDict
from datetime import datetime
from threading import Lock
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from video_synopsis.alpha import rect_feather, silhouette_alpha
from video_synopsis.background import BackgroundTrack
from video_synopsis.scheduler import ScheduleEntry


# ---- crop cache ---------------------------------------------------------
# Decoded-jpg cache shared across every render_frame() call. A tube frame's
# crop file never changes, but naive render_frame() decodes it on every
# synopsis frame it appears in — and again on every replay. This turns the
# per-frame hot path into a dict lookup once the tube has been seen once.


class _CropCache:
    """Thread-safe, byte-bounded LRU of decoded BGR uint8 arrays keyed by path."""

    def __init__(self, max_bytes: int = 512 * 1024 * 1024):
        self._store: "OrderedDict[str, np.ndarray]" = OrderedDict()
        self._bytes: int = 0
        self._max: int = int(max_bytes)
        self._lock = Lock()

    def set_max_bytes(self, n: int) -> None:
        with self._lock:
            self._max = int(n)
            self._evict_locked()

    @property
    def bytes(self) -> int:
        return self._bytes

    def __len__(self) -> int:
        return len(self._store)

    def clear(self) -> None:
        with self._lock:
            self._store.clear()
            self._bytes = 0

    def _evict_locked(self) -> None:
        while self._bytes > self._max and self._store:
            _, v = self._store.popitem(last=False)
            self._bytes -= int(v.nbytes)

    def get(self, path: str) -> Optional[np.ndarray]:
        with self._lock:
            img = self._store.get(path)
            if img is not None:
                self._store.move_to_end(path)
                return img
        # Decode outside the lock so concurrent decodes of different paths
        # don't serialize.
        img = cv2.imread(path, cv2.IMREAD_COLOR)
        if img is None:
            return None
        with self._lock:
            existing = self._store.get(path)
            if existing is not None:
                self._store.move_to_end(path)
                return existing
            self._store[path] = img
            self._bytes += int(img.nbytes)
            self._evict_locked()
        return img


_crop_cache = _CropCache()


def get_crop_cache() -> _CropCache:
    """Module-wide crop cache. Use `.set_max_bytes()` to size it."""
    return _crop_cache


class _MaskCache:
    """Single-channel-uint8 LRU keyed by path. Mirrors _CropCache's API."""

    def __init__(self, max_bytes: int = 64 * 1024 * 1024):
        self._store: "OrderedDict[str, Optional[np.ndarray]]" = OrderedDict()
        self._bytes: int = 0
        self._max: int = int(max_bytes)
        self._lock = Lock()

    def set_max_bytes(self, n: int) -> None:
        with self._lock:
            self._max = int(n)
            self._evict_locked()

    def _evict_locked(self) -> None:
        while self._bytes > self._max and self._store:
            _, v = self._store.popitem(last=False)
            if v is not None:
                self._bytes -= int(v.nbytes)

    def clear(self) -> None:
        with self._lock:
            self._store.clear()
            self._bytes = 0

    def get(self, path: str) -> Optional[np.ndarray]:
        with self._lock:
            if path in self._store:
                self._store.move_to_end(path)
                return self._store[path]
        # Decode outside the lock. Cache None too — repeated misses for
        # tubes-without-saved-masks shouldn't keep stat()ing the disk.
        # stat() first so cv2.imread doesn't spam a WARN for every absent mask
        # (rect_feather fallback in render_frame handles missing masks).
        if not os.path.isfile(path):
            img = None
        else:
            img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        with self._lock:
            if path in self._store:
                self._store.move_to_end(path)
                return self._store[path]
            self._store[path] = img
            if img is not None:
                self._bytes += int(img.nbytes)
            self._evict_locked()
        return img


_mask_cache = _MaskCache()


def get_mask_cache() -> _MaskCache:
    """Module-wide grayscale mask cache (per-crop binary fgmask PNGs)."""
    return _mask_cache


# Cache of GaussianBlur'd alphas at the mask's native resolution. Keyed by
# (mask_path, feather_px). Each entry is a float32 [0,1] array of the same
# spatial size as the source mask. This lifts the per-frame `cv.GaussianBlur`
# out of the render hot loop — the only per-call work is `cv.resize` of a
# 100×100 alpha to the tube's bbox dim, which is cheap even at large bboxes.
_soft_alpha_cache: "OrderedDict[Tuple[str, int], np.ndarray]" = OrderedDict()
_soft_alpha_cache_max = 4096
_soft_alpha_cache_lock = Lock()


def _get_soft_alpha(mask_uint8: np.ndarray, mask_path: str, feather_px: int) -> np.ndarray:
    """Return float32 alpha [0,1] at the mask's native resolution, cached by
    (mask_path, feather_px). Caller resizes to bbox dim per frame."""
    key = (mask_path, int(feather_px))
    with _soft_alpha_cache_lock:
        a = _soft_alpha_cache.get(key)
        if a is not None:
            _soft_alpha_cache.move_to_end(key)
            return a
    # Compute outside the lock so concurrent first-misses for different
    # masks don't serialize.
    a = silhouette_alpha(mask_uint8, feather_px=feather_px)
    with _soft_alpha_cache_lock:
        existing = _soft_alpha_cache.get(key)
        if existing is not None:
            _soft_alpha_cache.move_to_end(key)
            return existing
        _soft_alpha_cache[key] = a
        if len(_soft_alpha_cache) > _soft_alpha_cache_max:
            _soft_alpha_cache.popitem(last=False)
    return a


def _mask_path_for(crop_path: str) -> str:
    """Sibling mask filename: <eid>_<fid>.jpg → <eid>_<fid>_mask.png."""
    if crop_path.endswith(".jpg"):
        return crop_path[:-4] + "_mask.png"
    return crop_path + "_mask.png"


def _hour_color(ts: float) -> Tuple[int, int, int]:
    """Map wall-clock hour-of-day to a distinct BGR color."""
    hour = datetime.fromtimestamp(ts).hour + datetime.fromtimestamp(ts).minute / 60.0
    h = (hour / 24.0) % 1.0
    r, g, b = colorsys.hsv_to_rgb(h, 0.75, 1.0)
    return int(b * 255), int(g * 255), int(r * 255)


def build_active_index(
    schedule_entries: List[ScheduleEntry],
    total_frames: int,
    fps: float,
) -> List[List[Tuple[ScheduleEntry, int]]]:
    """For each synopsis-frame f, list of (entry, local_frame_index_into_tube).

    Each tube frame is held across the synopsis frames between it and the
    next tube frame. RTSP/pipeline jitter makes consecutive tube-frame
    timestamps occasionally round to sf and sf+2 (or further apart), which
    would otherwise leave sf+1 empty — the alpha-blended crop and the
    label drawn inside the same compositor loop both vanish for one frame.
    """
    active: List[List[Tuple[ScheduleEntry, int]]] = [[] for _ in range(total_frames)]
    for entry in schedule_entries:
        frames = entry.tube.frames
        n = len(frames)
        if n == 0:
            continue
        t0 = frames[0].timestamp
        sfs = [entry.offset_frame + int(round((tf.timestamp - t0) * fps))
               for tf in frames]
        for i in range(n):
            sf_start = sfs[i]
            sf_next = max(sfs[i + 1], sf_start + 1) if i + 1 < n else sf_start + 1
            a = max(0, sf_start)
            b = min(total_frames, sf_next)
            for sf in range(a, b):
                active[sf].append((entry, i))
    return active


# Back-compat alias (private name referenced in compositor.render_synopsis below)
_build_active_index = build_active_index


def render_frame(
    f: int,
    active_entries: List[Tuple[ScheduleEntry, int]],
    bg,  # BackgroundTrack
    *,
    fps: float,
    total_frames: int,
    window_start_ts: float,
    window_end_ts: float,
    coord_scale: float = 1.0,
    feather_px: int = 12,
    draw_labels: bool = True,
    compression: Optional[float] = None,
    canvas_hw: Optional[Tuple[int, int]] = None,
    use_mask: bool = True,
    mask_feather_px: int = 20,
    output_crop: Optional[Tuple[float, float, float, float]] = None,
    output_size: Optional[Tuple[int, int]] = None,
    event_chain_labels: Optional[Dict[int, str]] = None,
) -> np.ndarray:
    """Render a single synopsis frame. Used by the MP4 writer loop and the
    live SynopsisPlayer.

    canvas_hw: COORDINATE space (H, W) for tube bbox positions and the
      `output_crop` rectangle. Defaults to bg.canvas_hw.

    output_crop / output_size: interactive viewer optimization. When BOTH
      are given, the renderer downsamples bg's panzoom-crop region directly
      to `output_size`, then blends every tube at that smaller resolution
      (bbox dims projected from canvas coords → output coords). This avoids
      compositing at full canvas resolution and then downscaling. When None,
      the renderer composites at canvas resolution as before.

    use_mask, mask_feather_px: per-crop binary fgmask alpha source (default
      ON) with Gaussian feather. Cached by silhouette alpha at native res so
      the GaussianBlur runs once per mask file across all frames.
    """
    if canvas_hw is None:
        canvas_H, canvas_W = bg.canvas_hw
    else:
        canvas_H, canvas_W = canvas_hw
    if compression is None:
        compression = max(1e-6, (window_end_ts - window_start_ts) / max(1e-6, total_frames / fps))

    synopsis_t_s = f / float(fps)
    wall_t = window_start_ts + synopsis_t_s * compression

    direct_to_output = output_crop is not None and output_size is not None
    if direct_to_output:
        px, py, cw, ch = output_crop
        out_w, out_h = output_size
        H, W = int(out_h), int(out_w)
        # Map panzoom crop (canvas coords) to bg's native pixel coords, then
        # downsample directly to output_size. This is the only bg op needed
        # — we never allocate a canvas-resolution buffer.
        bg_full = bg.sample_at(wall_t)
        full_h, full_w = bg_full.shape[:2]
        sx_bg = full_w / float(canvas_W)
        sy_bg = full_h / float(canvas_H)
        bx1 = max(0, int(round(px * sx_bg)))
        by1 = max(0, int(round(py * sy_bg)))
        bx2 = min(full_w, int(round((px + cw) * sx_bg)))
        by2 = min(full_h, int(round((py + ch) * sy_bg)))
        if bx2 <= bx1 or by2 <= by1:
            return np.full((H, W, 3), 96, dtype=np.uint8)
        bg_crop = bg_full[by1:by2, bx1:bx2]
        canvas = cv2.resize(bg_crop, (W, H), interpolation=cv2.INTER_AREA)
        # Projection canvas_coord → output_coord (post-pan-offset):
        proj_sx = out_w / float(cw) if cw > 0 else 1.0
        proj_sy = out_h / float(ch) if ch > 0 else 1.0
        proj_px, proj_py = float(px), float(py)
    else:
        H, W = canvas_H, canvas_W
        canvas = bg.sample_at(wall_t)
        if canvas.shape[0] != H or canvas.shape[1] != W:
            canvas = cv2.resize(canvas, (W, H))
        proj_sx = proj_sy = 1.0
        proj_px = proj_py = 0.0

    for entry, local_i in active_entries:
        tube_frame = entry.tube.frames[local_i]
        try:
            crop = _crop_cache.get(tube_frame.crop_path)
        except Exception:
            crop = None
        if crop is None:
            continue

        x1, y1, x2, y2 = tube_frame.bbox
        # Raw bbox → canvas coords → render-space coords. In canvas-resolution
        # mode (proj_*=identity) this collapses to the legacy formula.
        bx1 = x1 * coord_scale
        by1 = y1 * coord_scale
        bx2 = x2 * coord_scale
        by2 = y2 * coord_scale
        dx1 = int(round((bx1 - proj_px) * proj_sx))
        dy1 = int(round((by1 - proj_py) * proj_sy))
        dx2 = int(round((bx2 - proj_px) * proj_sx))
        dy2 = int(round((by2 - proj_py) * proj_sy))
        dw = dx2 - dx1
        dh = dy2 - dy1
        if dw <= 1 or dh <= 1:
            continue
        # Skip tubes entirely outside the render rect (common in pan/zoom).
        if dx2 <= 0 or dy2 <= 0 or dx1 >= W or dy1 >= H:
            continue

        if crop.shape[1] != dw or crop.shape[0] != dh:
            crop = cv2.resize(crop, (dw, dh), interpolation=cv2.INTER_LINEAR)

        cx1 = max(0, dx1); cy1 = max(0, dy1)
        cx2 = min(W, dx2); cy2 = min(H, dy2)
        if cx2 <= cx1 or cy2 <= cy1:
            continue
        ox1 = cx1 - dx1
        oy1 = cy1 - dy1
        ox2 = ox1 + (cx2 - cx1)
        oy2 = oy1 + (cy2 - cy1)

        crop_roi = crop[oy1:oy2, ox1:ox2]
        alpha_full = None
        if use_mask:
            mask_path = _mask_path_for(tube_frame.crop_path)
            mask_img = _mask_cache.get(mask_path)
            if mask_img is not None:
                # Pre-blurred soft alpha cached at mask's native resolution.
                # Per-frame work shrinks to one INTER_LINEAR resize of a small
                # float32 array — the GaussianBlur runs once per (mask_path,
                # feather_px) for the lifetime of the cache.
                soft_native = _get_soft_alpha(mask_img, mask_path, mask_feather_px)
                if soft_native.shape[0] != dh or soft_native.shape[1] != dw:
                    alpha_full = cv2.resize(soft_native, (dw, dh),
                                            interpolation=cv2.INTER_LINEAR)
                else:
                    alpha_full = soft_native
        if alpha_full is None:
            alpha_full = rect_feather(dh, dw, feather_px)
        alpha = alpha_full[oy1:oy2, ox1:ox2]
        alpha3 = alpha[..., None]

        canvas_roi = canvas[cy1:cy2, cx1:cx2]
        blended = (alpha3 * crop_roi.astype(np.float32)
                   + (1.0 - alpha3) * canvas_roi.astype(np.float32))
        canvas[cy1:cy2, cx1:cx2] = blended.astype(np.uint8)

        if draw_labels:
            color = _hour_color(tube_frame.timestamp)
            ts_dt = datetime.fromtimestamp(tube_frame.timestamp)
            date_str = ts_dt.strftime("%Y-%m-%d")
            time_str = ts_dt.strftime("%H:%M:%S")
            chain_str = (event_chain_labels.get(entry.tube.event_id)
                         if event_chain_labels else None)
            font = cv2.FONT_HERSHEY_SIMPLEX
            scale = 0.4
            line_h = 13  # baseline-to-baseline gap for scale=0.4
            lx = cx1
            ly_time = max(12, cy1 - 4)
            ly_date = max(12, ly_time - line_h)
            ly_chain = max(12, ly_date - line_h)
            lines = [(date_str, ly_date), (time_str, ly_time)]
            if chain_str:
                lines.append((chain_str, ly_chain))
            # Black stroke behind colored text (eventsReview style): thicker
            # black putText first, then the color on top — readable on any
            # background without painting a solid box that hides the crop.
            for text, ly in lines:
                cv2.putText(canvas, text, (lx, ly), font, scale,
                            (0, 0, 0), 3, cv2.LINE_AA)
                cv2.putText(canvas, text, (lx, ly), font, scale,
                            color, 1, cv2.LINE_AA)

    return canvas


def render_synopsis(
    schedule_entries: List[ScheduleEntry],
    bg: BackgroundTrack,
    *,
    out_path: str,
    fps: float,
    total_frames: int,
    window_start_ts: float,
    window_end_ts: float,
    coord_scale: float = 1.0,
    feather_px: int = 12,
    draw_labels: bool = True,
    canvas_hw: Optional[Tuple[int, int]] = None,
    progress=None,
    fourcc: str = "mp4v",
    use_mask: bool = True,
    mask_feather_px: int = 20,
) -> str:
    """Render synopsis MP4. Returns out_path.

    canvas_hw: (H, W) of output frames. Defaults to bg's native size; pass a
    larger size to render at raw camera resolution (bg gets upscaled)."""
    os.makedirs(os.path.dirname(os.path.abspath(out_path)) or ".", exist_ok=True)
    H, W = canvas_hw if canvas_hw is not None else bg.canvas_hw

    writer = cv2.VideoWriter(
        out_path,
        cv2.VideoWriter_fourcc(*fourcc),
        float(fps),
        (W, H),
    )
    if not writer.isOpened():
        raise RuntimeError(f"VideoWriter failed to open {out_path}")

    active = build_active_index(schedule_entries, total_frames, fps)

    compression = max(1e-6, (window_end_ts - window_start_ts) / max(1e-6, total_frames / fps))

    it = range(total_frames) if progress is None else progress(range(total_frames), desc="render")
    try:
        for f in it:
            canvas = render_frame(
                f,
                active[f],
                bg,
                fps=fps,
                total_frames=total_frames,
                window_start_ts=window_start_ts,
                window_end_ts=window_end_ts,
                coord_scale=coord_scale,
                feather_px=feather_px,
                draw_labels=draw_labels,
                compression=compression,
                canvas_hw=(H, W),
                use_mask=use_mask,
                mask_feather_px=mask_feather_px,
            )
            writer.write(canvas)
    finally:
        writer.release()

    return out_path
