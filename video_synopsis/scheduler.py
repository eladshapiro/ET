"""Greedy chronological tube scheduler.

Tubes are placed in wall-clock order. Each tube gets the earliest synopsis-frame
offset at which its per-frame footprint doesn't collide with already-placed
tubes in a coarse pixel-time occupancy grid.

The output is a list of ScheduleEntry(tube, offset_frame).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

from video_synopsis.tubes import Tube


@dataclass
class ScheduleEntry:
    tube: Tube
    offset_frame: int  # synopsis-frame index at which the tube's first frame plays


def _footprint_rect_bins(bbox, bin_px: int, canvas_hw, coord_scale: float):
    """Return (x1b, y1b, x2b, y2b) bin-space rect, clamped to canvas in bins."""
    H, W = canvas_hw
    x1, y1, x2, y2 = bbox
    # apply coord scale from raw coordinates to canvas coordinates
    x1 *= coord_scale; y1 *= coord_scale; x2 *= coord_scale; y2 *= coord_scale
    H_bins = (H + bin_px - 1) // bin_px
    W_bins = (W + bin_px - 1) // bin_px
    x1b = max(0, int(x1 // bin_px))
    y1b = max(0, int(y1 // bin_px))
    x2b = min(W_bins, int((x2 + bin_px - 1) // bin_px))
    y2b = min(H_bins, int((y2 + bin_px - 1) // bin_px))
    return x1b, y1b, x2b, y2b, H_bins, W_bins


_USE_NUMBA_SCHEDULER = True


def set_numba_scheduler(enabled: bool) -> None:
    """Toggle the numba-accelerated scheduler at runtime.

    When enabled (default), `schedule()` tries `schedule_numba()` first and
    falls back to this Python implementation on import failure or frame
    budget overflow. Tests and debugging can disable it to force the
    reference path."""
    global _USE_NUMBA_SCHEDULER
    _USE_NUMBA_SCHEDULER = bool(enabled)


def schedule(
    tubes: List[Tube],
    *,
    window_start_ts: float,
    window_end_ts: float,
    target_duration_s: float,
    fps: float,
    canvas_hw: Tuple[int, int],
    coord_scale: float = 1.0,
    bin_px: int = 16,
    dilate_bins: int = 1,
    max_concurrent: int = 0,
    max_scan_frames: Optional[int] = None,
    progress_cb=None,
) -> Tuple[List[ScheduleEntry], int]:
    """Return (schedule_entries, total_synopsis_frames).

    window_start_ts / window_end_ts: Unix epoch seconds of the wall-clock filter range.
    coord_scale: raw->canvas coord scale (e.g. 0.5 if canvas is downscaled).
    max_concurrent: 0 = unlimited.
    max_scan_frames: per-tube scan budget. When None, auto-scales based on the
      tube count so dense scenes (thousands of tubes) terminate in seconds.
    progress_cb(frac: float) — called occasionally during placement.

    When numba is available this function delegates to `schedule_numba()`,
    which runs the same algorithm in a JIT-compiled loop with a bit-packed
    occupancy grid (5–50× faster on large windows). On overflow or import
    failure it transparently falls back to the Python implementation below.
    """
    if _USE_NUMBA_SCHEDULER and tubes:
        try:
            from video_synopsis.scheduler_numba import (
                schedule_numba, TMaxExceeded, HAVE_NUMBA,
            )
            if HAVE_NUMBA:
                return schedule_numba(
                    tubes,
                    window_start_ts=window_start_ts,
                    window_end_ts=window_end_ts,
                    target_duration_s=target_duration_s,
                    fps=fps,
                    canvas_hw=canvas_hw,
                    coord_scale=coord_scale,
                    bin_px=bin_px,
                    dilate_bins=dilate_bins,
                    max_concurrent=max_concurrent,
                    max_scan_frames=max_scan_frames,
                    progress_cb=progress_cb,
                )
        except TMaxExceeded as e:
            # The Python reference is too slow above a few thousand tubes —
            # falling back would hang or OOM. Re-raise with the numba msg so
            # the caller surfaces the actionable advice (raise scale, filter).
            if len(tubes) > 2000:
                raise RuntimeError(
                    f"Synopsis scheduler overflowed and Python fallback would "
                    f"OOM at {len(tubes)} tubes. {e}"
                ) from e
            print(f"[schedule] numba path overflowed ({e}); falling back to Python")
        except Exception as e:
            if len(tubes) > 2000:
                raise
            print(f"[schedule] numba path unavailable ({e!r}); falling back to Python")

    if not tubes:
        return [], int(target_duration_s * fps)

    tubes_sorted = sorted(tubes, key=lambda t: t.t0_wall)
    fps_f = float(fps)

    # Pre-compute per-tube inputs
    #   - length_frames: number of synopsis frames the tube spans
    #     derived from its per-frame timestamps at native output fps
    #   - per_frame_footprints: list of (dx, dy, bbox_in_bins) by synopsis-frame offset
    # We iterate the tube's native frames and assign them to synopsis-relative frame indices
    # spaced by the real wall delta between frames (compressed by 1.0; tube playback speed
    # matches real-time — compression is global via offset, not tube speed).

    # Occupancy: dict[synopsis_frame_idx] -> 2D bool np.ndarray (H_bins, W_bins)
    H, W = canvas_hw
    H_bins = (H + bin_px - 1) // bin_px
    W_bins = (W + bin_px - 1) // bin_px
    occ: Dict[int, np.ndarray] = {}

    # Concurrency counter per synopsis frame (only used if max_concurrent > 0)
    concur: Dict[int, int] = {}

    def tube_frame_offsets(t: Tube) -> List[int]:
        """Return per-frame synopsis-frame offsets relative to the tube's own start."""
        t0 = t.frames[0].timestamp
        return [int(round((f.timestamp - t0) * fps_f)) for f in t.frames]

    def tube_footprints(t: Tube) -> List[Tuple[int, int, int, int]]:
        """Per-frame (x1b,y1b,x2b,y2b) in bin-space."""
        out = []
        for f in t.frames:
            x1b, y1b, x2b, y2b, _, _ = _footprint_rect_bins(
                f.bbox, bin_px, (H, W), coord_scale
            )
            if dilate_bins > 0:
                x1b = max(0, x1b - dilate_bins)
                y1b = max(0, y1b - dilate_bins)
                x2b = min(W_bins, x2b + dilate_bins)
                y2b = min(H_bins, y2b + dilate_bins)
            out.append((x1b, y1b, x2b, y2b))
        return out

    entries: List[ScheduleEntry] = []
    max_offset_used = 0
    n_total = len(tubes_sorted)
    progress_step = max(1, n_total // 50)

    # Per-tube scan upper bound. With the wall-clock anchor gone, we want each
    # tube to find its earliest non-colliding offset *anywhere* in the schedule
    # built so far — capped to `max_scan_frames` only as a perf safety valve.
    scan_cap = int(max_scan_frames) if max_scan_frames is not None else 10**9

    for t_idx, tube in enumerate(tubes_sorted):
        if progress_cb is not None and (t_idx % progress_step == 0):
            progress_cb(t_idx / n_total)
        tube_offsets = tube_frame_offsets(tube)
        tube_footprints_bins = tube_footprints(tube)
        if not tube_offsets:
            continue

        # Scan up to (current end) + 1: that last candidate is past every prior
        # tube's footprint, so the canvas is empty there and the fit succeeds
        # trivially — no separate fallback branch needed.
        scan_end = min(max_offset_used + 2, scan_cap)
        for candidate in range(0, scan_end):
            collides = False
            for local_off, (x1b, y1b, x2b, y2b) in zip(tube_offsets, tube_footprints_bins):
                sf = candidate + local_off
                if x2b <= x1b or y2b <= y1b:
                    continue
                if max_concurrent > 0 and concur.get(sf, 0) >= max_concurrent:
                    collides = True
                    break
                mask = occ.get(sf)
                if mask is not None and mask[y1b:y2b, x1b:x2b].any():
                    collides = True
                    break
            if collides:
                continue
            for local_off, (x1b, y1b, x2b, y2b) in zip(tube_offsets, tube_footprints_bins):
                sf = candidate + local_off
                if x2b <= x1b or y2b <= y1b:
                    continue
                m = occ.get(sf)
                if m is None:
                    m = np.zeros((H_bins, W_bins), dtype=bool)
                    occ[sf] = m
                m[y1b:y2b, x1b:x2b] = True
                if max_concurrent > 0:
                    concur[sf] = concur.get(sf, 0) + 1
                if sf > max_offset_used:
                    max_offset_used = sf
            entries.append(ScheduleEntry(tube=tube, offset_frame=candidate))
            break

    total_frames = max(1, max_offset_used + 1)
    return entries, total_frames
