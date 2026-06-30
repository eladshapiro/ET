"""Lazy incremental scheduler for large synopsis filter sets.

Key ideas:
  - Pre-sort events chronologically from the filter DataFrame (CSV-only, no disk).
  - Lazy-load each tube (JSON + image listing) only when the scheduler actually
    places it. Frame crops are opened even later, at composite time.
  - Placement uses the same per-frame collision-avoidance logic as the existing
    eager scheduler — just driven by a cursor that advances on demand.
  - `schedule_up_to(f)` extends placement so that every tube whose natural
    compression offset sits within `f + lookahead_frames` has been placed.
    Called by `SynopsisPlayer.frame_at(f)` before rendering.

Scale profile (per 100k events):
  - configure()   : ~1s (CSV sort + DataFrame slicing)
  - first frame   : ~0.5s (schedule first ~lookahead_frames worth of tubes)
  - steady play   : tens of ms per new tube (amortized across playback)
  - big forward   : bounded by tubes scanned between old and new cursor positions
    seek            (bounded by scan_limit per tube; cold cache loads from disk)
  - backward seek : instant — all behind-cursor tubes are already placed.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

from video_synopsis.scheduler import ScheduleEntry, _footprint_rect_bins
from video_synopsis.tubes import Tube


def density_scan_limit(target_duration_s: float, fps: float, n_tubes: int) -> int:
    """Match `video_synopsis.scheduler.schedule`'s density-aware scan_limit so
    lazy placement produces the same 'squeeze' as the standalone CLI / smoke
    tests. See `scheduler.schedule()` for the rationale of the 4x and /500
    factors. Must be kept in sync with that function.
    """
    base = int(target_duration_s * fps * 4)
    density_cap = max(100, int(base / max(1.0, n_tubes / 500.0)))
    return max(1, min(base, density_cap))


@dataclass
class LightEntry:
    """Sort-key-only tube descriptor. No disk reads to build one."""
    event_id: int
    t0_wall: float        # Unix epoch seconds (for chronological sort + earliest_allowed)


def light_entries_from_df(df, *, drop_background: bool = True) -> List[LightEntry]:
    """Extract chronologically sorted LightEntries from a filter DataFrame.

    Skips `Predicted Class == 'Background'` unless drop_background=False.
    Skips ReID chain aggregate rows (`Is ReID Event == 1`) — those carry no
    tube frames. Chain parts are kept as individual tubes for now.
    """
    import pandas as pd
    if df is None or len(df) == 0:
        return []
    d = df
    if drop_background and "Predicted Class" in d.columns:
        d = d[d["Predicted Class"] != "Background"]
    if "Is ReID Event" in d.columns:
        d = d[d["Is ReID Event"] != 1]

    # Prefer the pre-parsed eventDateTime (datetime64) when present — it is
    # already in the main events df, just not in eventsReview's thin
    # _fast_slice_filtered slice. Fall back to dateTime (raw CSV string).
    if "eventDateTime" in d.columns:
        dt = pd.to_datetime(d["eventDateTime"], errors="coerce")
    elif "dateTime" in d.columns:
        dt = pd.to_datetime(d["dateTime"], errors="coerce")
    else:
        raise KeyError(
            "light_entries_from_df: DataFrame has no 'eventDateTime' nor "
            "'dateTime' column — cannot extract chronological order. "
            "Pass a slice of the full events df, not the thin filtered_df.")
    oid = d["Object ID"].astype("int64").to_numpy()
    # Align to datetime.timestamp() semantics used elsewhere in the project
    # (naive → local timestamp). .apply is slow but correct; measured ~1s / 100k.
    import warnings as _w
    with _w.catch_warnings():
        _w.simplefilter("ignore", FutureWarning)
        pydts = np.asarray(dt.dt.to_pydatetime())
    t_wall = np.array([x.timestamp() for x in pydts], dtype=np.float64)

    # Sort by wall-clock t0
    order = np.argsort(t_wall, kind="stable")
    return [LightEntry(event_id=int(oid[i]), t0_wall=float(t_wall[i])) for i in order]


class LazyScheduler:
    """Incremental per-frame-collision scheduler.

    Mirrors the semantics of `video_synopsis.scheduler.schedule` but places
    tubes on demand. The occupancy grid, placed-entry list, and per-frame
    active index all grow as `schedule_up_to(f)` is called.
    """

    def __init__(
        self,
        entries: List[LightEntry],
        *,
        window_start_ts: float,
        window_end_ts: float,
        target_duration_s: float,
        fps: float,
        canvas_hw: Tuple[int, int],
        coord_scale: float,
        bin_px: int,
        dilate_bins: int,
        max_concurrent: int,
        scan_limit: int,
        tube_loader: Callable[[int], Optional[Tube]],
    ):
        self.entries = entries
        self.tube_loader = tube_loader
        self.window_start_ts = window_start_ts
        self.window_end_ts = window_end_ts
        self.fps = float(fps)
        self.compression = max(
            1e-6,
            (window_end_ts - window_start_ts) / max(1e-6, target_duration_s),
        )
        self.canvas_hw = canvas_hw
        self.coord_scale = coord_scale
        self.bin_px = int(bin_px)
        self.dilate_bins = int(dilate_bins)
        self.max_concurrent = int(max_concurrent)
        self.scan_limit = int(scan_limit)

        H, W = canvas_hw
        self.H_bins = (H + self.bin_px - 1) // self.bin_px
        self.W_bins = (W + self.bin_px - 1) // self.bin_px

        self._cursor: int = 0
        self._placed: List[ScheduleEntry] = []
        self._occ: Dict[int, np.ndarray] = {}
        self._concur: Dict[int, int] = {}
        # synopsis_frame -> list of (placed_idx, local_frame_i_in_tube)
        self._active: Dict[int, List[Tuple[int, int]]] = {}
        self._max_offset: int = 0
        self._min_total_frames: int = max(1, int(round(target_duration_s * fps)))

    # ---------- introspection ----------

    @property
    def scheduled_count(self) -> int:
        return len(self._placed)

    @property
    def total_entries(self) -> int:
        return len(self.entries)

    @property
    def cursor(self) -> int:
        return self._cursor

    @property
    def fully_scheduled(self) -> bool:
        return self._cursor >= len(self.entries)

    @property
    def total_frames(self) -> int:
        return max(self._min_total_frames, self._max_offset + 1)

    # ---------- core API ----------

    def schedule_up_to(self, f: int, lookahead_frames: int = 125,
                       max_per_call: Optional[int] = None) -> int:
        """Extend placement so entries with natural offset ≤ f + lookahead are
        placed. Returns number of entries newly placed by this call.

        `max_per_call` bounds work per call (useful to keep UI snappy during
        scrub). None = no bound.
        """
        target = max(0, int(f)) + int(lookahead_frames)
        placed_this_call = 0
        while self._cursor < len(self.entries):
            if max_per_call is not None and placed_this_call >= max_per_call:
                break
            e = self.entries[self._cursor]
            nat_off = int(math.floor(
                (e.t0_wall - self.window_start_ts) / self.compression * self.fps))
            if nat_off > target:
                break
            self._place_one(e)
            self._cursor += 1
            placed_this_call += 1
        return placed_this_call

    def schedule_all(self, progress_cb: Optional[Callable[[float], None]] = None,
                     batch: int = 256) -> None:
        """Complete placement (e.g. before MP4 export). `progress_cb(frac)`
        is called occasionally with 0..1."""
        n = len(self.entries)
        if n == 0:
            return
        while self._cursor < n:
            self.schedule_up_to(self.total_frames, lookahead_frames=10_000_000,
                                max_per_call=batch)
            if progress_cb is not None:
                progress_cb(self._cursor / n)
        if progress_cb is not None:
            progress_cb(1.0)

    def active_at(self, f: int) -> List[Tuple[ScheduleEntry, int]]:
        """Placed entries active at synopsis frame `f`, in compositor-ready form."""
        raw = self._active.get(f)
        if not raw:
            return []
        return [(self._placed[idx], li) for idx, li in raw]

    def reset(self) -> None:
        """Forget all placement state (e.g. after a filter change requires a rebuild)."""
        self._cursor = 0
        self._placed.clear()
        self._occ.clear()
        self._concur.clear()
        self._active.clear()
        self._max_offset = 0

    # ---------- internals ----------

    def _tube_footprints(self, tube: Tube):
        """Per-frame (x1b, y1b, x2b, y2b) in bin-space, dilated."""
        out = []
        for f in tube.frames:
            x1b, y1b, x2b, y2b, _, _ = _footprint_rect_bins(
                f.bbox, self.bin_px, self.canvas_hw, self.coord_scale)
            if self.dilate_bins > 0:
                x1b = max(0, x1b - self.dilate_bins)
                y1b = max(0, y1b - self.dilate_bins)
                x2b = min(self.W_bins, x2b + self.dilate_bins)
                y2b = min(self.H_bins, y2b + self.dilate_bins)
            out.append((x1b, y1b, x2b, y2b))
        return out

    def _tube_frame_offsets(self, tube: Tube) -> List[int]:
        """Per-frame synopsis-frame offsets relative to the tube's own start."""
        t0 = tube.frames[0].timestamp
        return [int(round((f.timestamp - t0) * self.fps)) for f in tube.frames]

    def _place_one(self, e: LightEntry) -> None:
        tube = self.tube_loader(e.event_id)
        if tube is None or not tube.frames:
            return
        offsets = self._tube_frame_offsets(tube)
        foots = self._tube_footprints(tube)
        if not offsets:
            return

        earliest_allowed = int(math.floor(
            (tube.t0_wall - self.window_start_ts) / self.compression * self.fps))
        earliest_allowed = max(0, earliest_allowed)

        placed = False
        for candidate in range(earliest_allowed, earliest_allowed + self.scan_limit):
            collides = False
            for local_off, (x1b, y1b, x2b, y2b) in zip(offsets, foots):
                sf = candidate + local_off
                if x2b <= x1b or y2b <= y1b:
                    continue
                if self.max_concurrent > 0 and self._concur.get(sf, 0) >= self.max_concurrent:
                    collides = True
                    break
                mask = self._occ.get(sf)
                if mask is not None and mask[y1b:y2b, x1b:x2b].any():
                    collides = True
                    break
            if collides:
                continue
            self._commit(tube, offsets, foots, candidate)
            placed = True
            break

        if not placed:
            candidate = self._max_offset + 1
            self._commit(tube, offsets, foots, candidate)

    def _commit(self, tube: Tube, offsets, foots, candidate: int) -> None:
        idx = len(self._placed)
        self._placed.append(ScheduleEntry(tube=tube, offset_frame=candidate))
        for local_i, (local_off, (x1b, y1b, x2b, y2b)) in enumerate(zip(offsets, foots)):
            sf = candidate + local_off
            if x2b > x1b and y2b > y1b:
                m = self._occ.get(sf)
                if m is None:
                    m = np.zeros((self.H_bins, self.W_bins), dtype=bool)
                    self._occ[sf] = m
                m[y1b:y2b, x1b:x2b] = True
                if self.max_concurrent > 0:
                    self._concur[sf] = self._concur.get(sf, 0) + 1
            if sf > self._max_offset:
                self._max_offset = sf
            self._active.setdefault(sf, []).append((idx, local_i))
