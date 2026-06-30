"""SynopsisPlayer — live, filter-reactive synopsis renderer used by eventsReview.

The player owns:
  - BackgroundTrack (rebuilt only when the wall-clock window changes)
  - list[Tube] (rebuilt when the filter signature changes)
  - scheduler entries + total_frames (rebuilt with tubes)
  - an LRU cache of rendered frames

Frames are rendered on demand via `frame_at(f)`. The compositor helper
`render_frame` is shared with the standalone MP4 writer.

Hover hooks (for later — see project_synopsis_hover_playback.md):
  - `active_at(f)` returns list[(canvas_bbox, Tube)] for that synopsis frame
  - `tube_at_xy(f, x, y)` is a thin convenience over it
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Callable, List, Optional, Tuple

import numpy as np

from video_synopsis.background import BackgroundTrack, ClipsBackgroundTrack, StaticClipBackground
from video_synopsis.compositor import render_frame
from video_synopsis.lazy_scheduler import LazyScheduler, density_scan_limit, light_entries_from_df
from video_synopsis.pipeline import SynopsisConfig
from video_synopsis.scheduler import ScheduleEntry
from video_synopsis.tubes import Tube, TubeCache


def _make_gray_canvas(h: int, w: int) -> np.ndarray:
    c = np.full((h, w, 3), 96, dtype=np.uint8)
    return c


def _load_raw_frame_shape(events_root: str, sensor_id) -> Optional[Tuple[int, int]]:
    """Read the per-sensor raw (camera) frame shape from `frame_shape.pkl`.
    Returns (H, W) or None if the file is missing/unreadable. The pipeline
    stores tube bboxes in raw coords, so this is the reference for
    computing the coord_scale into a smaller canvas."""
    import os, pickle
    p = os.path.join(events_root, f"sensor_{sensor_id}", "Data", "frame_shape.pkl")
    if not os.path.isfile(p):
        return None
    try:
        with open(p, "rb") as f:
            sh = pickle.load(f)
        if isinstance(sh, (tuple, list)) and len(sh) >= 2:
            return int(sh[0]), int(sh[1])
    except Exception:
        return None
    return None


class _StaticBG:
    """Fallback BackgroundTrack-shaped object that always returns a gray plate.
    Used when chunks_dir is missing / unreadable so the player still renders something."""

    def __init__(self, canvas_hw: Tuple[int, int]):
        self._hw = canvas_hw
        self._img = _make_gray_canvas(*canvas_hw)

    @property
    def canvas_hw(self):
        return self._hw

    @property
    def scale(self):
        return 1.0

    def sample_at(self, t_wall: float) -> np.ndarray:
        return self._img.copy()


class SynopsisPlayer:
    def __init__(
        self,
        *,
        events_root: str,
        sensor_id,
        chunks_dir: Optional[str] = None,
        clips_dir: Optional[str] = None,
        cfg: SynopsisConfig = SynopsisConfig(),
        cache_seconds: float = 5.0,
        lookahead_seconds: float = 5.0,
        fallback_canvas_hw: Tuple[int, int] = (1080, 1920),
        display_canvas_hw: Optional[Tuple[int, int]] = None,
    ):
        self.events_root = events_root
        self.sensor_id = sensor_id
        self.chunks_dir = chunks_dir
        self.clips_dir = clips_dir
        self.cfg = cfg
        self._fallback_canvas_hw = fallback_canvas_hw
        # Target render size. When set, bg is upscaled / downscaled to match;
        # coord_scale is derived as display_w / raw_w so raw bboxes project
        # correctly. Typically set to eventsReview's (display_height, display_width).
        self.display_canvas_hw: Optional[Tuple[int, int]] = display_canvas_hw

        self._build_sig: Any = None       # (filter_sig, t_start_ts, t_end_ts, cfg key)
        self._bg_sig: Any = None          # (source_key, t_start_ts, t_end_ts, sample_period, scale)

        self._bg: Optional[BackgroundTrack] = None
        self._scheduler: Optional[LazyScheduler] = None
        self._total_light_entries: int = 0
        # Raw bbox coords → canvas coords. Computed after bg build from
        # frame_shape.pkl (raw) and bg.canvas_hw. Tubes are stored in raw coords.
        self._coord_scale: float = 1.0

        self._frame_cache: "OrderedDict[int, np.ndarray]" = OrderedDict()
        self._cache_max = max(1, int(cache_seconds * cfg.fps))
        self._lookahead_seconds = max(0.0, float(lookahead_seconds))

        self._tube_cache: TubeCache = TubeCache.shared(events_root, sensor_id)
        self._last_cache_save_size: int = len(self._tube_cache)
        print(f"[SynopsisPlayer] tube cache: {len(self._tube_cache)} entries "
              f"@ {self._tube_cache.path}")

        self._window_start_ts: float = 0.0
        self._window_end_ts: float = 0.0

    # ---------- public API ----------

    @property
    def total_frames(self) -> int:
        return self._scheduler.total_frames if self._scheduler is not None else 0

    @property
    def scheduled_count(self) -> int:
        return self._scheduler.scheduled_count if self._scheduler is not None else 0

    @property
    def total_entries(self) -> int:
        return self._scheduler.total_entries if self._scheduler is not None else 0

    @property
    def fps(self) -> float:
        return self.cfg.fps

    @property
    def canvas_hw(self) -> Tuple[int, int]:
        if self.display_canvas_hw is not None:
            return self.display_canvas_hw
        if self._bg is not None:
            return self._bg.canvas_hw
        return self._fallback_canvas_hw

    @property
    def ready(self) -> bool:
        return self._scheduler is not None and self._scheduler.total_entries > 0

    def configure(
        self,
        *,
        filtered_df,
        t_start: datetime,
        t_end: datetime,
        filter_sig: Any,
        progress_cb: Optional[Callable[[str, float], None]] = None,
    ) -> bool:
        """Rebuild (tubes + schedule), and rebuild background if window changed.
        Returns True if anything changed.
        """
        t_start_ts = t_start.timestamp()
        t_end_ts = t_end.timestamp()

        # Cfg knobs that change outputs go into the build sig
        cfg_key = (
            self.cfg.target_duration_s, self.cfg.fps, self.cfg.feather_px,
            self.cfg.max_concurrent, self.cfg.canvas_scale,
            self.cfg.bin_px, self.cfg.dilate_bins,
        )
        new_sig = (filter_sig, t_start_ts, t_end_ts, cfg_key)
        if new_sig == self._build_sig and self._scheduler is not None and self._scheduler.total_entries > 0:
            return False

        # Background: depends only on (sources, window, bg params, scale)
        bg_sig = (
            self.clips_dir, self.chunks_dir, t_start_ts, t_end_ts,
            self.cfg.bg_sample_period_s, self.cfg.bg_median_window_s,
            self.cfg.bg_median_samples, self.cfg.canvas_scale,
        )
        if bg_sig != self._bg_sig or self._bg is None:
            self._bg = self._build_bg(t_start, t_end, progress_cb=progress_cb)
            self._bg_sig = bg_sig

        # Derive coord_scale = canvas_w / raw_w. Bboxes are raw (camera) coords;
        # the rendered canvas is whatever the player advertises — which may be
        # larger than the bg source (bg gets upscaled by compositor in that case).
        raw_shape = _load_raw_frame_shape(self.events_root, self.sensor_id)
        canvas_h, canvas_w = self.canvas_hw
        if raw_shape is not None:
            raw_h, raw_w = raw_shape
            self._coord_scale = canvas_w / float(raw_w)
        else:
            self._coord_scale = 1.0
        print(f"[SynopsisPlayer] canvas={self.canvas_hw} bg={self._bg.canvas_hw} "
              f"raw={raw_shape} coord_scale={self._coord_scale:.4f}")

        # Light entries (CSV-only sort, no disk I/O).
        if progress_cb:
            progress_cb("Indexing events...", 0.70)
        light = light_entries_from_df(filtered_df, drop_background=True)
        self._total_light_entries = len(light)
        print(f"[SynopsisPlayer] light entries: {len(light)} (from {len(filtered_df)} rows)")

        # Scheduler — lazy. Tubes load on demand via TubeCache.
        self._frame_cache.clear()
        self._window_start_ts = t_start_ts
        self._window_end_ts = t_end_ts

        # Density-aware scan_limit matches the standalone scheduler so the
        # resulting synopsis "squeeze" is identical to smoke-test output.
        scan_limit = density_scan_limit(
            self.cfg.target_duration_s, self.cfg.fps, len(light))

        def _loader(eid: int):
            t = self._tube_cache.get_or_load(eid)
            return t

        self._scheduler = LazyScheduler(
            light,
            window_start_ts=t_start_ts,
            window_end_ts=t_end_ts,
            target_duration_s=self.cfg.target_duration_s,
            fps=self.cfg.fps,
            canvas_hw=self.canvas_hw,
            coord_scale=self._coord_scale,
            bin_px=self.cfg.bin_px,
            dilate_bins=self.cfg.dilate_bins,
            max_concurrent=self.cfg.max_concurrent,
            scan_limit=scan_limit,
            tube_loader=_loader,
        )
        self._build_sig = new_sig

        # LAZY: no upfront schedule_all. Warm up ~5s of lookahead so the very
        # first rendered frame has content; `frame_at()` extends placement on
        # demand as the user plays or seeks forward.
        lookahead = int(round(self._lookahead_seconds * self.cfg.fps))
        self._scheduler.schedule_up_to(0, lookahead_frames=lookahead)
        if len(self._tube_cache) - self._last_cache_save_size > 0:
            self._tube_cache.save()
            self._last_cache_save_size = len(self._tube_cache)

        if progress_cb:
            progress_cb(
                f"Ready: {self._scheduler.scheduled_count}/{len(light)} placed "
                f"(lazy +{self._lookahead_seconds:.0f}s ahead)", 1.0)
        return True

    def frame_at(self, f: int) -> np.ndarray:
        if self._scheduler is None or self._scheduler.total_entries <= 0:
            H, W = self.canvas_hw
            return _make_gray_canvas(H, W)

        # Lazy scheduling: extend placement so every tube whose natural offset
        # sits within f + lookahead has been placed. Steady playback costs
        # ~one tube-load per new tube entering the window; big forward seeks
        # scan linearly through the chronological entry list (bounded per
        # tube by scan_limit).
        lookahead = int(round(self._lookahead_seconds * self.cfg.fps))
        self._scheduler.schedule_up_to(int(max(0, f)), lookahead_frames=lookahead)

        total = self._scheduler.total_frames
        f = max(0, min(f, total - 1))

        cached = self._frame_cache.get(f)
        if cached is not None:
            self._frame_cache.move_to_end(f)
            return cached

        active = self._scheduler.active_at(f)
        frame = render_frame(
            f,
            active,
            self._bg,
            fps=self.cfg.fps,
            total_frames=total,
            window_start_ts=self._window_start_ts,
            window_end_ts=self._window_end_ts,
            coord_scale=self._coord_scale,
            feather_px=self.cfg.feather_px,
            canvas_hw=self.canvas_hw,
        )
        self._frame_cache[f] = frame
        if len(self._frame_cache) > self._cache_max:
            self._frame_cache.popitem(last=False)
        return frame

    def active_at(self, f: int) -> List[Tuple[Tuple[int, int, int, int], Tube]]:
        """Return list of (canvas_bbox, Tube) active at synopsis frame f.
        Used later for hover-to-play-event. Canvas bbox is (x1,y1,x2,y2)
        in canvas (display) coordinates."""
        if self._scheduler is None or self._scheduler.total_entries <= 0:
            return []
        lookahead = int(round(self._lookahead_seconds * self.cfg.fps))
        self._scheduler.schedule_up_to(int(max(0, f)), lookahead_frames=lookahead)
        total = self._scheduler.total_frames
        f = max(0, min(f, total - 1))
        s = self._coord_scale
        out = []
        for entry, local_i in self._scheduler.active_at(f):
            tf = entry.tube.frames[local_i]
            x1, y1, x2, y2 = tf.bbox
            cbbox = (
                int(round(x1 * s)), int(round(y1 * s)),
                int(round(x2 * s)), int(round(y2 * s)),
            )
            out.append((cbbox, entry.tube))
        return out

    def tube_at_xy(self, f: int, x: int, y: int) -> Optional[Tube]:
        # Reverse order so tubes drawn last (topmost) win on hover hit-tests
        for cbbox, tube in reversed(self.active_at(f)):
            x1, y1, x2, y2 = cbbox
            if x1 <= x < x2 and y1 <= y < y2:
                return tube
        return None

    def invalidate(self) -> None:
        """Force a full rebuild on next configure()."""
        self._build_sig = None
        self._frame_cache.clear()

    def flush_tube_cache(self) -> None:
        """Persist any tubes that were lazy-loaded since the last save.
        Call periodically (e.g., on filter change or app shutdown)."""
        if len(self._tube_cache) > self._last_cache_save_size:
            self._tube_cache.save()
            self._last_cache_save_size = len(self._tube_cache)

    # ---------- internals ----------

    def _build_bg(
        self,
        t_start: datetime,
        t_end: datetime,
        *,
        progress_cb: Optional[Callable[[str, float], None]] = None,
    ) -> "BackgroundTrack | ClipsBackgroundTrack | _StaticBG":
        """Build a background from clips_dir (preferred, production source) or
        chunks_dir (dev/demo). Fall back to gray static bg on failure."""
        import os

        if progress_cb:
            progress_cb("Building background...", 0.05)

        def _bg_progress(it, desc="bg anchors"):
            total_guess = None
            try:
                total_guess = len(it)
            except Exception:
                total_guess = None
            count = 0
            for x in it:
                yield x
                count += 1
                if progress_cb and total_guess:
                    frac = 0.05 + 0.60 * (count / total_guess)
                    progress_cb(f"{desc}: {count}/{total_guess}", frac)

        print(f"[SynopsisPlayer] _build_bg window=[{t_start} .. {t_end}] "
              f"clips_dir={self.clips_dir!r} chunks_dir={self.chunks_dir!r}")

        # Preferred: clips (what production has). Static single-frame plate
        # for now — drifting/time-varying bg is deferred (TODO).
        if self.clips_dir and os.path.isdir(self.clips_dir):
            try:
                bg = StaticClipBackground(
                    self.clips_dir, self.events_root, self.sensor_id,
                    t_start, t_end,
                ).build(
                    sample_period_s=self.cfg.bg_sample_period_s,
                    median_window_s=self.cfg.bg_median_window_s,
                    median_samples=self.cfg.bg_median_samples,
                    scale=self.cfg.canvas_scale,
                    progress=_bg_progress,
                )
                print(f"[SynopsisPlayer] clips bg ready (static) canvas={bg.canvas_hw}")
                return bg
            except Exception as e:
                import traceback as _tb
                print(f"[SynopsisPlayer] clips bg build failed: {e!r}")
                _tb.print_exc()

        # Fallback: raw stream chunks (dev/demo machines with recordings).
        if self.chunks_dir and os.path.isdir(self.chunks_dir):
            try:
                bg = BackgroundTrack(self.chunks_dir, t_start, t_end).build(
                    sample_period_s=self.cfg.bg_sample_period_s,
                    median_window_s=self.cfg.bg_median_window_s,
                    median_samples=self.cfg.bg_median_samples,
                    scale=self.cfg.canvas_scale,
                    progress=_bg_progress,
                )
                print(f"[SynopsisPlayer] chunks bg built: {len(bg._anchors)} anchors "
                      f"canvas={bg.canvas_hw}")
                return bg
            except Exception as e:
                print(f"[SynopsisPlayer] chunks bg build failed: {e!r}")

        print(f"[SynopsisPlayer] no bg source — falling back to gray "
              f"{self._fallback_canvas_hw}")
        return _StaticBG(self._fallback_canvas_hw)
