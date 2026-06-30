"""Background tracks: sample video sources to build drifting background anchors.

Two sources:
 - `BackgroundTrack`: raw RTSP stream chunks (chunk_NNN_YYYYMMDD_HHMMSS.mp4).
 - `ClipsBackgroundTrack`: per-sensor `video_clips/clip_NNNNNNNN.mp4` written
   by the live pipeline. Needed in production, where raw chunks aren't kept.

Both produce wall-clock-timestamped anchors; `sample_at(t)` linearly
interpolates between the two bracketing anchors, or holds the nearest one
across a detected discontinuity (gap > 2x sample period).
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from datetime import datetime
from typing import List, Optional, Tuple

import cv2
import numpy as np


_CHUNK_NAME_RE = re.compile(r"chunk_(\d+)_(\d{8})_(\d{6})\.mp4$")


def parse_chunk_name(name: str) -> Optional[Tuple[int, datetime]]:
    """Parse 'chunk_NNN_YYYYMMDD_HHMMSS.mp4' -> (index, wall_start). Returns None if no match."""
    m = _CHUNK_NAME_RE.search(name)
    if not m:
        return None
    idx = int(m.group(1))
    dt = datetime.strptime(m.group(2) + m.group(3), "%Y%m%d%H%M%S")
    return idx, dt


def _scan_chunks(chunks_dir: str) -> List[Tuple[int, datetime, str]]:
    out = []
    for name in os.listdir(chunks_dir):
        parsed = parse_chunk_name(name)
        if parsed is None:
            continue
        idx, dt = parsed
        out.append((idx, dt, os.path.join(chunks_dir, name)))
    out.sort(key=lambda x: x[1])
    return out


@dataclass
class _Anchor:
    t_wall: float       # Unix epoch seconds
    image: np.ndarray   # BGR HxWx3 uint8


def _interp_anchors(anchors: List["_Anchor"], t_wall: float, sample_period_s: float) -> np.ndarray:
    """Linear blend between bracketing anchors; hold nearest across gaps > 2x period."""
    if not anchors:
        raise RuntimeError("no anchors")
    if t_wall <= anchors[0].t_wall:
        return anchors[0].image.copy()
    if t_wall >= anchors[-1].t_wall:
        return anchors[-1].image.copy()
    lo, hi = 0, len(anchors) - 1
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if anchors[mid].t_wall <= t_wall:
            lo = mid
        else:
            hi = mid
    left, right = anchors[lo], anchors[hi]
    gap = right.t_wall - left.t_wall
    if gap > 2.0 * sample_period_s:
        return left.image.copy() if (t_wall - left.t_wall) < (right.t_wall - t_wall) else right.image.copy()
    alpha = (t_wall - left.t_wall) / gap if gap > 0 else 0.0
    return cv2.addWeighted(left.image, 1.0 - alpha, right.image, alpha, 0.0)


def _median_from_cap(cap: cv2.VideoCapture, center_idx: int, window_s: float,
                     n_samples: int, fps: float, total: int) -> Optional[np.ndarray]:
    """Grab n_samples frames within ±window_s/2 of center_idx in an opened cap, return per-pixel median.

    For n_samples=1 this is a fast path: one seek, one read, no median.
    """
    if n_samples <= 1:
        fi = max(0, min(center_idx, total - 1))
        cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
        ok, fr = cap.read()
        return fr if (ok and fr is not None) else None
    half_frames = int(round((window_s / 2.0) * fps))
    step = max(1, (2 * half_frames) // max(1, n_samples - 1))
    indices = [center_idx + k * step - half_frames for k in range(n_samples)]
    indices = [max(0, min(i, total - 1)) for i in indices]
    indices = sorted(set(indices))
    frames = []
    for fi in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
        ok, fr = cap.read()
        if ok and fr is not None:
            frames.append(fr)
    if not frames:
        return None
    stack = np.stack(frames, axis=0)
    return np.median(stack, axis=0).astype(np.uint8)


class BackgroundTrack:
    """Build and serve a drifting background over a wall-clock window.

    Usage:
        bg = BackgroundTrack(chunks_dir, start_dt, end_dt).build(
            sample_period_s=60, median_window_s=10, scale=0.5)
        frame = bg.sample_at(epoch_seconds)
    """

    def __init__(self, chunks_dir: str, start: datetime, end: datetime):
        self.chunks_dir = chunks_dir
        self.start = start
        self.end = end
        self._anchors: List[_Anchor] = []
        self._sample_period_s: float = 60.0
        self._canvas_hw: Optional[Tuple[int, int]] = None   # (H, W)
        self._scale: float = 1.0

    @property
    def canvas_hw(self) -> Tuple[int, int]:
        if self._canvas_hw is None:
            raise RuntimeError("BackgroundTrack.build() must be called first")
        return self._canvas_hw

    @property
    def scale(self) -> float:
        return self._scale

    def build(
        self,
        *,
        sample_period_s: float = 60.0,
        median_window_s: float = 10.0,
        median_samples: int = 5,
        scale: float = 1.0,
        progress=None,
    ) -> "BackgroundTrack":
        """Scan chunks in [start, end], sample at sample_period_s, median over a
        ±median_window_s/2 window, downscale by `scale`, cache anchors.
        """
        self._sample_period_s = float(sample_period_s)
        self._scale = float(scale)

        chunks = _scan_chunks(self.chunks_dir)
        if not chunks:
            raise FileNotFoundError(f"No chunk_*.mp4 under {self.chunks_dir}")

        # Target sample wall-times across the window
        start_ts = self.start.timestamp()
        end_ts = self.end.timestamp()
        t = start_ts
        targets: List[float] = []
        while t <= end_ts:
            targets.append(t)
            t += self._sample_period_s
        if not targets:
            targets = [start_ts]

        iterator = targets if progress is None else progress(targets, desc="bg anchors")
        for tgt in iterator:
            img = self._sample_median(chunks, tgt, median_window_s, median_samples)
            if img is None:
                continue
            if self._scale != 1.0:
                new_w = int(round(img.shape[1] * self._scale))
                new_h = int(round(img.shape[0] * self._scale))
                img = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)
            self._anchors.append(_Anchor(t_wall=tgt, image=img))
            if self._canvas_hw is None:
                self._canvas_hw = (img.shape[0], img.shape[1])

        if not self._anchors:
            raise RuntimeError("No background anchors built; check chunk coverage of [start, end]")
        return self

    def _find_chunk_for(self, chunks, t_wall: float):
        """Return (chunk_path, frame_index, fps) for wall time, or None if uncovered."""
        for i, (_idx, dt_start, path) in enumerate(chunks):
            start_s = dt_start.timestamp()
            # chunk end = next chunk start, or +10min fallback
            if i + 1 < len(chunks):
                end_s = chunks[i + 1][1].timestamp()
            else:
                end_s = start_s + 10 * 60
            if start_s <= t_wall < end_s:
                # Open briefly just to get fps
                cap = cv2.VideoCapture(path)
                if not cap.isOpened():
                    cap.release()
                    return None
                fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
                total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                cap.release()
                frame_idx = int(round((t_wall - start_s) * fps))
                frame_idx = max(0, min(frame_idx, total - 1))
                return path, frame_idx, fps, start_s, end_s
        return None

    def _sample_median(self, chunks, t_target: float, window_s: float, n_samples: int) -> Optional[np.ndarray]:
        """Open the covering chunk, grab n_samples frames within ±window_s/2, return per-pixel median."""
        found = self._find_chunk_for(chunks, t_target)
        if found is None:
            return None
        path, center_idx, fps, _start_s, _end_s = found
        cap = cv2.VideoCapture(path)
        if not cap.isOpened():
            cap.release()
            return None
        try:
            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            return _median_from_cap(cap, center_idx, window_s, n_samples, fps, total)
        finally:
            cap.release()

    def sample_at(self, t_wall: float) -> np.ndarray:
        """Return interpolated background (or copy of nearest anchor across a gap)."""
        return _interp_anchors(self._anchors, t_wall, self._sample_period_s)


# ------------------------------------------------------------------------
# Clips-based background (production source — stream chunks aren't saved live)
# ------------------------------------------------------------------------

_CLIP_NAME_RE = re.compile(r"^clip_(\d+)\.mp4$")
_CLIP_JPG_NAME_RE = re.compile(r"^clip_(\d+)\.jpg$")


def _scan_clip_indices(clips_dir: str) -> List[int]:
    """Return sorted list of clip indices present in clips_dir (mp4 files only)."""
    out = []
    for name in os.listdir(clips_dir):
        m = _CLIP_NAME_RE.match(name)
        if m:
            out.append(int(m.group(1)))
    out.sort()
    return out


def _scan_clip_jpg_indices(clips_dir: str) -> List[Tuple[int, int]]:
    """Return sorted list of (clip_index, index_width) for .jpg files in clips_dir.

    The pipeline writes a sparse subset of clips as full-resolution JPGs (see
    synopsis-prep memo): dense first 30, then ~hourly. This is the source set
    the JPG-based bg plate builder samples from.
    """
    out: List[Tuple[int, int]] = []
    for name in os.listdir(clips_dir):
        m = _CLIP_JPG_NAME_RE.match(name)
        if m:
            out.append((int(m.group(1)), len(m.group(1))))
    out.sort(key=lambda x: x[0])
    return out


def _read_clip_json(clips_dir: str, clip_idx: int, index_width: int) -> Optional[dict]:
    """Read clip_NNNNNNNN.mp4.json sidecar; return dict or None."""
    name = f"clip_{clip_idx:0{index_width}d}.mp4.json"
    path = os.path.join(clips_dir, name)
    try:
        with open(path, "r") as f:
            return json.load(f)
    except Exception:
        return None


def _load_event_frame_anchors(events_root: str, sensor_id, start: datetime, end: datetime
                              ) -> List[Tuple[int, float]]:
    """Return sorted list of (Start Frame, dateTime-epoch) pairs for events
    in [start-1d, end+1d]. Widened by 1 day so a query near the window edges
    still has a nearby anchor.

    Falls back silently to [] if CSV is missing; caller must handle empty.
    """
    try:
        from display_utils import load_events_csv_partitioned  # type: ignore
    except Exception:
        return []
    sensor_data = os.path.join(events_root, f"sensor_{sensor_id}", "Data")
    try:
        df, _parts, _sizes = load_events_csv_partitioned(
            sensor_data, usecols=["dateTime", "Start Frame"])
    except Exception:
        return []
    if df is None or df.empty:
        return []
    import pandas as pd  # local to keep bg import light
    dt = pd.to_datetime(df["dateTime"], errors="coerce")
    mask = dt.notna() & df["Start Frame"].notna()
    if not mask.any():
        return []
    # Use datetime.timestamp() semantics (naive → local) to match the rest of the project.
    import warnings as _warnings
    with _warnings.catch_warnings():
        _warnings.simplefilter("ignore", FutureWarning)
        pydts = np.asarray(dt[mask].dt.to_pydatetime())
    ts = np.array([x.timestamp() for x in pydts], dtype=np.float64)
    widen_s = 86400.0
    lo = start.timestamp() - widen_s
    hi = end.timestamp() + widen_s
    ts_mask = (ts >= lo) & (ts <= hi)
    if not ts_mask.any():
        return []
    sf = df.loc[mask, "Start Frame"].astype("int64").to_numpy()[ts_mask]
    tw = ts[ts_mask]
    order = np.argsort(sf)
    return [(int(sf[i]), float(tw[i])) for i in order]


class ClipsBackgroundTrack:
    """Drifting background built from the live pipeline's saved `video_clips/`.

    Clip files (`clip_NNNNNNNN.mp4`) are written continuously by the pipeline
    with `startFrame/endFrame` recorded in a JSON sidecar. To convert a
    target wall-clock time to an absolute frame — and then to a clip — we
    use events in `documentedEvents.csv` as frame↔wall-clock anchors
    (`Start Frame` + `dateTime`).

    Drop-in replacement for `BackgroundTrack`: same `canvas_hw`/`scale`/
    `sample_at(t_wall)` API.
    """

    def __init__(self, clips_dir: str, events_root: str, sensor_id,
                 start: datetime, end: datetime):
        self.clips_dir = clips_dir
        self.events_root = events_root
        self.sensor_id = sensor_id
        self.start = start
        self.end = end
        # metadata populated by build(); frame reads happen lazily in sample_at()
        self._sample_period_s: float = 60.0
        self._median_window_s: float = 10.0
        self._median_samples: int = 5
        self._canvas_hw: Optional[Tuple[int, int]] = None
        self._scale: float = 1.0
        self._clip_indices: List[int] = []
        self._index_width: int = 8
        self._fps: float = 30.0
        self._clip_len: int = 300
        self._first_idx: int = 0
        self._first_start_frame: int = 0
        self._evt_frames: Optional[np.ndarray] = None
        self._evt_walls: Optional[np.ndarray] = None
        # Lazy anchor cache: grid_index (int) -> _Anchor | None. LRU-capped,
        # grown in build() to hold the full budget.
        from collections import OrderedDict as _OD
        self._anchor_cache: "_OD[int, Optional[_Anchor]]" = _OD()
        self._anchor_cache_max: int = 400

    @property
    def canvas_hw(self) -> Tuple[int, int]:
        if self._canvas_hw is None:
            raise RuntimeError("ClipsBackgroundTrack.build() must be called first")
        return self._canvas_hw

    @property
    def scale(self) -> float:
        return self._scale

    def build(
        self,
        *,
        sample_period_s: float = 60.0,
        median_window_s: float = 10.0,
        median_samples: int = 5,
        scale: float = 1.0,
        progress=None,
    ) -> "ClipsBackgroundTrack":
        """Index clip metadata + event anchors; do NOT sample any frames yet.
        Anchors are built on demand by sample_at(). For very long windows the
        sample_period is auto-coarsened so total anchors ≤ ~300; the bg drifts
        slowly anyway (illumination / weather), so this is plenty."""
        window_s = max(1.0, (self.end - self.start).total_seconds())
        max_total_anchors = 300
        min_period = float(sample_period_s)
        eff_period = max(min_period, window_s / max_total_anchors)
        self._sample_period_s = eff_period
        # Size the cache to hold the full budget + a little slack, so a full
        # playback pass is a one-time cost — second pass / scrub-back is free.
        self._anchor_cache_max = max(
            self._anchor_cache_max, int(window_s / eff_period) + 16)
        self._median_window_s = float(median_window_s)
        self._median_samples = int(median_samples)
        self._scale = float(scale)
        if eff_period != min_period:
            print(f"[ClipsBackgroundTrack] window={window_s/3600:.1f}h — "
                  f"sample_period auto-raised from {min_period:.0f}s to "
                  f"{eff_period:.0f}s (~{int(window_s/eff_period)} anchors)")

        self._clip_indices = _scan_clip_indices(self.clips_dir)
        if not self._clip_indices:
            raise FileNotFoundError(f"No clip_*.mp4 under {self.clips_dir}")
        self._index_width = 8
        for n in os.listdir(self.clips_dir):
            m = _CLIP_NAME_RE.match(n)
            if m:
                self._index_width = len(m.group(1))
                break

        first_js = _read_clip_json(
            self.clips_dir, self._clip_indices[0], self._index_width)
        if not first_js:
            raise RuntimeError(
                f"Cannot read first clip JSON sidecar in {self.clips_dir}")
        self._fps = float(first_js.get("fps") or 30.0)
        clip_len = int(first_js.get("endFrame", 0)) - int(first_js.get("startFrame", 0)) + 1
        self._clip_len = clip_len if clip_len > 0 else 300
        self._first_idx = self._clip_indices[0]
        self._first_start_frame = int(first_js.get("startFrame", 1))

        # Canvas dims from first clip metadata (no decode needed).
        h0 = int(first_js.get("height") or 360)
        w0 = int(first_js.get("width") or 640)
        if self._scale != 1.0:
            w0 = int(round(w0 * self._scale))
            h0 = int(round(h0 * self._scale))
        self._canvas_hw = (h0, w0)

        evt = _load_event_frame_anchors(
            self.events_root, self.sensor_id, self.start, self.end)
        if not evt:
            raise RuntimeError(
                "No event-based frame↔wall anchors; documentedEvents.csv missing "
                "or has no events near window")
        self._evt_frames = np.array([a[0] for a in evt], dtype=np.int64)
        self._evt_walls = np.array([a[1] for a in evt], dtype=np.float64)

        self._anchor_cache.clear()

        # Keep progress_cb contract happy with a single-step pulse so the UI
        # doesn't get stuck at "Building background..." percentage.
        if progress is not None:
            for _ in progress([1], desc="bg anchors"):
                pass
        return self

    # ---------------- internals ----------------

    def _wall_to_frame(self, t_wall: float) -> int:
        idx = int(np.argmin(np.abs(self._evt_walls - t_wall)))
        af = int(self._evt_frames[idx])
        aw = float(self._evt_walls[idx])
        return af + int(round((t_wall - aw) * self._fps))

    def _clip_for_frame(self, f_abs: int) -> Optional[Tuple[str, int, dict]]:
        guess = self._first_idx + max(
            0, (f_abs - self._first_start_frame) // self._clip_len)
        for delta in (0, -1, 1, -2, 2, -3, 3):
            cand = guess + delta
            if cand < self._clip_indices[0] or cand > self._clip_indices[-1]:
                continue
            js = _read_clip_json(self.clips_dir, cand, self._index_width)
            if not js:
                continue
            sF = int(js.get("startFrame", 0))
            eF = int(js.get("endFrame", 0))
            if sF <= f_abs <= eF:
                path = os.path.join(
                    self.clips_dir, f"clip_{cand:0{self._index_width}d}.mp4")
                return path, f_abs - sF, js
        return None

    def _build_anchor_at(self, t_wall: float) -> Optional[_Anchor]:
        f_abs = self._wall_to_frame(t_wall)
        found = self._clip_for_frame(f_abs)
        if found is None:
            return None
        path, local_center, js = found
        cap = cv2.VideoCapture(path)
        if not cap.isOpened():
            cap.release()
            return None
        try:
            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or int(
                js.get("framesWritten", 0))
            if total <= 0:
                return None
            img = _median_from_cap(cap, local_center, self._median_window_s,
                                   self._median_samples, self._fps, total)
        finally:
            cap.release()
        if img is None:
            return None
        if self._scale != 1.0:
            nw = int(round(img.shape[1] * self._scale))
            nh = int(round(img.shape[0] * self._scale))
            img = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
        return _Anchor(t_wall=t_wall, image=img)

    def _get_or_build(self, grid_idx: int) -> Optional[_Anchor]:
        """Lazy-build and cache the anchor at t = grid_idx * period."""
        if grid_idx in self._anchor_cache:
            self._anchor_cache.move_to_end(grid_idx)
            return self._anchor_cache[grid_idx]
        a = self._build_anchor_at(grid_idx * self._sample_period_s)
        self._anchor_cache[grid_idx] = a   # may be None for uncovered slots
        if len(self._anchor_cache) > self._anchor_cache_max:
            self._anchor_cache.popitem(last=False)
        return a

    def sample_at(self, t_wall: float) -> np.ndarray:
        q = t_wall / self._sample_period_s
        lo_q = int(np.floor(q))
        hi_q = lo_q + 1
        a_lo = self._get_or_build(lo_q)
        a_hi = self._get_or_build(hi_q)
        if a_lo is None and a_hi is None:
            H, W = self._canvas_hw
            return np.full((H, W, 3), 96, dtype=np.uint8)
        if a_lo is None:
            return a_hi.image.copy()
        if a_hi is None:
            return a_lo.image.copy()
        gap = a_hi.t_wall - a_lo.t_wall
        if gap <= 0:
            return a_lo.image.copy()
        alpha = max(0.0, min(1.0, (t_wall - a_lo.t_wall) / gap))
        return cv2.addWeighted(a_lo.image, 1.0 - alpha, a_hi.image, alpha, 0.0)


class StaticClipBackground:
    """Single-frame background plate sampled from one clip near the window
    midpoint. `sample_at(t)` returns the same plate for every synopsis frame.
    Drifting/time-varying bg is deferred (see TODO: drifting bg from clips).
    """

    def __init__(self, clips_dir: str, events_root: str, sensor_id,
                 start: datetime, end: datetime):
        self._helper = ClipsBackgroundTrack(
            clips_dir, events_root, sensor_id, start, end)
        self.start = start
        self.end = end
        self._image: Optional[np.ndarray] = None
        self._scale: float = 1.0

    @property
    def canvas_hw(self) -> Tuple[int, int]:
        if self._image is None:
            raise RuntimeError("StaticClipBackground.build() must be called first")
        return (self._image.shape[0], self._image.shape[1])

    @property
    def scale(self) -> float:
        return self._scale

    def build(
        self,
        *,
        sample_period_s: float = 60.0,
        median_window_s: float = 4.0,
        median_samples: int = 1,
        scale: float = 1.0,
        progress=None,
    ) -> "StaticClipBackground":
        self._scale = float(scale)
        self._helper.build(
            sample_period_s=sample_period_s,
            median_window_s=median_window_s,
            median_samples=median_samples,
            scale=scale,
            progress=None,
        )
        # Try window midpoint first, then a handful of fallbacks across the window.
        mid = (self.start.timestamp() + self.end.timestamp()) / 2.0
        start_ts = self.start.timestamp()
        end_ts = self.end.timestamp()
        span = max(1.0, end_ts - start_ts)
        candidates = [mid]
        for frac in (0.25, 0.75, 0.1, 0.9, 0.0, 1.0):
            candidates.append(start_ts + frac * span)
        for t in candidates:
            a = self._helper._build_anchor_at(t)
            if a is not None:
                self._image = a.image
                break
        if self._image is None:
            raise RuntimeError(
                "Could not build static bg from clips: no decodable clip "
                "found covering the window")
        if progress is not None:
            for _ in progress([1], desc="bg anchors"):
                pass
        return self

    def sample_at(self, t_wall: float) -> np.ndarray:
        return self._image.copy()


# ------------------------------------------------------------------------
# Cached averaged plate — one-off build from a chunk video, saved to disk.
# ------------------------------------------------------------------------


def build_averaged_plate(
    video_path: str,
    out_path: str,
    *,
    n_samples: int = 25,
    mode: str = "median",
) -> np.ndarray:
    """Sample n_samples evenly-spaced frames from one video, per-pixel
    median (or mean) across them, save as PNG to out_path. Returns the plate.

    Plate is saved at the video's native resolution. Callers that want a
    downscaled runtime canvas should downscale on load (CachedPlateBackground
    accepts a scale param).

    mode="median" stacks frames in RAM (≈ n_samples * frame_bytes). For 25
    samples at 4K that's ≈600MB — use mode="mean" for a streaming accumulator
    when memory is tight.
    """
    if mode not in ("median", "mean"):
        raise ValueError(f"mode must be 'median' or 'mean', got {mode!r}")

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        cap.release()
        raise RuntimeError(f"Cannot open video: {video_path}")
    try:
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
        if total <= 0:
            raise RuntimeError(f"No frames in video: {video_path}")
        n = max(1, min(int(n_samples), total))
        indices = np.linspace(0, total - 1, n, dtype=int).tolist()

        if mode == "median":
            frames: List[np.ndarray] = []
            for fi in indices:
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(fi))
                ok, fr = cap.read()
                if ok and fr is not None:
                    frames.append(fr)
            if not frames:
                raise RuntimeError(f"No frames decoded from {video_path}")
            plate = np.median(np.stack(frames, axis=0), axis=0).astype(np.uint8)
        else:
            acc: Optional[np.ndarray] = None
            count = 0
            for fi in indices:
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(fi))
                ok, fr = cap.read()
                if not ok or fr is None:
                    continue
                if acc is None:
                    acc = np.zeros(fr.shape, dtype=np.float64)
                acc += fr.astype(np.float64)
                count += 1
            if acc is None or count == 0:
                raise RuntimeError(f"No frames decoded from {video_path}")
            plate = (acc / count).astype(np.uint8)
    finally:
        cap.release()

    os.makedirs(os.path.dirname(os.path.abspath(out_path)) or ".", exist_ok=True)
    ok = cv2.imwrite(out_path, plate)
    if not ok:
        raise RuntimeError(f"cv2.imwrite failed for {out_path}")
    return plate


def build_averaged_plate_from_jpgs(
    clips_dir: str,
    events_root: str,
    sensor_id,
    start: datetime,
    end: datetime,
    out_path: str,
    *,
    n_samples: int = 25,
    mode: str = "median",
    progress=None,
) -> Optional[np.ndarray]:
    """Median (or mean) the per-clip raw-resolution JPGs whose mapped wall-time
    falls within [start, end] into a single bg plate. If fewer than
    `n_samples` clips fall in the window, tops up with the temporally nearest
    out-of-window clips so the median still has enough frames to suppress
    moving objects. Saves to `out_path` (PNG).

    Returns the plate ndarray, or None if no JPGs are available at all
    (caller should fall back to the chunk-based plate builder).

    `mode='median'` stacks frames in RAM (≈ n_samples × frame_bytes); use
    `'mean'` for a streaming accumulator when memory is tight.
    """
    if mode not in ("median", "mean"):
        raise ValueError(f"mode must be 'median' or 'mean', got {mode!r}")

    if not os.path.isdir(clips_dir):
        return None

    jpg_pairs = _scan_clip_jpg_indices(clips_dir)
    if not jpg_pairs:
        return None
    index_width = jpg_pairs[0][1]
    jpg_indices = [ci for ci, _ in jpg_pairs]

    anchors = _load_event_frame_anchors(events_root, sensor_id, start, end)
    if not anchors:
        return None
    af = np.array([a[0] for a in anchors], dtype=np.int64)
    aw = np.array([a[1] for a in anchors], dtype=np.float64)

    # Pull fps from any sidecar so we can interpolate frame ↔ wall in
    # between event anchors (clip startFrames usually fall in those gaps).
    fps = 30.0
    for ci in jpg_indices:
        js = _read_clip_json(clips_dir, ci, index_width)
        if js and js.get("fps"):
            fps = float(js["fps"])
            break

    def _frame_to_wall(f_abs: int) -> float:
        idx = int(np.argmin(np.abs(af - f_abs)))
        return float(aw[idx]) + (float(f_abs) - float(af[idx])) / fps

    start_ts = start.timestamp()
    end_ts = end.timestamp()
    all_jpgs: List[Tuple[int, float, str]] = []
    for ci in jpg_indices:
        js = _read_clip_json(clips_dir, ci, index_width)
        if not js:
            continue
        sf = int(js.get("startFrame", 0))
        if sf <= 0:
            continue
        t_wall = _frame_to_wall(sf)
        jpg_path = os.path.join(
            clips_dir, f"clip_{ci:0{index_width}d}.jpg")
        all_jpgs.append((ci, t_wall, jpg_path))

    if not all_jpgs:
        return None

    in_window = [j for j in all_jpgs if start_ts <= j[1] <= end_ts]
    in_window_count = len(in_window)

    # Min samples below which the median is statistically unsafe; above
    # this we prefer fewer-but-in-window samples over padding from
    # outside the synopsis window (out-of-window samples drag bg-plate
    # lighting away from the time being viewed).
    MIN_FLOOR = 8

    # Cap the in-window sample count by even-stride subsampling.
    if in_window_count > n_samples:
        idxs = np.linspace(0, in_window_count - 1, n_samples, dtype=int).tolist()
        in_window = [in_window[i] for i in idxs]
    # Top up with temporally nearest out-of-window JPGs ONLY when the window
    # has fewer than MIN_FLOOR clips. Above the floor, in-window samples are
    # enough for a robust median and we keep the plate lighting consistent
    # with the synopsis time.
    elif in_window_count < MIN_FLOOR:
        out_window = [j for j in all_jpgs
                      if j[1] < start_ts or j[1] > end_ts]
        out_window.sort(key=lambda j: (start_ts - j[1]) if j[1] < start_ts
                        else (j[1] - end_ts))
        needed = MIN_FLOOR - in_window_count
        in_window = sorted(in_window + out_window[:needed], key=lambda j: j[1])
        if len(in_window) > in_window_count:
            print(f"[bg]   window had {in_window_count} JPGs (<{MIN_FLOOR} floor); "
                  f"padded to {len(in_window)} with nearest out-of-window clips "
                  f"for a stable median.")

    iter_obj = in_window if progress is None else progress(in_window, desc="bg jpgs")
    if mode == "median":
        frames: List[np.ndarray] = []
        for _ci, _t, p in iter_obj:
            img = cv2.imread(p, cv2.IMREAD_COLOR)
            if img is not None:
                frames.append(img)
        if not frames:
            return None
        # Resize all frames to the first frame's shape so a stale-resolution
        # JPG mixed in with the rest doesn't crash np.stack.
        h0, w0 = frames[0].shape[:2]
        for i, fr in enumerate(frames[1:], 1):
            if fr.shape[0] != h0 or fr.shape[1] != w0:
                frames[i] = cv2.resize(fr, (w0, h0), interpolation=cv2.INTER_AREA)
        plate = np.median(np.stack(frames, axis=0), axis=0).astype(np.uint8)
    else:
        acc: Optional[np.ndarray] = None
        h0 = w0 = 0
        count = 0
        for _ci, _t, p in iter_obj:
            img = cv2.imread(p, cv2.IMREAD_COLOR)
            if img is None:
                continue
            if acc is None:
                acc = np.zeros(img.shape, dtype=np.float64)
                h0, w0 = img.shape[:2]
            elif img.shape[0] != h0 or img.shape[1] != w0:
                img = cv2.resize(img, (w0, h0), interpolation=cv2.INTER_AREA)
            acc += img.astype(np.float64)
            count += 1
        if acc is None or count == 0:
            return None
        plate = (acc / count).astype(np.uint8)

    os.makedirs(os.path.dirname(os.path.abspath(out_path)) or ".", exist_ok=True)
    ok = cv2.imwrite(out_path, plate)
    if not ok:
        raise RuntimeError(f"cv2.imwrite failed for {out_path}")
    return plate


class CachedPlateBackground:
    """Single-frame background loaded from a PNG plate on disk.

    Drop-in for BackgroundTrack / StaticClipBackground: exposes `canvas_hw`,
    `scale`, and `sample_at(t)`. Always returns the same plate.

    Built once via `build_averaged_plate()` then loaded with `.load()` on
    subsequent runs — bypasses the per-run anchor-sampling loop entirely.
    """

    def __init__(self, image: np.ndarray, scale: float = 1.0):
        self._image = image
        self._scale = float(scale)

    @classmethod
    def load(cls, path: str, *, scale: float = 1.0) -> "CachedPlateBackground":
        img = cv2.imread(path, cv2.IMREAD_COLOR)
        if img is None:
            raise FileNotFoundError(f"Cannot read bg plate: {path}")
        if scale != 1.0:
            nw = int(round(img.shape[1] * scale))
            nh = int(round(img.shape[0] * scale))
            img = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
        return cls(img, scale=scale)

    @property
    def canvas_hw(self) -> Tuple[int, int]:
        return (self._image.shape[0], self._image.shape[1])

    @property
    def scale(self) -> float:
        return self._scale

    def sample_at(self, t_wall: float) -> np.ndarray:
        return self._image.copy()
