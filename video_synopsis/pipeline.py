"""End-to-end glue: tubes + bg + scheduler + compositor."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Callable, List, Optional, Tuple

from video_synopsis.background import (
    BackgroundTrack, ClipsBackgroundTrack, StaticClipBackground)
from video_synopsis.compositor import render_synopsis
from video_synopsis.scheduler import schedule
from video_synopsis.tubes import Tube, TubeCache, load_tube, merge_tubes


def _parse_chain_id(v):
    try:
        import pandas as pd
        if pd.isna(v):
            return None
    except Exception:
        pass
    s = str(v).strip()
    if not s or s.lower() in ("nan", "none"):
        return None
    try:
        return int(float(s))
    except Exception:
        return None


def build_tubes_from_events(
    events_root: str,
    sensor_id,
    df,
    *,
    merge_reid: bool = True,
    drop_background: bool = True,
    gap_collapse_s: float = 2.0,
    max_tubes: int = 0,
    cache: Optional[TubeCache] = None,
    progress: Optional[Callable] = None,
) -> List[Tube]:
    """Build tubes from an events DataFrame.

    Filters (applied in order):
      - `Predicted Class == 'Background'` rows are dropped unless drop_background=False
      - If merge_reid: parts of each ReID chain (Is ReID Event == 0 + non-empty
        ReID Chain) are merged into one Tube; chain aggregate rows (Is ReID
        Event == 1) contribute no frames. Standalone rows become standalone tubes.
      - If max_tubes > 0 the row set is evenly subsampled across dateTime so
        the final tube count is at most that many. Preserves coverage of the
        whole window for visual validation on huge filters.
    """
    import pandas as pd

    df = df.copy()
    if drop_background and "Predicted Class" in df.columns:
        df = df[df["Predicted Class"] != "Background"]

    if max_tubes and len(df) > max_tubes:
        if "dateTime" in df.columns:
            df = df.sort_values("dateTime").reset_index(drop=True)
        step = max(1, len(df) // max_tubes)
        df = df.iloc[::step].head(max_tubes).reset_index(drop=True)

    df["_chain_id"] = df["ReID Chain"].apply(_parse_chain_id) if "ReID Chain" in df.columns else None

    def _load(eid: int) -> Optional[Tube]:
        try:
            if cache is not None:
                return cache.get_or_load(eid)
            return load_tube(events_root, sensor_id, eid)
        except Exception:
            return None

    def _warm(eids):
        # Pull the whole batch from sqlite in one round trip so the per-tube
        # cache.get() calls below all hit memory. Falls back to no-op for
        # caches that don't support warm() (older callers, fallback path).
        if cache is None:
            return
        warm = getattr(cache, "warm", None)
        if warm is None:
            return
        try:
            warm(eids)
        except Exception:
            pass

    if not merge_reid or "ReID Chain" not in df.columns:
        event_ids = df["Object ID"].dropna().astype(int).tolist()
        _warm(event_ids)
        tubes: List[Tube] = []
        it = event_ids if progress is None else progress(event_ids, desc="load tubes")
        for eid in it:
            t = _load(int(eid))
            if t is not None:
                tubes.append(t)
        return tubes

    is_agg_col = df["Is ReID Event"] if "Is ReID Event" in df.columns else None

    standalone_mask = df["_chain_id"].isna()
    if is_agg_col is not None:
        standalone_mask &= (is_agg_col != 1)
    standalone_ids = df.loc[standalone_mask, "Object ID"].dropna().astype(int).tolist()

    chain_df = df[df["_chain_id"].notna()]

    tubes: List[Tube] = []

    # Warm everything we'll touch (standalones + every chain part) in one pass.
    chain_part_ids: List[int] = []
    if not chain_df.empty:
        for v in chain_df["Object ID"].to_numpy():
            try:
                chain_part_ids.append(int(v))
            except (TypeError, ValueError):
                continue
    _warm(standalone_ids + chain_part_ids)

    it = standalone_ids
    if progress is not None:
        it = progress(standalone_ids, desc="load standalone")
    for eid in it:
        t = _load(int(eid))
        if t is not None:
            tubes.append(t)

    if not chain_df.empty:
        # Manual groupby via dict, bypassing pandas' `groupby(...).list()`.
        # Callers (like eventsReview) may pass a 50+ column DataFrame
        # containing numpy arrays / lists per cell; pandas groupby
        # materialization then takes seconds-to-minutes copying the heavy
        # sub-DataFrames. We only need (chain_id, [part_ids]) — flatten with
        # native Python and skip pandas' machinery entirely.
        from collections import defaultdict as _dd
        _chain_ids = chain_df["_chain_id"].to_numpy()
        _oids = chain_df["Object ID"].to_numpy()
        if is_agg_col is not None:
            _is_agg = chain_df["Is ReID Event"].to_numpy()
        else:
            _is_agg = None
        chain_to_pids: "dict[int, list[int]]" = _dd(list)
        for _i in range(len(_chain_ids)):
            cid = _chain_ids[_i]
            try:
                cid_i = int(cid)
            except Exception:
                continue
            if _is_agg is not None and _is_agg[_i] == 1:
                continue
            try:
                pid = int(_oids[_i])
            except Exception:
                continue
            chain_to_pids[cid_i].append(pid)
        items = list(chain_to_pids.items())
        it = items
        if progress is not None:
            it = progress(items, desc="merge chains")
        for chain_id, part_ids in it:
            if not part_ids:
                continue
            part_tubes: List[Tube] = []
            for pid in part_ids:
                pt = _load(pid)
                if pt is not None and len(pt):
                    part_tubes.append(pt)
            if not part_tubes:
                continue
            merged = merge_tubes(part_tubes, event_id=int(chain_id), gap_collapse_s=gap_collapse_s)
            if merged is not None:
                tubes.append(merged)

    return tubes


@dataclass
class SynopsisConfig:
    target_duration_s: float = 120.0
    fps: float = 30.0
    feather_px: int = 12
    max_concurrent: int = 0
    bg_sample_period_s: float = 60.0
    bg_median_window_s: float = 4.0
    bg_median_samples: int = 1     # single-frame bg plate (static for now)
    canvas_scale: float = 1.0      # bg source downscale factor (1.0 = use bg source at native res)
    max_tubes: int = 0             # 0 = unlimited. Set >0 for quick testing only.
    bin_px: int = 32
    dilate_bins: int = 0
    use_mask: bool = True          # blend tubes via per-crop binary fgmask PNG
    mask_feather_px: int = 20      # Gaussian softening of silhouette edges


def build_synopsis(
    *,
    tubes: List[Tube],
    chunks_dir: Optional[str] = None,
    clips_dir: Optional[str] = None,
    events_root: Optional[str] = None,
    sensor_id=None,
    start: datetime,
    end: datetime,
    out_path: str,
    cfg: SynopsisConfig = SynopsisConfig(),
    progress: Optional[Callable] = None,
) -> str:
    """Full pipeline: background -> schedule -> render -> out_path.

    Prefers `clips_dir` (production video_clips/) if provided; otherwise uses
    `chunks_dir` (raw RTSP chunks) for the background.
    """
    if not tubes:
        raise ValueError("No tubes to render")

    # Clips path uses StaticClipBackground (single-frame plate, fast & correct
    # bbox compositing). Chunks path still runs the raw-stream builder.
    if clips_dir:
        if events_root is None or sensor_id is None:
            raise ValueError("clips_dir requires events_root and sensor_id for frame↔wall mapping")
        bg = StaticClipBackground(clips_dir, events_root, sensor_id, start, end).build(
            sample_period_s=cfg.bg_sample_period_s,
            median_window_s=cfg.bg_median_window_s,
            median_samples=cfg.bg_median_samples,
            scale=cfg.canvas_scale,
            progress=progress,
        )
    elif chunks_dir:
        bg = BackgroundTrack(chunks_dir, start, end).build(
            sample_period_s=cfg.bg_sample_period_s,
            median_window_s=cfg.bg_median_window_s,
            median_samples=cfg.bg_median_samples,
            scale=cfg.canvas_scale,
            progress=progress,
        )
    else:
        raise ValueError("Pass either clips_dir or chunks_dir for background")
    # Canvas sized from raw camera res * canvas_scale so the quality/speed
    # dial still works. coord_scale maps raw bbox coords -> canvas. bg is
    # upscaled/downscaled to match inside render_frame.
    canvas_hw = bg.canvas_hw
    coord_scale = cfg.canvas_scale
    if events_root is not None and sensor_id is not None:
        import os, pickle
        _fs = os.path.join(events_root, f"sensor_{sensor_id}", "Data", "frame_shape.pkl")
        if os.path.isfile(_fs):
            try:
                with open(_fs, "rb") as _f:
                    _sh = pickle.load(_f)
                if isinstance(_sh, (tuple, list)) and len(_sh) >= 2:
                    s = float(cfg.canvas_scale)
                    canvas_hw = (int(round(_sh[0] * s)), int(round(_sh[1] * s)))
                    coord_scale = s
            except Exception:
                pass
    print(f"[synopsis] canvas={canvas_hw} bg_native={bg.canvas_hw} coord_scale={coord_scale:.4f}")

    window_start_ts = start.timestamp()
    window_end_ts = end.timestamp()

    entries, total_frames = schedule(
        tubes,
        window_start_ts=window_start_ts,
        window_end_ts=window_end_ts,
        target_duration_s=cfg.target_duration_s,
        fps=cfg.fps,
        canvas_hw=canvas_hw,
        coord_scale=coord_scale,
        bin_px=cfg.bin_px,
        dilate_bins=cfg.dilate_bins,
        max_concurrent=cfg.max_concurrent,
    )

    render_synopsis(
        entries,
        bg,
        out_path=out_path,
        fps=cfg.fps,
        total_frames=total_frames,
        window_start_ts=window_start_ts,
        window_end_ts=window_end_ts,
        coord_scale=coord_scale,
        feather_px=cfg.feather_px,
        canvas_hw=canvas_hw,
        progress=progress,
        use_mask=cfg.use_mask,
        mask_feather_px=cfg.mask_feather_px,
    )
    return out_path
