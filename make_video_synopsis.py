"""Standalone Video Synopsis generator (stage 1).

Reads documentedEvents.csv + Events_History_Data JSON + Images/<eventID>/*.jpg
for the given sensor and time range. Samples raw stream chunks for a drifting
background. Schedules tubes greedily in chronological order. Renders MP4.

Example:
    python make_video_synopsis.py \
        --sensor-id 0 \
        --start "2026-03-30 08:56:00" \
        --end   "2026-03-30 09:31:02" \
        --target-duration-s 30 \
        --out out/synopsis_smoke.mp4
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Iterable, List

import pandas as pd
from tqdm import tqdm

from video_synopsis.pipeline import SynopsisConfig, build_synopsis, build_tubes_from_events
from video_synopsis.tubes import Tube, load_tube, merge_tubes


def _read_base_path() -> str:
    bp = Path(__file__).parent / "basePath.txt"
    if bp.exists():
        return bp.read_text().strip()
    return "."


def _events_root_default() -> str:
    base = _read_base_path()
    return os.path.join(base, "outResults", "realTime")


def _parse_dt(s: str) -> datetime:
    return datetime.strptime(s, "%Y-%m-%d %H:%M:%S")


def _load_events_for_window(events_root: str, sensor_id, start: datetime, end: datetime) -> pd.DataFrame:
    """Load documentedEvents partitions for a sensor and filter by dateTime."""
    from display_utils import load_events_csv_partitioned
    data_dir = os.path.join(events_root, f"sensor_{sensor_id}", "Data")
    df, _paths, _sizes = load_events_csv_partitioned(data_dir)
    if df is None or df.empty:
        return pd.DataFrame()
    dt = pd.to_datetime(df["dateTime"], errors="coerce")
    m = (dt >= start) & (dt <= end)
    return df.loc[m].copy()


def _events_to_tubes(
    events_root: str,
    sensor_id,
    event_ids: Iterable,
    progress=None,
) -> List[Tube]:
    tubes: List[Tube] = []
    it = event_ids if progress is None else progress(list(event_ids), desc="load tubes")
    for eid in it:
        try:
            t = load_tube(events_root, sensor_id, int(eid))
        except Exception:
            t = None
        if t is not None:
            tubes.append(t)
    return tubes


def _parse_chain_id(v):
    if pd.isna(v):
        return None
    s = str(v).strip()
    if not s or s.lower() in ("nan", "none"):
        return None
    try:
        return int(float(s))
    except Exception:
        return None


# _build_tubes_from_df moved to video_synopsis.pipeline.build_tubes_from_events
# so the UI-side SynopsisPlayer can reuse it. The CLI calls that function directly.


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Video Synopsis (stage 1, standalone)")
    p.add_argument("--sensor-id", default="0")
    p.add_argument("--start", default="2026-03-30 08:56:00",
                   help='e.g. "2026-03-30 08:56:00"')
    p.add_argument("--end", default="2026-03-30 09:31:02",
                   help='e.g. "2026-03-30 09:31:02"')
    p.add_argument("--chunks-dir", default="/home/pp/Documents/stream_recordings_axis",
                   help="raw RTSP chunk dir (fallback if --clips-dir not set)")
    p.add_argument("--clips-dir", default=None,
                   help="preferred: per-sensor video_clips/ dir (production); "
                        "auto-resolved as <events-root>/sensor_<id>/video_clips when set")
    p.add_argument("--use-clips", action="store_true",
                   help="use per-sensor video_clips/ for bg (lower-res static plate) "
                        "instead of the default raw RTSP chunks")
    p.add_argument("--events-root", default=None,
                   help="defaults to <basePath>/outResults/realTime")
    p.add_argument("--out", default=None)
    p.add_argument("--target-duration-s", type=float, default=120.0)
    p.add_argument("--fps", type=float, default=30.0)
    p.add_argument("--feather-px", type=int, default=12)
    p.add_argument("--max-concurrent-tubes", type=int, default=0)
    p.add_argument("--bg-sample-period-s", type=float, default=60.0)
    p.add_argument("--bg-median-window-s", type=float, default=10.0)
    p.add_argument("--bg-median-samples", type=int, default=5)
    p.add_argument("--canvas-scale", type=float, default=0.5,
                   help="raw->canvas scale (0.5 => 3840x2160 raw to 1920x1080 canvas; "
                        "1.0 = full raw res, slowest)")
    p.add_argument("--bin-px", type=int, default=32)
    p.add_argument("--dilate-bins", type=int, default=0)
    p.add_argument("--use-mask", action=argparse.BooleanOptionalAction, default=True,
                   help="Blend tubes via per-crop binary fgmask PNG (silhouette) "
                        "instead of the rectangular bbox feather. Default ON; "
                        "pass --no-use-mask to disable. Falls back to rect-feather "
                        "for frames whose mask file is missing.")
    p.add_argument("--mask-feather-px", type=int, default=20,
                   help="Gaussian softening of silhouette edges, in mask pixels.")
    p.add_argument("--classes", default=None,
                   help="comma-separated Predicted Class filter, e.g. 'Vehicle,Human'")
    p.add_argument("--ended-only", action="store_true",
                   help="filter to 'Is ended event' == 1")
    p.add_argument("--keep-background", action="store_true",
                   help="by default Background class is dropped; pass this to keep it")
    p.add_argument("--no-merge-reid", action="store_true",
                   help="by default ReID chain parts are merged into one tube; pass this to treat each part as its own tube")
    p.add_argument("--reid-gap-collapse-s", type=float, default=2.0,
                   help="in merged chain tubes, inter-part gaps longer than this are compressed to it")
    p.add_argument("--max-events", type=int, default=0,
                   help="cap rows (0 = no cap, useful for debugging)")
    args = p.parse_args(argv)

    start = _parse_dt(args.start)
    end = _parse_dt(args.end)
    if end <= start:
        print("--end must be after --start", file=sys.stderr)
        return 2

    events_root = args.events_root or _events_root_default()
    out_path = args.out or f"out/synopsis_sensor{args.sensor_id}_{start.strftime('%Y%m%d_%H%M%S')}_to_{end.strftime('%H%M%S')}.mp4"

    t_total0 = time.perf_counter()
    real_window_s = (end - start).total_seconds()

    print(f"events_root: {events_root}")
    print(f"window:      {start} -> {end}  ({real_window_s:.1f}s)")

    t0 = time.perf_counter()
    df = _load_events_for_window(events_root, args.sensor_id, start, end)
    t_load_events = time.perf_counter() - t0
    print(f"events in window: {len(df)}")
    if df.empty:
        print("No events in window. Nothing to render.")
        return 1

    if args.ended_only and "Is ended event" in df.columns:
        df = df[df["Is ended event"] == 1]
        print(f"after --ended-only: {len(df)}")
    if not args.keep_background and "Predicted Class" in df.columns:
        before = len(df)
        df = df[df["Predicted Class"] != "Background"]
        print(f"after dropping Background: {len(df)} (was {before})")
    if args.classes:
        wanted = {c.strip() for c in args.classes.split(",") if c.strip()}
        df = df[df["Predicted Class"].isin(wanted)]
        print(f"after --classes filter: {len(df)}")

    if args.max_events and len(df) > args.max_events:
        df = df.head(args.max_events)
        print(f"capped to first {len(df)} rows")

    t0 = time.perf_counter()
    tubes = build_tubes_from_events(
        events_root,
        args.sensor_id,
        df,
        merge_reid=not args.no_merge_reid,
        drop_background=False,  # CLI already dropped above so it prints a count
        gap_collapse_s=args.reid_gap_collapse_s,
        progress=tqdm,
    )
    t_build_tubes = time.perf_counter() - t0
    n_reid_agg = int((df["Is ReID Event"] == 1).sum()) if "Is ReID Event" in df.columns else 0
    n_parts = int(df["ReID Chain"].apply(_parse_chain_id).notna().sum() - n_reid_agg)
    n_standalone = len(df) - n_parts - n_reid_agg
    print(f"tubes built: {len(tubes)} (rows: {len(df)} = {n_standalone} standalone + {n_parts} chain parts + {n_reid_agg} chain aggregates)")
    if not tubes:
        print("No tubes loadable (missing Images/Events_History_Data?). Aborting.")
        return 1

    cfg = SynopsisConfig(
        target_duration_s=args.target_duration_s,
        fps=args.fps,
        feather_px=args.feather_px,
        max_concurrent=args.max_concurrent_tubes,
        bg_sample_period_s=args.bg_sample_period_s,
        bg_median_window_s=args.bg_median_window_s,
        bg_median_samples=args.bg_median_samples,
        canvas_scale=args.canvas_scale,
        bin_px=args.bin_px,
        dilate_bins=args.dilate_bins,
        use_mask=args.use_mask,
        mask_feather_px=args.mask_feather_px,
    )

    import os as _os
    clips_dir = args.clips_dir
    if clips_dir is None and args.use_clips:
        _cand = _os.path.join(events_root, f"sensor_{args.sensor_id}", "video_clips")
        if _os.path.isdir(_cand):
            clips_dir = _cand
    chunks_dir = args.chunks_dir if (clips_dir is None or not _os.path.isdir(clips_dir)) else None
    bg_label = f"clips={clips_dir}" if clips_dir else f"chunks={chunks_dir}"
    print(f"background source: {bg_label}")
    t0 = time.perf_counter()
    build_synopsis(
        tubes=tubes,
        clips_dir=clips_dir,
        chunks_dir=chunks_dir,
        events_root=events_root,
        sensor_id=args.sensor_id,
        start=start,
        end=end,
        out_path=out_path,
        cfg=cfg,
        progress=tqdm,
    )
    t_build_synopsis = time.perf_counter() - t0
    t_total = time.perf_counter() - t_total0

    def _fmt(s: float) -> str:
        return str(timedelta(seconds=round(s)))

    ratio = real_window_s / t_total if t_total > 0 else 0.0
    proj_per_24h_s = (24 * 3600.0) / ratio if ratio > 0 else 0.0

    print(f"\nWrote {out_path}")
    print("--- timing ---")
    print(f"  load events:    {t_load_events:8.2f}s")
    print(f"  build tubes:    {t_build_tubes:8.2f}s")
    print(f"  build synopsis: {t_build_synopsis:8.2f}s  (bg + schedule + render)")
    print(f"  total:          {t_total:8.2f}s  ({_fmt(t_total)})")
    print(f"real-time window: {real_window_s:.1f}s  ({_fmt(real_window_s)})")
    if ratio > 0:
        print(f"speed ratio:      {ratio:.2f}x real-time "
              f"(1s wall = {ratio:.2f}s of footage)")
        print(f"projection:       24h of footage -> "
              f"{proj_per_24h_s:.1f}s processing  ({_fmt(proj_per_24h_s)})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
