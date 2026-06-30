"""Standalone Video Synopsis viewer — OpenCV window + trackbar.

Renders synopsis frames on demand into a cv2 window instead of writing an
MP4. First run builds (and caches) an averaged background plate from one
chunk video; subsequent runs load it instantly. Decoded tube crops are
kept in an in-memory LRU, so scrubbing back is free.

Keys:
  SPACE   play / pause
  LEFT  / A   step back one frame (pauses)
  RIGHT / D   step forward one frame (pauses)
  HOME    jump to 0
  END     jump to last
  -/+     slower / faster playback
  ESC / Q exit

Example:
    python synopsis_viewer.py \
        --sensor-id 0 \
        --start "2026-03-30 08:56:00" \
        --end   "2026-03-30 09:31:02" \
        --target-duration-s 30
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
import time
import warnings
from dataclasses import dataclass
from datetime import datetime
from typing import Callable, List, Optional, Tuple

# Silence numpy subnormal warnings from numba's finfo introspection.
warnings.filterwarnings(
    "ignore",
    message=r".*value of the smallest subnormal.*",
    category=UserWarning,
)

import cv2
import numpy as np
from tqdm import tqdm

from make_video_synopsis import (
    _events_root_default, _load_events_for_window, _parse_dt,
)
from video_synopsis.background import (
    CachedPlateBackground, _scan_chunks, build_averaged_plate,
    build_averaged_plate_from_jpgs,
)
from video_synopsis.compositor import (
    build_active_index, get_crop_cache, render_frame,
)
from video_synopsis.pipeline import SynopsisConfig, build_tubes_from_events
from video_synopsis.scheduler import ScheduleEntry, schedule
from video_synopsis.tubes import TubeCache


@dataclass
class SynopsisSession:
    """Bundle of all state produced by `build_session()` and consumed by the
    per-frame render loop. Mirrors the locals of `synopsis_viewer.main()`."""
    entries: List[ScheduleEntry]
    total_frames: int
    active_index: List[List[Tuple[ScheduleEntry, int]]]
    bg: CachedPlateBackground
    canvas_hw: Tuple[int, int]
    coord_scale: float
    fps: float
    feather_px: int
    window_start_ts: float
    window_end_ts: float
    use_mask: bool = True
    mask_feather_px: int = 20


def _default_bg_cache(events_root: str, sensor_id) -> str:
    return os.path.join(
        events_root, f"sensor_{sensor_id}", "Data", "synopsis_bg_plate.png")


def _bg_cache_meta_path(cache_path: str) -> str:
    return cache_path + ".meta.json"


def _bg_cache_is_fresh(cache_path: str, start: datetime, end: datetime) -> bool:
    """True if the cached bg plate was built for exactly this [start, end].
    Without this check the on-disk PNG is reused forever — extending the
    review window forward picks up new events but renders them on a stale
    backdrop that may predate any of them."""
    if not os.path.isfile(cache_path):
        return False
    meta_path = _bg_cache_meta_path(cache_path)
    if not os.path.isfile(meta_path):
        return False
    try:
        with open(meta_path) as f:
            meta = json.load(f)
        return (meta.get("start") == start.isoformat()
                and meta.get("end") == end.isoformat())
    except Exception:
        return False


def _bg_cache_write_meta(cache_path: str, start: datetime, end: datetime) -> None:
    try:
        with open(_bg_cache_meta_path(cache_path), "w") as f:
            json.dump({"start": start.isoformat(),
                       "end": end.isoformat()}, f)
    except OSError:
        pass


def _pick_chunk_covering(chunks_dir: str, mid: datetime) -> Optional[str]:
    """Return the chunk that contains `mid`, or the closest one before it."""
    chunks = _scan_chunks(chunks_dir)
    if not chunks:
        return None
    best_path = chunks[0][2]
    for _idx, dt, path in chunks:
        if dt <= mid:
            best_path = path
        else:
            break
    return best_path


def _canvas_from_frame_shape(
    events_root: str, sensor_id, scale: float, fallback_hw: Tuple[int, int]
) -> Tuple[Tuple[int, int], float]:
    """Mirror pipeline.build_synopsis: use raw frame_shape.pkl × scale for the
    canvas so tube bboxes project correctly. Falls back to `fallback_hw`."""
    p = os.path.join(events_root, f"sensor_{sensor_id}", "Data", "frame_shape.pkl")
    if os.path.isfile(p):
        try:
            with open(p, "rb") as f:
                sh = pickle.load(f)
            if isinstance(sh, (tuple, list)) and len(sh) >= 2:
                return (int(round(sh[0] * scale)), int(round(sh[1] * scale))), scale
        except Exception:
            pass
    return fallback_hw, scale


def _ensure_bg_plate(
    cache_path: str,
    *,
    rebuild: bool,
    chunks_dir: Optional[str],
    bg_source: Optional[str],
    start: datetime,
    end: datetime,
    n_samples: int,
    mode: str,
    clips_dir: Optional[str] = None,
    events_root: Optional[str] = None,
    sensor_id=None,
) -> None:
    """Build (and save) the bg plate if it doesn't exist or rebuild is forced.

    Source priority:
      1. Per-clip raw JPGs in `clips_dir` (mapped to wall-time via the events
         CSV). This is the preferred path in production where raw chunks
         aren't archived. Returns None if no JPGs cover the window.
      2. A chunk video from `chunks_dir` (or explicit `bg_source`) — the
         existing path.
    """
    if not rebuild and _bg_cache_is_fresh(cache_path, start, end):
        return

    # JPG path first (production preferred).
    if clips_dir and events_root is not None and sensor_id is not None and os.path.isdir(clips_dir):
        print(f"[viewer] building bg plate from clip JPGs in {clips_dir} "
              f"(n={n_samples}, mode={mode})")
        t0 = time.perf_counter()
        try:
            plate = build_averaged_plate_from_jpgs(
                clips_dir, events_root, sensor_id, start, end, cache_path,
                n_samples=n_samples, mode=mode,
            )
        except Exception as e:
            print(f"[viewer]   JPG-based build failed: {e!r} — falling back to chunks")
            plate = None
        if plate is not None:
            _bg_cache_write_meta(cache_path, start, end)
            print(f"[viewer]   built in {time.perf_counter()-t0:.1f}s, "
                  f"plate={plate.shape[1]}x{plate.shape[0]} -> {cache_path}")
            return
        print("[viewer]   no JPGs cover the window — falling back to chunks")

    # Fallback: chunk-based plate.
    src = bg_source
    if src is None:
        if not chunks_dir or not os.path.isdir(chunks_dir):
            raise RuntimeError(
                "No bg plate cached and no JPGs / --bg-source / --chunks-dir given")
        mid = datetime.fromtimestamp((start.timestamp() + end.timestamp()) / 2.0)
        src = _pick_chunk_covering(chunks_dir, mid)
        if src is None:
            raise RuntimeError(f"No chunks found under {chunks_dir}")
    print(f"[viewer] building bg plate from {src} (n={n_samples}, mode={mode})")
    t0 = time.perf_counter()
    plate = build_averaged_plate(src, cache_path, n_samples=n_samples, mode=mode)
    _bg_cache_write_meta(cache_path, start, end)
    print(f"[viewer]   built in {time.perf_counter()-t0:.1f}s, "
          f"plate={plate.shape[1]}x{plate.shape[0]} -> {cache_path}")


def _filter_events(df, *, ended_only, classes, max_events):
    if df.empty:
        return df
    if ended_only and "Is ended event" in df.columns:
        df = df[df["Is ended event"] == 1]
    # Background events are always excluded from synopsis — they carry no
    # information, hide real tubes behind collisions, and inflate the
    # schedule.
    if "Predicted Class" in df.columns:
        df = df[df["Predicted Class"] != "Background"]
    if classes:
        wanted = {c.strip() for c in classes.split(",") if c.strip()}
        df = df[df["Predicted Class"].isin(wanted)]
    if max_events and len(df) > max_events:
        df = df.head(max_events)
    return df


def _draw_hud(img, f, total, playing, speed, placed, fps):
    H = img.shape[0]
    status = "PLAY" if playing else "PAUSE"
    msg = (f"{status}  f={f}/{total-1}  speed={speed:.2f}x  "
           f"fps={fps:.1f}  tubes={placed}")
    cv2.rectangle(img, (0, H - 22), (len(msg) * 9, H), (0, 0, 0), -1)
    cv2.putText(img, msg, (6, H - 6), cv2.FONT_HERSHEY_SIMPLEX,
                0.45, (255, 255, 255), 1, cv2.LINE_AA)


def _hms(s: float) -> str:
    s = int(round(s))
    return f"{s//3600:d}h{(s%3600)//60:02d}m{s%60:02d}s"


def build_session(
    *,
    events_root: str,
    sensor_id,
    df,
    start: datetime,
    end: datetime,
    target_duration_s: float = 120.0,
    fps: float = 30.0,
    feather_px: int = 12,
    canvas_scale: float = 0.5,
    bin_px: int = 32,
    dilate_bins: int = 0,
    max_concurrent: int = 0,
    merge_reid: bool = True,
    reid_gap_collapse_s: float = 2.0,
    bg_cache_path: Optional[str] = None,
    chunks_dir: Optional[str] = None,
    bg_source: Optional[str] = None,
    bg_samples: int = 25,
    bg_mode: str = "median",
    rebuild_bg: bool = False,
    crop_cache_mb: int = 1024,
    progress_cb: Optional[Callable[[str, float], None]] = None,
    tube_progress=None,
    use_mask: bool = True,
    mask_feather_px: int = 20,
) -> SynopsisSession:
    """Mirror of `synopsis_viewer.main()`'s build phase as a single call:
    events df -> tubes -> averaged bg plate -> dense schedule -> active_index.

    `df` is expected to be the already-filtered events DataFrame (caller is
    responsible for class / ended-only filtering). `progress_cb(text, frac)`
    is called at coarse milestones so callers can pump a UI; the optional
    `tube_progress` is forwarded into `build_tubes_from_events(progress=...)`
    as an iterable wrapper (e.g. tqdm).
    """
    if df is None or df.empty:
        raise RuntimeError("No events after filtering. Nothing to show.")

    def _emit(text: str, frac: float) -> None:
        if progress_cb is not None:
            try:
                progress_cb(text, frac)
            except Exception:
                pass

    # ---- events -> tubes ---------------------------------------------------
    _emit("Loading tubes...", 0.05)
    tube_cache = TubeCache.shared(events_root, sensor_id)
    print(f"tube cache: {len(tube_cache)} entries @ {tube_cache.path}", flush=True)
    t0 = time.perf_counter()
    tubes = build_tubes_from_events(
        events_root, sensor_id, df,
        merge_reid=merge_reid,
        drop_background=False,  # caller is responsible for filtering
        gap_collapse_s=reid_gap_collapse_s,
        cache=tube_cache,
        progress=tube_progress,
    )
    tube_cache.save()
    print(f"tubes: {len(tubes)} (built in {time.perf_counter()-t0:.2f}s)", flush=True)

    from collections import Counter
    cls_counts = Counter(t.class_name for t in tubes)
    print("classes: " + ", ".join(
        f"{c}={n}" for c, n in cls_counts.most_common()), flush=True)

    if not tubes:
        raise RuntimeError("No tubes loadable.")

    # ---- bg plate ----------------------------------------------------------
    _emit("Building bg plate...", 0.4)
    bg_path = bg_cache_path or _default_bg_cache(events_root, sensor_id)
    # Production preferred path: median the per-clip raw JPGs the live pipeline
    # writes under <events_root>/sensor_<id>/video_clips/. Falls back to the
    # chunk video when no JPGs cover the synopsis window.
    _bg_clips_dir = os.path.join(events_root, f"sensor_{sensor_id}", "video_clips")
    if not os.path.isdir(_bg_clips_dir):
        _bg_clips_dir = None
    _ensure_bg_plate(
        bg_path, rebuild=rebuild_bg,
        chunks_dir=chunks_dir, bg_source=bg_source,
        start=start, end=end,
        n_samples=bg_samples, mode=bg_mode,
        clips_dir=_bg_clips_dir,
        events_root=events_root,
        sensor_id=sensor_id,
    )
    bg = CachedPlateBackground.load(bg_path, scale=canvas_scale)
    print(f"bg plate: {bg.canvas_hw} (scaled to {canvas_scale}x) @ {bg_path}", flush=True)

    # ---- canvas + schedule -------------------------------------------------
    canvas_hw, coord_scale = _canvas_from_frame_shape(
        events_root, sensor_id, canvas_scale, bg.canvas_hw)
    print(f"canvas={canvas_hw} coord_scale={coord_scale:.4f}", flush=True)

    window_start_ts = start.timestamp()
    window_end_ts = end.timestamp()
    print(f"scheduling {len(tubes)} tubes (dense pack)...", flush=True)
    _emit("Scheduling...", 0.7)

    def _sched_cb(frac: float) -> None:
        # Remap scheduler's own progress (0..1) into the 0.7..0.95 band so
        # the caller's progress bar moves smoothly through the build.
        _emit("Scheduling...", 0.7 + max(0.0, min(1.0, frac)) * 0.25)

    t0 = time.perf_counter()
    entries, total_frames = schedule(
        tubes,
        window_start_ts=window_start_ts, window_end_ts=window_end_ts,
        target_duration_s=target_duration_s, fps=fps,
        canvas_hw=canvas_hw, coord_scale=coord_scale,
        bin_px=bin_px, dilate_bins=dilate_bins,
        max_concurrent=max_concurrent,
        progress_cb=_sched_cb,
    )
    wall_s = window_end_ts - window_start_ts
    syn_s = total_frames / fps if fps > 0 else 0.0
    ratio = wall_s / syn_s if syn_s > 0 else 0.0
    print(f"schedule: {len(entries)} placed, {total_frames} frames "
          f"in {time.perf_counter()-t0:.2f}s", flush=True)
    print(f"  wall-clock window: {_hms(wall_s)} ({wall_s:.0f}s)", flush=True)
    print(f"  synopsis duration: {_hms(syn_s)} ({syn_s:.1f}s @ {fps:.0f}fps)", flush=True)
    print(f"  compression:       {ratio:.1f}x  ({wall_s:.0f}s -> {syn_s:.1f}s)", flush=True)

    _emit("Indexing...", 0.95)
    active_index = build_active_index(entries, total_frames, fps)

    get_crop_cache().set_max_bytes(int(crop_cache_mb) * 1024 * 1024)
    print(f"crop cache budget: {crop_cache_mb} MB", flush=True)

    _emit("Done", 1.0)
    return SynopsisSession(
        entries=entries,
        total_frames=total_frames,
        active_index=active_index,
        bg=bg,
        canvas_hw=canvas_hw,
        coord_scale=coord_scale,
        fps=fps,
        feather_px=feather_px,
        window_start_ts=window_start_ts,
        window_end_ts=window_end_ts,
        use_mask=use_mask,
        mask_feather_px=mask_feather_px,
    )


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Video Synopsis viewer (cv2 window + trackbar)")
    p.add_argument("--sensor-id", default="0")
    p.add_argument("--start", default="2026-03-29 08:56:00")
    p.add_argument("--end", default="2026-03-30 09:31:02")
    p.add_argument("--events-root", default=None)
    p.add_argument("--chunks-dir", default="/home/pp/Documents/stream_recordings_axis",
                   help="used only when building the bg plate")
    p.add_argument("--bg-cache", default=None,
                   help="path to bg plate PNG (default: <data>/synopsis_bg_plate.png)")
    p.add_argument("--bg-source", default=None,
                   help="explicit video file to build the bg plate from")
    p.add_argument("--bg-samples", type=int, default=25)
    p.add_argument("--bg-mode", default="median", choices=("median", "mean"))
    p.add_argument("--rebuild-bg", action="store_true")
    p.add_argument("--target-duration-s", type=float, default=120.0)
    p.add_argument("--fps", type=float, default=30.0)
    p.add_argument("--feather-px", type=int, default=12)
    p.add_argument("--max-concurrent-tubes", type=int, default=0)
    p.add_argument("--canvas-scale", type=float, default=0.5)
    p.add_argument("--bin-px", type=int, default=32)
    p.add_argument("--dilate-bins", type=int, default=0)
    p.add_argument("--use-mask", action=argparse.BooleanOptionalAction, default=True,
                   help="Blend tubes via per-crop binary fgmask PNG (default ON). "
                        "Pass --no-use-mask to disable. Press 'm' in the viewer "
                        "to toggle at runtime.")
    p.add_argument("--mask-feather-px", type=int, default=20)
    p.add_argument("--classes", default=None)
    p.add_argument("--ended-only", action="store_true")
    p.add_argument("--no-merge-reid", action="store_true")
    p.add_argument("--reid-gap-collapse-s", type=float, default=2.0)
    p.add_argument("--max-events", type=int, default=0)
    p.add_argument("--crop-cache-mb", type=int, default=1024,
                   help="decoded-jpg cache size (per process)")
    p.add_argument("--window", default="Video Synopsis")
    args = p.parse_args(argv)

    start = _parse_dt(args.start)
    end = _parse_dt(args.end)
    if end <= start:
        print("--end must be after --start", file=sys.stderr)
        return 2

    events_root = args.events_root or _events_root_default()
    print(f"events_root: {events_root}")
    print(f"window:      {start} -> {end}  ({(end-start).total_seconds():.1f}s)")

    # ---- events ------------------------------------------------------------
    t0 = time.perf_counter()
    df = _load_events_for_window(events_root, args.sensor_id, start, end)
    df = _filter_events(
        df, ended_only=args.ended_only,
        classes=args.classes, max_events=args.max_events,
    )
    if df.empty:
        print("No events after filtering. Nothing to show.")
        return 1
    print(f"events: {len(df)} (loaded+filtered in {time.perf_counter()-t0:.2f}s)")

    # ---- build session (tubes -> bg plate -> schedule -> active_index) -----
    try:
        sess = build_session(
            events_root=events_root,
            sensor_id=args.sensor_id,
            df=df,
            start=start, end=end,
            target_duration_s=args.target_duration_s,
            fps=args.fps,
            feather_px=args.feather_px,
            canvas_scale=args.canvas_scale,
            bin_px=args.bin_px,
            dilate_bins=args.dilate_bins,
            max_concurrent=args.max_concurrent_tubes,
            merge_reid=not args.no_merge_reid,
            reid_gap_collapse_s=args.reid_gap_collapse_s,
            bg_cache_path=args.bg_cache,
            chunks_dir=args.chunks_dir,
            bg_source=args.bg_source,
            bg_samples=args.bg_samples,
            bg_mode=args.bg_mode,
            rebuild_bg=args.rebuild_bg,
            crop_cache_mb=args.crop_cache_mb,
            tube_progress=tqdm,
            use_mask=args.use_mask,
            mask_feather_px=args.mask_feather_px,
        )
    except RuntimeError as e:
        print(str(e))
        return 1
    entries = sess.entries
    total_frames = sess.total_frames
    active_index = sess.active_index
    bg = sess.bg
    canvas_hw = sess.canvas_hw
    coord_scale = sess.coord_scale
    window_start_ts = sess.window_start_ts
    window_end_ts = sess.window_end_ts

    # ---- viewer loop -------------------------------------------------------
    win = args.window
    cv2.namedWindow(win, cv2.WINDOW_AUTOSIZE)

    playing = True
    speed = 1.0
    last_f: Optional[int] = None
    last_img: Optional[np.ndarray] = None
    frame_period = 1.0 / max(1e-3, args.fps * speed)
    next_frame_at = time.perf_counter()
    render_ms_ema = 10.0

    # VLC-style seek: auto-pause while the user drags the trackbar, then
    # resume once the slider has been idle for SEEK_RESUME_DELAY seconds.
    # `expected_f` is the last position we set ourselves; the trackbar
    # callback fires on every user drag tick (Qt) so we detect drags even
    # before getTrackbarPos commits the new value.
    expected_f = 0
    was_playing_before_seek: Optional[bool] = None
    last_seek_at = 0.0
    SEEK_RESUME_DELAY = 0.25
    use_mask = bool(args.use_mask)
    mask_feather_px = int(args.mask_feather_px)

    def on_track(v: int) -> None:
        nonlocal was_playing_before_seek, last_seek_at, playing, expected_f
        if v == expected_f:
            return  # programmatic update from set_frame
        if was_playing_before_seek is None:
            was_playing_before_seek = playing
        playing = False
        last_seek_at = time.perf_counter()
        expected_f = v

    def set_frame(v: int) -> None:
        nonlocal expected_f, was_playing_before_seek
        expected_f = v
        was_playing_before_seek = None
        cv2.setTrackbarPos("frame", win, v)

    cv2.createTrackbar("frame", win, 0, max(1, total_frames - 1), on_track)

    try:
        while True:
            f = cv2.getTrackbarPos("frame", win)
            f = max(0, min(f, total_frames - 1))

            now_seek = time.perf_counter()
            # Polling fallback: if the callback didn't fire (backend quirk),
            # still notice an out-of-band trackbar change.
            if f != expected_f:
                if was_playing_before_seek is None:
                    was_playing_before_seek = playing
                playing = False
                last_seek_at = now_seek
                expected_f = f
            elif (was_playing_before_seek is not None
                  and now_seek - last_seek_at > SEEK_RESUME_DELAY):
                if was_playing_before_seek:
                    playing = True
                    next_frame_at = now_seek + frame_period
                was_playing_before_seek = None

            # Re-render only when the frame index changed (scrub, step, or auto-advance).
            if f != last_f:
                t_r0 = time.perf_counter()
                img = render_frame(
                    f, active_index[f], bg,
                    fps=args.fps, total_frames=total_frames,
                    window_start_ts=window_start_ts,
                    window_end_ts=window_end_ts,
                    coord_scale=coord_scale,
                    feather_px=args.feather_px,
                    canvas_hw=canvas_hw,
                    use_mask=use_mask,
                    mask_feather_px=mask_feather_px,
                )
                r_ms = (time.perf_counter() - t_r0) * 1000.0
                render_ms_ema = 0.9 * render_ms_ema + 0.1 * r_ms
                last_f = f
                last_img = img
            else:
                img = last_img

            disp = img.copy()
            _draw_hud(disp, f, total_frames, playing, speed,
                      len(entries), 1000.0 / max(1e-3, render_ms_ema))
            cv2.imshow(win, disp)

            # Pacing: aim for frame_period per auto-advance; yield any leftover to waitKey.
            if playing:
                wait_ms = max(1, int((next_frame_at - time.perf_counter()) * 1000))
            else:
                wait_ms = 30
            raw = cv2.waitKeyEx(wait_ms)
            key = raw & 0xFF if raw != -1 else -1

            # Arrow / Home / End: compare raw codes (Linux X11 values).
            # Ambiguity with Shift+<letter> when masked to 8 bits, so keep raw.
            if raw in (65361, 2424832):          # Left
                set_frame(max(0, f - 1))
                playing = False
            elif raw in (65363, 2555904):        # Right
                set_frame(min(total_frames - 1, f + 1))
                playing = False
            elif raw in (65360, 2359296):        # Home
                set_frame(0)
            elif raw in (65367, 2293760):        # End
                set_frame(total_frames - 1)
            elif key == 27 or key == ord('q'):
                break
            elif key == ord(' '):
                playing = not playing
                was_playing_before_seek = None
                next_frame_at = time.perf_counter() + frame_period
            elif key == ord('a'):
                set_frame(max(0, f - 1))
                playing = False
            elif key == ord('d'):
                set_frame(min(total_frames - 1, f + 1))
                playing = False
            elif key in (ord('+'), ord('=')):
                speed = min(8.0, speed * 1.5)
                frame_period = 1.0 / max(1e-3, args.fps * speed)
                next_frame_at = time.perf_counter() + frame_period
            elif key in (ord('-'), ord('_')):
                speed = max(0.125, speed / 1.5)
                frame_period = 1.0 / max(1e-3, args.fps * speed)
                next_frame_at = time.perf_counter() + frame_period
            elif key == ord('m'):
                use_mask = not use_mask
                last_f = None  # force re-render with the new alpha source
                print(f"[viewer] use_mask -> {use_mask}", flush=True)

            # Check the window was not closed by the user (WM X button).
            # GTK highgui lacks WND_PROP_VISIBLE (always -1); getWindowImageRect
            # width turns <0 when the window is closed (works on GTK and Qt).
            try:
                if cv2.getWindowImageRect(win)[2] < 0:
                    break
            except cv2.error:
                break

            if playing:
                new_f = f + 1
                if new_f >= total_frames:
                    playing = False
                else:
                    set_frame(new_f)
                    next_frame_at += frame_period
                    now = time.perf_counter()
                    if now > next_frame_at + 0.5:
                        # Fell behind by more than 500ms: resync.
                        next_frame_at = now + frame_period
    finally:
        cv2.destroyAllWindows()

    return 0


if __name__ == "__main__":
    sys.exit(main())
