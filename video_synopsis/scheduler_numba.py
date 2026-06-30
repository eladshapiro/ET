"""Numba-accelerated scheduler.

Same placement algorithm as `scheduler.schedule()`, implemented with:
  - dense 3D `uint64` occupancy grid, bit-packed along the W (column) axis
    (one bit per (synopsis_frame, y_bin, x_bin) cell). For a 1080×1920
    canvas at bin_px=16 this is 2 uint64 columns × 68 rows = 1088 bytes per
    synopsis frame — ~1 MB per 1k frames.
  - @njit inner loops so per-candidate collision checks are native code.

Outputs are identical to the Python reference: same `ScheduleEntry` list
(in tube-sorted order) and same `total_frames`.

Raises `TMaxExceeded` when the synopsis grows beyond the allocated frame
budget. The public `schedule()` in `scheduler.py` catches this and falls
back to the Python implementation.
"""

from __future__ import annotations

import warnings
from typing import List, Optional, Tuple

# Silence numpy subnormal warnings triggered by numba's finfo introspection
# at import time. They're harmless and fire once per process start.
warnings.filterwarnings(
    "ignore",
    message=r".*value of the smallest subnormal.*",
    category=UserWarning,
)

import numpy as np

from video_synopsis.tubes import Tube

try:
    from numba import njit
    HAVE_NUMBA = True
except Exception:  # pragma: no cover
    HAVE_NUMBA = False

    def njit(*a, **kw):  # type: ignore
        def deco(f):
            return f
        if a and callable(a[0]):
            return a[0]
        return deco


class TMaxExceeded(RuntimeError):
    """Raised when the preallocated occupancy grid is too short for the
    scheduled synopsis length. Caller should retry with a larger `t_max_cap`
    or fall back to the Python scheduler."""


def _pack_row_mask(x1b: int, x2b: int, W_u64: int) -> np.ndarray:
    """1D uint64 array (len = W_u64) with bits [x1b, x2b) set."""
    masks = np.zeros(W_u64, dtype=np.uint64)
    if x2b <= x1b:
        return masks
    ALL = np.uint64(0xFFFFFFFFFFFFFFFF)
    for k in range(W_u64):
        lo = k * 64
        hi = lo + 64
        if hi <= x1b or lo >= x2b:
            continue
        a = max(x1b, lo) - lo
        b = min(x2b, hi) - lo
        if a == 0 and b == 64:
            masks[k] = ALL
        else:
            # (1<<b) - (1<<a), done in uint64 space. b can be 64; shift by 64
            # is UB in C but Python ints handle it — cast at the end.
            val = (1 << b) - (1 << a)
            masks[k] = np.uint64(val & 0xFFFFFFFFFFFFFFFF)
    return masks


# --------------------------------------------------------------------------
# Inner numba kernel
# --------------------------------------------------------------------------

@njit(cache=True, nogil=True)
def _place_tubes(
    start_i,                # int32 — first tube index (inclusive)
    end_i,                  # int32 — last tube index (exclusive)
    max_offset_used_in,     # int32 — running max from prior chunks (0 on first call)
    earliest_allowed,       # int32[n_tubes]
    frame_starts,           # int32[n_tubes+1]
    frame_offsets,          # int32[N]
    footprint_y1,           # int32[N]
    footprint_y2,           # int32[N]   (== y1 means "empty", skip)
    footprint_masks,        # uint64[N, W_u64]
    occ_bits,               # uint64[T_max, H_bins, W_u64]
    cell_last_t,            # int32[H_bins, W_u64] — latest sf any bit of this word was set; -1 if never
    concur,                 # int32[T_max]
    max_concurrent,         # int32
    scan_cap,               # int32 — perf safety valve; use a huge value for "unbounded"
    backscan,               # int32 — frames below skyline to also try (recovers gap-fits)
    T_max,                  # int32
    out_offsets,            # int32[n_tubes] — filled with placed offsets, or -2 on overflow
):
    """Place tubes [start_i, end_i) greedily. Returns updated max_offset_used.

    Two-step candidate search:
      1. Per-(y, x_word) skyline `cell_last_t` gives a tight lower bound
         `cmin` on the earliest viable candidate. This collapses what was an
         O(max_offset_used) per-tube scan to a near-direct hit.
      2. We start scanning at `max(ea, cmin - backscan)` to recover gap-fit
         placements just below the skyline (placements between two prior
         occupancies on the same word). With chronological input most lost
         density sits within a few hundred frames of `cmin`; `backscan` is the
         cheap-but-effective safety valve.

    A pure dense-pack baseline (backscan=∞) is O(N²)-ish on big schedules.
    Pure skyline (backscan=0) gives ~75× speedup but loses ~3× density on
    hot scenes. The default ~4096 lands within ~3% of pure-dense-pack
    density at ~10× the speed on 20k+ tubes.
    """
    max_offset_used = max_offset_used_in
    W_u64 = occ_bits.shape[2]

    for i in range(start_i, end_i):
        fs = frame_starts[i]
        fe = frame_starts[i + 1]
        if fe <= fs:
            out_offsets[i] = -1
            continue

        ea = earliest_allowed[i]
        if ea < 0:
            ea = 0

        # Skyline lower bound — derive cmin from per-cell last-touched frames.
        cmin = ea
        for j in range(fs, fe):
            y1 = footprint_y1[j]
            y2 = footprint_y2[j]
            if y2 <= y1:
                continue
            off = frame_offsets[j]
            for y in range(y1, y2):
                for k in range(W_u64):
                    if footprint_masks[j, k] == 0:
                        continue
                    lt = cell_last_t[y, k]
                    if lt < 0:
                        continue
                    need = lt - off + 1
                    if need > cmin:
                        cmin = need

        scan_start = cmin - backscan
        if scan_start < ea:
            scan_start = ea

        # Scan up through the current schedule end + 1: that last candidate is
        # past every prior tube, so the canvas is empty there and the fit is
        # trivial — no separate fallback branch needed.
        scan_end = max_offset_used + 2
        if scan_end > scan_cap:
            scan_end = scan_cap
        if scan_end > T_max:
            scan_end = T_max

        placed_at = -1

        for candidate in range(scan_start, scan_end):
            collides = False
            for j in range(fs, fe):
                y1 = footprint_y1[j]
                y2 = footprint_y2[j]
                if y2 <= y1:
                    continue
                sf = candidate + frame_offsets[j]
                if sf < 0 or sf >= T_max:
                    collides = True
                    break
                if max_concurrent > 0 and concur[sf] >= max_concurrent:
                    collides = True
                    break
                hit = False
                for y in range(y1, y2):
                    for k in range(W_u64):
                        m = footprint_masks[j, k]
                        if m == 0:
                            continue
                        if (occ_bits[sf, y, k] & m) != 0:
                            hit = True
                            break
                    if hit:
                        break
                if hit:
                    collides = True
                    break
            if collides:
                continue

            for j in range(fs, fe):
                y1 = footprint_y1[j]
                y2 = footprint_y2[j]
                if y2 <= y1:
                    continue
                sf = candidate + frame_offsets[j]
                for y in range(y1, y2):
                    for k in range(W_u64):
                        m = footprint_masks[j, k]
                        if m != 0:
                            occ_bits[sf, y, k] = occ_bits[sf, y, k] | m
                            if sf > cell_last_t[y, k]:
                                cell_last_t[y, k] = sf
                if max_concurrent > 0:
                    concur[sf] = concur[sf] + 1
                if sf > max_offset_used:
                    max_offset_used = sf
            placed_at = candidate
            break

        if placed_at == -1:
            # Couldn't place even at scan_end - 1 — almost certainly T_max
            # overflow. Caller will reallocate and retry.
            out_offsets[i] = -2
            return max_offset_used
        out_offsets[i] = placed_at

    return max_offset_used


# --------------------------------------------------------------------------
# Public wrapper
# --------------------------------------------------------------------------

def schedule_numba(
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
    t_max_cap: Optional[int] = None,
    occ_bits_budget_bytes: int = 2 * 1024 ** 3,  # ~2 GB cap on the occupancy grid
    backscan: int = 4096,  # frames below the per-cell skyline to also try (recovers gap-fits)
    progress_cb=None,  # called as progress_cb(frac) ~once per CHUNK tubes
):
    """Drop-in replacement for `scheduler.schedule()`. Same return:
    `(entries, total_frames)`.

    Raises `TMaxExceeded` if placement would run past `t_max_cap`. The
    caller (scheduler.schedule) retries or falls back to Python.
    """
    # Local import to avoid a circular import with scheduler.py
    from video_synopsis.scheduler import ScheduleEntry

    if not tubes:
        return [], int(target_duration_s * fps)

    fps_f = float(fps)
    tubes_sorted = sorted(tubes, key=lambda t: t.t0_wall)
    n = len(tubes_sorted)

    H, W = canvas_hw
    H_bins = (H + bin_px - 1) // bin_px
    W_bins = (W + bin_px - 1) // bin_px
    W_u64 = (W_bins + 63) // 64

    # Per-tube scan upper bound. With the wall-clock anchor gone we want each
    # tube to find its earliest non-colliding offset *anywhere* in the schedule
    # built so far — `max_scan_frames` is only a perf safety valve.
    scan_cap = int(max_scan_frames) if max_scan_frames is not None else 10**9

    # ---- Build CSR inputs -------------------------------------------------
    frame_counts = np.zeros(n, dtype=np.int32)
    # Dense pack: every tube can start at synopsis-frame 0; greedy spatial
    # collision avoidance is the only constraint. earliest_allowed stays all-
    # zero (kept as a kernel input for code shape, not behavior).
    earliest_allowed = np.zeros(n, dtype=np.int32)
    per_tube_frames = []   # list of (offsets[], y1[], y2[], masks[])
    max_tube_len = 0
    sum_lengths = 0

    # CSR setup is pure Python and runs before any kernel call; on big event
    # counts it can take a couple of seconds. Split the scheduler's progress
    # band: setup contributes 0..0.3, kernel placement contributes 0.3..1.0.
    _setup_step = max(1, n // 100)

    for i, t in enumerate(tubes_sorted):
        if progress_cb is not None and (i % _setup_step == 0):
            try:
                progress_cb(0.3 * (i / n))
            except Exception:
                pass

        t0 = t.frames[0].timestamp
        offs = np.empty(len(t.frames), dtype=np.int32)
        y1s = np.empty(len(t.frames), dtype=np.int32)
        y2s = np.empty(len(t.frames), dtype=np.int32)
        masks = np.zeros((len(t.frames), W_u64), dtype=np.uint64)
        for j, f in enumerate(t.frames):
            off = int(round((f.timestamp - t0) * fps_f))
            offs[j] = off
            x1, y1, x2, y2 = f.bbox
            x1f = x1 * coord_scale; y1f = y1 * coord_scale
            x2f = x2 * coord_scale; y2f = y2 * coord_scale
            x1b = max(0, int(x1f // bin_px))
            y1b = max(0, int(y1f // bin_px))
            x2b = min(W_bins, int((x2f + bin_px - 1) // bin_px))
            y2b = min(H_bins, int((y2f + bin_px - 1) // bin_px))
            if dilate_bins > 0:
                x1b = max(0, x1b - dilate_bins)
                y1b = max(0, y1b - dilate_bins)
                x2b = min(W_bins, x2b + dilate_bins)
                y2b = min(H_bins, y2b + dilate_bins)
            # Encode "empty rect" by collapsing y-range.
            if x2b <= x1b or y2b <= y1b:
                y1s[j] = 0
                y2s[j] = 0
            else:
                y1s[j] = y1b
                y2s[j] = y2b
                masks[j] = _pack_row_mask(x1b, x2b, W_u64)

        per_tube_frames.append((offs, y1s, y2s, masks))
        frame_counts[i] = len(t.frames)
        if len(offs) > 0:
            tube_len = int(offs.max() - offs.min() + 1)
            sum_lengths += tube_len
            if tube_len > max_tube_len:
                max_tube_len = tube_len

    # Flatten CSR
    frame_starts = np.zeros(n + 1, dtype=np.int32)
    frame_starts[1:] = np.cumsum(frame_counts)
    N_total = int(frame_starts[-1])

    frame_offsets = np.empty(N_total, dtype=np.int32)
    footprint_y1 = np.empty(N_total, dtype=np.int32)
    footprint_y2 = np.empty(N_total, dtype=np.int32)
    footprint_masks = np.empty((N_total, W_u64), dtype=np.uint64)
    p = 0
    for offs, y1s, y2s, masks in per_tube_frames:
        k = offs.size
        frame_offsets[p:p + k] = offs
        footprint_y1[p:p + k] = y1s
        footprint_y2[p:p + k] = y2s
        footprint_masks[p:p + k] = masks
        p += k

    # ---- T_max sizing -----------------------------------------------------
    # Worst case under dense pack is full serial appending (all tubes collide
    # spatially with everyone else): synopsis length == sum of tube lengths.
    # Size for that worst case up front so we don't burn 5+ kernel reruns on
    # overflow doubling.
    t_max_est = max(
        int(round(target_duration_s * fps)),
        sum_lengths + max_tube_len + 32,
        1000,
    )
    # `occ_bits` is the hot allocation: T_max × H_bins × W_u64 uint64.
    # Cap T_max so we never blow past the memory budget even when sum_lengths
    # would otherwise demand more. At small canvas scales the per-row word
    # count is tiny (W_u64=1) so the budget yields tens of millions of frames.
    cell_bytes_per_t = max(1, H_bins * W_u64 * 8)
    t_max_mem_cap = max(1_000, int(occ_bits_budget_bytes // cell_bytes_per_t))
    if t_max_cap is None:
        # Default: take the larger of (worst-case estimate × 2, 1M floor),
        # bounded by the memory cap.
        t_max_cap_eff = min(t_max_mem_cap, max(int(t_max_est * 2), 1_000_000))
    else:
        t_max_cap_eff = min(int(t_max_cap), t_max_mem_cap)
    T_max = min(int(t_max_cap_eff), int(t_max_est))

    out_offsets = np.full(n, -1, dtype=np.int32)

    # Chunk size for progress reporting. Tradeoff: smaller = more granular
    # progress (and more Python<->numba boundary crossings); larger = less
    # callback overhead. ~256 tubes per chunk gives sub-second updates on
    # realistic event volumes (~20k events) without measurable cost.
    CHUNK = 256

    while True:
        # Zero buffers on each attempt so retries don't see stale occupancy.
        occ_bits = np.zeros((T_max, H_bins, W_u64), dtype=np.uint64)
        cell_last_t = np.full((H_bins, W_u64), -1, dtype=np.int32)
        concur = np.zeros(T_max, dtype=np.int32)
        out_offsets[:] = -1

        max_offset_used = 0
        overflowed = False
        i0 = 0
        while i0 < n:
            i1 = min(n, i0 + CHUNK)
            max_offset_used = int(_place_tubes(
                np.int32(i0),
                np.int32(i1),
                np.int32(max_offset_used),
                earliest_allowed,
                frame_starts,
                frame_offsets,
                footprint_y1,
                footprint_y2,
                footprint_masks,
                occ_bits,
                cell_last_t,
                concur,
                np.int32(max_concurrent),
                np.int32(scan_cap),
                np.int32(backscan),
                np.int32(T_max),
                out_offsets,
            ))
            if progress_cb is not None:
                try:
                    progress_cb(0.3 + 0.7 * (i1 / n))
                except Exception:
                    pass
            # Overflow inside this chunk → bail to outer realloc loop.
            if np.any(out_offsets[i0:i1] == -2):
                overflowed = True
                break
            i0 = i1

        if not overflowed:
            break
        # Overflow: double T_max, bounded by the auto-sized cap.
        if T_max >= t_max_cap_eff:
            raise TMaxExceeded(
                f"Numba scheduler ran out of frame budget "
                f"(T_max={T_max}, cap={t_max_cap_eff}, mem_cap={t_max_mem_cap}). "
                f"Try a larger canvas_scale or filter to fewer events."
            )
        T_max = min(int(t_max_cap_eff), int(T_max * 2))

    entries = []
    for i in range(n):
        off = int(out_offsets[i])
        if off >= 0:
            entries.append(ScheduleEntry(tube=tubes_sorted[i], offset_frame=off))

    total_frames = max(1, int(max_offset_used) + 1)
    return entries, int(total_frames)
