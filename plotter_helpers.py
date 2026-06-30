# plotter_helpers.py
import os
import glob
import re
import pickle
import gc
from typing import List, Dict, Any, Tuple, Optional
import numpy as np

# ============================================================
# CHUNK WRITER (generic)
# ============================================================

class EventLogChunkWriter:
    def __init__(self, out_dir: str, prefix: str, max_per_file: int = 2000, flush_every: int = 200):
        self.out_dir = out_dir
        self.prefix = prefix
        self.max_per_file = int(max_per_file)
        self.flush_every = max(1, int(flush_every))

        os.makedirs(self.out_dir, exist_ok=True)
        self._buf: List[Dict[str, Any]] = []

        files = sorted(glob.glob(self._glob_pattern()))
        if files:
            last = files[-1]
            self._path = last
            m = re.search(rf"{re.escape(self.prefix)}(\d+)\.pkl$", os.path.basename(last))
            self._idx = int(m.group(1)) if m else self._next_index()
        else:
            self._idx = 1
            self._path = self._make_path(self._idx)

        print(f"[PLOT] log chunk file: {os.path.basename(self._path)}")

    def _glob_pattern(self) -> str:
        return os.path.join(self.out_dir, f"{self.prefix}*.pkl")

    def _make_path(self, idx: int) -> str:
        return os.path.join(self.out_dir, f"{self.prefix}{idx:06d}.pkl")

    def _next_index(self) -> int:
        files = sorted(glob.glob(self._glob_pattern()))
        if not files:
            return 1
        last = os.path.basename(files[-1])
        m = re.search(rf"{re.escape(self.prefix)}(\d+)\.pkl$", last)
        return int(m.group(1)) + 1 if m else 1

    def _read_list(self, path: str) -> List[Dict[str, Any]]:
        if not os.path.exists(path):
            return []
        try:
            with open(path, "rb") as f:
                return list(pickle.load(f) or [])
        except Exception:
            return []

    def _write_list(self, path: str, data: List[Dict[str, Any]]) -> None:
        with open(path, "wb") as f:
            pickle.dump(data, f, protocol=pickle.HIGHEST_PROTOCOL)

    def append(self, row: Dict[str, Any]) -> None:
        self._buf.append(row)
        if len(self._buf) >= self.flush_every:
            self.flush(force=False)

    def flush(self, force: bool = True) -> None:
        if not self._buf:
            return
        if (not force) and (len(self._buf) < self.flush_every):
            return

        try:
            old = self._read_list(self._path)
            old.extend(self._buf)
            self._write_list(self._path, old)

            self._buf.clear()
            del old
            gc.collect()

            try:
                cur = self._read_list(self._path)
                cur_len = len(cur)
                del cur
            except Exception:
                cur_len = 0

            if cur_len >= self.max_per_file:
                self._idx += 1
                self._path = self._make_path(self._idx)
                print(f"[PLOT] rotate -> {os.path.basename(self._path)}")

        except Exception as e:
            print(f"[PLOT][WARN] failed to flush chunk: {e}")

    def close(self) -> None:
        try:
            self.flush(force=True)
        except Exception:
            pass


# ============================================================
# LOAD ALL CHUNKS FOR A PREFIX
# ============================================================

def load_chunks_all(eventlog_dir: str, pattern_glob: str) -> Tuple[List[Dict[str, Any]], Optional[float], List[str]]:
    pat = os.path.join(eventlog_dir, pattern_glob)
    files = sorted(glob.glob(pat))
    if not files:
        return [], None, []

    all_rows: List[Dict[str, Any]] = []
    newest = None

    for p in files:
        try:
            mt = os.path.getmtime(p)
            newest = mt if newest is None else max(newest, mt)
        except Exception:
            pass

        try:
            with open(p, "rb") as f:
                chunk = list(pickle.load(f) or [])
            all_rows.extend(chunk)
        except Exception:
            continue

    return all_rows, newest, files


# ============================================================
# SAFE HELPERS
# ============================================================

def safe_float(x):
    try:
        if x is None:
            return None
        x = float(x)
        if x != x or x in (float("inf"), float("-inf")):
            return None
        return x
    except Exception:
        return None

def safe_int(x):
    try:
        if x is None:
            return None
        return int(x)
    except Exception:
        return None

def safe_dt_row(r: Dict[str, Any]) -> str:
    return (
        r.get("dt")
        or r.get("dateTime")
        or r.get("datetime")
        or r.get("time")
        or ""
    )

def safe_oid_row(r: Dict[str, Any]):
    return (
        r.get("event_id")
        or r.get("eventID")
        or r.get("Object ID")
        or r.get("ObjectID")
        or r.get("obj_id")
        or r.get("track_id")
        or r.get("id")
        or None
    )


# ============================================================
# BUILD SERIES FOR PLOTTER
# ============================================================

def build_sparse_rates(rows: List[Dict[str, Any]]):
    """
    rows: [{"kind":"rate","bin_end_idx":int,"rate":float,"poly":...,"cls":...},...]
    Returns xs, ys
    """
    import numpy as np
    xs, ys = [], []
    for r in rows:
        if r.get("kind") != "rate":
            continue
        x = safe_int(r.get("bin_end_idx"))
        y = safe_float(r.get("rate"))
        if x is None or y is None:
            continue
        if y < 0.0:
            continue
        xs.append(x)
        ys.append(y)
    return np.asarray(xs, dtype=np.int32), np.asarray(ys, dtype=np.float64)

def build_sparse_scores(rows: List[Dict[str, Any]]):
    """
    rows: [{"kind":"score","idx":int,"score":float,"event_id":...,"dt":...,"poly":...,"cls":...,"reason":...},...]
    Returns idx, score, oids, dts, reasons, orig_classes, is_reid_flags, chain_ids
    """
    import numpy as np
    xs, ys, oids, dts, reasons, orig_classes, is_reid_flags, chain_ids = [], [], [], [], [], [], [], []
    for r in rows:
        if r.get("kind") != "score":
            continue
        x = safe_int(r.get("idx"))
        y = safe_float(r.get("score"))
        if x is None:
            continue
        if y is None:
            y = 0.0
        xs.append(x)
        ys.append(y)
        oids.append(safe_oid_row(r))
        dts.append(safe_dt_row(r))
        reasons.append(str(r.get("reason", "")) if r.get("reason") else "")
        orig_classes.append(str(r.get("orig_cls", "")) if r.get("orig_cls") else "")
        is_reid_flags.append(bool(r.get("is_reid", False)))
        chain_ids.append(r.get("chain_id"))
    return (
        np.asarray(xs, dtype=np.int32),
        np.asarray(ys, dtype=np.float64),
        oids,
        dts,
        reasons,
        orig_classes,
        is_reid_flags,
        chain_ids,
    )

def resume_plot_idx_by_pc(log_dir: str) -> dict:
    """
    Return dict: (poly, cls) -> max idx seen on disk
    """
    import os, glob, pickle

    out = {}

    def _norm(poly, cls):
        if poly is None or cls is None:
            return None
        poly = str(poly).strip()
        cls = str(cls).strip()
        if not poly or not cls:
            return None
        return (poly, cls)

    def _set(k, v):
        try:
            v = int(v)
        except Exception:
            return
        prev = out.get(k)
        if prev is None or v > prev:
            out[k] = v

    # score logs
    for p in glob.glob(os.path.join(log_dir, "proto_score_log_*.pkl")):
        try:
            with open(p, "rb") as f:
                rows = pickle.load(f) or []
        except Exception:
            continue

        for r in rows:
            k = _norm(r.get("poly"), r.get("cls"))
            if k is not None and "idx" in r:
                _set(k, r["idx"])

    # rate logs
    for p in glob.glob(os.path.join(log_dir, "proto_rate_log_*.pkl")):
        try:
            with open(p, "rb") as f:
                rows = pickle.load(f) or []
        except Exception:
            continue

        for r in rows:
            k = _norm(r.get("poly"), r.get("cls"))
            if k is not None and "bin_end_idx" in r:
                _set(k, r["bin_end_idx"])

    return out


def log_sparse_plot_points(
    *,
    event_id: int,
    now_str: str,

    # flags
    is_novelty: bool,

    # polygons / class context
    start_polygon,
    end_polygon,
    true_predicted_class,
    novelty_event_row,
    col_names,

    # scores
    novelty_score_end,

    # live cache entry for this event (dict or {})
    c_live: dict,

    # state (mutated)
    plot_event_idx_by_pc,
    plot_event_idx_total_by_poly,
    rate_bucket_by_pc,
    rate_bucket_total_by_poly,

    # config
    bucket_events: int,

    # writers
    score_writer,
    rate_writer,

    # re-ID options
    skip_rate: bool = False,
    is_reid: bool = False,
    chain_id: int = None,
):
    """
    SPARSE logging for plotter (MATCH CONSOLE)

    Plots at most one point per event_id.

    An event produces a plotted point only if it would have produced a console print:
      - LIVE: when the live-novelty hold is first satisfied (printed_live_start == True)
      - ENDED: when the ended-event alert fires (is_novelty == True)

    If BOTH LIVE and ENDED occurred for the same event:
      - A SINGLE point is plotted (not two)
      - The event is treated as LIVE for poly / class / timestamp
      - The plotted score is max(live_score, ended_score)

    Rate bins are computed over ended events in buckets of `bucket_events`,
    counting 1 if the event was plotted (printed in console), else 0.
    """

    printed_live = bool(c_live.get("printed_live_start", False))
    printed_ended = bool(is_novelty)
    should_plot = printed_live or printed_ended

    # --- build poly/class strings ---
    # Always use the FINAL predicted class (true_predicted_class) rather than the
    # live-cached class, because early in an event's life the majority vote may be
    # wrong (e.g. CLIP initially says "Animal" but later settles on "Human").
    if printed_live:
        poly_name = str(c_live.get("plot_live_poly", end_polygon)).strip() or str(end_polygon).strip()
        cls_name = str(true_predicted_class).strip() if true_predicted_class else "Unknown"
        dt_txt = str(c_live.get("plot_live_dt", now_str))
    else:
        ep_cmp = "None" if end_polygon is None else str(end_polygon).strip()
        poly_name = ep_cmp

        if (novelty_event_row is not None) and ('Predicted Class' in col_names):
            cls_name = novelty_event_row[col_names.index('Predicted Class')]
        else:
            cls_name = true_predicted_class if true_predicted_class else "Unknown"
        cls_name = str(cls_name).strip() if cls_name else "Unknown"

        dt_txt = now_str

    # --- choose a score to display for that plotted point ---
    s_unified = None
    try:
        s1 = c_live.get("plot_live_score", None) if printed_live else None
        s2 = float(novelty_score_end) if (novelty_score_end is not None and np.isfinite(float(novelty_score_end))) else None

        if s1 is not None and s2 is not None:
            s_unified = max(float(s1), float(s2))
        elif s1 is not None:
            s_unified = float(s1)
        elif s2 is not None:
            s_unified = float(s2)
    except Exception:
        s_unified = None

    # --- per (poly,cls) local index ---
    pc_key = (poly_name, cls_name)
    plot_event_idx_by_pc[pc_key] += 1
    idx_pc = int(plot_event_idx_by_pc[pc_key])

    # --- TOTAL per-poly local index ---
    plot_event_idx_total_by_poly[poly_name] += 1
    idx_total = int(plot_event_idx_total_by_poly[poly_name])

    # --- extract explanation reason and build sentence ---
    expl_raw = str(c_live.get("last_explanation", "")) if c_live else ""
    reason_part = expl_raw.split(" -- ", 1)[1] if " -- " in expl_raw else expl_raw
    reason_txt_pc = ""
    reason_txt_total = ""
    if reason_part:
        # for live events, convert present-tense phrases to past tense
        if printed_live:
            _PRESENT_TO_PAST = [
                ("moving faster than usual", "moved faster than usual"),
                ("moving slower than usual", "moved slower than usual"),
                ("taking a new direction",   "took a new direction"),
                ("following a new path",     "followed a new path"),
                ("moving at a new speed",    "moved at a new speed"),
                ("here for a long time",     "was here for a long time"),
                ("has been active unusually long/short", "was active for an unusual duration"),
            ]
            for present, past in _PRESENT_TO_PAST:
                reason_part = reason_part.replace(present, past)

        # replace last comma with " and" for natural listing
        last_comma = reason_part.rfind(", ")
        if last_comma != -1:
            reason_part = reason_part[:last_comma] + " and " + reason_part[last_comma + 2:]

        # use class name as subject when available
        has_cls = cls_name and cls_name not in ("Unknown", "")
        subj = f"this {cls_name.lower()}" if has_cls else "this object"

        if printed_live:
            reason_txt_pc = f"During movement, {subj} {reason_part}."
            reason_txt_total = f"During movement, {subj} {reason_part}."
        else:
            reason_txt_pc = f"At the end, {subj} {reason_part}."
            reason_txt_total = f"At the end, {subj} {reason_part}."

    # --- write score point ONLY if console would have printed ---
    if should_plot:
        _score_pc = {
            "kind": "score",
            "idx": idx_pc,
            "event_id": int(event_id),
            "score": float(s_unified) if s_unified is not None else float('nan'),
            "dt": dt_txt,
            "cls": cls_name,
            "poly": poly_name,
            "reason": reason_txt_pc,
        }
        _score_total = {
            "kind": "score",
            "idx": idx_total,
            "event_id": int(event_id),
            "score": float(s_unified) if s_unified is not None else float('nan'),
            "dt": dt_txt,
            "cls": "__TOTAL__",
            "poly": poly_name,
            "reason": reason_txt_total,
            "orig_cls": cls_name,
        }
        if is_reid:
            _score_pc["is_reid"] = True
            _score_total["is_reid"] = True
            if chain_id is not None:
                _score_pc["chain_id"] = chain_id
                _score_total["chain_id"] = chain_id
        score_writer.append(_score_pc)
        score_writer.append(_score_total)

    # --- rate buckets should match console too ---
    # Re-ID aggregators skip rate to avoid double-counting with member events.
    if not skip_rate:
        rate_bucket_by_pc[pc_key].append(1 if should_plot else 0)
        rate_bucket_total_by_poly[poly_name].append(1 if should_plot else 0)

        # ---- per-class rate bins ----
        if len(rate_bucket_by_pc[pc_key]) >= bucket_events:
            r = float(sum(rate_bucket_by_pc[pc_key])) / float(bucket_events)
            # if r > 0.0:
            rate_writer.append({
                "kind": "rate",
                "bin_end_idx": idx_pc,
                "rate": float(r),
                "cls": cls_name,
                "poly": poly_name,
            })
            rate_bucket_by_pc[pc_key].clear()

        # ---- TOTAL rate bins ----
        if len(rate_bucket_total_by_poly[poly_name]) >= bucket_events:
            r = float(sum(rate_bucket_total_by_poly[poly_name])) / float(bucket_events)
            # if r > 0.0:
            rate_writer.append({
                "kind": "rate",
                "bin_end_idx": idx_total,
                "rate": float(r),
                "cls": "__TOTAL__",
                "poly": poly_name,
            })
            rate_bucket_total_by_poly[poly_name].clear()
