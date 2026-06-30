# proto_model.py
import dataclasses
import os
import pickle
import queue
import threading
from collections import deque
from datetime import timedelta

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler


# ───────────────────── Explainability ─────────────────────

@dataclasses.dataclass
class ProtoExplanation:
    score: float
    alert: bool
    text: str                              # one-line human-readable summary
    tier: str                              # "single_feature"|"multi"|"combination"|"first_event"|"no_protos"|"normal"|"no_data"
    feature_contributions: dict            # {label: float} sums to 1.0
    group_contributions: dict              # {group: float} sums to 1.0
    nearest_proto_raw: object = None       # raw features of nearest match


# Feature semantics: label -> (group, human_name, high_word, low_word)
DEFAULT_SEMANTIC = ("Other", "feature", "unusually high", "unusually low")

FEATURE_SEMANTICS = {
    "lifeTime":                  ("Duration", "duration",           "stayed for a long time",        "passed very quickly"),
    "endLocationX":              ("Location", "exit position",      "ended at a new location",       "ended at a new location"),
    "endLocationY":              ("Location", "exit position",      "ended at a new location",       "ended at a new location"),
    "startLocationX":            ("Location", "entry position",     "started at a new location",     "started at a new location"),
    "startLocationY":            ("Location", "entry position",     "started at a new location",     "started at a new location"),
    "cX":                        ("Location", "position",           "took a new path",               "took a new path"),
    "cY":                        ("Location", "position",           "took a new path",               "took a new path"),
    "absVelocity":               ("Speed",    "speed",              "moved faster than usual",       "moved slower than usual"),
    "maxVelocity":               ("Speed",    "max speed",          "had a sudden burst of speed",   "had a sudden burst of speed"),
    "instantaneous_velocitySTD": ("Speed",    "speed variability",  "had erratic speed changes",     "had erratic speed changes"),
    "pathAngle":                 ("Direction", "direction",         "took a new direction",          "took a new direction"),
    "Motion Polarity":           ("Direction", "polarity",          "had high directional polarity",  "had low directional polarity"),
    "sqrt_area":                 ("Size",     "size",               "was larger than usual",         "was smaller than usual"),
    "aspectRatio":               ("Size",     "aspect ratio",       "was more elongated than usual", "was more compact than usual"),
    "pathLength":                ("Size",     "path length",        "traveled further than usual",   "traveled less than usual"),
    "hour":                      ("Time",     "time of day",        "appeared at a new time of day",  "appeared at a new time of day"),
    "minInDay":                  ("Time",     "time of day",        "appeared at a new time of day",  "appeared at a new time of day"),
    "weekDay":                   ("Time",     "day of week",        "appeared on a new day of week",  "appeared on a new day of week"),
}

# Per-model-type overrides for features where live vs ended wording differs
FEATURE_SEMANTICS_OVERRIDES = {
    "novelties_live": {
        "lifeTime":     ("Duration", "duration",        "here for a long time",              "appeared only briefly"),
        "endLocationX": ("Location", "current position", "reached an unexpected position",   "reached an unexpected position"),
        "endLocationY": ("Location", "current position", "reached an unexpected position",   "reached an unexpected position"),
        "absVelocity":  ("Speed",    "speed",            "moving faster than usual",         "moving slower than usual"),
        "pathAngle":    ("Direction", "direction",        "taking a new direction",           "taking a new direction"),
        "pathLength":   ("Size",     "path so far",      "traveled further than usual",      "traveled less than usual"),
    },
}

# Group-level templates (used when no single feature dominates)
GROUP_TEMPLATES = {
    "Location":  {"novelties_live": "following a new path",
                  "novelties_ended": "took a new path",
                  "__default__": "took a new path"},
    "Speed":     {"novelties_live": "moving at a new speed",
                  "novelties_ended": "moved at a new speed",
                  "__default__": "moved at a new speed"},
    "Duration":  {"novelties_live": "has been active unusually long/short",
                  "novelties_ended": "lasted an unusual amount of time",
                  "__default__": "lasted an unusual amount of time"},
    "Direction": {"__default__": "took a new direction"},
    "Size":      {"__default__": "had a new size or path length"},
    "Time":      {"__default__": "appeared at a new time"},
    "Behavior":  {"__default__": "had a new movement pattern"},
    "Other":     {"__default__": "had a new feature combination"},
}


def _get_feature_semantic(label, model_type):
    """Return (group, human_name, high_word, low_word) for a feature label."""
    overrides = FEATURE_SEMANTICS_OVERRIDES.get(model_type, {})
    if label in overrides:
        return overrides[label]
    return FEATURE_SEMANTICS.get(label, DEFAULT_SEMANTIC)


def _get_group_template(group, model_type):
    """Return the group-level phrase for a given model type."""
    templates = GROUP_TEMPLATES.get(group, GROUP_TEMPLATES["Other"])
    return templates.get(model_type, templates.get("__default__", "unusual"))


def _build_preamble(model_type, cls, start_poly, end_poly):
    """Build a human-readable preamble from model type and polygon context."""
    sp = str(start_poly).strip() if start_poly else ""
    ep = str(end_poly).strip() if end_poly else ""
    if sp.lower() == "none":
        sp = ""
    if ep.lower() == "none":
        ep = ""

    if model_type == "novelties_live":
        if sp and ep and sp != ep:
            return f"{cls} moving from {sp} to {ep} (active)"
        zone = ep or sp or "zone"
        return f"{cls} in {zone} (active)"

    # novelties_ended (default)
    if sp and ep and sp != ep:
        return f"{cls} crossed from {sp} to {ep}"
    zone = ep or sp or "zone"
    return f"{cls} in {zone}"


def one_hot_encode(data, col_indices, categories):
    """
    Perform one-hot encoding on a list of lists based on the specified column index.
    Remove the original categorical column from the output.

    Parameters:
    - data: List of lists representing the dataset.
    - col_index: Index of the column to one-hot encode.

    Returns:
    - List of lists with one-hot encoding (without the original categorical column).
    """

    if not col_indices:
        return data

    col_indices = sorted(col_indices, reverse=True)

    for col_index in col_indices:

        unique_values = categories[col_index]

        # Perform one-hot encoding
        encoded_data = []
        for row in data:
            one_hot_row = [1 if row[col_index] == value else 0 for value in unique_values]
            encoded_data.append(row[:col_index] + row[col_index + 1:] + one_hot_row)

        data = encoded_data

    return data


class ProtoStateSaver:
    def __init__(self):
        self.q = queue.Queue(maxsize=1)  # keep only latest request
        self.stop = threading.Event()
        self.t = threading.Thread(target=self._loop, daemon=True)
        self.t.start()

    def submit(self, items):
        """
        items: list of (path, state_dict)
        """
        # drop any pending older save; keep newest only
        try:
            while True:
                self.q.get_nowait()
                self.q.task_done()
        except queue.Empty:
            pass

        try:
            self.q.put_nowait(items)
        except queue.Full:
            pass

    def _loop(self):
        while not self.stop.is_set():
            try:
                items = self.q.get(timeout=0.2)
            except queue.Empty:
                continue

            for path, state in items:
                tmp = path + ".tmp"
                with open(tmp, "wb") as f:
                    pickle.dump(state, f, protocol=pickle.HIGHEST_PROTOCOL)
                os.replace(tmp, path)  # atomic replace

            self.q.task_done()

    def shutdown(self, timeout=2.0):
        self.stop.set()
        self.t.join(timeout=timeout)


class ProtoObject:
    def __init__(self,
                 Features,
                 FeatureLabels,
                 ColNames,
                 RollingHistoryLengthHours,
                 Type,
                 per_class_model,
                 per_polygon_model,
                 poly_label_to_weight,
                 max_protos=5000,
                 add_radius=1.0,
                 tau=1.0,
                 rebuild_every=50,
                 alert_threshold=0.2,):

        self.alert_threshold = alert_threshold

        self.rebuild_every = int(rebuild_every)
        self.type = Type
        self.features = Features
        self.featureLabels = FeatureLabels
        self.colNames = ColNames

        self.per_class_model = per_class_model
        self.per_polygon_model = per_polygon_model
        self.poly_label_to_weight = poly_label_to_weight

        self.class_col = ColNames.index("Predicted Class")
        self.end_poly_col = ColNames.index("end_polygon")
        self.time_col = ColNames.index("dateTime")

        self.max_protos = int(max_protos)
        self.tau = float(tau)
        self.rolling_delta = timedelta(hours=RollingHistoryLengthHours)

        # one-hot encoding (UNCHANGED)
        target_labels = {"weekDay": list(range(7))}
        self.one_hot_encoding_indices = []
        self.one_hot_encoding_categories = {}
        for i, lbl in enumerate(self.featureLabels):
            if lbl in target_labels:
                self.one_hot_encoding_indices.append(i)
                self.one_hot_encoding_categories[i] = target_labels[lbl]

        # reverse map: encoded dimension index -> original feature label
        self._dim_to_orig_label = self._build_reverse_map()

        # predict cache for explain()
        self._last_predict_cache = None

        # per-key state
        self.mem = {}  # key -> dict

    # ---------------- helpers ----------------
    def _build_reverse_map(self):
        """Map each encoded dimension back to the original feature label."""
        labels = list(self.featureLabels)
        indices_desc = sorted(self.one_hot_encoding_indices, reverse=True)
        for col_index in indices_desc:
            orig_label = labels[col_index]
            n_cats = len(self.one_hot_encoding_categories[col_index])
            labels = labels[:col_index] + labels[col_index + 1:] + [orig_label] * n_cats
        return labels

    def _novelty(self, d):
        return float(1.0 - np.exp(-d / (self.tau + 1e-12)))

    def _make_key(self, row):
        if not self.per_class_model and not self.per_polygon_model:
            return ("__single__",)

        poly = row[self.end_poly_col]
        if poly is None:
            return None

        cls = row[self.class_col]

        if self.per_class_model and self.per_polygon_model:
            return (poly, cls)
        elif self.per_polygon_model:
            return (poly,)
        else:
            return (cls,)

    def _ensure_key(self, key, D):
        if key in self.mem:
            return

        self.mem[key] = {
            # prototypes (raw and normalized)
            "P_raw": np.empty((self.max_protos, D), dtype=np.float32),
            "P": np.empty((self.max_protos, D), dtype=np.float32),

            # times for each inserted prototype (aligned with insertion order)
            "proto_times": deque(),

            # rolling raw window (past only)
            "raw_window": deque(),
            "window_times": deque(),

            "scaler": StandardScaler(),

            # proto book-keeping
            "M": 0,  # total number of prototypes ever inserted and still stored in arrays region [0:M)

            # last point fallback
            "last_raw": None,
            "last_time": None,

            "since_rebuild": 0,
            "scaler_ready": False,

        }

    # ---------------- main API ----------------
    def predict(self, event_row, update_model: bool = True):

        now = pd.to_datetime(event_row[self.time_col])
        key = self._make_key(event_row)

        if key is None:
            return 0.0, False

        # ---- feature extraction (UNCHANGED PATH) ----
        raw_feats = [event_row[i] for i in self.features]
        X = one_hot_encode(
            [raw_feats],
            self.one_hot_encoding_indices,
            self.one_hot_encoding_categories
        )
        x_raw = np.asarray(X[0], dtype=np.float32)
        D = x_raw.shape[0]

        self._ensure_key(key, D)

        m = self.mem[key]

        cutoff = now - self.rolling_delta

        # ---- prune rolling window (past-only) ----
        while m["window_times"] and m["window_times"][0] < cutoff:
            m["window_times"].popleft()
            m["raw_window"].popleft()

        # ---- empty window: seed rolling window but preserve prototypes ----
        window_just_seeded = False
        if not m["raw_window"]:
            if update_model:
                m["raw_window"].append(x_raw)
                m["window_times"].append(now)
                m["last_raw"] = x_raw
                m["last_time"] = now
                window_just_seeded = True

            if m["M"] == 0:
                # truly first event ever for this key -- seed one prototype
                score = 1.0
                if update_model:
                    m["P_raw"][0] = x_raw
                    m["proto_times"].clear()
                    m["proto_times"].append(now)
                    m["M"] = 1
                    W = np.vstack(m["raw_window"])
                    m["scaler"] = StandardScaler()
                    m["scaler"].fit(W)
                    m["P"][0] = m["scaler"].transform(x_raw.reshape(1, -1))[0]
                    m["scaler_ready"] = True
                    m["since_rebuild"] = 0
                self._last_predict_cache = {
                    "key": key, "x": x_raw.copy(), "x_raw": x_raw.copy(),
                    "nearest_idx": None,
                }
                return score, True
            # else: prototypes exist but window was pruned (e.g. gap or
            # rolling_delta change) -- fall through to normal scoring path
            # so existing prototypes are still used

        M = m["M"]

        # build mask of protos within active window (robust to len desync)
        M_use = min(M, len(m["proto_times"])) if m["proto_times"] else 0
        if M_use > 0:
            keep = np.array([t >= cutoff for t in list(m["proto_times"])[:M_use]], dtype=bool)
            # pad with False if proto_times was shorter than M
            if M_use < M:
                keep = np.concatenate([keep, np.zeros(M - M_use, dtype=bool)])
        else:
            keep = None

        # ---- (re)fit scaler occasionally on current rolling window ----
        if update_model:
            m["since_rebuild"] = int(m.get("since_rebuild", 0)) + 1
            if (not m.get("scaler_ready", False)) or (m["since_rebuild"] >= self.rebuild_every):
                if len(m["raw_window"]) >= 2:
                    W = np.vstack(m["raw_window"])
                    m["scaler"] = StandardScaler()
                    m["scaler"].fit(W)
                    m["scaler_ready"] = True
                    m["since_rebuild"] = 0

                    # rebuild normalized prototypes under this scaler
                    M = m["M"]
                    if M > 0:
                        m["P"][:M] = m["scaler"].transform(m["P_raw"][:M])

        # always transform current point using latest scaler
        if m.get("scaler_ready", False):
            x = m["scaler"].transform(x_raw.reshape(1, -1))[0]
        else:
            # no scaler yet (e.g., update_model=False before any training)
            x = x_raw.copy()

        # If scaler isn't ready yet, we cannot compare in normalized space.
        # Treat as fully novel
        nearest_global = None
        if not m.get("scaler_ready", False):
            dmin2 = np.inf
            score = 1.0
        else:
            if keep is not None and keep.any():
                P_use = m["P"][:M][keep]
                diff = P_use - x
                d2 = np.einsum("ij,ij->i", diff, diff)
                dmin2 = float(d2.min())
                score = self._novelty(float(np.sqrt(dmin2)))

                # remember nearest prototype for timestamp refresh
                keep_indices = np.where(keep)[0]
                nearest_global = int(keep_indices[int(d2.argmin())])
            else:
                dmin2 = np.inf
                score = 1.0

        # --- ALERT DEFINITION (SINGLE SOURCE OF TRUTH) ---
        alert = bool(score >= self.alert_threshold)

        # ---- memory update ----
        if update_model:
            if alert:
                # novel event -- add new prototype
                if m["M"] < self.max_protos:
                    # append
                    idx = m["M"]
                    m["M"] += 1
                    m["proto_times"].append(now)
                else:
                    # overwrite the oldest prototype (timestamps may be
                    # out of order due to refresh, so find the true oldest)
                    pt = m["proto_times"]
                    oldest_idx = int(min(range(len(pt)), key=lambda i: pt[i]))
                    idx = oldest_idx

                    # replace its timestamp
                    pt[oldest_idx] = now

                m["P_raw"][idx] = x_raw
                m["P"][idx] = x
            elif nearest_global is not None:
                # non-novel event -- refresh nearest prototype's timestamp
                # so that normal prototypes don't expire
                m["proto_times"][nearest_global] = now

        # ---- AFTER scoring: add to rolling window ----
        if update_model and not window_just_seeded:
            m["raw_window"].append(x_raw)
            m["window_times"].append(now)

            m["last_raw"] = x_raw
            m["last_time"] = now

        # cache for explain()
        self._last_predict_cache = {
            "key": key,
            "x": x.copy(),
            "x_raw": x_raw.copy(),
            "nearest_idx": nearest_global,
        }

        return float(np.round(score, 3)), alert

    # ---------------- explainability ----------------
    def explain(self, event_row, score, alert):
        """Build a human-readable explanation for the most recent predict() call."""
        empty = ProtoExplanation(score=score, alert=alert, text="", tier="no_data",
                                 feature_contributions={}, group_contributions={})

        cache = self._last_predict_cache
        if cache is None:
            return empty

        key = cache["key"]
        x = cache["x"]
        nearest_idx = cache["nearest_idx"]

        # --- extract class / polygons for preamble ---
        cls_name = event_row[self.class_col] if self.class_col < len(event_row) else ""
        end_poly = event_row[self.end_poly_col] if self.end_poly_col < len(event_row) else ""
        start_poly_col = self.colNames.index("start_polygon") if "start_polygon" in self.colNames else None
        start_poly = event_row[start_poly_col] if (start_poly_col is not None and start_poly_col < len(event_row)) else ""
        if not cls_name or cls_name == "Unknown":
            cls_name = "Event"

        # --- edge: key not in mem or M==0 → first event ---
        if key not in self.mem or self.mem[key]["M"] == 0:
            text = f"First {cls_name} in {end_poly or 'zone'}" if alert else ""
            return ProtoExplanation(score=score, alert=alert, text=text,
                                   tier="first_event", feature_contributions={},
                                   group_contributions={})

        m = self.mem[key]

        if not m.get("scaler_ready", False):
            text = "Not enough history for proto score" if alert else ""
            return ProtoExplanation(score=score, alert=alert, text=text,
                                   tier="no_protos", feature_contributions={},
                                   group_contributions={})

        if not alert:
            return ProtoExplanation(score=score, alert=False, text="", tier="normal",
                                   feature_contributions={}, group_contributions={})

        if nearest_idx is None or nearest_idx >= m["M"]:
            text = f"First {cls_name} in {end_poly or 'zone'}"
            return ProtoExplanation(score=score, alert=alert, text=text,
                                   tier="first_event", feature_contributions={},
                                   group_contributions={})

        P_nearest = m["P"][nearest_idx]
        nearest_raw = m["P_raw"][nearest_idx].copy()

        delta = x - P_nearest
        nan_mask = ~np.isfinite(delta)
        delta[nan_mask] = 0.0

        delta_sq = delta ** 2
        total_d2 = delta_sq.sum()

        if total_d2 < 1e-12:
            preamble = _build_preamble(self.type, cls_name, start_poly, end_poly)
            return ProtoExplanation(score=score, alert=alert,
                                   text=f"{preamble} -- showed marginal novelty",
                                   tier="contrastive", feature_contributions={},
                                   group_contributions={}, nearest_proto_raw=nearest_raw)

        contrib_per_dim = delta_sq / total_d2
        sign_per_dim = np.sign(delta)

        # --- per-feature novelty score (same formula as overall, per dimension) ---
        per_dim_score = 1.0 - np.exp(-np.abs(delta) / (self.tau + 1e-12))

        # --- reverse-map to original labels ---
        dim_labels = self._dim_to_orig_label
        feat_contrib = {}
        feat_sign = {}
        feat_score = {}
        for i, c in enumerate(contrib_per_dim):
            lbl = dim_labels[i] if i < len(dim_labels) else f"dim_{i}"
            feat_contrib[lbl] = feat_contrib.get(lbl, 0.0) + float(c)
            feat_sign[lbl] = feat_sign.get(lbl, 0.0) + float(sign_per_dim[i] * c)
            feat_score[lbl] = max(feat_score.get(lbl, 0.0), float(per_dim_score[i]))

        # --- group contributions ---
        model_type = self.type
        group_contrib = {}
        for lbl, c in feat_contrib.items():
            grp = _get_feature_semantic(lbl, model_type)[0]
            group_contrib[grp] = group_contrib.get(grp, 0.0) + c

        # --- build preamble ---
        preamble = _build_preamble(model_type, cls_name, start_poly, end_poly)

        # --- collect all features whose individual score exceeds the alert threshold ---
        threshold = self.alert_threshold

        significant = []
        seen_phrases = set()
        for lbl, sc in sorted(feat_score.items(), key=lambda kv: -kv[1]):
            if sc >= threshold:
                sem = _get_feature_semantic(lbl, model_type)
                phrase = sem[2] if feat_sign.get(lbl, 0) >= 0 else sem[3]
                if phrase not in seen_phrases:
                    seen_phrases.add(phrase)
                    significant.append(phrase)

        if significant:
            text = f"{preamble} -- {', '.join(significant)}"
            tier = "multi" if len(significant) > 1 else "single_feature"
        else:
            text = f"{preamble} -- had an unusual combination of features"
            tier = "combination"

        return ProtoExplanation(
            score=score, alert=alert, text=text, tier=tier,
            feature_contributions=feat_contrib, group_contributions=group_contrib,
            nearest_proto_raw=nearest_raw,
        )

    # ---------------- persistence ----------------
    @staticmethod
    def _dt_to_str_list(dts):
        return [None if t is None else pd.to_datetime(t).isoformat() for t in dts]

    @staticmethod
    def _restore_dt_list(items):
        """Accept both ISO strings (v1) and native timestamps (v2) for backward compat."""
        return [None if t is None else (pd.to_datetime(t) if isinstance(t, str) else t)
                for t in items]

    def get_state(self):
        state = {
            "version": 2,
            "rolling_delta_seconds": float(self.rolling_delta.total_seconds()),
            "mem": {}
        }

        for key, m in self.mem.items():
            M = int(m.get("M", 0))
            P_raw_valid = m["P_raw"][:M].copy() if M > 0 else np.empty((0, 0), dtype=np.float32)

            state["mem"][key] = {
                "P_raw_valid": P_raw_valid,
                "proto_times": list(m.get("proto_times", deque())),
                "raw_window": [np.asarray(x, dtype=np.float32) for x in m.get("raw_window", deque())],
                "window_times": list(m.get("window_times", deque())),
                "since_rebuild": int(m.get("since_rebuild", 0)),
                "scaler_state": {},
            }

        return state

    def set_state(self, state: dict):
        if not isinstance(state, dict) or state.get("version") not in (1, 2):
            raise ValueError("Bad ProtoObject state")

        # Do NOT restore rolling_delta from saved state -- use the
        # constructor value (from config).  A corrupt or stale saved value
        # (e.g. negative or zero) would break the sliding window.
        # self.rolling_delta is already set by __init__.

        self.mem = {}

        for key, saved in state.get("mem", {}).items():
            P_raw_valid = np.asarray(saved.get("P_raw_valid", np.empty((0, 0))), dtype=np.float32)
            valid = int(P_raw_valid.shape[0])
            if valid > 0 and P_raw_valid.ndim == 2 and P_raw_valid.shape[1] > 0:
                D = int(P_raw_valid.shape[1])
            else:
                rw = saved.get("raw_window", [])
                if rw:
                    D = int(np.asarray(rw[0]).shape[0])
                else:
                    # cannot infer D from this state -> skip loading this key
                    print(f"[PROTO][WARN] skipping key={key}: cannot infer D (no protos, no raw_window)")
                    continue

            self._ensure_key(key, D)
            m = self.mem[key]

            # reset
            m["M"] = 0
            m["proto_times"].clear()
            m["raw_window"].clear()
            m["window_times"].clear()
            m["scaler_ready"] = False
            m["since_rebuild"] = 0

            # restore rolling window
            rw = saved.get("raw_window", [])
            wt = self._restore_dt_list(saved.get("window_times", []))
            for x in rw:
                m["raw_window"].append(np.asarray(x, dtype=np.float32))
            for t in wt:
                m["window_times"].append(t)

            m["proto_times"].clear()

            if valid > 0:
                m["P_raw"][:valid] = P_raw_valid
                m["M"] = valid

                pt = self._restore_dt_list(saved.get("proto_times", []))
                for t in pt[:valid]:
                    m["proto_times"].append(t)

                # keep lengths consistent (proto_times must match M)
                if len(m["proto_times"]) != m["M"]:
                    m["M"] = min(m["M"], len(m["proto_times"]))
                    # (optional) also trim P_raw if needed

            # do NOT restore sklearn scaler; refit on demand
            m["scaler_ready"] = False
            m["since_rebuild"] = 0

            # normalized protos will be rebuilt on first refit
            if valid > 0:
                m["P"][:valid] = 0.0

    def save_state(self, path: str):
        with open(path, "wb") as f:
            pickle.dump(self.get_state(), f, protocol=pickle.HIGHEST_PROTOCOL)

    def load_state(self, path: str):
        with open(path, "rb") as f:
            state = pickle.load(f)
        self.set_state(state)

    def warm_start(self, min_points=2):
        """
        Rebuild per-key scaler + normalized prototypes from persisted raw_window / P_raw.
        Call once after load_state().
        """
        for key, m in self.mem.items():
            M = int(m.get("M", 0))

            # Pick data to fit scaler on
            if len(m.get("raw_window", [])) >= min_points:
                W = np.vstack(m["raw_window"])
            elif M >= min_points:
                W = np.asarray(m["P_raw"][:M], dtype=np.float32)
            else:
                # not enough data to build scaler
                m["scaler_ready"] = False
                continue

            m["scaler"] = StandardScaler()
            m["scaler"].fit(W)
            m["scaler_ready"] = True
            m["since_rebuild"] = 0

            # rebuild normalized prototypes
            if M > 0:
                m["P"][:M] = m["scaler"].transform(m["P_raw"][:M])

    def dump_protos(self):
        cutoff = pd.Timestamp.now() - self.rolling_delta
        items = []

        for key, m in self.mem.items():
            M = int(m.get("M", 0))
            times = m.get("proto_times", [])
            active = sum(pd.to_datetime(t) >= cutoff for t in times) if times else 0

            # normalize key -> (poly, cls) for printing
            if key == ("__single__",):
                poly, cls = "All", "Unknown"  # class not tracked, so show *
            elif len(key) == 2:
                poly, cls = key  # (poly, cls)
            elif len(key) == 1:
                # if this model is per-class only, show polygon as All
                if self.per_class_model and not self.per_polygon_model:
                    poly, cls = "All", key[0]  # (cls,)
                else:
                    poly, cls = key[0], "Unknown"  # (poly,)  (no class)
            else:
                poly, cls = "-", "-"

            items.append((str(poly), str(cls), active, M))

        if not items:
            print(f"[PROTO] {self.type} | (empty)")
            return

        # sort: polygon -- class
        items.sort(key=lambda x: (x[0], x[1]))

        parts = [f"{p}/{c} --> {a}/{m}" for p, c, a, m in items]
        print(f"[PROTO] {self.type} | " + ", ".join(parts))
