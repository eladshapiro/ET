"""ReID real-time alerts.

Persistence + runtime matcher for user-defined "person of interest" galleries.
Created/edited from eventsReview.py; consumed by every per-sensor videoPipeline.
File lives at <basePath>/outResults/realTime/reid_alerts.pkl (shared, atomic).

Schema (version 1):
    {
        "version": 1,
        "alerts": [
            {
                "alert_id": str,                # uuid4 hex
                "name": str,
                "threshold": float,             # cosine sim
                "silenced": bool,
                "created": float,               # unix ts
                "modified": float,
                "source_events": [
                    {"sensor_id": int, "object_id": int}, ...
                ],
                "gallery": {
                    int(object_id): np.ndarray (Nv, D) float32,  # L2-normalized
                    ...
                },
            },
            ...
        ],
    }
"""

import os
import pickle
import time
import uuid

import numpy as np


# ── persistence ──────────────────────────────────────────────────────────────

_EMPTY = {"version": 1, "alerts": []}


def format_hits(hits):
    """Render {alert_id: {'name', 'score'}} as the canonical CSV cell string
    'name:score;name:score'. eventsReview parses the column with this layout."""
    return ';'.join(f"{h['name']}:{h['score']:.3f}" for h in hits.values())


def make_alert(name, threshold, source_events, gallery):
    """Build a fresh alert record. `gallery` is dict[oid -> (Nv, D) float32]."""
    now = time.time()
    return {
        "alert_id": uuid.uuid4().hex,
        "name": str(name),
        "threshold": float(threshold),
        "silenced": False,
        "created": now,
        "modified": now,
        "source_events": list(source_events),
        "gallery": dict(gallery),
    }


class ReIDAlertStore:
    """Atomic load/save for the shared alerts pickle."""

    @staticmethod
    def load(path):
        if not os.path.exists(path):
            return {"version": 1, "alerts": []}
        try:
            with open(path, "rb") as f:
                data = pickle.load(f)
        except Exception as e:
            print(f"[reid_alerts] failed to read {path}: {e!r} — returning empty store")
            return {"version": 1, "alerts": []}
        if not isinstance(data, dict) or "alerts" not in data:
            return {"version": 1, "alerts": []}
        return data

    @staticmethod
    def save(path, data):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        tmp = path + ".tmp"
        with open(tmp, "wb") as f:
            pickle.dump(data, f, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(tmp, path)


# ── runtime matcher ──────────────────────────────────────────────────────────


class ReIDAlertManager:
    """Pipeline-side matcher with mtime-based reload.

    Build the gallery into a single (G, D) matrix for fast matmul, plus a
    parallel int array mapping each row to its alert index. Silenced alerts are
    kept in the matrix — the pipeline still records the match (for the CSV
    column) but suppresses display + console output.
    """

    def __init__(self, path, reid_min_inference_frames):
        self.path = path
        self.reid_min_inference_frames = int(reid_min_inference_frames)
        self._mtime = (-1, -1)           # (st_mtime_ns, st_size)
        self.alerts = []                 # list of meta dicts (no gallery vectors)
        self.gallery_matrix = None       # (G, D) float32 or None
        self.alert_owner = None          # (G,) int32 or None

    # ----- reload -----

    def maybe_reload(self):
        """Cheap stat poll. Reloads + rebuilds caches when the file changes.
        Uses ns-precision mtime + file size to defeat coarse timestamp ties."""
        try:
            st = os.stat(self.path)
            sig = (st.st_mtime_ns, st.st_size)
        except OSError:
            sig = (0, 0)
        if sig == self._mtime:
            return False
        self._mtime = sig
        self._rebuild_from_disk()
        return True

    def _rebuild_from_disk(self):
        data = ReIDAlertStore.load(self.path) if os.path.exists(self.path) else _EMPTY
        alerts_raw = data.get("alerts", [])

        meta = []
        rows = []
        owner = []
        for idx, a in enumerate(alerts_raw):
            gal = a.get("gallery", {}) or {}
            took = 0
            for _oid, mat in gal.items():
                if mat is None:
                    continue
                arr = np.asarray(mat, dtype=np.float32)
                if arr.ndim != 2 or arr.shape[0] == 0:
                    continue
                rows.append(arr)
                owner.append(np.full(arr.shape[0], idx, dtype=np.int32))
                took += arr.shape[0]
            if took == 0:
                # Alert with no usable views — skip but keep id for the dropdown side;
                # for matcher purposes it can't fire.
                continue
            meta.append({
                "alert_id": a.get("alert_id", ""),
                "name": a.get("name", ""),
                "threshold": float(a.get("threshold", 0.7)),
                "silenced": bool(a.get("silenced", False)),
            })

        if rows:
            self.gallery_matrix = np.vstack(rows).astype(np.float32, copy=False)
            self.alert_owner = np.concatenate(owner).astype(np.int32, copy=False)
        else:
            self.gallery_matrix = None
            self.alert_owner = None
        self.alerts = meta

        # Reindex owner: above we used the position in alerts_raw, but `meta` may
        # be shorter (skipped empty alerts). Remap.
        if self.alert_owner is not None and len(meta) != len(alerts_raw):
            old_to_new = {}
            cursor = 0
            for old_idx, a in enumerate(alerts_raw):
                gal = a.get("gallery", {}) or {}
                if any((np.asarray(m).ndim == 2 and np.asarray(m).shape[0] > 0)
                       for m in gal.values() if m is not None):
                    old_to_new[old_idx] = cursor
                    cursor += 1
            remapped = np.array([old_to_new[i] for i in self.alert_owner.tolist()], dtype=np.int32)
            self.alert_owner = remapped

    # ----- match -----

    def match(self, view_slots, n_inference):
        """Return [(alert_idx, score), ...] for each alert that fires.

        view_slots: iterable of (D,) L2-normalized float vectors.
        n_inference: int — the live track's inference-frame count.
        """
        if self.gallery_matrix is None or not self.alerts:
            return []
        if n_inference < self.reid_min_inference_frames:
            return []
        if not view_slots:
            return []

        Q = np.stack([np.asarray(v, dtype=np.float32) for v in view_slots], axis=0)
        if Q.shape[1] != self.gallery_matrix.shape[1]:
            return []  # dim mismatch — schema drift; ignore quietly

        # cosine sim (vectors are L2-normalized on both sides)
        S = Q @ self.gallery_matrix.T  # (K, G)

        out = []
        # per-alert max sim across all (query view, gallery view) pairs
        for ai, meta in enumerate(self.alerts):
            mask = self.alert_owner == ai
            if not mask.any():
                continue
            score = float(S[:, mask].max())
            if score >= meta["threshold"]:
                out.append((ai, score))
        return out
