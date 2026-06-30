"""Per-partition pooled CLIP embedding store.

Persists one mean-pooled, L2-normalized vector per event in npz shards aligned
with `documentedEvents/part_NNNN.csv`. Lets `_CLIPSimilarFinder` skip the
per-session rebuild of the in-memory pooled matrix from the per-crop HDF5
cache (which costs an os.listdir per event + 500K+ HDF5 reads at 100K events).

Layout under `<data_dir>/clip_pooled/`:
  part_0000.npz       — {oids: int64[N], feats: float16[N, D]}
  part_0000.meta.json — {model_name, pretrained, force_modality,
                         preprocess_hash, feature_dim, n_rows}

Older shards are immutable in normal operation; only the partition that
the live pipeline is currently writing into grows. A shard whose meta
doesn't match the active CLIP config is ignored — callers fall back to
the per-crop HDF5 path and re-pool from there.
"""
from __future__ import annotations

import json
import os
import threading
from pathlib import Path

import numpy as np


class ClipPooledShardStore:
    SHARD_GLOB = "part_*.npz"

    def __init__(self, base_dir, model_name, pretrained, force_modality,
                 preprocess_hash, feature_dim=512):
        self.dir = Path(base_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.feature_dim = int(feature_dim)
        self._meta = {
            "model_name": str(model_name),
            "pretrained": str(pretrained),
            "force_modality": str(force_modality) if force_modality is not None else "",
            "preprocess_hash": str(preprocess_hash),
            "feature_dim": self.feature_dim,
        }
        self._lock = threading.Lock()

    def _shard_path(self, pidx: int) -> Path:
        return self.dir / f"part_{int(pidx):04d}.npz"

    def _meta_path(self, pidx: int) -> Path:
        return self.dir / f"part_{int(pidx):04d}.meta.json"

    def _shard_paths(self):
        return sorted(self.dir.glob(self.SHARD_GLOB))

    def _meta_matches(self, meta: dict) -> bool:
        # force_modality intentionally excluded — it only affects text
        # prefixes, not the pooled image features stored here.
        for k in ("model_name", "pretrained", "preprocess_hash"):
            if str(meta.get(k)) != str(self._meta[k]):
                return False
        if int(meta.get("feature_dim", 0)) != self.feature_dim:
            return False
        return True

    def _meta_valid(self, path: Path) -> bool:
        meta_p = path.with_name(path.stem + ".meta.json")
        if not meta_p.exists():
            return False
        try:
            with open(meta_p) as f:
                meta = json.load(f)
        except (OSError, json.JSONDecodeError):
            return False
        return self._meta_matches(meta)

    def _load_one(self, path: Path):
        if not self._meta_valid(path):
            return None, None
        try:
            with np.load(path) as z:
                oids = z["oids"].astype(np.int64, copy=False)
                feats = z["feats"].astype(np.float16, copy=False)
        except (OSError, KeyError, ValueError):
            return None, None
        if oids.shape[0] != feats.shape[0] or feats.shape[1] != self.feature_dim:
            return None, None
        return oids, feats

    def load_all(self):
        """Read every valid shard. Returns (oids, feats) — both empty if none."""
        oids_list, feats_list = [], []
        for p in self._shard_paths():
            o, f = self._load_one(p)
            if o is None:
                continue
            oids_list.append(o)
            feats_list.append(f)
        if not oids_list:
            return (np.empty((0,), dtype=np.int64),
                    np.empty((0, self.feature_dim), dtype=np.float16))
        return np.concatenate(oids_list), np.vstack(feats_list)

    def load_partitions(self, partition_indices):
        """Read only the listed partitions (for future time/zone filtering)."""
        oids_list, feats_list = [], []
        for pidx in sorted(set(int(i) for i in partition_indices)):
            p = self._shard_path(pidx)
            if not p.exists():
                continue
            o, f = self._load_one(p)
            if o is None:
                continue
            oids_list.append(o)
            feats_list.append(f)
        if not oids_list:
            return (np.empty((0,), dtype=np.int64),
                    np.empty((0, self.feature_dim), dtype=np.float16))
        return np.concatenate(oids_list), np.vstack(feats_list)

    def append(self, partition_idx, new_oids, new_feats):
        """Merge `new_oids`/`new_feats` into the partition shard (dedup by oid).

        Writes are atomic via a `.tmp` rename. If the existing shard's meta
        doesn't match the active config, it is treated as empty (overwritten).
        """
        new_oids = np.asarray(new_oids, dtype=np.int64).reshape(-1)
        new_feats = np.asarray(new_feats, dtype=np.float16)
        if new_oids.size == 0:
            return
        if new_feats.ndim != 2 or new_feats.shape[1] != self.feature_dim:
            raise ValueError(
                f"feats shape {new_feats.shape} != (*, {self.feature_dim})"
            )
        if new_feats.shape[0] != new_oids.shape[0]:
            raise ValueError("oids and feats length mismatch")

        with self._lock:
            path = self._shard_path(partition_idx)
            existing_oids, existing_feats = (None, None)
            if path.exists():
                existing_oids, existing_feats = self._load_one(path)
            if existing_oids is None:
                existing_oids = np.empty((0,), dtype=np.int64)
                existing_feats = np.empty((0, self.feature_dim), dtype=np.float16)

            keep = ~np.isin(existing_oids, new_oids)
            oids = np.concatenate([existing_oids[keep], new_oids])
            feats = np.vstack([existing_feats[keep], new_feats])

            tmp = path.with_suffix(".npz.tmp")
            # Pass a file handle so numpy doesn't auto-append ".npz" to the
            # temp filename (it does that for str/Path inputs, which would
            # write to <name>.npz.tmp.npz instead of <name>.npz.tmp).
            with open(tmp, "wb") as fh:
                np.savez(fh, oids=oids, feats=feats)
            os.replace(tmp, path)

            meta_p = self._meta_path(partition_idx)
            meta_tmp = meta_p.with_suffix(".meta.json.tmp")
            payload = dict(self._meta, n_rows=int(len(oids)))
            with open(meta_tmp, "w") as f:
                json.dump(payload, f)
            os.replace(meta_tmp, meta_p)

    def append_grouped(self, oid_to_partition, oids, feats) -> int:
        """Bulk-append, splitting by partition. `oid_to_partition` maps int oid
        → int partition_idx. Returns the count of oids dropped because they
        had no partition mapping."""
        oids = np.asarray(oids, dtype=np.int64).reshape(-1)
        feats = np.asarray(feats, dtype=np.float16)
        if oids.size == 0:
            return 0
        pidx_arr = np.array(
            [oid_to_partition.get(int(o), -1) for o in oids],
            dtype=np.int64,
        )
        valid = pidx_arr >= 0
        n_unmapped = int((~valid).sum())
        if not valid.any():
            return n_unmapped
        oids = oids[valid]
        feats = feats[valid]
        pidx_arr = pidx_arr[valid]
        for pidx in np.unique(pidx_arr):
            sel = pidx_arr == pidx
            self.append(int(pidx), oids[sel], feats[sel])
        return n_unmapped

    def covered_partitions(self):
        """Set of partition indices that currently have a valid shard on disk."""
        out = set()
        for p in self._shard_paths():
            try:
                pidx = int(p.stem.split("_")[-1])
            except ValueError:
                continue
            if self._meta_valid(p):
                out.add(pidx)
        return out
