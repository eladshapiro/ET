"""One-shot migration: pool the per-crop HDF5 cache into per-partition shards.

Reads `<data_dir>/clip_similar_embeddings.h5` (built by
`clip_similar_embedding_cache.EmbeddingCache`), groups rows by event_id,
mean-pools + L2-normalizes, then writes one npz per `documentedEvents/
part_NNNN.csv` partition under `<data_dir>/clip_pooled/`. CPU only —
no CLIP model is loaded, no crops are re-encoded.

Usage:
    python consolidate_clip_pooled.py                      # all sensors
    python consolidate_clip_pooled.py --data-dir <path>    # single dir
    python consolidate_clip_pooled.py --sensor 0           # single sensor

After this runs, `_CLIPSimilarFinder._build_all_features` will load shards
on first prompt search instead of re-pooling 100K+ events from the H5.
"""
from __future__ import annotations

import argparse
import glob
import os
import sys
import time
from pathlib import Path

import numpy as np

from clip_pooled_shard_store import ClipPooledShardStore
from display_utils import load_events_csv_partitioned


def _find_data_dirs(base_path: str) -> list[str]:
    pattern = os.path.join(base_path, "outResults", "realTime", "sensor_*", "Data")
    return sorted(glob.glob(pattern))


def _load_oid_to_partition(data_dir: str) -> dict[int, int]:
    """Map Object ID -> partition idx via the standard event-CSV loader."""
    df, _, _ = load_events_csv_partitioned(data_dir, usecols=["Object ID"])
    if df is None or df.empty or "_partition_idx" not in df.columns:
        return {}
    return dict(zip(df["Object ID"].astype(np.int64).values,
                    df["_partition_idx"].astype(np.int64).values))


def _pool_h5(h5_path: str):
    """Stream the H5 once, pool per event_id. Returns (oids, feats, meta)."""
    import h5py

    with h5py.File(h5_path, "r") as f:
        feats_ds = f["features"]
        keys_ds = f["keys"]
        n = feats_ds.shape[0]
        feature_dim = int(feats_ds.shape[1])
        attrs = feats_ds.attrs
        meta = {
            "model_name": str(attrs.get("model_name", "")),
            "pretrained": str(attrs.get("pretrained", "")),
            "force_modality": str(attrs.get("force_modality", "")),
            "preprocess_hash": str(attrs.get("preprocess_hash", "")),
            "feature_dim": feature_dim,
        }
        if n == 0:
            return (np.empty((0,), dtype=np.int64),
                    np.empty((0, feature_dim), dtype=np.float16),
                    meta)

        keys = keys_ds[:]
        event_ids = keys["event_id"].astype(np.int64)

        # Bulk-read all features into RAM (fp16, ~1KB per row → 250MB at 250K).
        # Then group-mean by event_id without a Python loop.
        feats = feats_ds[:].astype(np.float32)

    order = np.argsort(event_ids, kind="stable")
    eids_sorted = event_ids[order]
    feats_sorted = feats[order]

    unique_eids, starts, counts = np.unique(
        eids_sorted, return_index=True, return_counts=True)

    # Vectorized group-mean: reduceat sums each event's contiguous run; then
    # divide by counts. ~100x faster than a Python loop over unique events.
    sums = np.add.reduceat(feats_sorted, starts, axis=0)
    pooled = sums / counts[:, None]

    norms = np.linalg.norm(pooled, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    pooled /= norms

    return unique_eids.astype(np.int64), pooled.astype(np.float16), meta


def consolidate(data_dir: str) -> bool:
    h5_path = os.path.join(data_dir, "clip_similar_embeddings.h5")
    if not os.path.exists(h5_path):
        print(f"  [skip] no H5 cache at {h5_path}")
        return False

    print(f"  reading H5 ({os.path.getsize(h5_path) / 1e6:.0f} MB)...", flush=True)
    t0 = time.perf_counter()
    oids, feats, meta = _pool_h5(h5_path)
    print(f"  pooled {len(oids)} events in {time.perf_counter() - t0:.1f}s",
          flush=True)
    if not len(oids):
        return False

    if not meta["preprocess_hash"]:
        print("  [warn] H5 missing preprocess_hash attr — shards will not "
              "match the live config and will be ignored. Re-run after "
              "opening Prompt Search once so the cache is rebuilt.")

    print("  loading partition map from documentedEvents...", flush=True)
    oid_to_pidx = _load_oid_to_partition(data_dir)
    if not oid_to_pidx:
        print(f"  [skip] no documentedEvents under {data_dir}")
        return False

    store = ClipPooledShardStore(
        base_dir=os.path.join(data_dir, "clip_pooled"),
        model_name=meta["model_name"],
        pretrained=meta["pretrained"],
        force_modality=meta["force_modality"],
        preprocess_hash=meta["preprocess_hash"],
        feature_dim=meta["feature_dim"],
    )

    t0 = time.perf_counter()
    n_unmapped = store.append_grouped(oid_to_pidx, oids, feats)
    n_partitions = len(store.covered_partitions())
    print(f"  wrote {n_partitions} shard(s) in "
          f"{time.perf_counter() - t0:.1f}s", flush=True)

    if n_unmapped:
        print(f"  [info] {n_unmapped} pooled events had no partition match "
              "(deleted from documentedEvents?) — dropped from shards.")
    return True


def _read_base_path() -> str:
    here = os.path.dirname(os.path.abspath(__file__))
    bp_file = os.path.join(here, "basePath.txt")
    if os.path.exists(bp_file):
        with open(bp_file) as f:
            return f.read().strip()
    return os.path.join(here, "outResults")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", help="Specific Data/ folder to migrate")
    p.add_argument("--sensor", type=int,
                   help="Sensor id (resolved against basePath.txt)")
    args = p.parse_args(argv)

    if args.data_dir:
        targets = [args.data_dir]
    elif args.sensor is not None:
        base = _read_base_path()
        targets = [os.path.join(base, "outResults", "realTime",
                                f"sensor_{args.sensor}", "Data")]
    else:
        base = _read_base_path()
        targets = _find_data_dirs(base)

    if not targets:
        print("No data directories found.")
        return 1

    any_done = False
    for d in targets:
        print(f"=== {d}")
        if not os.path.isdir(d):
            print("  [skip] not a directory")
            continue
        try:
            if consolidate(d):
                any_done = True
        except Exception as exc:
            print(f"  [error] {exc}")

    return 0 if any_done else 1


if __name__ == "__main__":
    sys.exit(main())
