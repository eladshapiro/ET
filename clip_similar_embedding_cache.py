"""HDF5-backed image-embedding cache for on-demand CLIP similarity search.

Ported from the clip_prompt_tuner branch to support eventsReview.py's
"Prompt Search" feature. Pre-computes CLIP image embeddings per event so
subsequent queries only need a cheap matmul against the pooled matrix.
The cache is keyed on (event_id, frame_file) and survives across runs
when the CLIP model + preprocess haven't changed.
"""
from __future__ import annotations

import hashlib
import os
import re
import threading
from pathlib import Path

import cv2
import h5py
import numpy as np


_KEY_DTYPE = np.dtype([("event_id", "i8"), ("frame_file", "S64")])


def _preprocess_hash(clf) -> str:
    """Stable hash of the CLIP image preprocess. Invalidates cache only when
    the image pipeline actually changes (transform params: size, mean, std).
    Model architecture/weights are tracked separately via model_name/pretrained.
    Prompts, thermal/visible mode, and class_names don't affect image features,
    so they're intentionally excluded."""
    try:
        rep = repr(clf.preprocess)
    except Exception:
        rep = "preprocess-unknown"
    # open_clip's Compose repr embeds bare functions (e.g. _convert_to_rgb)
    # as "<function ... at 0x7f...>"; that address is reassigned every process,
    # so hashing it raw invalidates the cache on every launch. Strip it so the
    # hash tracks only the real pipeline params (size, mean, std, ordering).
    rep = re.sub(r" at 0x[0-9a-fA-F]+", "", rep)
    return hashlib.sha1(rep.encode("utf-8")).hexdigest()


class EmbeddingCache:
    """HDF5 image-embedding cache (float16, L2-normalized)."""

    def __init__(self, h5_path: str | Path, images_dir: str | Path,
                 model_name: str, pretrained: str, force_modality: str | None,
                 preprocess_hash: str, feature_dim: int = 512):
        self.h5_path = str(h5_path)
        self.images_dir = str(images_dir)
        self.feature_dim = feature_dim
        self._lock = threading.Lock()

        Path(self.h5_path).parent.mkdir(parents=True, exist_ok=True)

        for _attempt in range(2):
            new_file = not os.path.exists(self.h5_path)
            self._f = h5py.File(self.h5_path, "a")

            if new_file:
                self._f.create_dataset(
                    "features",
                    shape=(0, feature_dim),
                    maxshape=(None, feature_dim),
                    dtype="float16",
                    chunks=(256, feature_dim),
                )
                self._f.create_dataset(
                    "keys",
                    shape=(0,),
                    maxshape=(None,),
                    dtype=_KEY_DTYPE,
                    chunks=(256,),
                )
                m = self._f["features"].attrs
                m["model_name"] = model_name
                m["pretrained"] = pretrained
                m["preprocess_hash"] = preprocess_hash
                break

            m = self._f["features"].attrs
            if (m.get("model_name") == model_name and
                    m.get("pretrained") == pretrained and
                    m.get("preprocess_hash") == preprocess_hash):
                break

            # Genuine mismatch (e.g. clip_model swapped). Old features have a
            # different meaning/dim, so they're unusable — drop the file and
            # rebuild on the second pass. This used to crash callers.
            self._f.close()
            print(f"[CLIP cache] {self.h5_path} was built with a different "
                  f"CLIP model — rebuilding.")
            os.remove(self.h5_path)
        else:
            raise RuntimeError(
                f"Embedding cache {self.h5_path} could not be initialized."
            )

        # Build in-memory index lazily.
        self._index: dict[tuple[int, str], int] | None = None

    # ------------------------------------------------------------------ utils

    def close(self):
        try:
            self._f.close()
        except Exception:
            pass

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()

    def _build_index(self):
        keys = self._f["keys"][:]
        self._index = {
            (int(row["event_id"]), row["frame_file"].decode("utf-8")): i
            for i, row in enumerate(keys)
        }

    def _ensure_index(self):
        # Rebuild if never built, or if the on-disk key count has grown past
        # what we indexed (e.g. the index was first built against an empty
        # file and later rows were appended without a matching invalidation).
        if self._index is None or len(self._index) != int(self._f["keys"].shape[0]):
            self._build_index()

    def __len__(self):
        return int(self._f["features"].shape[0])

    def event_ids(self) -> list[int]:
        """Sorted unique event IDs currently in the cache."""
        self._ensure_index()
        return sorted({eid for (eid, _) in self._index.keys()})

    # ---------------------------------------------------------- crop picking

    @staticmethod
    def _pick_frame_files(event_dir: str, n_crops: int) -> list[str]:
        try:
            files = sorted(f for f in os.listdir(event_dir) if f.endswith(".jpg"))
        except FileNotFoundError:
            return []
        if not files:
            return []
        if len(files) <= n_crops:
            return files
        idxs = np.linspace(0, len(files) - 1, n_crops).round().astype(int)
        return [files[i] for i in idxs]

    def _load_crop(self, event_id: int, frame_file: str):
        path = os.path.join(self.images_dir, str(event_id), frame_file)
        img = cv2.imread(path)
        if img is None or img.size == 0:
            return None
        return img

    # ----------------------------------------------------------- public API

    def get_or_compute(self, event_ids, clf, n_crops: int = 5,
                       batch_size: int = 256, progress_cb=None,
                       n_loader_workers: int = 8) -> dict[int, np.ndarray]:
        """Return `{event_id: ndarray(k, feature_dim)}` of normalized features.

        Crops already in the cache are reused; the rest are encoded in batches
        through ``clf.model.encode_image``. Image loading + PIL resize is
        parallelized across ``n_loader_workers`` background threads so the
        GPU stays fed. ``progress_cb(done, total)`` is called periodically for
        UI progress bars.
        """
        from concurrent.futures import ThreadPoolExecutor

        import torch
        torch_device = getattr(clf, "device", "cuda")

        self._ensure_index()
        event_ids = [int(e) for e in event_ids]

        # Plan once: pick frame files per event (one listdir each), then reuse
        # the same picks in the post-compute gather pass so we don't pay a
        # second os.listdir per event for large runs.
        picks_by_eid: dict[int, list[str]] = {}
        plan = []   # list of (event_id, frame_file, existing_row_idx_or_None)
        for eid in event_ids:
            event_dir = os.path.join(self.images_dir, str(eid))
            picks = self._pick_frame_files(event_dir, n_crops)
            picks_by_eid[eid] = picks
            for fname in picks:
                idx = self._index.get((eid, fname))
                plan.append((eid, fname, idx))

        # What needs to be computed?
        misses = [(e, f) for (e, f, i) in plan if i is None]
        total = len(misses)
        done = 0

        # Flush to h5 every FLUSH_ROWS encoded vectors to keep peak memory bounded
        # (a full-cache build of ~300k crops used to hold everything in RAM and OOM).
        FLUSH_ROWS = 2048

        if misses:
            with self._lock:
                new_vectors: list = []
                new_keys: list = []

                def _flush():
                    if not new_vectors:
                        return
                    self._append_rows(np.stack(new_vectors), new_keys)
                    new_vectors.clear()
                    new_keys.clear()

                def _load_and_prep(item):
                    eid, fname = item
                    crop = self._load_crop(eid, fname)
                    if crop is None:
                        return (eid, fname, None)
                    try:
                        prepped = clf._preprocess_bgr(crop)
                    except Exception:
                        return (eid, fname, None)
                    return (eid, fname, prepped)

                batch_tensors = []
                batch_meta = []
                # Parallel image-read + preprocess pipeline feeds GPU batches.
                # ``imap`` with a prefetch bound keeps the in-flight prepped-tensor
                # queue short (prior ``pool.map`` eagerly queued every task).
                pool = ThreadPoolExecutor(max_workers=n_loader_workers)
                try:
                    prefetch = max(n_loader_workers * 4, 64)
                    miss_iter = iter(misses)
                    inflight: list = []
                    # Prime the pipeline.
                    for _ in range(prefetch):
                        try:
                            inflight.append(pool.submit(_load_and_prep, next(miss_iter)))
                        except StopIteration:
                            break
                    while inflight:
                        fut = inflight.pop(0)
                        # Refill one slot as we consume one.
                        try:
                            inflight.append(pool.submit(_load_and_prep, next(miss_iter)))
                        except StopIteration:
                            pass
                        eid, fname, prepped = fut.result()
                        if prepped is None:
                            # Unreadable crop: write a zero row so we don't retry.
                            new_vectors.append(np.zeros(self.feature_dim, dtype=np.float16))
                            new_keys.append((eid, fname.encode("utf-8")[:64]))
                            done += 1
                            if progress_cb and done % 64 == 0:
                                progress_cb(done, total)
                            if len(new_vectors) >= FLUSH_ROWS:
                                _flush()
                            continue
                        batch_tensors.append(prepped)
                        batch_meta.append((eid, fname))

                        if len(batch_tensors) >= batch_size:
                            feats = self._encode_batch(clf, batch_tensors, torch_device)
                            for (e2, f2), v in zip(batch_meta, feats):
                                new_vectors.append(v)
                                new_keys.append((e2, f2.encode("utf-8")[:64]))
                            done += len(batch_tensors)
                            batch_tensors = []
                            batch_meta = []
                            if progress_cb:
                                progress_cb(done, total)
                            if len(new_vectors) >= FLUSH_ROWS:
                                _flush()
                finally:
                    pool.shutdown(wait=True)

                if batch_tensors:
                    feats = self._encode_batch(clf, batch_tensors, torch_device)
                    for (e2, f2), v in zip(batch_meta, feats):
                        new_vectors.append(v)
                        new_keys.append((e2, f2.encode("utf-8")[:64]))
                    done += len(batch_tensors)
                    if progress_cb:
                        progress_cb(done, total)

                _flush()
                # Rebuild the in-memory index once, now that all new rows are on disk.
                self._index = None
                self._ensure_index()

        # Gather per-event feature matrices from the cache with ONE bulk h5
        # read instead of per-row indexing (that loop used to dominate round
        # latency when scoring ~66k events per pass).
        per_eid_rows: dict[int, list[int]] = {}
        for eid in event_ids:
            for fname in picks_by_eid.get(eid, ()):
                i = self._index.get((eid, fname))
                if i is not None:
                    per_eid_rows.setdefault(eid, []).append(i)

        flat_rows: list[int] = []
        for eid in event_ids:
            flat_rows.extend(per_eid_rows.get(eid, []))
        if not flat_rows:
            return {}

        flat = np.asarray(flat_rows, dtype=np.int64)
        # h5py fancy indexing requires ascending unique indices for a single
        # slice. Dedup + sort, read, then scatter back to original order.
        unique_sorted, inverse = np.unique(flat, return_inverse=True)
        features_unique = self._f["features"][unique_sorted.tolist()].astype(np.float32)
        features_flat = features_unique[inverse]

        out: dict[int, np.ndarray] = {}
        cursor = 0
        for eid in event_ids:
            n = len(per_eid_rows.get(eid, []))
            if n > 0:
                out[eid] = features_flat[cursor:cursor + n]
                cursor += n
        return out

    @staticmethod
    def _encode_batch(clf, tensors, device) -> list[np.ndarray]:
        import torch
        stack = torch.stack(tensors).to(device)
        with torch.no_grad():
            feats = clf.model.encode_image(stack)
            feats = feats / feats.norm(dim=-1, keepdim=True)
        return [feats[i].cpu().numpy().astype(np.float16) for i in range(feats.shape[0])]

    def _append_rows(self, features: np.ndarray, keys: list[tuple[int, bytes]]):
        """Append a batch of rows to the HDF5 datasets."""
        n_new = features.shape[0]
        feats_ds = self._f["features"]
        keys_ds = self._f["keys"]
        old_n = feats_ds.shape[0]
        feats_ds.resize((old_n + n_new, feats_ds.shape[1]))
        feats_ds[old_n:old_n + n_new] = features
        keys_ds.resize((old_n + n_new,))
        arr = np.zeros(n_new, dtype=_KEY_DTYPE)
        for i, (eid, fname_b) in enumerate(keys):
            arr[i]["event_id"] = eid
            arr[i]["frame_file"] = fname_b
        keys_ds[old_n:old_n + n_new] = arr
        self._f.flush()

