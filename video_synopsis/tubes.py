"""Tube: per-event bundle of per-frame crop references + BBs + timestamps.

A Tube is a *lazy* view over on-disk artifacts. Crop image content is not
loaded until the compositor asks for it.

Source artifacts (per event), under events_root/sensor_<id>/:
  - Events_History_Data/<eventID>.json  (path_history.bbox, path_history.time_stamp, class)
  - Images/<eventID>/image_dims.csv     (per-frame crop dims)
  - Images/<eventID>/<eventID>_<frameID>.jpg  (per-frame RGB crops)

bbox format in path_history: [x1, y1, x2, y2, frameID] in FULL-FRAME raw coords.
time_stamp is Unix epoch (float seconds).
"""

from __future__ import annotations

import json
import os
import pickle
import sqlite3
import time
from dataclasses import dataclass, field
from datetime import datetime
from typing import Dict, Iterable, List, Optional, Set, Tuple


@dataclass
class TubeFrame:
    frame_id: int
    bbox: Tuple[int, int, int, int]   # (x1, y1, x2, y2) in raw full-frame coords
    timestamp: float                   # Unix epoch seconds
    crop_path: str                     # absolute path to the jpg


@dataclass
class Tube:
    sensor_id: int
    event_id: int
    frames: List[TubeFrame]
    class_name: str
    score: Optional[float] = None
    polygon_sig: Optional[str] = None
    mask_source: str = "rect_feather"   # future: "fgmask_npz"

    @property
    def t0_wall(self) -> float:
        return self.frames[0].timestamp

    @property
    def t1_wall(self) -> float:
        return self.frames[-1].timestamp

    @property
    def duration_s(self) -> float:
        return self.t1_wall - self.t0_wall

    @property
    def bbox_union(self) -> Tuple[int, int, int, int]:
        xs1 = min(f.bbox[0] for f in self.frames)
        ys1 = min(f.bbox[1] for f in self.frames)
        xs2 = max(f.bbox[2] for f in self.frames)
        ys2 = max(f.bbox[3] for f in self.frames)
        return (xs1, ys1, xs2, ys2)

    def __len__(self) -> int:
        return len(self.frames)


def _sensor_dir(events_root: str, sensor_id) -> str:
    return os.path.join(events_root, f"sensor_{sensor_id}")


def _event_json_path(events_root: str, sensor_id, event_id) -> str:
    return os.path.join(_sensor_dir(events_root, sensor_id), "Events_History_Data", f"{int(event_id)}.json")


def _images_dir(events_root: str, sensor_id, event_id) -> str:
    return os.path.join(_sensor_dir(events_root, sensor_id), "Images", str(int(event_id)))


def load_tube(events_root: str, sensor_id, event_id) -> Optional[Tube]:
    """Return Tube for (sensor_id, event_id), or None if artifacts missing/empty."""
    json_path = _event_json_path(events_root, sensor_id, event_id)
    images_dir = _images_dir(events_root, sensor_id, event_id)

    if not os.path.exists(json_path) or not os.path.isdir(images_dir):
        return None

    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    ph = data.get("path_history") or {}
    bboxes = ph.get("bbox") or []
    timestamps = ph.get("time_stamp") or []

    if not bboxes or not timestamps:
        return None

    # One listdir per event is cheaper than per-bbox stat; use the set for
    # O(1) membership checks without spamming cv2.imread warnings later.
    try:
        present = set(os.listdir(images_dir))
    except Exception:
        present = set()

    n = min(len(bboxes), len(timestamps))
    frames: List[TubeFrame] = []
    # Ghost frames (yolo_only with inference_freq>1) have a Kalman-predicted
    # bbox but no per-crop JPG — only inference frames get a crop saved. To
    # keep the tube dense and avoid synopsis flicker, carry forward the most
    # recent valid crop_path AND its dims; on ghost frames we only re-center
    # on the Kalman-predicted center. Without this, the compositor would
    # cv2.resize the carried-forward crop into the predicted-bbox shape,
    # which wobbles in size/aspect between detections — objects appeared to
    # twist on every gap frame.
    last_crop_path: Optional[str] = None
    last_dw: Optional[int] = None
    last_dh: Optional[int] = None
    for i in range(n):
        bb = bboxes[i]
        # bb = [x1, y1, x2, y2, frameID]
        if bb is None or len(bb) < 5:
            continue
        x1, y1, x2, y2, fid = int(bb[0]), int(bb[1]), int(bb[2]), int(bb[3]), int(bb[4])
        if x2 <= x1 or y2 <= y1:
            continue
        fname = f"{int(event_id)}_{fid}.jpg"
        if fname in present:
            last_crop_path = os.path.join(images_dir, fname)
            last_dw = x2 - x1
            last_dh = y2 - y1
        elif last_dw is not None and last_dh is not None:
            cx = (x1 + x2) // 2
            cy = (y1 + y2) // 2
            x1 = cx - last_dw // 2
            y1 = cy - last_dh // 2
            x2 = x1 + last_dw
            y2 = y1 + last_dh
        if last_crop_path is None:
            continue
        frames.append(TubeFrame(
            frame_id=fid,
            bbox=(x1, y1, x2, y2),
            timestamp=float(timestamps[i]),
            crop_path=last_crop_path,
        ))

    if not frames:
        return None

    class_name = data.get("class")
    # `class` in the JSON is sometimes a list (per-frame) and sometimes a string
    if isinstance(class_name, list):
        class_name = class_name[0] if class_name else "Unknown"
    if class_name is None:
        class_name = "Unknown"

    score = data.get("class_confidence")
    if isinstance(score, list):
        score = score[0] if score else None

    return Tube(
        sensor_id=int(sensor_id) if str(sensor_id).lstrip("-").isdigit() else sensor_id,
        event_id=int(event_id),
        frames=frames,
        class_name=str(class_name),
        score=float(score) if score is not None else None,
    )


def merge_tubes(
    tubes: List["Tube"],
    *,
    event_id: Optional[int] = None,
    gap_collapse_s: float = 2.0,
) -> Optional["Tube"]:
    """Merge parts of a ReID chain into one Tube.

    Frames are sorted by timestamp. Inter-part gaps longer than
    `gap_collapse_s` are compressed to `gap_collapse_s` so a sparse chain
    doesn't balloon the synopsis duration. Gap collapsing adjusts frame
    timestamps (not wall-clock semantics used for labels — labels still use
    the original timestamp; see below).

    The returned tube's per-frame timestamps are the *collapsed* timestamps
    (used by the scheduler for offset math). The original wall-clock
    timestamps are preserved on a parallel attribute via TubeFrame, but to
    keep the dataclass minimal we carry the original timestamp on the
    frame.timestamp field for labels. Scheduler uses per-frame timestamps
    relative to the tube's t0, so we must pick ONE semantics.

    Chosen: scheduler semantics wins -> timestamps are collapsed. Labels
    will show the (slightly shifted) local time within gap-collapsed
    sections. For non-gap frames this is identical to the original.
    """
    if not tubes:
        return None
    all_frames: List[TubeFrame] = []
    for t in tubes:
        all_frames.extend(t.frames)
    if not all_frames:
        return None
    all_frames.sort(key=lambda f: f.timestamp)

    if gap_collapse_s > 0 and len(all_frames) > 1:
        collapsed: List[TubeFrame] = [all_frames[0]]
        offset = 0.0
        for i in range(1, len(all_frames)):
            prev = all_frames[i - 1]
            cur = all_frames[i]
            gap = cur.timestamp - prev.timestamp
            if gap > gap_collapse_s:
                offset -= (gap - gap_collapse_s)
            collapsed.append(TubeFrame(
                frame_id=cur.frame_id,
                bbox=cur.bbox,
                timestamp=cur.timestamp + offset,
                crop_path=cur.crop_path,
            ))
        all_frames = collapsed

    first = tubes[0]
    return Tube(
        sensor_id=first.sensor_id,
        event_id=int(event_id) if event_id is not None else first.event_id,
        frames=all_frames,
        class_name=first.class_name,
        score=first.score,
    )


# --- persistent tube cache ---------------------------------------------------
# First-run tube loading scans Events_History_Data/*.json + Images/<eid>/ for
# every event in the filter — ~0.4ms per event × 85k events = ~30s. We persist
# {event_id -> pickled Tube} as rows in a sqlite db so subsequent runs only
# read the keys the caller asks about; incremental loads add only events not
# yet in the cache.
#
# Migration: if the legacy `.pkl` exists alongside no `.db`, we deserialize it
# once on first construction and bulk-insert into the new sqlite store, then
# rename the pickle to `.pkl.bak`.

_LOADED_CACHES: "Dict[Tuple[str, int], TubeCache]" = {}


def _rebase_crop_path(crop_path: str, events_root: str, sensor_id) -> str:
    """Resolve a tube frame's `crop_path` against the current `events_root`.

    Older caches stored absolute paths baked in at build time. If the user
    later renamed or moved that folder (e.g. realTime → realTime_36h),
    those absolute paths are now dangling. Both formats are accepted:

      - Already under the current sensor dir → returned unchanged.
      - Absolute path under some OTHER sensor_<id>/ root → strip everything
        up to and including that marker, rejoin under the current root.
      - Relative path → joined with the current events_root.

    Falls through to the original string if no portable suffix is found —
    imread will surface the original error in that case, same as today.
    """
    if not crop_path:
        return crop_path
    cur_sensor_dir = os.path.join(events_root, f"sensor_{sensor_id}")
    if crop_path.startswith(cur_sensor_dir + os.sep):
        return crop_path
    if not os.path.isabs(crop_path):
        return os.path.join(events_root, crop_path)
    marker = f"{os.sep}sensor_{sensor_id}{os.sep}"
    idx = crop_path.find(marker)
    if idx >= 0:
        suffix = crop_path[idx + 1:]  # "sensor_<id>/Images/..."
        return os.path.join(events_root, suffix)
    return crop_path


def _normalize_tube_paths(t: "Tube", events_root: str, sensor_id) -> "Tube":
    """Rebase every frame's crop_path against the current events_root. Mutates
    `t` in place (the in-memory _store entry is the single source of truth)
    and returns it for call-chaining."""
    for f in t.frames:
        f.crop_path = _rebase_crop_path(f.crop_path, events_root, sensor_id)
    return t


def close_stale_caches(current_events_root: str) -> None:
    """Close + drop any shared TubeCache whose events_root differs from the
    one we're about to use. Without this, every folder switch leaks an open
    sqlite connection (and its file lock) for the lifetime of the process."""
    keep = str(current_events_root)
    for key in list(_LOADED_CACHES.keys()):
        if key[0] != keep:
            _LOADED_CACHES.pop(key).close()


class TubeCache:
    # v3 invalidates v2 caches built before the ghost-frame *dims* fix in
    # load_tube: v2 stored ghost frames with the Kalman-predicted bbox (which
    # wobbles in size/aspect), causing the compositor to stretch the carried-
    # forward crop into a twisting shape. v3 keeps the last fresh inference's
    # dims on ghost frames and only updates the bbox center.
    CACHE_FILENAME = "synopsis_tube_cache_v3.db"
    LEGACY_PICKLE_FILENAME = "synopsis_tube_cache.pkl"

    def __init__(self, events_root: str, sensor_id):
        self.events_root = events_root
        self.sensor_id = sensor_id
        data_dir = os.path.join(events_root, f"sensor_{sensor_id}", "Data")
        self._path = os.path.join(data_dir, self.CACHE_FILENAME)
        self._legacy_pickle = os.path.join(data_dir, self.LEGACY_PICKLE_FILENAME)
        # Hot in-memory tubes (decoded). Hits skip the sqlite round-trip.
        self._store: Dict[int, Tube] = {}
        # Pending writes accumulated since last save() — flushed in one tx.
        self._dirty: Dict[int, Tube] = {}
        self._loaded = False
        self._mtime_at_load: float = 0.0
        self._conn: Optional[sqlite3.Connection] = None
        self._row_count: int = 0

    @classmethod
    def shared(cls, events_root: str, sensor_id) -> "TubeCache":
        """Return a process-wide shared, already-loaded TubeCache for this
        (events_root, sensor_id). The first call opens the sqlite db (and
        migrates a legacy pickle if present); subsequent callers reuse the
        same connection and any tubes already pulled into memory.

        If the on-disk db has been replaced since we opened (e.g. another
        process wrote it), discards the cached instance and reopens."""
        key = (str(events_root), int(sensor_id))
        c = _LOADED_CACHES.get(key)
        if c is not None:
            try:
                if os.path.getmtime(c._path) <= c._mtime_at_load:
                    return c
            except OSError:
                return c
        c = cls(events_root, sensor_id).load()
        _LOADED_CACHES[key] = c
        return c

    @property
    def path(self) -> str:
        return self._path

    def __len__(self) -> int:
        # Total persisted rows + dirty inserts not yet flushed.
        return self._row_count + sum(1 for k in self._dirty if k not in self._store)

    # --- internals ---------------------------------------------------------

    def _open_conn(self) -> sqlite3.Connection:
        os.makedirs(os.path.dirname(self._path), exist_ok=True)
        # `check_same_thread=False`: the cache instance is module-memoized
        # (TubeCache.shared / _LOADED_CACHES) and reused across synopsis
        # builds, but each build runs in its own worker thread. Without this,
        # sqlite raises ProgrammingError as soon as the next-build worker
        # touches the connection — which silently drops every NEW OID
        # (the ones not already cached in _store from the previous build),
        # leaving fresh events invisible in the synopsis.
        # Safe here: builds run sequentially, never concurrent.
        conn = sqlite3.connect(self._path, timeout=10.0, check_same_thread=False)
        conn.execute(
            "CREATE TABLE IF NOT EXISTS tubes ("
            "event_id INTEGER PRIMARY KEY, data BLOB NOT NULL)"
        )
        # Bulk reads + writes are the hot path; turn off sync for speed.
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
        return conn

    def _migrate_pickle_if_needed(self) -> None:
        if os.path.isfile(self._path):
            return
        if not os.path.isfile(self._legacy_pickle):
            return
        t0 = time.perf_counter()
        try:
            with open(self._legacy_pickle, "rb") as f:
                data = pickle.load(f)
        except Exception as e:
            print(f"[TubeCache] legacy pickle load failed ({e!r}); skipping migration")
            return
        if not isinstance(data, dict):
            return
        items = [(int(k), pickle.dumps(v, protocol=pickle.HIGHEST_PROTOCOL))
                 for k, v in data.items() if isinstance(v, Tube)]
        conn = self._open_conn()
        try:
            with conn:
                conn.executemany("INSERT OR REPLACE INTO tubes VALUES (?,?)", items)
        finally:
            conn.close()
        try:
            os.replace(self._legacy_pickle, self._legacy_pickle + ".bak")
        except OSError:
            pass
        print(f"[TubeCache] migrated {len(items)} tubes pkl→sqlite "
              f"in {time.perf_counter()-t0:.1f}s; pickle renamed to .pkl.bak")

    # --- public API --------------------------------------------------------

    def load(self) -> "TubeCache":
        if self._loaded:
            return self
        self._loaded = True
        self._migrate_pickle_if_needed()
        if not os.path.isfile(self._path):
            self._row_count = 0
            return self
        self._mtime_at_load = os.path.getmtime(self._path)
        self._conn = self._open_conn()
        cur = self._conn.execute("SELECT COUNT(*) FROM tubes")
        self._row_count = int(cur.fetchone()[0])
        return self

    def close(self) -> None:
        if self._conn is not None:
            try:
                self._conn.close()
            except Exception:
                pass
            self._conn = None
        self._store.clear()
        self._dirty.clear()
        self._loaded = False

    def save(self) -> None:
        if not self._dirty:
            return
        if self._conn is None:
            self._conn = self._open_conn()
        items = [(int(eid), pickle.dumps(t, protocol=pickle.HIGHEST_PROTOCOL))
                 for eid, t in self._dirty.items()]
        try:
            with self._conn:
                self._conn.executemany("INSERT OR REPLACE INTO tubes VALUES (?,?)", items)
            self._dirty.clear()
            cur = self._conn.execute("SELECT COUNT(*) FROM tubes")
            self._row_count = int(cur.fetchone()[0])
            try:
                self._mtime_at_load = os.path.getmtime(self._path)
            except OSError:
                pass
        except Exception as e:
            print(f"[TubeCache] failed to save {self._path!r}: {e!r}")

    def warm(self, event_ids: Iterable[int]) -> None:
        """Batch-fetch the given event_ids from sqlite into the in-memory
        store. Skips ids already present in memory. Cuts per-id query
        overhead from N round-trips down to N/CHUNK."""
        if self._conn is None:
            return
        needed: List[int] = []
        seen: Set[int] = set()
        for eid in event_ids:
            try:
                k = int(eid)
            except (TypeError, ValueError):
                continue
            if k in seen or k in self._store:
                continue
            seen.add(k)
            needed.append(k)
        if not needed:
            return
        # SQLite's default SQLITE_MAX_VARIABLE_NUMBER is 999 (older builds);
        # 32k on modern builds. 500 is a safe chunk that's still efficient.
        CHUNK = 500
        for i in range(0, len(needed), CHUNK):
            batch = needed[i:i + CHUNK]
            placeholders = ",".join("?" * len(batch))
            cur = self._conn.execute(
                f"SELECT event_id, data FROM tubes WHERE event_id IN ({placeholders})",
                batch,
            )
            for eid, blob in cur:
                try:
                    t = pickle.loads(blob)
                except Exception:
                    continue
                if isinstance(t, Tube):
                    self._store[int(eid)] = _normalize_tube_paths(
                        t, self.events_root, self.sensor_id)

    def get(self, event_id: int) -> Optional[Tube]:
        eid = int(event_id)
        t = self._store.get(eid)
        if t is not None:
            return t
        if self._conn is None:
            return None
        cur = self._conn.execute(
            "SELECT data FROM tubes WHERE event_id=?", (eid,)
        )
        row = cur.fetchone()
        if row is None:
            return None
        try:
            t = pickle.loads(row[0])
        except Exception:
            return None
        if isinstance(t, Tube):
            _normalize_tube_paths(t, self.events_root, self.sensor_id)
            self._store[eid] = t
            return t
        return None

    def get_or_load(self, event_id: int) -> Optional[Tube]:
        eid = int(event_id)
        t = self.get(eid)
        if t is not None:
            return t
        t = load_tube(self.events_root, self.sensor_id, eid)
        if t is not None:
            self._store[eid] = t
            self._dirty[eid] = t
        return t
