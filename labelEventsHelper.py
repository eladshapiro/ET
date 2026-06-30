import os
import re
import cv2 as cv
import json
import bisect
import numpy as np
import pandas as pd
import math

import glob

USE_IMAGES_THUMBS = True
IMAGES_DIR = None
_THUMB_INDEX_CACHE = {}   # obj_id -> list[(fid:int, path:str)]
THUMB_SIZE = (192, 192)

def init_images_thumbs(sensor_dir: str):
    """
    Call once when sensor changes / results dir changes.
    Checks existence of Images/ ONCE and sets a flag.
    """
    global USE_IMAGES_THUMBS, IMAGES_DIR, _THUMB_INDEX_CACHE

    IMAGES_DIR = os.path.join(sensor_dir, "Images")  # capital I
    USE_IMAGES_THUMBS = os.path.isdir(IMAGES_DIR)    # check ONCE
    _THUMB_INDEX_CACHE.clear()



def _build_thumb_index_for_object(obj_id: int):
    """
    Build list[(fid, path)] for Images/<obj_id>/*.jpg/png.
    We accept many filename styles:
      - 123_456.jpg
      - frame_456.jpg
      - 456.jpg
      - img_2025-..._456.png
    Rule:
      - If filename contains 'fid' or 'frame', we try to use the number after it.
      - Else we use the LAST integer found in the filename.
    """
    if not USE_IMAGES_THUMBS or IMAGES_DIR is None:
        return []

    obj_id = int(obj_id)
    obj_dir = os.path.join(IMAGES_DIR, str(obj_id))
    if not os.path.isdir(obj_dir):
        return []

    items = []
    patterns = (
        glob.glob(os.path.join(obj_dir, "*.jpg")) +
        glob.glob(os.path.join(obj_dir, "*.jpeg")) +
        glob.glob(os.path.join(obj_dir, "*.png"))
    )

    for p in patterns:
        base = os.path.basename(p)

        fid = None

        # Prefer explicit tokens like fid_123 / frame123 / frame_123
        m = re.search(r"(?:fid|frame)[^\d]*(\d+)", base, flags=re.IGNORECASE)
        if m:
            fid = int(m.group(1))
        else:
            # fallback: last integer group in the filename
            nums = re.findall(r"(\d+)", base)
            if nums:
                fid = int(nums[-1])

        if fid is None:
            continue

        items.append((fid, p))

    items.sort(key=lambda t: t[0])

    # de-dup by fid (keep first)
    dedup = []
    seen = set()
    for fid, p in items:
        if fid in seen:
            continue
        seen.add(fid)
        dedup.append((fid, p))

    return dedup

def get_thumb_from_images(obj_id: int, fid: int, out_size=THUMB_SIZE):
    """
    Returns BGR thumb (resized to out_size) or None.

    Falls back to the nearest *prior* inference-frame thumb when no exact
    match exists for `fid`. With yolo_inference_frequency>1 the dense
    bbox path includes Kalman-predicted ghost frames that have no per-crop
    JPG; carrying forward keeps the thumbnail visible during wheel-scan.
    """
    if not USE_IMAGES_THUMBS:
        return None

    obj_id = int(obj_id)
    fid = int(fid)

    if obj_id not in _THUMB_INDEX_CACHE:
        _THUMB_INDEX_CACHE[obj_id] = _build_thumb_index_for_object(obj_id)

    idx = _THUMB_INDEX_CACHE.get(obj_id, [])
    if not idx:
        return None

    # idx is sorted by fid; pick the latest entry with f <= fid.
    best_p = None
    for f, p in idx:
        if f > fid:
            break
        best_p = p

    if best_p is None:
        return None
    img = cv.imread(best_p, cv.IMREAD_COLOR)
    if img is None:
        return None
    return cv.resize(img, out_size, interpolation=cv.INTER_AREA)


def get_representative_thumb(obj_id: int, out_size=THUMB_SIZE):
    """Return a representative crop image (BGR) for the event, or None.
    Picks the middle available frame from the Images/ directory."""
    if not USE_IMAGES_THUMBS:
        return None
    obj_id = int(obj_id)
    if obj_id not in _THUMB_INDEX_CACHE:
        _THUMB_INDEX_CACHE[obj_id] = _build_thumb_index_for_object(obj_id)
    idx = _THUMB_INDEX_CACHE.get(obj_id, [])
    if not idx:
        return None
    mid = len(idx) // 2
    _, p = idx[mid]
    img = cv.imread(p, cv.IMREAD_COLOR)
    if img is None:
        return None
    return cv.resize(img, out_size, interpolation=cv.INTER_AREA)


def _parse_clip_ids(cell):
    """cell can be '[1,2,3]' or list. Return list[int]."""
    if cell is None or cell == "" or (isinstance(cell, float) and np.isnan(cell)):
        return []
    try:
        if isinstance(cell, str):
            v = json.loads(cell)
        else:
            v = cell
        if isinstance(v, list):
            return [int(x) for x in v]
    except Exception:
        pass
    return []

class VirtualClipCapture:
    """
    Virtual capture backed by multiple back-to-back clips.
    Each clip has sidecar: clip_<id>.mp4.json containing startFrame/endFrame (global frame ids).
    """
    def __init__(self, clips_dir, clip_ids):
        self.clips_dir = clips_dir
        self.clip_ids = [int(x) for x in clip_ids]
        self._ranges = []   # {id, mp4, json, start, end, nframes}
        self._starts = []   # list of startFrame for bisect
        self._cap = None
        self._cur_clip_i = None
        self._global_fid = None
        self._fps = None
        self._frame_size = None
        self._load_ranges()
        if self._ranges:
            self.seek_global(self._ranges[0]["start"])

    def _load_ranges(self):
        ranges = []
        for cid in self.clip_ids:
            mp4 = os.path.join(self.clips_dir, f"clip_{cid:08d}.mp4")
            js  = mp4 + ".json"  # clip_123.mp4.json
            if not os.path.exists(mp4) or not os.path.exists(js):
                continue
            try:
                with open(js, "r") as f:
                    meta = json.load(f)
                start = int(meta["startFrame"])
                end   = int(meta["endFrame"])
            except Exception:
                continue
            ranges.append({"id": cid, "mp4": mp4, "json": js, "start": start, "end": end})

        ranges.sort(key=lambda r: r["start"])

        # grab fps/size from first clip and KEEP it open so the first read()
        # doesn't have to re-open the same MP4 (~15 ms saved per playback).
        if ranges:
            cap0 = cv.VideoCapture(ranges[0]["mp4"])
            if cap0.isOpened():
                fps = cap0.get(cv.CAP_PROP_FPS)
                if fps and fps > 0:
                    self._fps = float(fps)
                w = int(cap0.get(cv.CAP_PROP_FRAME_WIDTH))
                h = int(cap0.get(cv.CAP_PROP_FRAME_HEIGHT))
                if w > 0 and h > 0:
                    self._frame_size = (w, h)
                self._cap = cap0
                self._cur_clip_i = 0
            else:
                cap0.release()

        for r in ranges:
            r["nframes"] = max(0, r["end"] - r["start"] + 1)

        self._ranges = ranges
        self._starts = [r["start"] for r in ranges]

    def isOpened(self):
        return bool(self._ranges)

    def release(self):
        if self._cap is not None:
            self._cap.release()
        self._cap = None
        self._cur_clip_i = None

    def get_fps(self, default=25.0):
        return self._fps if self._fps is not None else default

    def get_total_frames(self):
        return sum(r["nframes"] for r in self._ranges) if self._ranges else 0

    def get_global_bounds(self):
        if not self._ranges:
            return (0, -1)
        return (self._ranges[0]["start"], self._ranges[-1]["end"])

    def _open_clip_index(self, i):
        if i is None or i < 0 or i >= len(self._ranges):
            return False
        if self._cur_clip_i == i and self._cap is not None and self._cap.isOpened():
            return True
        if self._cap is not None:
            self._cap.release()
        self._cap = cv.VideoCapture(self._ranges[i]["mp4"])
        if not self._cap.isOpened():
            self._cap = None
            return False
        self._cur_clip_i = i
        return True

    def _find_clip_for_fid(self, fid):
        i = bisect.bisect_right(self._starts, fid) - 1
        if i < 0:
            return None
        r = self._ranges[i]
        if fid > r["end"]:
            return None
        return i

    def seek_global(self, fid):
        if not self._ranges:
            return False
        lo, hi = self.get_global_bounds()
        fid = max(lo, min(hi, int(fid)))

        i = self._find_clip_for_fid(fid)
        if i is None:
            return False
        if not self._open_clip_index(i):
            return False

        r = self._ranges[i]
        local_idx = int(fid - r["start"])
        self._cap.set(cv.CAP_PROP_POS_FRAMES, local_idx)
        self._global_fid = int(fid)
        return True

    def tell_global(self):
        return self._global_fid

    def read(self):
        if not self._ranges:
            return False, None
        if self._global_fid is None:
            self.seek_global(self._ranges[0]["start"])

        i = self._find_clip_for_fid(self._global_fid)
        if i is None:
            return False, None
        if not self._open_clip_index(i):
            return False, None

        r = self._ranges[i]
        expected_local = int(self._global_fid - r["start"])
        pos = int(self._cap.get(cv.CAP_PROP_POS_FRAMES))
        if abs(pos - expected_local) > 2:
            self._cap.set(cv.CAP_PROP_POS_FRAMES, expected_local)

        ret, frame = self._cap.read()
        if not ret:
            if i + 1 < len(self._ranges):
                next_start = self._ranges[i + 1]["start"]
                if self.seek_global(next_start):
                    return self.read()
            return False, None

        self._global_fid += 1
        return True, frame


def _get_event_clip_ids(df: pd.DataFrame, objectID: int, fallback_clip_id: int):
    """
    Best-effort: if df has 'Video Clips' column -> use it.
    Else: use [fallback_clip_id] (your current single-clip behavior).

    Uses cached attrs dicts `_oid_to_iloc` + `_video_clips_arr` for O(1) access
    instead of scanning the Object ID column or going through `df.iat`.
    """
    try:
        if "Video Clips" in df.columns:
            cell = None
            _map = df.attrs.get('_oid_to_iloc') if hasattr(df, 'attrs') else None
            _vc_arr = df.attrs.get('_video_clips_arr') if hasattr(df, 'attrs') else None
            if _map is not None and _vc_arr is not None:
                _i = _map.get(int(objectID))
                if _i is not None:
                    cell = _vc_arr[_i]
            elif _map is not None:
                _i = _map.get(int(objectID))
                if _i is not None:
                    cell = df.iat[_i, df.columns.get_loc("Video Clips")]
            else:
                row = df.loc[df["Object ID"] == objectID]
                if not row.empty:
                    cell = row.iloc[0]["Video Clips"]
            if cell is not None:
                ids = _parse_clip_ids(cell)
                if ids:
                    return ids
    except Exception:
        pass
    return [int(fallback_clip_id)]


def draw_text_bg(img, text, org, font, scale, color,
                 thickness=1, bg_color=(0, 0, 0), alpha=0.5, pad=2):
    """
    Draw text with a semi-transparent background.
    org = (x, y) baseline-left of text
    """
    (w, h), baseline = cv.getTextSize(text, font, scale, thickness)
    x, y = org

    # Rectangle coords
    x1 = x - pad
    y1 = y - h - pad
    x2 = x + w + pad
    y2 = y + baseline + pad

    # Clip to image
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(img.shape[1], x2), min(img.shape[0], y2)

    # Overlay
    overlay = img.copy()
    cv.rectangle(overlay, (x1, y1), (x2, y2), bg_color, -1)

    # Blend
    cv.addWeighted(overlay, alpha, img, 1 - alpha, 0, img)

    # Text
    cv.putText(img, text, org, font, scale, color, thickness, cv.LINE_AA)

def prune_path_after_seek(path_mapping, cur_fid):
    # remove points that are "ahead" of the current displayed fid
    for fid in list(path_mapping.keys()):
        if fid > cur_fid:
            del path_mapping[fid]

def list_sensor_ids(results_dir: str):
    """
    Scan results_dir for folders like:
      sensor_0, sensor_1, sensor_12 ...
    Return sorted list of ints.
    """
    if not results_dir or not os.path.isdir(results_dir):
        return []

    ids = []
    for name in os.listdir(results_dir):
        m = re.match(r"^sensor_(\d+)$", name)
        if not m:
            continue
        full = os.path.join(results_dir, name)
        if os.path.isdir(full):
            ids.append(int(m.group(1)))

    return sorted(ids)


def scale_xyxy(x1, y1, x2, y2, src_wh, dst_wh):
    sw, sh = src_wh
    dw, dh = dst_wh
    sx = dw / float(sw)
    sy = dh / float(sh)

    x1 = int(round(x1 * sx)); x2 = int(round(x2 * sx))
    y1 = int(round(y1 * sy)); y2 = int(round(y2 * sy))

    # clamp
    x1 = max(0, min(dw - 1, x1))
    x2 = max(0, min(dw - 1, x2))
    y1 = max(0, min(dh - 1, y1))
    y2 = max(0, min(dh - 1, y2))
    return x1, y1, x2, y2

def verify_event_playback_ranges_for_sensor(
    df,
    video_clips_dir,
    events_json_dir,
    *,
    object_id_col="Object ID",
    clips_col="Video Clips",
    clip_sidecar_pattern="clip_{clip_id:08d}.mp4.json",
    event_json_exts=(".json", ""),   # try <id>.json then <id>
    allow_missing_video_clips_col=False,
    sensor_id=None,
    verbose=True,
    max_print=25,
):
    """
    Run after loading sensor data (df + VIDEO_DIR + JSON_DIR).

    Verifies that each event's playbackStartFrame/playbackEndFrame (from Events_History_Data/<ObjectID>.json)
    is within the global [min(startFrame), max(endFrame)] covered by the clips listed in df[clips_col].

    Expects:
      - Event JSON: <events_json_dir>/<object_id>.json  (or without extension)
        containing: playbackStartFrame, playbackEndFrame
      - Clip sidecar JSON: <video_clips_dir>/clip_<id>.mp4.json
        containing: startFrame, endFrame

    Returns:
      issues: list[dict] with details for missing data / mismatches.
    """

    def _is_nan(x):
        return x is None or (isinstance(x, float) and math.isnan(x))

    def _as_int(x):
        try:
            return int(x)
        except Exception:
            return None

    def _parse_clip_ids(cell):
        """Cell can be list, tuple, '1,2,3', '[1,2,3]', '1 2 3', etc."""
        if _is_nan(cell) or cell == "":
            return []
        if isinstance(cell, (list, tuple)):
            out = []
            for v in cell:
                iv = _as_int(v)
                if iv is not None:
                    out.append(iv)
            return out

        s = str(cell).strip()
        if not s:
            return []

        # Try JSON list first
        try:
            v = json.loads(s)
            if isinstance(v, list):
                out = []
                for it in v:
                    iv = _as_int(it)
                    if iv is not None:
                        out.append(iv)
                return out
        except Exception:
            pass

        # Fallback: extract ints from string
        nums = re.findall(r"\d+", s)
        return [int(n) for n in nums] if nums else []

    def _event_json_path(object_id):
        oid = str(object_id)
        for ext in event_json_exts:
            p = os.path.join(events_json_dir, oid + ext)
            if os.path.exists(p):
                return p
        return None

    def _clip_sidecar_path(clip_id):
        return os.path.join(video_clips_dir, clip_sidecar_pattern.format(clip_id=int(clip_id)))

    def _read_json(path):
        with open(path, "r") as f:
            return json.load(f)

    issues = []

    if df is None or len(df) == 0:
        return issues

    if not os.path.isdir(video_clips_dir):
        issues.append({
            "type": "bad_video_dir",
            "video_clips_dir": video_clips_dir,
        })
        if verbose:
            print(f"[verify] ERROR: video_clips_dir not found: {video_clips_dir}")
        return issues

    if not os.path.isdir(events_json_dir):
        issues.append({
            "type": "bad_events_json_dir",
            "events_json_dir": events_json_dir,
        })
        if verbose:
            print(f"[verify] ERROR: events_json_dir not found: {events_json_dir}")
        return issues

    if clips_col not in df.columns:
        if allow_missing_video_clips_col:
            if verbose:
                print(f"[verify] WARNING: df missing '{clips_col}' column; skipping clip-range checks.")
            return issues
        else:
            issues.append({
                "type": "missing_column",
                "column": clips_col,
            })
            if verbose:
                print(f"[verify] ERROR: df missing '{clips_col}' column.")
            return issues

    # Cache clip ranges so we don't read the same sidecar 1000 times
    clip_range_cache = {}  # clip_id -> (startFrame, endFrame) or None if unreadable/missing

    def _get_clip_range(clip_id):
        clip_id = int(clip_id)
        if clip_id in clip_range_cache:
            return clip_range_cache[clip_id]

        sidecar = _clip_sidecar_path(clip_id)
        if not os.path.exists(sidecar):
            clip_range_cache[clip_id] = None
            return None

        try:
            meta = _read_json(sidecar)
            s = _as_int(meta.get("startFrame"))
            e = _as_int(meta.get("endFrame"))
            if s is None or e is None:
                clip_range_cache[clip_id] = None
                return None
            if e < s:
                s, e = e, s
            clip_range_cache[clip_id] = (s, e)
            return (s, e)
        except Exception:
            clip_range_cache[clip_id] = None
            return None

    # Iterate events
    _n_events = len(df)
    _pb_tag = f"[verify sensor {sensor_id}]" if sensor_id is not None else "[verify]"
    for _ei, (idx, row) in enumerate(df.iterrows()):
        if verbose and _n_events > 100 and (_ei % max(1, _n_events // 20) == 0 or _ei == _n_events - 1):
            print(f"\r{_pb_tag} verifying event {_ei + 1}/{_n_events} ...", end="", flush=True)
        if verbose and _ei == _n_events - 1:
            print()  # newline after progress
        oid = row.get(object_id_col, None)
        if _is_nan(oid):
            continue
        # Skip re-ID events (combined chain events have no own playback)
        if row.get('Is ReID Event', 0) == 1:
            continue
        oid_int = _as_int(oid)
        if oid_int is None:
            issues.append({
                "type": "bad_object_id",
                "row_index": int(idx),
                "object_id": oid,
            })
            continue

        # Read event JSON
        ev_path = _event_json_path(oid_int)
        if not ev_path:
            issues.append({
                "type": "missing_event_json",
                "row_index": int(idx),
                "object_id": oid_int,
                "expected_dir": events_json_dir,
            })
            continue

        try:
            ev = _read_json(ev_path)
        except Exception as e:
            issues.append({
                "type": "unreadable_event_json",
                "row_index": int(idx),
                "object_id": oid_int,
                "event_json": ev_path,
                "error": str(e),
            })
            continue

        ps = _as_int(ev.get("playbackStartFrame"))
        pe = _as_int(ev.get("playbackEndFrame"))
        if ps is None or pe is None:
            issues.append({
                "type": "missing_playback_frames",
                "row_index": int(idx),
                "object_id": oid_int,
                "event_json": ev_path,
                "playbackStartFrame": ev.get("playbackStartFrame"),
                "playbackEndFrame": ev.get("playbackEndFrame"),
            })
            continue

        if pe < ps:
            ps, pe = pe, ps  # normalize

        clip_ids = _parse_clip_ids(row.get(clips_col, None))
        if not clip_ids:
            issues.append({
                "type": "missing_clip_ids_for_event",
                "row_index": int(idx),
                "object_id": oid_int,
                "clips_cell": row.get(clips_col, None),
                "playback": (ps, pe),
            })
            continue

        # Gather clip ranges
        ranges = []
        missing_sidecars = []
        for cid in clip_ids:
            r = _get_clip_range(cid)
            if r is None:
                missing_sidecars.append(cid)
            else:
                ranges.append((cid, r[0], r[1]))

        if missing_sidecars:
            issues.append({
                "type": "missing_clip_sidecars",
                "row_index": int(idx),
                "object_id": oid_int,
                "missing_clip_ids": missing_sidecars,
                "video_clips_dir": video_clips_dir,
                "playback": (ps, pe),
            })
            # still continue if we have at least one valid range
            if not ranges:
                continue

        # Global coverage across listed clips
        min_start = min(s for _, s, _ in ranges)
        max_end   = max(e for _, _, e in ranges)

        # Verify
        if ps < min_start or pe > max_end:
            issues.append({
                "type": "playback_out_of_clip_coverage",
                "row_index": int(idx),
                "object_id": oid_int,
                "playback": (ps, pe),
                "clip_coverage": (min_start, max_end),
                "clip_ids": clip_ids,
                "clip_ranges": ranges,  # list of (cid, start, end)
                "event_json": ev_path,
            })

    # Print summary
    if verbose:
        n = len(issues)
        if n == 0:
            print(f"[verify sensor {sensor_id}] {_GREEN}OK{_RESET}: all events playback ranges are within their listed clip coverage.")
        else:
            print(f"[verify sensor {sensor_id}] Found {n} issue(s). Showing up to {max_print}:")
            for it in issues[:max_print]:
                t = it.get("type", "issue")
                oid = it.get("object_id", "?")
                pb = it.get("playback", None)
                cov = it.get("clip_coverage", None)
                if t == "playback_out_of_clip_coverage":
                    print(f"  - {t}: ObjectID={oid} playback={pb} coverage={cov} clips={it.get('clip_ids')}")
                elif t == "missing_clip_sidecars":
                    print(f"  - {t}: ObjectID={oid} missing={it.get('missing_clip_ids')} playback={pb}")
                elif t == "missing_event_json":
                    print(f"  - {t}: ObjectID={oid} (no json in {it.get('expected_dir')})")
                else:
                    print(f"  - {t}: ObjectID={oid}")

    return issues

_RED = "\033[91m"
_YELLOW = "\033[93m"
_GREEN = "\033[92m"
_RESET = "\033[0m"


def verify_reid_chains_for_sensor(
    df,
    events_json_dir,
    *,
    sensor_id=None,
    verbose=True,
    max_print=50,
):
    """
    Validate ReID chain integrity: CSV↔JSON consistency, bounding boxes,
    positions, trail counts, frame arrays, and part completeness.

    Called at startup alongside verify_event_playback_ranges_for_sensor().
    Returns list of issue dicts.
    """
    tag = f"[ReID verify sensor {sensor_id}]" if sensor_id is not None else "[ReID verify]"

    if 'ReID Chain' not in df.columns or 'Is ReID Event' not in df.columns:
        if verbose:
            print(f"{tag} No ReID columns in CSV — skipping.")
        return []

    _json_cache = {}
    _json_files = set(os.listdir(events_json_dir)) if os.path.isdir(events_json_dir) else set()
    def _load_json(oid):
        oid = int(oid)
        if oid in _json_cache:
            return _json_cache[oid]
        fname = f"{oid}.json"
        if fname not in _json_files:
            _json_cache[oid] = None
            return None
        try:
            with open(os.path.join(events_json_dir, fname)) as f:
                _json_cache[oid] = json.load(f)
                return _json_cache[oid]
        except Exception:
            _json_cache[oid] = None
            return None

    issues = []

    def _fail(chain_id, msg):
        issues.append({"type": "reid_error", "chain_id": int(chain_id), "msg": msg})

    def _warn(chain_id, msg):
        issues.append({"type": "reid_warning", "chain_id": int(chain_id), "msg": msg})

    # Identify all chains — pre-build lookups for speed
    _is_reid = df['Is ReID Event'].fillna(0).astype(int)
    chain_col = pd.to_numeric(df['ReID Chain'], errors='coerce')
    chain_ids = sorted(chain_col.dropna().unique())
    _n_chains = len(chain_ids)

    # Pre-index: Object ID → row, chain_id → member rows, chain_id → aggregator row
    _oid_to_row = {}
    _chain_to_members = {}
    _chain_to_agg = {}
    for idx, row in df.iterrows():
        oid = int(row['Object ID'])
        _oid_to_row[oid] = row
        cval = chain_col.get(idx)
        if pd.notna(cval):
            cid_int = int(cval)
            if _is_reid.get(idx, 0) == 1:
                _chain_to_agg[cid_int] = row
            else:
                _chain_to_members.setdefault(cid_int, []).append(row)

    for _ci, chain_id in enumerate(chain_ids):
        if verbose and _n_chains > 20 and (_ci % max(1, _n_chains // 20) == 0 or _ci == _n_chains - 1):
            print(f"\r{tag} verifying chain {_ci + 1}/{_n_chains} ...", end="", flush=True)
        if verbose and _ci == _n_chains - 1:
            print()  # newline after progress
        cid = int(chain_id)

        # --- Gather members (real tracks, not aggregator) ---
        _member_rows = _chain_to_members.get(cid, [])
        orig_row_data = _oid_to_row.get(cid)
        orig_in_csv = orig_row_data is not None
        # Build members_df from pre-indexed rows
        _all_rows = list(_member_rows)
        if orig_in_csv and cid not in {int(r['Object ID']) for r in _member_rows}:
            _all_rows.insert(0, orig_row_data)
        members_df = pd.DataFrame(_all_rows) if _all_rows else pd.DataFrame(columns=df.columns)
        members_df = members_df.sort_values(['Start Frame', 'Object ID'])
        member_ids = members_df['Object ID'].astype(int).tolist()

        # --- Aggregator event ---
        agg_row_data = _chain_to_agg.get(cid)
        agg_eid = int(agg_row_data['Object ID']) if agg_row_data is not None else None

        # ── 1. Originator must exist in CSV ──
        if not orig_in_csv:
            _fail(cid, f"Originator {cid} NOT in CSV (short-lived track entered ReID gallery)")

        # ── 2. Aggregator event must exist ──
        if agg_eid is None:
            _fail(cid, f"No Re-ID aggregator event row (Is ReID Event=1) in CSV")
        else:
            agg_json = _load_json(agg_eid)
            if agg_json is None:
                _fail(cid, f"Aggregator {agg_eid}: JSON file missing")
            else:
                agg_ph = agg_json.get('path_history', {})

                # ── 3. Aggregator should have is_reid_event=True and empty bbox ──
                if not agg_ph.get('is_reid_event'):
                    _fail(cid, f"Aggregator {agg_eid}: is_reid_event not True in JSON")
                if agg_ph.get('bbox'):
                    _warn(cid, f"Aggregator {agg_eid}: has non-empty bbox (expected empty)")

                # ── 4. Aggregator reid_chain_id must match chain_id ──
                j_chain = agg_ph.get('reid_chain_id')
                if j_chain != cid:
                    _fail(cid, f"Aggregator {agg_eid}: reid_chain_id={j_chain}, expected {cid}")

                # ── 5. Frame arrays must be aligned ──
                fids = agg_ph.get('reid_frame_ids', [])
                scores = agg_ph.get('reid_live_scores', [])
                alerts = agg_ph.get('reid_live_alerts', [])
                expls = agg_ph.get('reid_live_explanations', [])
                parts = agg_ph.get('reid_frame_part_ids', [])
                if fids:
                    if len(scores) != len(fids):
                        _fail(cid, f"Aggregator {agg_eid}: reid_live_scores length {len(scores)} != frame_ids {len(fids)}")
                    if len(alerts) != len(fids):
                        _fail(cid, f"Aggregator {agg_eid}: reid_live_alerts length {len(alerts)} != frame_ids {len(fids)}")
                    if parts and len(parts) != len(fids):
                        _fail(cid, f"Aggregator {agg_eid}: reid_frame_part_ids length {len(parts)} != frame_ids {len(fids)}")
                else:
                    _warn(cid, f"Aggregator {agg_eid}: no reid_frame_ids")

                # ── 6. All part IDs in frame_part_ids must exist in CSV+JSON ──
                if parts:
                    unique_parts = sorted(set(parts))
                    for pid in unique_parts:
                        pid_in_csv = not df[df['Object ID'] == pid].empty
                        if not pid_in_csv:
                            _fail(cid, f"Part {pid} in reid_frame_part_ids but NOT in CSV (short-lived)")
                        pid_json = _load_json(pid)
                        if pid_json is None:
                            _fail(cid, f"Part {pid} in reid_frame_part_ids but has no JSON file")

                # ── 7. Aggregator frame range should cover all members ──
                # Note: off-by-one startFrame/endFrame mismatches are expected
                # (OC-SORT confirmation timing) and cosmetic — only flag large gaps.
                if member_ids and fids:
                    agg_sf = agg_json.get('startFrame', 0)
                    agg_ef = agg_json.get('endFrame', 0)
                    first_sf = int(members_df.iloc[0]['Start Frame'])
                    last_ef = int(members_df.iloc[-1]['End Frame'])
                    if agg_sf > first_sf + 5:
                        _warn(cid, f"Aggregator {agg_eid}: startFrame {agg_sf} > first member startFrame {first_sf}")
                    if agg_ef < last_ef - 5:
                        _warn(cid, f"Aggregator {agg_eid}: endFrame {agg_ef} < last member endFrame {last_ef}")

                # ── 8. Aggregator trail count should equal number of members ──
                agg_trails = agg_ph.get('reid_chain_trails', [])
                if len(agg_trails) != len(member_ids):
                    _warn(cid, f"Aggregator {agg_eid}: {len(agg_trails)} trails vs {len(member_ids)} members")

        # ── 9. Per-member checks ──
        trail_counts = {}
        for mid in member_ids:
            jdata = _load_json(mid)
            if jdata is None:
                _fail(cid, f"Member {mid}: JSON file missing")
                continue
            ph = jdata.get('path_history', {})

            # CSV↔JSON field alignment
            csv_row = _oid_to_row.get(mid)
            j_sf = jdata.get('startFrame')
            j_ef = jdata.get('endFrame')
            c_sf = int(csv_row['Start Frame'])
            c_ef = int(csv_row['End Frame'])
            if c_sf != j_sf or c_ef != j_ef:
                _fail(cid, f"Member {mid}: frame mismatch CSV=({c_sf},{c_ef}) JSON=({j_sf},{j_ef})")

            # reid_chain_id alignment
            j_chain = ph.get('reid_chain_id')
            c_chain = csv_row.get('ReID Chain')
            c_chain_int = int(float(c_chain)) if pd.notna(c_chain) and c_chain != '' else None
            # Originator has None in JSON, NaN in CSV — OK
            if mid == cid:
                if j_chain is not None:
                    _fail(cid, f"Originator {mid}: reid_chain_id={j_chain} in JSON, expected None")
            else:
                if j_chain != c_chain_int:
                    _fail(cid, f"Member {mid}: reid_chain_id mismatch JSON={j_chain} CSV={c_chain_int}")

            # Bounding boxes
            bboxes = ph.get('bbox', [])
            if not bboxes:
                _fail(cid, f"Member {mid}: empty bbox array")
            else:
                bad_bb = [i for i, bb in enumerate(bboxes) if not isinstance(bb, list) or len(bb) != 5]
                if bad_bb:
                    _fail(cid, f"Member {mid}: {len(bad_bb)} malformed bboxes (expected [x1,y1,x2,y2,fid])")

                # Position consistency: first/last bbox vs CSV start/end locations
                first_bb = bboxes[0]
                last_bb = bboxes[-1]
                bb_start_cx = (first_bb[0] + first_bb[2]) / 2
                bb_start_cy = (first_bb[1] + first_bb[3]) / 2
                bb_end_cx = (last_bb[0] + last_bb[2]) / 2
                bb_end_cy = (last_bb[1] + last_bb[3]) / 2
                csv_sx = float(csv_row.get('startLocationX', 0))
                csv_sy = float(csv_row.get('startLocationY', 0))
                csv_ex = float(csv_row.get('endLocationX', 0))
                csv_ey = float(csv_row.get('endLocationY', 0))
                _tol = 50  # pixels tolerance (tracker median vs bbox center can differ)
                if abs(bb_start_cx - csv_sx) > _tol or abs(bb_start_cy - csv_sy) > _tol:
                    _warn(cid, f"Member {mid}: startLocation CSV=({csv_sx:.0f},{csv_sy:.0f}) "
                               f"vs first bbox center=({bb_start_cx:.0f},{bb_start_cy:.0f})")
                if abs(bb_end_cx - csv_ex) > _tol or abs(bb_end_cy - csv_ey) > _tol:
                    _warn(cid, f"Member {mid}: endLocation CSV=({csv_ex:.0f},{csv_ey:.0f}) "
                               f"vs last bbox center=({bb_end_cx:.0f},{bb_end_cy:.0f})")

                # Bbox frame IDs should be within Start Frame..End Frame
                bb_fids = [bb[4] for bb in bboxes if len(bb) == 5]
                if bb_fids:
                    if min(bb_fids) < c_sf or max(bb_fids) > c_ef:
                        _warn(cid, f"Member {mid}: bbox frameIDs [{min(bb_fids)},{max(bb_fids)}] "
                                   f"outside CSV range [{c_sf},{c_ef}]")

            # Trail counts
            trails = ph.get('reid_chain_trails', [])
            trail_counts[mid] = len(trails)

            # Match info for non-originators
            if mid != cid and j_chain is not None:
                if not trails:
                    _fail(cid, f"Non-originator {mid}: has no reid_chain_trails")
                else:
                    last_trail = trails[-1]
                    for key in ('similarity', 'distance', 'gap_seconds'):
                        if last_trail.get(key) is None:
                            _fail(cid, f"Non-originator {mid}: trails[-1] missing '{key}'")
                    # Trail bbox sanity
                    for ti, trail in enumerate(trails):
                        tb = trail.get('bboxes', [])
                        if not tb:
                            _warn(cid, f"Member {mid}: trail[{ti}] has empty bboxes")

        # ── 10. Trail count validation ──
        # NOTE: OCSORT tracker confirmation order may differ from Object ID order
        # (two trackers created in the same frame can reach min_hits at different times).
        # So we only check that: originator has 0 trails, and trail counts span valid range.
        if trail_counts:
            if cid in trail_counts and trail_counts[cid] != 0:
                _fail(cid, f"Originator {cid}: has {trail_counts[cid]} trails (expected 0)")
            tc_vals = sorted(trail_counts.values())
            expected = list(range(len(tc_vals)))
            if tc_vals != expected:
                _warn(cid, f"Trail counts {tc_vals} don't form sequence {expected}")

        # ── 11. Temporal order vs Object ID order ──
        # Removed: OC-SORT confirmation timing means Object ID order can
        # legitimately differ from Start Frame order (see commit a75929a).

    # ── Print summary ──
    if verbose:
        errors = [i for i in issues if i['type'] == 'reid_error']
        warnings = [i for i in issues if i['type'] == 'reid_warning']
        if not errors and not warnings:
            print(f"{tag} {_GREEN}OK{_RESET}: {len(chain_ids)} ReID chains validated — "
                  f"all parts, bboxes, positions, trails consistent.")
        else:
            print(f"{tag} {len(chain_ids)} chains: "
                  f"{_RED}{len(errors)} errors{_RESET}, "
                  f"{_YELLOW}{len(warnings)} warnings{_RESET}")
            shown = 0
            for it in issues:
                if shown >= max_print:
                    remaining = len(issues) - shown
                    print(f"  ... and {remaining} more")
                    break
                cid = it['chain_id']
                msg = it['msg']
                if it['type'] == 'reid_error':
                    print(f"  {_RED}ERR{_RESET}  chain {cid}: {msg}")
                else:
                    print(f"  {_YELLOW}WARN{_RESET} chain {cid}: {msg}")
                shown += 1

    return issues


def verify_documented_events_for_sensor(
    df,
    *,
    novelty_threshold=0.19,
    sensor_id=None,
    verbose=True,
    max_print=20,
):
    """
    Verify every documented event has a valid reason to exist:
    - Score >= novelty_threshold, OR
    - Is Novelty (live) == 1, OR
    - ReID Chain is not empty (part of a documented chain)

    Returns list of issue dicts.
    """
    tag = f"[Doc verify sensor {sensor_id}]" if sensor_id is not None else "[Doc verify]"

    issues = []

    has_score = df['Score'] >= novelty_threshold
    has_live = df['Is Novelty (live)'] == 1
    has_chain = df['ReID Chain'].notna() & (df['ReID Chain'] != '')

    unexplained = ~has_score & ~has_live & ~has_chain
    n_bad = unexplained.sum()

    if n_bad == 0:
        if verbose:
            print(f"{tag} {_GREEN}OK{_RESET}: no unexplained events — all {len(df)} documented events "
                  f"have valid reason (novelty score, live alert, or chain membership).")
    else:
        for _, row in df[unexplained].head(max_print).iterrows():
            msg = (f"Event {int(row['Object ID'])}: Score={row['Score']:.3f}, "
                   f"Novelty(live)={int(row.get('Is Novelty (live)', 0))}, "
                   f"ReID Chain={row.get('ReID Chain', '')}, "
                   f"class={row.get('Predicted Class', '?')}, "
                   f"lifeTime={row.get('lifeTime', '?')}")
            issues.append({"type": "doc_error", "event_id": int(row['Object ID']), "msg": msg})
        if verbose:
            print(f"{tag} {_RED}{n_bad} unexplained events{_RESET} "
                  f"(no novelty score, live alert, or chain membership)")
            for i in issues[:max_print]:
                print(f"  {i['msg']}")
            if n_bad > max_print:
                print(f"  ... and {n_bad - max_print} more")

    return issues


def verify_reid_debug_for_sensor(
    df,
    data_dir,
    *,
    sensor_id=None,
    verbose=True,
    max_print=30,
):
    """
    Cross-validate reid_debug.csv against documentedEvents CSV.

    For every accepted match in reid_debug.csv, verifies:
    - new_id exists in the CSV
    - new_id has ReID Chain set and matching the expected chain_id
    - An aggregator row (Is ReID Event=1) exists for that chain

    Returns list of issue dicts.  Skips silently if reid_debug.csv doesn't exist.
    """
    tag = f"[ReID debug verify sensor {sensor_id}]" if sensor_id is not None else "[ReID debug verify]"

    debug_path = os.path.join(data_dir, "reid_debug.csv")
    if not os.path.isfile(debug_path):
        return []

    try:
        dbg = pd.read_csv(debug_path)
    except Exception as e:
        if verbose:
            print(f"{tag} {_RED}Cannot read reid_debug.csv: {e}{_RESET}")
        return [{"type": "reid_debug_error", "msg": str(e)}]

    if dbg.empty or 'decision' not in dbg.columns:
        return []

    accepted = dbg[dbg['decision'] == 'accepted']
    if accepted.empty:
        if verbose:
            print(f"{tag} no accepted matches in reid_debug.csv — skipping.")
        return []

    if 'ReID Chain' not in df.columns or 'Is ReID Event' not in df.columns:
        if verbose:
            print(f"{tag} CSV missing ReID columns — skipping.")
        return []

    _oid_float = df['Object ID'].astype(float)
    oid_set = set(_oid_float)
    chain_num = pd.to_numeric(df['ReID Chain'], errors='coerce')
    oid_to_chain = dict(zip(_oid_float, chain_num))
    agg_chains = set(
        chain_num[df['Is ReID Event'].fillna(0).astype(int) == 1].dropna()
    )

    issues = []
    n_accepted = len(accepted)
    n_missing_csv = 0
    n_missing_chain = 0
    n_chain_mismatch = 0

    debug_chains = set(
        accepted['old_chain_id'].dropna().astype(float).unique()
    )
    chains_missing_agg = debug_chains - agg_chains
    for cid in sorted(chains_missing_agg):
        if len(issues) < max_print:
            issues.append({
                "type": "reid_debug_error",
                "msg": f"Chain {int(cid)}: accepted matches in reid_debug but no "
                       f"aggregator row (Is ReID Event=1) in CSV"
            })

    for _, row in accepted.iterrows():
        new_id = float(row['new_id'])
        old_chain_id = float(row['old_chain_id']) if pd.notna(row.get('old_chain_id')) else float(row['old_id'])

        if new_id not in oid_set:
            n_missing_csv += 1
            if len(issues) < max_print:
                issues.append({
                    "type": "reid_debug_error",
                    "msg": f"Accepted match {int(row['old_id'])}→{int(new_id)}: "
                           f"new_id {int(new_id)} not in CSV"
                })
            continue

        csv_chain = oid_to_chain.get(new_id)
        if pd.isna(csv_chain) or csv_chain == '':
            n_missing_chain += 1
            if len(issues) < max_print:
                issues.append({
                    "type": "reid_debug_error",
                    "msg": f"Accepted match {int(row['old_id'])}→{int(new_id)}: "
                           f"ReID Chain is empty in CSV (expected {int(old_chain_id)})"
                })
        elif float(csv_chain) != old_chain_id:
            n_chain_mismatch += 1
            if len(issues) < max_print:
                issues.append({
                    "type": "reid_debug_error",
                    "msg": f"Accepted match {int(row['old_id'])}→{int(new_id)}: "
                           f"ReID Chain={int(csv_chain)} != expected {int(old_chain_id)}"
                })

    if verbose:
        if not issues:
            print(f"{tag} {_GREEN}OK{_RESET}: {n_accepted} accepted matches in reid_debug.csv — "
                  f"all have CSV rows, correct ReID Chain, and aggregator rows.")
        else:
            print(f"{tag} {n_accepted} accepted matches: "
                  f"{_RED}{n_missing_csv} missing from CSV, "
                  f"{n_missing_chain} missing ReID Chain, "
                  f"{n_chain_mismatch} chain mismatches, "
                  f"{len(chains_missing_agg)} chains without aggregator{_RESET}")
            for i in issues[:max_print]:
                print(f"  {i['msg']}")
            if len(issues) > max_print:
                print(f"  ... and {len(issues) - max_print} more")

    return issues


def verify_all_sensors_once(results_dir, verbose=True):
    sensor_ids = list_sensor_ids(results_dir)
    if not sensor_ids:
        raise FileNotFoundError(f"No sensor_<id> folders found under: {results_dir}")

    # Read record_all_non_background from config to skip the "unexplained events" check
    # when all non-background events are documented by design.
    _save_all = False
    try:
        from config_loader import load_config, per_sensor
        _cfg = load_config()
        # True if ANY sensor has it on (conservative — skip the check entirely)
        _save_all = any(per_sensor(_cfg, 'record_all_non_background', sid) for sid in sensor_ids)
    except Exception:
        pass

    all_issues = {}

    for sid in sensor_ids:
        sensor_dir = os.path.join(results_dir, f"sensor_{int(sid)}")
        video_dir  = os.path.join(sensor_dir, "video_clips")
        json_dir   = os.path.join(sensor_dir, "Events_History_Data")
        data_dir   = os.path.join(sensor_dir, "Data")
        events_csv = os.path.join(data_dir, "documentedEvents.csv")

        issues = []

        import display_utils as _du
        df_sensor = _du.load_events_csv(data_dir, dtype={'User Class': 'str'})
        if df_sensor.empty and not os.path.exists(events_csv):
            issues = [{"error": "missing documentedEvents", "path": data_dir}]
        elif not os.path.isdir(video_dir):
            issues = [{"error": "missing video_clips_dir", "path": video_dir}]
        elif not os.path.isdir(json_dir):
            issues = [{"error": "missing events_json_dir", "path": json_dir}]
        else:
            issues = verify_event_playback_ranges_for_sensor(
                df=df_sensor,
                video_clips_dir=video_dir,
                events_json_dir=json_dir,
                sensor_id=sid,
                verbose=verbose
            ) or []
            reid_issues = verify_reid_chains_for_sensor(
                df=df_sensor,
                events_json_dir=json_dir,
                sensor_id=sid,
                verbose=verbose
            ) or []
            issues.extend(reid_issues)
            if not _save_all:
                doc_issues = verify_documented_events_for_sensor(
                    df=df_sensor,
                    sensor_id=sid,
                    verbose=verbose
                ) or []
                issues.extend(doc_issues)
            debug_issues = verify_reid_debug_for_sensor(
                df=df_sensor,
                data_dir=data_dir,
                sensor_id=sid,
                verbose=verbose
            ) or []
            issues.extend(debug_issues)

        all_issues[int(sid)] = issues


    return all_issues

def safe_destroy_window(win_name: str):
    """Destroy OpenCV window only if it exists (prevents GTK spam)."""
    try:
        # GTK highgui lacks WND_PROP_VISIBLE (always -1); getWindowImageRect
        # width is >0 while the window exists and -1 once it's gone, on both
        # the GTK and Qt builds.
        if cv.getWindowImageRect(win_name)[2] > 0:
            cv.destroyWindow(win_name)
    except Exception:
        pass

def compute_wheel_step(event_lo, event_hi, *,
                       frac=0.05,
                       min_step=1,
                       max_step=30):
    """
    Compute mouse-wheel frame step based on event length.
    Pure function: no globals.
    """
    if event_lo is None or event_hi is None:
        return min_step

    length = max(1, int(event_hi) - int(event_lo) + 1)
    step = int(length * frac)

    return max(min_step, min(step, max_step))


def _safe_crop_thumb_from_frame(frame_bgr, bbox, out_size=(128, 128), pad=3, min_size=2):
    """
    Crop a thumbnail from an in-memory frame using bbox=(x1,y1,x2,y2) in *frame coordinates*.
    Always returns a BGR image of size out_size (default 128x128), or None.
    """
    if frame_bgr is None or bbox is None:
        return None

    H, W = frame_bgr.shape[:2]
    x1, y1, x2, y2 = bbox

    # normalize
    x1, x2 = (x1, x2) if x1 <= x2 else (x2, x1)
    y1, y2 = (y1, y2) if y1 <= y2 else (y2, y1)

    # pad
    x1 -= pad
    y1 -= pad
    x2 += pad
    y2 += pad

    # clamp
    x1 = max(0, min(W - 1, int(x1)))
    y1 = max(0, min(H - 1, int(y1)))
    x2 = max(0, min(W,     int(x2)))
    y2 = max(0, min(H,     int(y2)))

    if (x2 - x1) < min_size or (y2 - y1) < min_size:
        return None

    crop = frame_bgr[y1:y2, x1:x2]

    # Force exact size (128x128)
    crop_128 = cv.resize(crop, out_size, interpolation=cv.INTER_AREA)

    return crop_128


def draw_multiline_text(frame, lines, x1, y1, x2, y2,
                        bg_color=(0, 0, 0), text_color=(255, 255, 255),
                        alpha=0.5):
    """
    Draws each string in `lines` around the box [x1,y1,x2,y2] with
    a semi-transparent background.
    """
    font, fs, ft = cv.FONT_HERSHEY_SIMPLEX, 0.35, 1
    lh = 20
    fw = frame.shape[1]
    max_w = max(cv.getTextSize(line, font, fs, ft)[0][0] for line in lines)

    # Text X start
    tx = x1 - 2
    if x1 + max_w > fw:
        tx = fw - max_w

    total_h = len(lines) * lh
    # Decide whether to draw above or below the box
    if y1 - total_h < 0:
        # below
        sy = y2 + lh
        ys = lambda i: sy + i * lh + 4
    else:
        # above
        ys = lambda i: (y1) - i * lh - 4

    for i, line in enumerate(lines):
        (tw, th0), baseline = cv.getTextSize(line, font, fs, ft)
        y = ys(i)
        x0, y0 = tx, y - th0 - baseline
        x1b, y1b = tx + tw, y + baseline

        # clamp ROI
        x0n, y0n = max(0, x0), max(0, y0)
        x1n, y1n = min(frame.shape[1], x1b), min(frame.shape[0], y1b)
        if x1n <= x0n or y1n <= y0n:
            continue

        # ROI blend background
        roi = frame[y0n:y1n, x0n:x1n]
        overlay = roi.copy()
        cv.rectangle(overlay, (0, 0), (x1n - x0n, y1n - y0n), bg_color, cv.FILLED)
        cv.addWeighted(overlay, alpha, roi, 1 - alpha, 0, roi)

        # draw text
        cv.putText(frame, line, (tx, y), font, fs, text_color, ft, cv.LINE_AA)


def step_to_existing_clip(files, i, direction):
    """
    Move to the next/prev clip that looks "complete" on disk:
      - <clip>.mp4 exists and non-empty
      - <clip>.mp4.json exists and non-empty

    NOTE: This does NOT guarantee the mp4 is decodable (moov/corrupt);
    read_first_frame() still needs to validate decoding.
    """
    n = len(files)
    for _ in range(n):
        i = (i + direction) % n
        mp4 = files[i]
        js = mp4 + ".json"
        if (
            os.path.isfile(mp4) and os.path.getsize(mp4) > 0 and
            os.path.isfile(js) and os.path.getsize(js) > 0
        ):
            return i
    return i  # fallback (should not happen)