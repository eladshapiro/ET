import queue
import threading
from concurrent.futures import ThreadPoolExecutor
import cv2 as cv
import numpy as np
import time
import os
import glob
import json


# Module-level thread pool for non-blocking event file writes.
# Single worker ensures CSV chunk saves don't overlap on the same file.
_json_writer_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="EventIO")


class _NumpySafeEncoder(json.JSONEncoder):
    """Handles numpy types that default json.dump can't serialize."""
    def default(self, obj):
        import numpy as np
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating,)):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return super().default(obj)


def _write_json(path, data):
    """Write JSON data to path atomically (runs in background thread)."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, cls=_NumpySafeEncoder)
    os.replace(tmp, path)  # atomic rename


def save_event_outputs(
    *,
    path_history,
    Events_History_Data_Folder,
    eventID,
    jsonData,
    cropped_images,
    resultsDir,
    sensorID,
    image_saver: "AsyncCroppedImageSaver | None" = None,
    save_cropped_images
):
    """
    Non-blocking:
      - submits {eventID}.json write to thread pool
      - submits cropped_images writing job to image_saver thread (if provided)
    """

    # Ensure payload includes path history (in case caller forgot)
    jsonData = dict(jsonData)  # shallow copy so we don't mutate caller's dict
    jsonData["path_history"] = path_history

    path_history_fileName = os.path.join(Events_History_Data_Folder, f"{int(eventID)}.json")
    _json_writer_pool.submit(_write_json, path_history_fileName, jsonData)

    # Offload images+dims to worker thread
    if image_saver is not None and cropped_images and save_cropped_images:
        image_saver.submit(
            resultsDir=resultsDir,
            sensorID=sensorID,
            eventID=eventID,
            cropped_images=cropped_images
        )


class AsyncCroppedImageSaver:
    """
    Writes cropped images + image_dims.csv in a background thread.
    Call submit(...) per event. Call close() once on shutdown.
    """

    def __init__(self, queue_size=64):
        self._q = queue.Queue(maxsize=queue_size)
        self._stop = threading.Event()
        self._t = threading.Thread(target=self._loop, name="AsyncCroppedImageSaver", daemon=True)
        self._t.start()

    def submit(self, *, resultsDir, sensorID, eventID, cropped_images):
        """
        cropped_images: iterable of (cropped_image, fg_mask, frameID, dims)
                       fg_mask is a uint8 binary mask (0/255) at the same spatial
                       size as cropped_image, or None if unavailable.
                       dims expected as (h, w) or (height, width).
        """
        if not cropped_images:
            return

        # Make a lightweight list NOW so producer can drop references / continue safely.
        # (If cropped_image is reused/mutated elsewhere, consider .copy() below.)
        items = []
        for cropped_image, fg_mask, frameID, dims in cropped_images:
            # If you ever reuse/modify cropped_image later, uncomment the next line:
            # cropped_image = cropped_image.copy()
            h, w = int(dims[0]), int(dims[1])
            items.append((cropped_image, fg_mask, int(frameID), h, w))

        job = (resultsDir, sensorID, int(eventID), items)

        try:
            self._q.put(job)
        except queue.Full:
            # Under pressure: drop the job (or change to blocking put if you prefer)
            print("AsyncCroppedImageSaver queue full - Holding main thread")
            pass

    def close(self, timeout=None):
        """Stop thread after draining the queue."""
        self._stop.set()
        try:
            self._q.put_nowait(None)  # sentinel
        except queue.Full:
            pass
        self._t.join(timeout=timeout)

    def _loop(self):
        while not self._stop.is_set():
            job = self._q.get()
            if job is None:
                self._q.task_done()
                break

            try:
                resultsDir, sensorID, eventID, items = job
                sensor_dir = os.path.join(resultsDir, f"sensor_{sensorID}")
                cropped_image_folder = os.path.join(sensor_dir, "Images", str(eventID))
                os.makedirs(cropped_image_folder, exist_ok=True)
                dims_file = os.path.join(cropped_image_folder, "image_dims.csv")

                # Write images (+ optional binary fgmask sidecar) + collect dims lines
                lines = ["image_name,cropped_height,cropped_width\n"]
                for cropped_image, fg_mask, frameID, h, w in items:
                    image_name = f"{eventID}_{frameID}.jpg"
                    out_path = os.path.join(cropped_image_folder, image_name)

                    # If you want max speed and can tolerate occasional failure, you can ignore return value.
                    ok = cv.imwrite(out_path, cropped_image, [cv.IMWRITE_JPEG_QUALITY, 85])
                    if ok:
                        lines.append(f"{image_name},{h},{w}\n")

                    if fg_mask is not None:
                        mask_name = f"{eventID}_{frameID}_mask.png"
                        mask_path = os.path.join(cropped_image_folder, mask_name)
                        # PNG keeps the mask exactly binary; small file size for 0/255 content.
                        cv.imwrite(mask_path, fg_mask, [cv.IMWRITE_PNG_COMPRESSION, 9])

                # One fast write for the CSV
                with open(dims_file, "w", encoding="utf-8", newline="") as f:
                    f.writelines(lines)

            except Exception:
                # Don’t let the worker die silently; replace with logging if you have it.
                import traceback
                traceback.print_exc()
            finally:
                self._q.task_done()


class PartialClipWriter:
    """
    Writes fixed-length video clips (partial_clip_time seconds) in a background thread.
    Saves clips resized to (display_width, display_height).

    Uses increasing zero-padded filenames:
        clip_00000001.mp4, clip_00000002.mp4, ...

    Writes sidecar JSON metadata per clip.

    IMPORTANT FIX:
    - snapshot_segments() includes the currently-open clip as a "provisional" segment
      (endFrame = last written frame). This prevents [] when partial_clip_time is long.
    """

    def __init__(
        self,
        clips_dir: str,
        fps: float,
        frame_size: tuple[int, int],  # (w, h) == DISPLAY size
        clip_len_frames: int,
        fourcc: str = "avc1",
        queue_size: int = 240,
        run_start_frame: int = 1,
        index_width: int = 8,
        persist_index: bool = True,   # set False if you don't want clip_index.txt
    ):
        self.clips_dir = clips_dir
        os.makedirs(self.clips_dir, exist_ok=True)

        self.fps = float(fps)
        self.w, self.h = int(frame_size[0]), int(frame_size[1])
        self.clip_len_frames = int(clip_len_frames)
        self.fourcc = cv.VideoWriter_fourcc(*fourcc)
        self.index_width = int(index_width)
        self.persist_index = bool(persist_index)

        # ---- persistent clip index (optional) ----
        self.index_file = os.path.join(self.clips_dir, "clip_index.txt")
        if self.persist_index and os.path.exists(self.index_file):
            try:
                with open(self.index_file, "r") as f:
                    self.clip_index = int(f.read().strip())
            except Exception:
                self.clip_index = 1
        else:
            self.clip_index = 1

        self.run_start_frame = int(run_start_frame)
        self.run_start_clip_index = int(self.clip_index)  # next clip to be opened

        # Count existing clip_*.jpg once at startup; incremented in _loop on
        # each new write. Lets producers gate the dense-bootstrap burst on
        # disk state without re-scanning the (large) clips dir each boundary.
        self.raw_jpg_count = sum(
            1 for n in os.listdir(self.clips_dir)
            if n.startswith("clip_") and n.endswith(".jpg")
        )

        # ---- threading ----
        self._q = queue.Queue(maxsize=queue_size)
        self._stop = threading.Event()
        self._t = threading.Thread(target=self._loop, daemon=True)
        # Background pool for raw-resolution per-clip JPG writes (one per clip).
        self._raw_jpg_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="ClipRawJpg")

        # ---- clip state ----
        self._writer = None
        self._clip_start_frame = None
        self._clip_frame_count = 0
        self._current_path = None
        self._current_jpg_path = None
        self._current_index = None
        self._last_written_frame = None

        # ---- segments tracking (closed + open/provisional) ----
        self._lock = threading.Lock()
        self._segments = []          # closed segments list[dict]
        self._open_start = None      # startFrame of open clip
        self._open_index = None      # clip_index of open clip

        self._t.start()

    def qsize(self):
        return self._q.qsize() if hasattr(self, '_q') else -2

    def push(self, frame_id: int, frame_bgr: np.ndarray, raw_frame: np.ndarray | None = None):
        """Non-blocking push; drops frame if congested.

        raw_frame: optional full-resolution BGR frame. When provided AND this push
        triggers opening a new clip, it is saved as clip_NNNNNNNN.jpg next to the mp4.
        Producers should only pass raw_frame on clip-boundary frames to avoid extra
        memory in the queue.
        """
        self._q.put((int(frame_id), frame_bgr, raw_frame))

    def drop_segments_by_index(self, clip_indices):
        """
        Remove CLOSED segments from internal registry (does not delete files).
        Use this after you deleted clip files from disk, so snapshot_segments()
        won't keep returning deleted clips forever.
        """
        drop = set(int(x) for x in clip_indices)
        with self._lock:
            self._segments = [s for s in self._segments if int(s.get("clip_index", -1)) not in drop]

    # -------------------------------------------------------------

    def _open_new_clip(self, start_frame: int):
        self._clip_start_frame = int(start_frame)
        self._clip_frame_count = 0
        self._current_index = int(self.clip_index)

        name = f"clip_{self._current_index:0{self.index_width}d}.mp4"
        self._current_path = os.path.join(self.clips_dir, name)
        self._current_jpg_path = os.path.join(
            self.clips_dir, f"clip_{self._current_index:0{self.index_width}d}.jpg"
        )

        self._writer = cv.VideoWriter(
            self._current_path,
            self.fourcc,
            self.fps,
            (self.w, self.h),
            True,
        )
        if not self._writer.isOpened():
            raise RuntimeError(f"Failed to open clip writer at {self._current_path}")

        with self._lock:
            self._open_start = int(start_frame)
            self._open_index = int(self._current_index)
            self._last_written_frame = None

    def _close_clip(self, end_frame: int):
        if self._writer is None:
            return

        self._writer.release()
        self._writer = None

        end_frame = int(end_frame)
        mp4_path = self._current_path
        json_path = mp4_path + ".json"

        # ---- metadata ----
        meta = {
            "clip_index": int(self._current_index),
            "startFrame": int(self._clip_start_frame),
            "endFrame": int(end_frame),
            "fps": float(self.fps),
            "width": int(self.w),
            "height": int(self.h),
            "framesWritten": int(self._clip_frame_count),
        }
        try:
            with open(json_path, "w") as f:
                json.dump(meta, f, indent=2)
        except Exception:
            pass

        # ---- record closed segment ----
        with self._lock:
            self._segments.append(
                {
                    "clip_index": int(self._current_index),
                    "startFrame": int(self._clip_start_frame),
                    "endFrame": int(end_frame),
                    "mp4": mp4_path,
                    "json": json_path,
                    "provisional": False,
                }
            )
            self._open_start = None
            self._open_index = None
            self._last_written_frame = None

        # ---- advance index (persist if enabled) ----
        self.clip_index += 1
        if self.persist_index:
            try:
                with open(self.index_file, "w") as f:
                    f.write(str(int(self.clip_index)))
            except Exception:
                pass

        # ---- reset state ----
        self._current_path = None
        self._current_jpg_path = None
        self._clip_start_frame = None
        self._clip_frame_count = 0
        self._current_index = None

    # -------------------------------------------------------------

    def snapshot_segments(self):
        """
        Returns list of segments including the currently-open clip as a provisional segment
        (endFrame = last written frame so far). This prevents [] when clips are long.
        """
        with self._lock:
            segs = list(self._segments)
            if (
                self._open_index is not None
                and self._open_start is not None
                and self._last_written_frame is not None
                and self._current_path is not None
            ):
                segs.append(
                    {
                        "clip_index": int(self._open_index),
                        "startFrame": int(self._open_start),
                        "endFrame": int(self._last_written_frame),
                        "mp4": self._current_path,
                        "json": self._current_path + ".json",
                        "provisional": True,
                    }
                )
        return segs

    def get_clip_ids_for_range(self, start_frame: int, end_frame: int):
        start_frame = int(start_frame)
        end_frame = int(end_frame)

        if self.clip_len_frames <= 0 or end_frame < start_frame:
            return []

        # Don’t return negative clip ids for ranges before this run’s start
        start_frame = max(start_frame, self.run_start_frame)
        end_frame = max(end_frame, self.run_start_frame)
        if end_frame < start_frame:
            return []

        first_clip_offset = (start_frame - self.run_start_frame) // self.clip_len_frames
        last_clip_offset = (end_frame - self.run_start_frame) // self.clip_len_frames

        first_id = self.run_start_clip_index + first_clip_offset
        last_id = self.run_start_clip_index + last_clip_offset

        return list(range(first_id, last_id + 1))

    # -------------------------------------------------------------

    def _loop(self):
        last_frame_id = None

        while not self._stop.is_set() or not self._q.empty():
            try:
                frame_id, frame, raw_frame = self._q.get(timeout=0.05)
            except queue.Empty:
                continue

            opened_new = False
            if self._writer is None:
                self._open_new_clip(frame_id)
                opened_new = True

            # If this push triggered a new clip and a raw frame was supplied,
            # persist it as clip_NNNNNNNN.jpg (full resolution, async, best-effort).
            if opened_new and raw_frame is not None and self._current_jpg_path is not None:
                jpg_path = self._current_jpg_path
                self._raw_jpg_pool.submit(
                    cv.imwrite, jpg_path, raw_frame, [cv.IMWRITE_JPEG_QUALITY, 90]
                )
                self.raw_jpg_count += 1

            # resize to display size if needed
            if frame.shape[1] != self.w or frame.shape[0] != self.h:
                frame = cv.resize(frame, (self.w, self.h), interpolation=cv.INTER_AREA)

            self._writer.write(frame)
            self._clip_frame_count += 1
            last_frame_id = frame_id

            with self._lock:
                self._last_written_frame = int(frame_id)

            # rollover
            if self._clip_frame_count >= self.clip_len_frames:
                self._close_clip(end_frame=frame_id)

            self._q.task_done()

        # flush remaining
        if self._writer is not None and last_frame_id is not None:
            self._close_clip(end_frame=last_frame_id)

    # -------------------------------------------------------------

    def stop(self):
        self._stop.set()
        self._t.join()

        # best-effort flush remaining frames
        try:
            last_frame_id = None
            while not self._q.empty():
                frame_id, frame, raw_frame = self._q.get_nowait()
                opened_new = False
                if self._writer is None:
                    self._open_new_clip(frame_id)
                    opened_new = True

                if opened_new and raw_frame is not None and self._current_jpg_path is not None:
                    jpg_path = self._current_jpg_path
                    self._raw_jpg_pool.submit(
                        cv.imwrite, jpg_path, raw_frame, [cv.IMWRITE_JPEG_QUALITY, 90]
                    )
                    self.raw_jpg_count += 1

                if frame.shape[1] != self.w or frame.shape[0] != self.h:
                    frame = cv.resize(frame, (self.w, self.h), interpolation=cv.INTER_AREA)

                self._writer.write(frame)
                self._clip_frame_count += 1
                last_frame_id = frame_id

                with self._lock:
                    self._last_written_frame = int(frame_id)

                self._q.task_done()

            if self._writer is not None and last_frame_id is not None:
                self._close_clip(end_frame=last_frame_id)
        except Exception:
            pass

        try:
            self._raw_jpg_pool.shutdown(wait=True)
        except Exception:
            pass


class ClipRetentionManager:
    """
    Keeps track of:
      1) referenced clip IDs (used by saved events)
      2) oldest live event startFrame (so we know which clips are still possibly needed)
    And deletes orphan clip files in a background thread.

    Safe delete rule:
      - Only delete CLOSED clips (provisional=False)
      - Only if clip.endFrame < cutoff_frame
      - Only if clip_index NOT in referenced set
    where cutoff_frame = oldest_live_startFrame - saveClipMarginFrames.
    """

    def __init__(
        self,
        clip_writer: "PartialClipWriter",
        stop_event: threading.Event,
        scan_interval_sec: float = 5.0,
        keep_last_n_clips: int = 2,   # safety: never delete the newest N clips
        print_lock=None
    ):
        self.clip_writer = clip_writer
        self.stop_event = stop_event
        self.scan_interval_sec = float(scan_interval_sec)
        self.keep_last_n_clips = int(keep_last_n_clips)
        self.print_lock = print_lock

        self._lock = threading.Lock()
        self._referenced = {}               # dict[int, int] — clip_id → reference count
        self._cutoff_frame = None           # int | None

        self._t = threading.Thread(target=self._loop, daemon=True)
        self._t.start()

    # -------------------------- public API --------------------------

    def seed_from_referenced_clips(self, rows, colNames):
        """
        Call once at init to keep clips referenced by already-loaded history.
        Expects the event rows list + your colNames.
        """
        try:
            idx = colNames.index("Video Clips")
        except ValueError:
            return

        ids = set()
        for r in rows:
            try:
                cell = r[idx]
                if not cell:
                    continue
                if isinstance(cell, (list, tuple)):
                    ids.update(int(x) for x in cell)
                else:
                    parsed = json.loads(cell)
                    if isinstance(parsed, list):
                        ids.update(int(x) for x in parsed)
            except Exception:
                pass

        if ids:
            with self._lock:
                for cid in ids:
                    self._referenced[int(cid)] = self._referenced.get(int(cid), 0) + 1

    def add_references(self, clip_ids):
        """Call whenever you create/update an event row with clip_ids. Reference-counted."""
        if not clip_ids:
            return
        with self._lock:
            for cid in clip_ids:
                self._referenced[int(cid)] = self._referenced.get(int(cid), 0) + 1

    def remove_references(self, clip_ids):
        """Decrement reference count. Clip becomes deletable only when count reaches 0."""
        if not clip_ids:
            return
        with self._lock:
            for cid in clip_ids:
                k = int(cid)
                if k in self._referenced:
                    self._referenced[k] -= 1
                    if self._referenced[k] <= 0:
                        del self._referenced[k]

    def update_oldest_live_start(self, oldest_start_frame: int, save_clip_margin_frames: int):
        """
        Call every frame (cheap): provide oldest live object StartFrame.
        We compute cutoff_frame = oldest_start_frame - save_clip_margin_frames
        """
        cutoff = int(oldest_start_frame) - int(save_clip_margin_frames)
        if cutoff < 1:
            cutoff = 1
        with self._lock:
            # cutoff only moves forward in time typically; keep max to avoid going backwards
            if self._cutoff_frame is None:
                self._cutoff_frame = cutoff
            else:
                self._cutoff_frame = max(self._cutoff_frame, cutoff)

    def stop(self):
        self._t.join(timeout=2.0)

    # -------------------------- internals --------------------------

    def _log(self, msg: str):
        if self.print_lock is None:
            print(msg)
        else:
            with self.print_lock:
                print(msg)

    def _loop(self):
        while not self.stop_event.is_set():
            try:
                self._scan_and_delete()
            except Exception as e:
                self._log(f"[ClipRetentionManager] warning: {e}")
            time.sleep(self.scan_interval_sec)

        # one last pass on shutdown (best effort)
        try:
            self._scan_and_delete()
        except Exception:
            pass

    def _scan_and_delete(self):
        with self._lock:
            cutoff_frame = self._cutoff_frame
            referenced = set(self._referenced)

        if cutoff_frame is None:
            return  # don’t delete anything until we know live cutoff

        segs = self.clip_writer.snapshot_segments()
        if not segs:
            return

        # newest clip indices safety window
        all_ids = [int(s["clip_index"]) for s in segs if "clip_index" in s]
        max_id = max(all_ids) if all_ids else 0
        protected_min_id = max_id - self.keep_last_n_clips + 1  # keep newest N

        deleted_ids = []

        for s in segs:
            try:
                if s.get("provisional", False):
                    continue  # never delete currently-open clip

                cid = int(s["clip_index"])
                if cid >= protected_min_id:
                    continue  # safety: keep newest N clips

                endF = int(s["endFrame"])
                if endF >= cutoff_frame:
                    continue  # might still be needed for live events

                if cid in referenced:
                    continue  # referenced by an event -> keep

                mp4 = s.get("mp4")
                js = s.get("json")

                # delete files (best effort)
                if mp4 and os.path.exists(mp4):
                    os.remove(mp4)
                if js and os.path.exists(js):
                    os.remove(js)

                deleted_ids.append(cid)

            except Exception:
                # ignore per-file issues; keep going
                pass

        if deleted_ids:
            # remove from writer registry so snapshot doesn't keep returning them
            self.clip_writer.drop_segments_by_index(deleted_ids)
            # self._log(f"[ClipRetentionManager] deleted orphan clips: {sorted(set(deleted_ids))} (cutoff_frame={cutoff_frame})")


def prune_unreferenced_clips_once(clips_dir, classificationTrainEventsList, colNames):
    """
    One-time startup cleanup:
      - referenced_ids = set() from classificationTrainEventsList["Video Clips"]
      - scan clips_dir for clip_*.mp4.json
      - delete mp4+json if clip_index not in referenced_ids
      - WARN if a referenced clip is missing on disk
    """
    # 1) build referenced set
    referenced = set()
    try:
        vc_idx = colNames.index("Video Clips")
    except ValueError:
        vc_idx = None

    if vc_idx is not None:
        for row in classificationTrainEventsList:
            if vc_idx >= len(row):
                continue
            cell = row[vc_idx]
            if cell is None or cell == "" or isinstance(cell, float):
                continue
            try:
                ids = json.loads(cell) if isinstance(cell, str) else cell
                if isinstance(ids, list):
                    referenced.update(int(x) for x in ids)
            except Exception:
                pass

    # 2) scan sidecars
    sidecars = glob.glob(os.path.join(clips_dir, "clip_*.mp4.json"))

    # map clip_index -> json path
    existing = {}
    for js_path in sidecars:
        try:
            with open(js_path, "r") as f:
                meta = json.load(f)
            cid = int(meta["clip_index"])
            existing[cid] = js_path
        except Exception:
            continue

    # ---- NEW: warn about referenced clips missing on disk ----
    missing = []
    for cid in referenced:
        js_path = existing.get(cid)
        mp4_path = os.path.join(clips_dir, f"clip_{cid:08d}.mp4")
        if js_path is None or not os.path.exists(mp4_path):
            missing.append(cid)

    if missing:
        print(
            f"[prune][WARNING] {len(missing)} referenced clips are missing on disk: "
            f"{sorted(missing)}"
        )
    # ----------------------------------------------------------

    deleted = 0
    kept = 0

    # 3) delete unreferenced
    for cid, js_path in existing.items():
        if cid in referenced:
            kept += 1
            continue

        mp4_path = js_path[:-5]  # remove ".json"

        try:
            if os.path.exists(mp4_path):
                os.remove(mp4_path)
            if os.path.exists(js_path):
                os.remove(js_path)
            deleted += 1
        except Exception as e:
            print(f"[prune] failed deleting clip {cid}: {e}")
            kept += 1

    print(
        f"[prune] clips_dir={clips_dir} referenced={len(referenced)} "
        f"deleted={deleted} kept={kept}"
    )
