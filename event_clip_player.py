"""
Standalone event clip player with bbox overlay, trajectory, and thumbnail.

Usage:
    python event_clip_player.py --sensor_dir /path/to/sensor_0 --event_id 12345
"""
import argparse
import json
import os
import pickle
import time

import cv2 as cv
import numpy as np
import pandas as pd
from display_utils import REID_PART_COLORS

from labelEventsHelper import (
    VirtualClipCapture,
    _get_event_clip_ids,
    scale_xyxy,
    draw_text_bg,
    draw_multiline_text,
    _safe_crop_thumb_from_frame,
    get_thumb_from_images,
    init_images_thumbs,
    compute_wheel_step,
    prune_path_after_seek,
    safe_destroy_window,
    THUMB_SIZE,
)

INF_TTL_FRAMES = 5

WINDOW_TITLE = "Event Clip Player"
THUMB_WIN_TITLE = "Event Thumb"


def _draw_dashed_line(img, pt1, pt2, color, thickness=1, gap=8):
    """Draw a dashed line between two points."""
    x1, y1 = pt1
    x2, y2 = pt2
    dx = x2 - x1
    dy = y2 - y1
    dist = max(1, int(np.sqrt(dx * dx + dy * dy)))
    pts = np.linspace(0, 1, max(2, dist // gap * 2))
    for i in range(0, len(pts) - 1, 2):
        s = (int(x1 + dx * pts[i]), int(y1 + dy * pts[i]))
        e = (int(x1 + dx * pts[min(i + 1, len(pts) - 1)]), int(y1 + dy * pts[min(i + 1, len(pts) - 1)]))
        cv.line(img, s, e, color, thickness, cv.LINE_AA)


class EventClipPlayer:
    def __init__(self, sensor_dir, frame_shape, colors=None,
                 show_thumbnails=True, show_track_line=True, show_fps=True):
        self.sensor_dir = sensor_dir
        self.frame_shape = frame_shape  # (H, W) of working resolution
        self.colors = colors or {}
        self.show_thumbnails = show_thumbnails
        self.show_track_line = show_track_line
        self.show_fps = show_fps

        self.video_clips_dir = os.path.join(sensor_dir, "video_clips")
        self.events_json_dir = os.path.join(sensor_dir, "Events_History_Data")
        self.data_dir = os.path.join(sensor_dir, "Data")
        # playback state
        self._cap = None
        self._active = False
        self._event_id = None
        self.frame_id = None
        self.event_lo = None
        self.event_hi = None
        self.is_paused = False

        # per-frame data
        self.bb_by_fid = {}
        self.live_anom_by_fid = {}
        self.live_score_by_fid = {}
        self.poly_by_fid = {}

        # inference cache
        self.last_inf = {"detector": "", "class": "", "last_fid": None}
        self.inference_frames_index = None
        self.inference_frames_set = set()
        self.detector_list = None
        self.class_list = None
        self.event_last_inf_fid = None
        self.past_last_inference = False

        # trajectory
        self.path_mapping = {}
        self.path_color = (255, 0, 255)

        # Re-ID chain state
        self._is_reid_event = False
        self._reid_chain_id = None
        self._reid_part_by_fid = {}  # fid -> part index
        self._reid_part_oids = {}    # part index -> member event ID (for thumbnails)
        self._reid_part_colors = REID_PART_COLORS

        # mouse wheel state (flag-based, consumed in tick)
        self._wheel_direction = 0   # -1=backward, 0=none, +1=forward
        self._wheel_shift = False

        # thumbnail
        self._thumb_img = None
        self._thumb_event_id = None
        self._thumb_fid = None
        self._thumb_initialized = False

        # timing
        self._target_ms = 40.0
        self._fps_last_t = 0.0
        self._fps_frames = 0
        self._fps_value = 0.0

        # display
        self._bb_color = (0, 255, 0)
        self._now_str = ""
        self._predicted_label = ""
        self._last_frame = None
        self._window_created = False

    def open(self, event_id, clip_ids=None):
        """Open an event for playback. Returns True on success."""
        self.close()
        self._event_id = int(event_id)

        # Load event JSON
        json_path = os.path.join(self.events_json_dir, f"{self._event_id}.json")
        if not os.path.exists(json_path):
            json_path2 = os.path.join(self.events_json_dir, str(self._event_id))
            if os.path.exists(json_path2):
                json_path = json_path2
            else:
                print(f"[clip_player] event JSON not found: {json_path}")
                return False

        try:
            with open(json_path, "r") as f:
                data = json.load(f)
        except Exception as e:
            print(f"[clip_player] failed to load event JSON: {e}")
            return False

        # Detect Re-ID aggregator event
        _ph = data.get("path_history", {})
        self._is_reid_event = _ph.get("is_reid_event", False) and not _ph.get("bbox")
        self._reid_chain_id = _ph.get("reid_chain_id")
        self._reid_part_by_fid = {}

        start_frame = data["playbackStartFrame"]
        end_frame = data["playbackEndFrame"]
        self._predicted_label = data.get("class", "")
        self._now_str = data.get("nowStr", "")

        self.event_lo = int(start_frame)
        self.event_hi = int(end_frame)

        # Build per-frame lookup dicts
        self.bb_by_fid = {}
        self.live_score_by_fid = {}
        self.poly_by_fid = {}
        self.live_anom_by_fid = {}

        if self._is_reid_event:
            # Re-ID chain: flatten trail bboxes from all parts,
            # interpolating between decimated keyframes to fill every frame.
            trails = _ph.get("reid_chain_trails", [])
            for part_idx, trail in enumerate(trails):
                raw = trail.get("bboxes", [])
                # Collect keyframes for this part (sorted by fid)
                keyframes = []
                for bbox_entry in raw:
                    if len(bbox_entry) >= 5:
                        keyframes.append((int(bbox_entry[4]),
                                          int(bbox_entry[0]), int(bbox_entry[1]),
                                          int(bbox_entry[2]), int(bbox_entry[3])))
                keyframes.sort(key=lambda t: t[0])
                # Interpolate between consecutive keyframes
                for ki in range(len(keyframes)):
                    fid_k, x1_k, y1_k, x2_k, y2_k = keyframes[ki]
                    self.bb_by_fid[fid_k] = (x1_k, y1_k, x2_k, y2_k)
                    self._reid_part_by_fid[fid_k] = part_idx
                    if ki + 1 < len(keyframes):
                        fid_n, x1_n, y1_n, x2_n, y2_n = keyframes[ki + 1]
                        gap = fid_n - fid_k
                        if gap > 1:
                            for fi in range(fid_k + 1, fid_n):
                                t = (fi - fid_k) / gap
                                self.bb_by_fid[fi] = (
                                    int(x1_k + (x1_n - x1_k) * t),
                                    int(y1_k + (y1_n - y1_k) * t),
                                    int(x2_k + (x2_n - x2_k) * t),
                                    int(y2_k + (y2_n - y2_k) * t),
                                )
                                self._reid_part_by_fid[fi] = part_idx

            # Map reid_frame_ids -> live scores/alerts
            reid_fids = _ph.get("reid_frame_ids", [])
            reid_scores = _ph.get("reid_live_scores", [])
            reid_alerts = _ph.get("reid_live_alerts", [])
            for i, fid in enumerate(reid_fids):
                fid = int(fid)
                if i < len(reid_scores):
                    s = reid_scores[i]
                    if s is not None and np.isfinite(s):
                        self.live_score_by_fid[fid] = float(s)
                if i < len(reid_alerts):
                    self.live_anom_by_fid[fid] = int(reid_alerts[i])

            # No per-frame inference data for Re-ID aggregator
            self.detector_list = np.array([])
            self.class_list = np.array([])
            self.inference_frames_index = np.array([], dtype=np.int32)
            self.inference_frames_set = set()
            self.event_last_inf_fid = None
            self.past_last_inference = False
            self.last_inf = {"detector": "", "class": "", "last_fid": None}

            # Map trail parts to member event IDs for thumbnail lookup
            chain_id = _ph.get("reid_chain_id")
            if chain_id is not None:
                self._build_reid_part_oids(int(float(chain_id)), trails)

            print(f"[clip_player] Re-ID chain with {len(trails)} parts, {len(self.bb_by_fid)} bbox frames")
        else:
            # Regular event
            self.detector_list = np.array(list(_ph["detector"]))
            self.class_list = np.array(list(_ph["class"]))
            self.inference_frames_index = np.array(list(_ph["inference_frames"]))
            self.inference_frames_set = set(map(int, self.inference_frames_index.tolist()))
            live_anom = np.array(list(_ph.get("live_novelty", [])), dtype=np.int32)
            poly_list = _ph.get("polygon", [])
            live_score = np.array(list(_ph.get("live_score", [])), dtype=np.float32)
            bb_list = _ph.get("bbox", [])

            if self.inference_frames_index is not None and len(self.inference_frames_index) > 0:
                self.event_last_inf_fid = int(np.max(self.inference_frames_index))
            else:
                self.event_last_inf_fid = None

            self.past_last_inference = False
            self.last_inf = {"detector": "", "class": "", "last_fid": None}

            for i, (x1, y1, x2, y2, fid) in enumerate(bb_list):
                fid = int(fid)
                self.bb_by_fid[fid] = (int(x1), int(y1), int(x2), int(y2))
                if i < len(live_score) and np.isfinite(live_score[i]):
                    self.live_score_by_fid[fid] = float(live_score[i])
                if i < len(poly_list):
                    self.poly_by_fid[fid] = str(poly_list[i]).strip()
                if i < len(live_anom):
                    self.live_anom_by_fid[fid] = int(live_anom[i])

        self.path_mapping = {}
        self._bb_color = self.colors.get(self._predicted_label, (0, 255, 0))
        self.path_color = (255, 0, 255)

        # Discover clip IDs
        if clip_ids is None:
            clip_ids = self._discover_clip_ids()

        self._cap = VirtualClipCapture(self.video_clips_dir, clip_ids)
        if not self._cap.isOpened():
            print(f"[clip_player] no valid clips found for event {self._event_id}")
            self._cap = None
            return False

        fps = self._cap.get_fps(default=25.0)
        self._target_ms = 1000.0 / max(fps, 1e-6)

        self._cap.seek_global(self.event_lo)

        # Read first frame for window sizing
        fid_before = self._cap.tell_global()
        ret, frame = self._cap.read()
        if not ret:
            print(f"[clip_player] failed to read first frame")
            self._cap.release()
            self._cap = None
            return False

        self.frame_id = fid_before

        # Scale bboxes from working resolution to clip resolution
        src_h, src_w = int(self.frame_shape[0]), int(self.frame_shape[1])
        dst_h, dst_w = frame.shape[:2]

        bb_scaled = {}
        for fid_, (x1_, y1_, x2_, y2_) in self.bb_by_fid.items():
            bb_scaled[fid_] = scale_xyxy(x1_, y1_, x2_, y2_, (src_w, src_h), (dst_w, dst_h))
        self.bb_by_fid = bb_scaled

        # Create window — use default (AUTOSIZE) like eventsReview;
        # WINDOW_NORMAL on GTK3 can intercept scroll events.
        cv.namedWindow(WINDOW_TITLE)
        self._window_created = True
        if self._is_reid_event and self._reid_chain_id is not None:
            cv.setWindowTitle(WINDOW_TITLE, f"ReID {self._reid_chain_id}  |  {self._predicted_label}")
        else:
            cv.setWindowTitle(WINDOW_TITLE, f"ID {self._event_id}  |  {self._predicted_label}")
        cv.imshow(WINDOW_TITLE, frame)

        # Mouse callback — set flag only, consumed in tick()
        self._mouse_cb = self._make_mouse_callback()
        cv.setMouseCallback(WINDOW_TITLE, self._mouse_cb)

        self._last_frame = frame
        self._fps_last_t = time.perf_counter()
        self._fps_frames = 0
        self._fps_value = 0.0
        self._thumb_initialized = False
        self._thumb_img = None
        self.is_paused = False
        self._active = True

        return True

    def _build_reid_part_oids(self, chain_id, trails):
        """Map trail part indices to member event IDs from CSV."""
        self._reid_part_oids = {}
        try:
            import display_utils
            df = display_utils.load_events_csv(self.data_dir, dtype={"User Class": "str"})
        except Exception:
            return
        if df.empty or "ReID Chain" not in df.columns:
            return

        has_reid_flag = "Is ReID Event" in df.columns
        members = []
        seen = set()

        # Originator
        orig = df[df["Object ID"] == chain_id]
        if not orig.empty:
            r = orig.iloc[0]
            if not has_reid_flag or r.get("Is ReID Event", 0) != 1:
                members.append((int(r["Object ID"]), int(r.get("Start Frame", 0))))
                seen.add(int(r["Object ID"]))

        # Other chain members
        chain_rows = df[pd.to_numeric(df["ReID Chain"], errors="coerce") == float(chain_id)]
        for _, r in chain_rows.iterrows():
            if has_reid_flag and r.get("Is ReID Event", 0) == 1:
                continue
            oid = int(r["Object ID"])
            if oid in seen:
                continue
            seen.add(oid)
            members.append((oid, int(r.get("Start Frame", 0))))

        # Sort by start frame to match trail part order
        members.sort(key=lambda t: t[1])
        for i, (oid, _) in enumerate(members):
            if i < len(trails):
                self._reid_part_oids[i] = oid

    def _discover_clip_ids(self):
        """Best-effort clip ID discovery for the current event."""
        # 1) Try CSV (partitioned or legacy)
        try:
            import display_utils
            df = display_utils.load_events_csv(self.data_dir, dtype={"User Class": "str"})
            if not df.empty:
                ids = _get_event_clip_ids(df, objectID=self._event_id,
                                          fallback_clip_id=self._event_id)
                if ids:
                    return ids
        except Exception:
            pass

        # 2) Fallback: scan sidecar JSONs for overlap with event frame range
        try:
            import glob as _glob
            sidecars = sorted(_glob.glob(os.path.join(self.video_clips_dir, "clip_*.mp4.json")))
            candidates = []
            for sc in sidecars:
                with open(sc) as f:
                    meta = json.load(f)
                s, e = int(meta["startFrame"]), int(meta["endFrame"])
                if s <= self.event_hi and e >= self.event_lo:
                    # extract clip id from filename
                    import re
                    m = re.search(r"clip_(\d+)\.mp4\.json$", os.path.basename(sc))
                    if m:
                        candidates.append(int(m.group(1)))
            if candidates:
                return candidates
        except Exception:
            pass

        # 3) Last resort
        return [self._event_id]

    def _sync_last_inf_cache_to_fid(self, cur_fid):
        """Recompute inference cache after seek/rewind."""
        if cur_fid is None or self.inference_frames_index is None or len(self.inference_frames_index) == 0:
            self.last_inf.update({"detector": "", "class": "", "last_fid": None})
            self.past_last_inference = False
            return

        self.past_last_inference = (
            self.event_last_inf_fid is not None and cur_fid >= self.event_last_inf_fid
        )

        idx = np.where(self.inference_frames_index <= int(cur_fid))[0]
        if len(idx) == 0:
            self.last_inf.update({"detector": "", "class": "", "last_fid": None})
            return

        j = int(idx[-1])
        fid0 = int(self.inference_frames_index[j])
        det = self.detector_list[j] if self.detector_list is not None and len(self.detector_list) > j else ""
        cls = self.class_list[j] if self.class_list is not None and len(self.class_list) > j else ""
        self.last_inf["detector"] = det if det is not None else ""
        self.last_inf["class"] = cls if cls is not None else ""
        self.last_inf["last_fid"] = fid0

    def tick(self):
        """Advance one frame. Returns True if still active."""
        if not self._active or self._cap is None:
            return False

        t_loop0 = time.perf_counter()
        ret = False
        frame = None

        # FPS tracking
        if self.show_fps and not self.is_paused:
            self._fps_frames += 1
            now_t = time.perf_counter()
            dt = now_t - self._fps_last_t
            if dt >= 0.5:
                self._fps_value = self._fps_frames / dt
                self._fps_frames = 0
                self._fps_last_t = now_t

        # Read frame
        if not self.is_paused:
            fid_before = self._cap.tell_global()
            if fid_before is None or fid_before < self.event_lo or fid_before > self.event_hi:
                self._cap.seek_global(self.event_lo)
                fid_before = self.event_lo
                self._sync_last_inf_cache_to_fid(self.event_lo)

            ret, frame = self._cap.read()
            if ret:
                self.frame_id = fid_before
                self._last_frame = frame.copy()

        # Render
        if self._last_frame is not None:
            display = self._last_frame.copy()
            self._render_overlays(display, ret)
            cv.imshow(WINDOW_TITLE, display)

        # Auto-loop on end-of-video
        if not ret and not self.is_paused:
            self._cap.seek_global(self.event_lo)
            self.frame_id = self.event_lo - 1
            self.path_mapping.clear()
            self.past_last_inference = False
            self.last_inf.update({"detector": "", "class": "", "last_fid": None})

        # Handle input
        elapsed_ms = (time.perf_counter() - t_loop0) * 1000.0
        wait_ms = 1 if self.is_paused else max(1, int(self._target_ms - elapsed_ms))
        key = cv.waitKeyEx(wait_ms)

        if key == -1:
            pass
        elif (key & 0xFF) == 27:  # ESC
            self._active = False
            return False
        elif (key & 0xFF) == 32:  # Space
            self.is_paused = not self.is_paused
        elif self.is_paused:
            masked = key & 0xFF
            if masked == 83 or key == 65363:  # Right arrow
                self._seek_relative(1)
            elif masked == 81 or key == 65361:  # Left arrow
                self._seek_relative(-1)

        # Consume mouse wheel flag
        if self._wheel_direction != 0:
            self.is_paused = True
            self.handle_mouse_wheel(self._wheel_direction, shift=self._wheel_shift)
            self._wheel_direction = 0

        return True

    def _seek_relative(self, direction):
        """Seek forward/backward by step frames, wrapping within event bounds."""
        step = compute_wheel_step(self.event_lo, self.event_hi)
        target = self.frame_id + direction * step

        if target > self.event_hi:
            target = self.event_lo
        elif target < self.event_lo:
            target = self.event_hi

        self._cap.seek_global(target)
        self.frame_id = target

        # Read the frame at the seek position
        fid_before = self._cap.tell_global()
        ret, frame = self._cap.read()
        if ret:
            self.frame_id = fid_before
            self._last_frame = frame.copy()

        prune_path_after_seek(self.path_mapping, self.frame_id)
        self._sync_last_inf_cache_to_fid(self.frame_id)

    def _make_mouse_callback(self):
        """Create mouse callback bound to this instance (prevent GC of closure)."""
        def _cb(event, x, y, flags, param):
            if event == cv.EVENT_MOUSEWHEEL:
                try:
                    d = cv.getMouseWheelDelta(flags)
                except Exception:
                    d = -120 if flags < 0 else 120
                self._wheel_direction = 1 if d < 0 else -1
                self._wheel_shift = bool(flags & cv.EVENT_FLAG_SHIFTKEY)
        return _cb

    def handle_mouse_wheel(self, direction, shift=False):
        """Inject mouse wheel event: direction +1=forward, -1=backward."""
        if not self._active:
            return
        self.is_paused = True
        step = compute_wheel_step(self.event_lo, self.event_hi)
        if shift:
            step = 1
        self._seek_relative(direction)

    def _get_reid_part_color(self, fid):
        """Get bbox/trajectory color for a Re-ID chain part."""
        part_idx = self._reid_part_by_fid.get(fid, 0)
        return self._reid_part_colors[part_idx % len(self._reid_part_colors)]

    def _render_overlays(self, display, has_new_frame):
        """Draw bbox, trajectory, inference text, thumbnail, and HUD on display frame."""
        fid = self.frame_id
        if fid is None:
            return

        x1 = y1 = x2 = y2 = None
        if fid in self.bb_by_fid:
            x1, y1, x2, y2 = self.bb_by_fid[fid]

        # Trajectory
        if x1 is not None:
            cx = (x1 + x2) // 2
            cy = (y1 + y2) // 2
            self.path_mapping[fid] = (cx, cy)

            for f in list(self.path_mapping.keys()):
                if f > fid:
                    del self.path_mapping[f]

            if self.show_track_line:
                ids = sorted(self.path_mapping.keys())
                if self._is_reid_event:
                    # Per-part colored trajectory; dashed style across part boundaries
                    for a, b in zip(ids, ids[1:]):
                        part_a = self._reid_part_by_fid.get(a, -1)
                        part_b = self._reid_part_by_fid.get(b, -1)
                        if part_a == part_b:
                            cv.line(display, self.path_mapping[a], self.path_mapping[b],
                                    self._get_reid_part_color(b), 2, cv.LINE_AA)
                        else:
                            # Gap between parts: draw dashed orange line
                            _draw_dashed_line(display, self.path_mapping[a], self.path_mapping[b],
                                              (0, 165, 255), 1, 8)
                else:
                    for a, b in zip(ids, ids[1:]):
                        cv.line(display, self.path_mapping[a], self.path_mapping[b],
                                self.path_color, 2)

        # Bbox
        if x1 is not None:
            is_live_anom = int(self.live_anom_by_fid.get(int(fid), 0)) == 1
            if is_live_anom:
                rect_color = (0, 0, 255)
            elif self._is_reid_event:
                rect_color = self._get_reid_part_color(fid)
            else:
                rect_color = self._bb_color
            cv.rectangle(display, (x1, y1), (x2, y2), rect_color, 2)

            if not self._is_reid_event:
                # Update inference cache (regular events only)
                if self.inference_frames_index is not None and fid in self.inference_frames_set:
                    dets = self.detector_list[self.inference_frames_index == fid]
                    cls = self.class_list[self.inference_frames_index == fid]
                    if len(dets) > 0:
                        self.last_inf["detector"] = dets[0]
                    if len(cls) > 0:
                        self.last_inf["class"] = cls[0]
                    self.last_inf["last_fid"] = fid

                if self.event_last_inf_fid is not None and fid >= self.event_last_inf_fid:
                    self.past_last_inference = True

                if self.past_last_inference:
                    if self.last_inf["last_fid"] is None or (fid - self.last_inf["last_fid"]) > INF_TTL_FRAMES:
                        self.last_inf.update({"detector": "", "class": "", "last_fid": None})

            # Build text lines
            lines = []
            if self._is_reid_event:
                part_idx = self._reid_part_by_fid.get(fid, 0)
                lines.append(f"Part {part_idx + 1}")
            else:
                if self.last_inf["class"]:
                    lines.append(self.last_inf["class"])
                if self.last_inf["detector"]:
                    lines.append(f"({self.last_inf['detector']})")
            ls = self.live_score_by_fid.get(int(fid), None)
            if ls is not None:
                lines.append(f"live: {ls:.2f}")
            poly = self.poly_by_fid.get(int(fid), "")
            if poly:
                lines.append(f"{poly}")

            if lines:
                draw_multiline_text(display, lines, x1, y1, x2, y2,
                                    bg_color=(0, 0, 0), text_color=(0, 255, 0), alpha=0.5)

        # Thumbnail
        if self.show_thumbnails and self._event_id is not None:
            self._update_thumbnail(display, x1, y1, x2, y2)

        # HUD
        sv = 22
        hud_line = 1
        if self._is_reid_event:
            _hud_cid = self._reid_chain_id if self._reid_chain_id is not None else '?'
            draw_text_bg(display, f"ReID {_hud_cid}  |  {self._predicted_label}", (7, sv * hud_line),
                         cv.FONT_HERSHEY_SIMPLEX, 0.5, (0, 200, 255), alpha=0.5)
            hud_line += 1
        draw_text_bg(display, self._now_str, (7, sv * hud_line),
                     cv.FONT_HERSHEY_SIMPLEX, 0.5, (100, 255, 0), alpha=0.5)
        hud_line += 1
        draw_text_bg(display, f"Frame: {fid}", (7, sv * hud_line),
                     cv.FONT_HERSHEY_SIMPLEX, 0.5, (100, 255, 0), alpha=0.5)
        hud_line += 1
        if self.show_fps and not self.is_paused:
            draw_text_bg(display, f"FPS: {self._fps_value:.0f}", (7, sv * hud_line),
                         cv.FONT_HERSHEY_SIMPLEX, 0.5, (100, 255, 0), alpha=0.5)

    def _update_thumbnail(self, display, x1, y1, x2, y2):
        """Update and show thumbnail window."""
        if x1 is None:
            if self._thumb_initialized and self._thumb_img is not None:
                cv.imshow(THUMB_WIN_TITLE, self._thumb_img)
            return

        need_new = (
            self._thumb_event_id != self._event_id or
            self._thumb_fid != self.frame_id or
            self._thumb_img is None
        )

        if need_new:
            # For ReID events, use the member's event ID for this trail part
            thumb_oid = self._event_id
            if self._is_reid_event:
                part = self._reid_part_by_fid.get(int(self.frame_id))
                if part is not None and part in self._reid_part_oids:
                    thumb_oid = self._reid_part_oids[part]
            img = get_thumb_from_images(int(thumb_oid), int(self.frame_id),
                                        out_size=THUMB_SIZE)
            if img is None:
                bbox = (x1, y1, x2, y2)
                img = _safe_crop_thumb_from_frame(self._last_frame, bbox,
                                                  out_size=THUMB_SIZE, pad=3)

            if img is not None:
                self._thumb_img = img
                self._thumb_event_id = self._event_id
                self._thumb_fid = self.frame_id

                if not self._thumb_initialized:
                    cv.namedWindow(THUMB_WIN_TITLE, cv.WINDOW_AUTOSIZE)
                    self._thumb_initialized = True

                cv.imshow(THUMB_WIN_TITLE, img)
            elif self._thumb_initialized and self._thumb_img is not None:
                cv.imshow(THUMB_WIN_TITLE, self._thumb_img)
        elif self._thumb_initialized and self._thumb_img is not None:
            cv.imshow(THUMB_WIN_TITLE, self._thumb_img)

    @property
    def is_active(self):
        return self._active

    def close(self):
        """Release resources and destroy windows."""
        if self._cap is not None:
            self._cap.release()
            self._cap = None
        if self._window_created:
            safe_destroy_window(WINDOW_TITLE)
            self._window_created = False
        if self._thumb_initialized:
            safe_destroy_window(THUMB_WIN_TITLE)
            self._thumb_initialized = False
        self._active = False
        self._thumb_img = None
        self.path_mapping.clear()


def main():
    ap = argparse.ArgumentParser(description="Play an event clip with overlays")
    ap.add_argument("--sensor_dir", required=True, help="Path to sensor_X directory")
    ap.add_argument("--event_id", type=int, required=True, help="Event/object ID to play")
    args = ap.parse_args()

    sensor_dir = args.sensor_dir
    data_dir = os.path.join(sensor_dir, "Data")

    # Load frame_shape
    frame_shape_path = os.path.join(data_dir, "frame_shape.pkl")
    if not os.path.exists(frame_shape_path):
        print(f"[clip_player] frame_shape.pkl not found: {frame_shape_path}")
        return
    with open(frame_shape_path, "rb") as f:
        frame_shape = pickle.load(f)

    # Load colors from classes.json
    colors = {}
    classes_json = os.path.join(os.path.dirname(os.path.abspath(__file__)), "classes.json")
    if os.path.exists(classes_json):
        try:
            with open(classes_json, "r") as f:
                cdata = json.load(f)
            colors = {cls: tuple(info.get("color", (0, 255, 0))) for cls, info in cdata.items()}
        except Exception:
            pass

    # Init image thumbnails
    init_images_thumbs(sensor_dir)

    player = EventClipPlayer(sensor_dir, frame_shape, colors=colors)
    if not player.open(args.event_id):
        return

    try:
        while player.tick():
            pass
    except KeyboardInterrupt:
        pass
    finally:
        player.close()


if __name__ == "__main__":
    main()
