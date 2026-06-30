# polygon_editor.py
"""
PolygonEditor — integrated polygon editor for videoPipeline.py.

Two polygon types:
  - Zone     : analysis regions (polygons.json + polygon_mask.npy in raw resolution)
  - Ignore   : filter detections inside area (ignore_polygons.json in raw resolution)

All points stored in raw (original) resolution.
Coordinate transforms use the shared PanZoomProcessor.
"""

import time
import json
import os
import warnings

import cv2
import numpy as np


# ── constants ────────────────────────────────────────────────────────────────

COLOR_PALETTE = [
    (255,   0,   0),   # blue
    (  0, 255,   0),   # green
    (255, 255,   0),   # cyan
    (255,   0, 255),   # magenta
    (  0, 255, 255),   # yellow
    (255, 128,   0),   # azure
    (128,   0, 255),   # violet
    (  0, 128, 255),   # orange
    (128, 128,   0),   # teal
    (  0, 255, 128),   # spring green
    # red (0, 0, 255) is intentionally excluded — reserved for ignore areas
]

_FONT       = cv2.FONT_HERSHEY_SIMPLEX
_FONT_SCALE = 0.55
_THICKNESS  = 1

# Enter key codes (raw and masked)
_ENTER_MASKED = {13, 10, 141}
_ENTER_RAW    = {65421, 65293}

_IGNORE_COLOR = (0, 0, 220)   # red (BGR)


# ── _TextInput ────────────────────────────────────────────────────────────────

class _TextInput:
    """Non-blocking on-screen text field driven by the cv2.waitKey loop."""

    def __init__(self, prompt, on_confirm, on_cancel, default=""):
        self.prompt     = prompt
        self.value      = default
        self.on_confirm = on_confirm
        self.on_cancel  = on_cancel

    def handle_key(self, key):
        k = key & 0xFF
        if k == 27:                                    # ESC → cancel
            self.on_cancel()
        elif k in _ENTER_MASKED or key in _ENTER_RAW:  # Enter → confirm
            self.on_confirm(self.value)
        elif k in (8, 127):                            # Backspace / Del
            self.value = self.value[:-1]
        elif 32 <= k <= 126:                           # printable ASCII
            self.value += chr(k)
        elif 176 <= k <= 185:                          # KP_0–KP_9
            self.value += str(k - 176)
        elif k == 174:                                 # KP_Decimal
            self.value += "."


# ── PolygonEditor ─────────────────────────────────────────────────────────────

class PolygonEditor:
    """
    Interactive polygon editor embedded in the video pipeline window.

    Usage inside VideoPipeline:
        self.poly_editor = PolygonEditor(raw_w, raw_h, full_w, full_h, panzoom)
        self.poly_editor.load(data_dir)
        # each frame:
        self.poly_editor.render_overlay(self.current_frame_display)
        # on key event (raw, unmasked):
        consumed = self.poly_editor.handle_key(raw_key)
        # on mouse event:
        self.poly_editor.handle_mouse(event, x, y, flags)
    """

    _PENDING = "__pending__"

    def __init__(self, raw_w, raw_h, full_w, full_h, panzoom):
        """
        raw_w / raw_h : original (capture) resolution
        full_w / full_h : rescaled working resolution (what panzoom coordinates use)
        panzoom : PanZoomProcessor instance (shared with the pipeline)
        """
        self.raw_w   = raw_w
        self.raw_h   = raw_h
        self.full_w  = full_w
        self.full_h  = full_h
        self.panzoom = panzoom

        # Zone polygon state
        self.zone_polygons       = []   # [{"points":[(x,y)…], "label":str, "weight":float}]
        self.zone_label_registry = {}   # {"label": {"id":int, "color":[B,G,R]}}
        self.zone_mask           = np.zeros((raw_h, raw_w), dtype=np.uint8)

        # Ignore polygon state
        self.ignore_polygons = []   # [{"points":[(x,y)…]}]

        # Cached working-resolution ignore mask (for early fgmask masking)
        self._working_ignore_mask = None   # np.uint8 at (full_h, full_w), 255=ignore
        self._working_ignore_dirty = True  # rebuild on first call / after edits

        # Editor mode: which top-level editor is active
        self.editor_mode = None   # None | "zone" | "ignore"

        # Drawing state (for manual polygon drawing in both zone & ignore)
        self.draw_mode       = None   # None | "zone" | "ignore"
        self.current_polygon = []     # in-progress raw coords

        # Ignore editor sub-mode
        self.ignore_sub_mode = "sam"  # "sam" | "manual"

        # SAM state (lazy-loaded)
        self._sam = None              # SAMSegmentor instance (or None)
        self._sam_pending_bgr = None  # pending BGR frame (before SAM loads)
        self._sam_frame_rgb = None    # current frame for SAM (RGB, raw resolution)
        self._sam_positive = []       # [(x,y), ...] in raw resolution
        self._sam_negative = []       # [(x,y), ...] in raw resolution
        self._sam_masks = None        # 3×H×W bool array
        self._sam_scores = None       # 3-element float array
        self._sam_active_idx = 1      # default to mask 2 (medium scope)
        self._sam_epsilon = 0.003     # polygon simplification
        self._sam_polygons = []       # extracted polygon contours from active mask

        # Selection state
        self.selected_type = None   # "zone" | "ignore" | None
        self.selected_idx  = None   # int | None

        # UI state
        self._text_input  = None    # _TextInput | None (active on-screen input)
        self.help_visible = False
        self._cursor_disp = (0, 0)
        self._cursor_in_frame = False  # tracks whether mouse is over the video frame

        # Set to True whenever zone_mask changes; pipeline reads and reloads polygons_mask
        self.mask_dirty = False

        # When False, polygon selection via double-click is disabled
        self.polygons_visible = True

        # Stored after load() so save callbacks can reach it
        self._data_dir = None

    # ── public API ────────────────────────────────────────────────────────────

    def load(self, data_dir):
        """Load zone polygons and ignore polygons from data_dir."""
        self._data_dir = data_dir

        zones_path   = os.path.join(data_dir, "polygons.json")
        mask_path    = os.path.join(data_dir, "polygon_mask.npy")
        ignores_path = os.path.join(data_dir, "ignore_polygons.json")

        # ── zone polygons ──
        if os.path.exists(zones_path):
            try:
                with open(zones_path, 'r') as f:
                    data = json.load(f)
                self.zone_polygons[:] = data.get("polygons", [])
                self.zone_label_registry.clear()
                self.zone_label_registry.update(data.get("labels", {}))
                for p in self.zone_polygons:
                    if "weight" not in p:
                        p["weight"] = 1.0
                if os.path.exists(mask_path):
                    m = np.load(mask_path)
                    if m.shape == (self.raw_h, self.raw_w):
                        self.zone_mask[:] = m
                    else:
                        print(f"[PolygonEditor] Mask shape mismatch {m.shape} vs "
                              f"({self.raw_h},{self.raw_w}); rebuilding.")
                        self._rebuild_zone_mask()
                else:
                    self._rebuild_zone_mask()
                print(f"[PolygonEditor] Loaded {len(self.zone_polygons)} zone polygon(s).")
            except Exception as e:
                print(f"[PolygonEditor] Could not load zones: {e}")

        # ── ignore polygons ──
        if os.path.exists(ignores_path):
            try:
                with open(ignores_path, 'r') as f:
                    data = json.load(f)
                self.ignore_polygons[:] = data.get("polygons", [])
                print(f"[PolygonEditor] Loaded {len(self.ignore_polygons)} ignore polygon(s).")
            except Exception as e:
                print(f"[PolygonEditor] Could not load ignores: {e}")

    def save_zones(self, data_dir):
        """Save zone polygons to polygons.json and polygon_mask.npy (compact IDs)."""
        zones_path = os.path.join(data_dir, "polygons.json")
        mask_path  = os.path.join(data_dir, "polygon_mask.npy")

        # Remove the pending placeholder label
        self.zone_label_registry.pop(self._PENDING, None)

        # Compact IDs: 1, 2, 3, …
        used = {p["label"] for p in self.zone_polygons}
        active = sorted(
            ((k, v) for k, v in self.zone_label_registry.items() if k in used),
            key=lambda kv: kv[1]["id"],
        )
        self.zone_label_registry.clear()
        for new_id, (label, info) in enumerate(active, start=1):
            self.zone_label_registry[label] = {"id": new_id, "color": info["color"]}

        self._rebuild_zone_mask()

        with open(zones_path, 'w') as f:
            json.dump({"polygons": self.zone_polygons,
                       "labels":   self.zone_label_registry}, f, indent=2)
        np.save(mask_path, self.zone_mask)
        print(f"[PolygonEditor] Saved {len(self.zone_polygons)} zone polygon(s).")

    def save_ignores(self, data_dir):
        """Save ignore polygons to ignore_polygons.json."""
        ignores_path = os.path.join(data_dir, "ignore_polygons.json")
        with open(ignores_path, 'w') as f:
            json.dump({"polygons": self.ignore_polygons}, f, indent=2)
        print(f"[PolygonEditor] Saved {len(self.ignore_polygons)} ignore polygon(s).")

    def get_zone_mask(self):
        """Return zone mask in raw resolution (uint8)."""
        return self.zone_mask.copy()

    def get_zone_label_registry(self):
        """Return the zone label registry dict."""
        return dict(self.zone_label_registry)

    # ── key handling ──────────────────────────────────────────────────────────

    def handle_key(self, key):
        """
        Process a raw (unmasked) key from cv2.waitKey.
        Returns True if the key was consumed (caller should not process further).
        """
        k = key & 0xFF

        # Text input captures all keys
        if self._text_input is not None:
            self._text_input.handle_key(key)
            return True

        # ── N: enter zone editor (or exit ignore first) ──
        if k in (ord('n'), ord('N')):
            if self.editor_mode == "ignore":
                self._exit_ignore_editor()
            if self.editor_mode is None:
                self.editor_mode = "zone"
                self.draw_mode = "zone"
                self.current_polygon = []
                self.selected_type = None
                self.selected_idx  = None
                print("[PolygonEditor] Zone draw mode: left-click to add points, Enter to close.")
            return True

        # ── I: enter ignore editor (or exit zone first) ──
        if k in (ord('i'), ord('I')):
            if self.editor_mode == "zone":
                self.current_polygon.clear()
                self.draw_mode = None
                self.editor_mode = None
            if self.editor_mode is None:
                self._enter_ignore_editor()
            return True

        # ── Keys only active inside ignore editor ──
        if self.editor_mode == "ignore":
            return self._handle_ignore_key(key, k)

        # ── Keys only active inside zone editor ──
        if self.editor_mode == "zone":
            return self._handle_zone_key(key, k)

        # ── No editor active — handle common keys ──

        # toggle help
        if k in (ord('h'), ord('H')):
            self.help_visible = not self.help_visible
            return True

        # delete selected polygon
        if k == 255 or key in (65535, 65439):   # Del / KP_Del
            if self.selected_idx is not None:
                self._delete_selected()
                return True
            return False

        # change zone weight
        if k in (ord('w'), ord('W')):
            if self.selected_type == "zone" and self.selected_idx is not None:
                self._change_zone_weight()
                return True
            return False

        # change zone label
        if k in (ord('l'), ord('L')):
            if self.selected_type == "zone" and self.selected_idx is not None:
                self._change_zone_label()
                return True
            return False

        # ESC: deselect → propagate
        if k == 27:
            if self.selected_idx is not None:
                self.selected_type = None
                self.selected_idx  = None
                return True
            return False   # not consumed → pipeline may exit

        return False

    # ── zone editor key handling ──────────────────────────────────────────

    def _handle_zone_key(self, key, k):
        """Handle keys while in zone editor mode."""
        # close polygon
        if k in _ENTER_MASKED or key in _ENTER_RAW:
            if self.draw_mode == "zone":
                self._close_polygon()
            return True

        # undo last point
        if k in (8, 127):
            if self.current_polygon:
                self.current_polygon.pop()
            return True

        # toggle help
        if k in (ord('h'), ord('H')):
            self.help_visible = not self.help_visible
            return True

        # delete selected
        if k == 255 or key in (65535, 65439):
            if self.selected_idx is not None:
                self._delete_selected()
                return True
            return False

        # ESC: cancel zone drawing → exit zone editor
        if k == 27:
            self.current_polygon.clear()
            self.draw_mode = None
            self.editor_mode = None
            return True

        return True  # consume all keys while in zone editor

    # ── ignore editor key handling ────────────────────────────────────────

    def _handle_ignore_key(self, key, k):
        """Handle keys while in ignore editor mode."""

        # M: toggle SAM / manual sub-mode
        if k in (ord('m'), ord('M')):
            if self.ignore_sub_mode == "sam":
                self._sam_reset_points()
                self.ignore_sub_mode = "manual"
                self.draw_mode = "ignore"
                self.current_polygon = []
                print("[PolygonEditor] Ignore mode: MANUAL (point-by-point)")
            else:
                self.current_polygon.clear()
                self.draw_mode = None
                self.ignore_sub_mode = "sam"
                print("[PolygonEditor] Ignore mode: SAM (click to segment)")
            return True

        # toggle help
        if k in (ord('h'), ord('H')):
            self.help_visible = not self.help_visible
            return True

        # delete selected
        if k == 255 or key in (65535, 65439):
            if self.selected_idx is not None:
                self._delete_selected()
                return True
            return False

        if self.ignore_sub_mode == "sam":
            return self._handle_sam_key(key, k)
        else:
            return self._handle_manual_ignore_key(key, k)

    def _handle_sam_key(self, key, k):
        """Handle keys in SAM sub-mode of ignore editor."""

        # 1/2/3: switch mask candidate
        if k == ord('1'):
            if self._sam_masks is not None:
                self._sam_active_idx = 0
                self._sam_update_polygons()
            return True
        if k == ord('2'):
            if self._sam_masks is not None:
                self._sam_active_idx = 1
                self._sam_update_polygons()
            return True
        if k == ord('3'):
            if self._sam_masks is not None:
                self._sam_active_idx = 2
                self._sam_update_polygons()
            return True

        # +/-: adjust simplification
        if k == ord('+') or k == ord('='):
            self._sam_epsilon = min(0.05, self._sam_epsilon * 1.5)
            self._sam_update_polygons()
            return True
        if k == ord('-') or k == ord('_'):
            self._sam_epsilon = max(0.0005, self._sam_epsilon / 1.5)
            self._sam_update_polygons()
            return True

        # Enter: accept SAM polygon as ignore polygon
        if k in _ENTER_MASKED or key in _ENTER_RAW:
            self._sam_accept_polygon()
            return True

        # ESC: if points exist → reset; else exit ignore editor
        if k == 27:
            if self._sam_positive or self._sam_negative:
                self._sam_reset_points()
                return True
            self._exit_ignore_editor()
            return True

        return True  # consume all keys while in SAM mode

    def _handle_manual_ignore_key(self, key, k):
        """Handle keys in manual sub-mode of ignore editor."""

        # close polygon
        if k in _ENTER_MASKED or key in _ENTER_RAW:
            if self.draw_mode == "ignore":
                self._close_polygon()
            return True

        # undo last point
        if k in (8, 127):
            if self.current_polygon:
                self.current_polygon.pop()
            return True

        # ESC: if drawing → cancel; else exit ignore editor
        if k == 27:
            if self.current_polygon:
                self.current_polygon.clear()
                return True
            self._exit_ignore_editor()
            return True

        return True  # consume all keys while in manual ignore mode

    # ── mouse handling ────────────────────────────────────────────────────────

    def set_cursor_outside(self):
        """Call when mouse moves outside the video frame area."""
        self._cursor_in_frame = False

    def handle_mouse(self, event, x, y, flags):
        """Process mouse events forwarded from the pipeline's mouse callback."""
        if event == cv2.EVENT_MOUSEMOVE:
            self._cursor_disp = (x, y)
            self._cursor_in_frame = True

        # Skip click actions during text input or before first frame
        if self._text_input is not None:
            return
        if self.panzoom.current_frame_display is None:
            return

        # Skip if modifier keys are held (let panzoom handle SHIFT/CTRL)
        if flags & (cv2.EVENT_FLAG_CTRLKEY | cv2.EVENT_FLAG_SHIFTKEY):
            return

        # SAM mode in ignore editor: left-click = positive, right-click = negative
        if self.editor_mode == "ignore" and self.ignore_sub_mode == "sam":
            if event == cv2.EVENT_LBUTTONDOWN:
                raw_x, raw_y = self._disp_to_raw(x, y)
                self._sam_positive.append((int(raw_x), int(raw_y)))
                self._sam_run()
                return
            if event == cv2.EVENT_RBUTTONDOWN:
                raw_x, raw_y = self._disp_to_raw(x, y)
                self._sam_negative.append((int(raw_x), int(raw_y)))
                if self._sam_positive:
                    self._sam_run()
                return
            # Double-click in SAM mode: select existing ignore polygon for deletion
            if event == cv2.EVENT_LBUTTONDBLCLK:
                self._select_polygon(x, y)
                return
            return

        # Manual drawing (zone or manual-ignore)
        if event == cv2.EVENT_LBUTTONDOWN:
            if self.draw_mode is not None:
                raw_x, raw_y = self._disp_to_raw(x, y)
                self.current_polygon.append((int(raw_x), int(raw_y)))

        if event == cv2.EVENT_LBUTTONDBLCLK:
            if self.draw_mode is None and self.polygons_visible:
                self._select_polygon(x, y)

    # ── detection filtering ───────────────────────────────────────────────────

    def is_ignored(self, x_raw, y_raw):
        """
        Single-point ignore test.
        x_raw / y_raw are in raw (capture) resolution coordinates.
        Returns True if the point falls inside any ignore polygon.
        """
        if not self.ignore_polygons:
            return False
        for poly in self.ignore_polygons:
            pts = np.array(poly["points"], dtype=np.float32)
            if len(pts) >= 3 and cv2.pointPolygonTest(
                    pts, (float(x_raw), float(y_raw)), False) >= 0:
                return True
        return False

    def is_ignored_batch(self, xc, yc):
        """
        Batch ignore test for vectorised VMD filtering.
        xc / yc are 1-D arrays in raw (capture) resolution coordinates.
        Returns np.bool array of same length.
        """
        result = np.zeros(len(xc), dtype=bool)
        if not self.ignore_polygons:
            return result
        raw_x = np.asarray(xc, dtype=np.float64)
        raw_y = np.asarray(yc, dtype=np.float64)
        for poly in self.ignore_polygons:
            pts = np.array(poly["points"], dtype=np.float32)
            if len(pts) < 3:
                continue
            for i in range(len(xc)):
                if not result[i]:
                    if cv2.pointPolygonTest(
                            pts, (float(raw_x[i]), float(raw_y[i])), False) >= 0:
                        result[i] = True
        return result

    def get_working_ignore_mask(self, shape):
        """Return a boolean mask at working resolution where True = ignored.

        The mask is cached and only rebuilt when ignore polygons change.
        `shape` is (h, w) of the working-resolution fgmask.
        """
        if self._working_ignore_mask is not None and not self._working_ignore_dirty:
            if self._working_ignore_mask.shape == shape:
                return self._working_ignore_mask

        mask = np.zeros(shape, dtype=np.uint8)
        h, w = shape
        sx = w / self.raw_w
        sy = h / self.raw_h
        for poly in self.ignore_polygons:
            raw_pts = np.array(poly["points"], dtype=np.float32)
            if len(raw_pts) < 3:
                continue
            # Scale raw polygon points to working resolution
            work_pts = raw_pts.copy()
            work_pts[:, 0] *= sx
            work_pts[:, 1] *= sy
            cv2.fillPoly(mask, [work_pts.astype(np.int32)], 255)
        self._working_ignore_mask = mask > 0
        self._working_ignore_dirty = False
        return self._working_ignore_mask

    # ── ignore editor lifecycle ─────────────────────────────────────────────

    def _enter_ignore_editor(self):
        """Enter ignore editor: load SAM, default to SAM sub-mode."""
        self.editor_mode = "ignore"
        self.ignore_sub_mode = "sam"
        self.draw_mode = None
        self.current_polygon = []
        self.selected_type = None
        self.selected_idx = None
        self._sam_reset_points()
        self._sam_load()
        # Grab the current frame for SAM
        self._sam_set_frame_from_pipeline()
        print("[PolygonEditor] Ignore editor: SAM mode (click objects). M=manual, ESC=exit.")

    def _exit_ignore_editor(self):
        """Exit ignore editor: unload SAM, clean up state."""
        self._sam_reset_points()
        self._sam_unload()
        self.current_polygon.clear()
        self.draw_mode = None
        self.editor_mode = None
        self.ignore_sub_mode = "sam"
        print("[PolygonEditor] Exited ignore editor.")

    def set_frame_for_sam(self, frame_bgr):
        """
        Called by the pipeline to provide the current video frame for SAM.
        frame_bgr: the raw-resolution BGR frame from the video source.
        Only converts to RGB when SAM is actually loaded (avoids wasted work).
        """
        if self._sam is not None:
            self._sam_frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        else:
            # Store BGR reference; will convert when SAM loads
            self._sam_pending_bgr = frame_bgr

    def _sam_set_frame_from_pipeline(self):
        """Convert any pending BGR frame to RGB for SAM."""
        if self._sam_frame_rgb is not None:
            return
        pending = getattr(self, '_sam_pending_bgr', None)
        if pending is not None:
            self._sam_frame_rgb = cv2.cvtColor(pending, cv2.COLOR_BGR2RGB)
            self._sam_pending_bgr = None

    # ── SAM operations ───────────────────────────────────────────────────

    def _sam_load(self):
        """Lazily load SAM model."""
        if self._sam is not None:
            return
        try:
            from sam_click_to_polygon import SAMSegmentor
            print("[PolygonEditor] Loading SAM model...")
            self._sam = SAMSegmentor()
        except Exception as e:
            print(f"[PolygonEditor] SAM load failed: {e}")
            self._sam = None

    def _sam_unload(self):
        """Unload SAM model and free GPU memory."""
        if self._sam is None:
            return
        del self._sam
        self._sam = None
        self._sam_frame_rgb = None
        try:
            import torch
            torch.cuda.empty_cache()
        except Exception:
            pass
        print("[PolygonEditor] SAM model unloaded.")

    def _sam_run(self):
        """Run SAM inference with current positive/negative points."""
        if self._sam is None or self._sam_frame_rgb is None:
            return
        if not self._sam_positive:
            return

        t0 = time.time()
        self._sam_masks, self._sam_scores = self._sam.segment(
            self._sam_frame_rgb, self._sam_positive, self._sam_negative
        )
        dt = time.time() - t0
        print(f"[PolygonEditor] SAM: {dt*1000:.0f}ms | "
              f"scores: {', '.join(f'{s:.3f}' for s in self._sam_scores)}")
        self._sam_update_polygons()

    def _sam_update_polygons(self):
        """Extract polygon contours from the active SAM mask."""
        if self._sam_masks is None:
            self._sam_polygons = []
            return
        from sam_click_to_polygon import mask_to_polygons
        mask = self._sam_masks[self._sam_active_idx]
        self._sam_polygons = mask_to_polygons(mask, self._sam_epsilon)

    def _sam_accept_polygon(self):
        """Accept the largest SAM polygon as an ignore polygon."""
        if not self._sam_polygons:
            print("[PolygonEditor] No polygon to accept.")
            return
        poly = self._sam_polygons[0]  # largest
        # SAM frame is always raw resolution (ct.full_frame from pipeline),
        # so polygon points are already in raw coords — matches ignore_polygons format
        self.ignore_polygons.append({"points": poly.tolist()})
        self._working_ignore_dirty = True
        if self._data_dir:
            self.save_ignores(self._data_dir)
        print(f"[PolygonEditor] Accepted ignore polygon ({len(poly)} vertices)")
        self._sam_reset_points()

    def _sam_reset_points(self):
        """Clear SAM interaction state (keep model loaded)."""
        self._sam_positive.clear()
        self._sam_negative.clear()
        self._sam_masks = None
        self._sam_scores = None
        self._sam_polygons = []

    # ── rendering ─────────────────────────────────────────────────────────────

    def render_overlay(self, canvas):
        """Draw all editor overlays onto canvas (display-resolution image, in-place)."""
        self._draw_zone_polygons(canvas)
        self._draw_ignore_polygons(canvas)
        self._draw_sam_preview(canvas)
        self._draw_in_progress(canvas)
        self._draw_status_bar(canvas)
        if self._text_input is not None:
            self._draw_text_input(canvas)
        if self.help_visible:
            self._draw_help_overlay(canvas)

    # ── polygon operations ────────────────────────────────────────────────────

    def _close_polygon(self):
        if len(self.current_polygon) < 3:
            print("[PolygonEditor] Need at least 3 points to close polygon.")
            return
        if self.draw_mode == "zone":
            self._close_zone_polygon()
        elif self.draw_mode == "ignore":
            self._close_ignore_polygon()

    def _close_zone_polygon(self):
        pending_color = list(self._next_zone_color())
        self.zone_label_registry[self._PENDING] = {"id": 0, "color": pending_color}
        self.zone_polygons.append({
            "points": list(self.current_polygon),
            "label":  self._PENDING,
            "weight": 1.0,
        })
        self.current_polygon = []
        self.draw_mode = None

        def _ask_weight(label_text):
            def on_confirm(text):
                try:
                    weight = float(text) if text.strip() else 1.0
                except ValueError:
                    weight = 1.0
                poly = self.zone_polygons[-1]
                self._ensure_zone_label(label_text)
                poly["label"]  = label_text
                poly["weight"] = weight
                self.zone_label_registry.pop(self._PENDING, None)
                self._rebuild_zone_mask()
                self._text_input = None
                self.editor_mode = None  # zone drawing complete
                if self._data_dir:
                    self.save_zones(self._data_dir)

            def on_cancel():
                on_confirm("1")

            self._text_input = _TextInput(
                f"Weight for '{label_text}' (default 1):",
                on_confirm, on_cancel, default="1",
            )

        def on_label_confirm(text):
            label = text.strip()
            if not label:
                self.zone_polygons.pop()
                self.zone_label_registry.pop(self._PENDING, None)
                self._text_input = None
                self.editor_mode = None  # cancelled
                return
            _ask_weight(label)

        def on_label_cancel():
            self.zone_polygons.pop()
            self.zone_label_registry.pop(self._PENDING, None)
            self._text_input = None
            self.editor_mode = None  # cancelled

        self._text_input = _TextInput(
            f"Label for polygon {len(self.zone_polygons)}:",
            on_label_confirm, on_label_cancel,
        )

    def _close_ignore_polygon(self):
        self.ignore_polygons.append({"points": list(self.current_polygon)})
        self._working_ignore_dirty = True
        self.current_polygon = []
        # Stay in manual ignore mode so user can draw more polygons
        # draw_mode remains "ignore" if in manual sub-mode
        if self.editor_mode == "ignore" and self.ignore_sub_mode == "manual":
            self.draw_mode = "ignore"
        else:
            self.draw_mode = None
        self.selected_type = None
        self.selected_idx  = None
        if self._data_dir:
            self.save_ignores(self._data_dir)

    def _select_polygon(self, x_disp, y_disp):
        if self.panzoom.current_frame_display is None:
            return
        raw_x, raw_y = self._disp_to_raw(x_disp, y_disp)

        # Zone polygons
        for i, poly in enumerate(self.zone_polygons):
            pts = np.array(poly["points"], dtype=np.float32)
            if len(pts) >= 3 and cv2.pointPolygonTest(
                    pts, (float(raw_x), float(raw_y)), False) >= 0:
                self.selected_type = "zone"
                self.selected_idx  = i
                return

        # Ignore polygons
        for i, poly in enumerate(self.ignore_polygons):
            pts = np.array(poly["points"], dtype=np.float32)
            if len(pts) >= 3 and cv2.pointPolygonTest(
                    pts, (float(raw_x), float(raw_y)), False) >= 0:
                self.selected_type = "ignore"
                self.selected_idx  = i
                return

        self.selected_type = None
        self.selected_idx  = None

    def _delete_selected(self):
        if self.selected_idx is None:
            return
        if self.selected_type == "zone":
            self.zone_polygons.pop(self.selected_idx)
            self._rebuild_zone_mask()
            if self._data_dir:
                self.save_zones(self._data_dir)
        elif self.selected_type == "ignore":
            self.ignore_polygons.pop(self.selected_idx)
            self._working_ignore_dirty = True
            if self._data_dir:
                self.save_ignores(self._data_dir)
        self.selected_type = None
        self.selected_idx  = None

    def _change_zone_weight(self):
        poly  = self.zone_polygons[self.selected_idx]
        old_w = float(poly.get("weight", 1.0))

        def on_confirm(text):
            try:
                poly["weight"] = float(text) if text.strip() else old_w
            except ValueError:
                poly["weight"] = old_w
            self._text_input = None
            if self._data_dir:
                self.save_zones(self._data_dir)

        def on_cancel():
            self._text_input = None

        self._text_input = _TextInput(
            f"Weight for '{poly['label']}' (current {old_w:g}):",
            on_confirm, on_cancel, default=f"{old_w:g}",
        )

    def _change_zone_label(self):
        poly      = self.zone_polygons[self.selected_idx]
        old_label = poly["label"]

        def on_confirm(text):
            new_label = text.strip()
            if new_label and new_label != old_label:
                self._ensure_zone_label(new_label)
                poly["label"] = new_label
                self._rebuild_zone_mask()
                if self._data_dir:
                    self.save_zones(self._data_dir)
            self._text_input = None

        def on_cancel():
            self._text_input = None

        self._text_input = _TextInput(
            f"Label (current '{old_label}'):",
            on_confirm, on_cancel, default=old_label,
        )

    # ── drawing helpers ───────────────────────────────────────────────────────

    def _draw_zone_polygons(self, canvas):
        """Draw stored zone polygons (fill + outline + label)."""
        overlay = canvas.copy()
        for i, poly in enumerate(self.zone_polygons):
            if i == self.selected_idx and self.selected_type == "zone":
                continue
            label = poly["label"]
            self._ensure_zone_label(label)
            color    = tuple(self.zone_label_registry[label]["color"])
            disp_pts = self._map_points(poly["points"])
            if disp_pts is None or len(disp_pts) < 3:
                continue
            cv2.fillPoly(overlay, [disp_pts], color)
        cv2.addWeighted(overlay, 0.2, canvas, 0.8, 0, dst=canvas)

        for i, poly in enumerate(self.zone_polygons):
            label  = poly["label"]
            weight = float(poly.get("weight", 1.0))
            self._ensure_zone_label(label)
            info     = self.zone_label_registry[label]
            color    = tuple(info["color"])
            label_id = int(info["id"])
            disp_pts = self._map_points(poly["points"])
            if disp_pts is None or len(disp_pts) < 3:
                continue
            is_sel = (i == self.selected_idx and self.selected_type == "zone")
            thickness = 3 if is_sel else 2
            outline   = (255, 255, 255) if is_sel else color
            cv2.polylines(canvas, [disp_pts], isClosed=True,
                          color=outline, thickness=thickness)
            self._draw_zone_label(canvas, label, label_id, weight,
                                  disp_pts, (255, 255, 255))

    def _draw_ignore_polygons(self, canvas):
        """Draw stored ignore polygons (red semi-transparent fill + dashed outline + X)."""
        if not self.ignore_polygons:
            return
        overlay = canvas.copy()
        for poly in self.ignore_polygons:
            disp_pts = self._map_points(poly["points"])
            if disp_pts is None or len(disp_pts) < 3:
                continue
            cv2.fillPoly(overlay, [disp_pts], _IGNORE_COLOR)
        cv2.addWeighted(overlay, 0.25, canvas, 0.75, 0, dst=canvas)

        for i, poly in enumerate(self.ignore_polygons):
            disp_pts = self._map_points(poly["points"])
            if disp_pts is None or len(disp_pts) < 3:
                continue
            is_sel  = (i == self.selected_idx and self.selected_type == "ignore")
            color   = (255, 255, 255) if is_sel else _IGNORE_COLOR
            thickness = 3 if is_sel else 2
            # Dashed outline (approximate with short segments)
            n = len(disp_pts)
            for j in range(n):
                p1 = tuple(disp_pts[j])
                p2 = tuple(disp_pts[(j + 1) % n])
                cv2.line(canvas, p1, p2, color, thickness)

            # Centre label
            m = cv2.moments(disp_pts)
            if m["m00"] != 0:
                cx = int(m["m10"] / m["m00"])
                cy = int(m["m01"] / m["m00"])
            else:
                cx, cy = int(disp_pts[0, 0]), int(disp_pts[0, 1])
            self._put_text_shadowed(canvas, "IGNORE", cx - 28, cy, (255, 255, 255))

    def _draw_sam_preview(self, canvas):
        """Draw SAM polygon preview + click points (red fill, only what Enter accepts)."""
        if self.editor_mode != "ignore" or self.ignore_sub_mode != "sam":
            return

        # Draw the polygon that Enter will accept (largest from SAM)
        if self._sam_polygons:
            poly = self._sam_polygons[0]
            disp_pts = self._map_points(poly.tolist())
            if disp_pts is not None and len(disp_pts) >= 3:
                # Red semi-transparent fill
                overlay = canvas.copy()
                cv2.fillPoly(overlay, [disp_pts], _IGNORE_COLOR)
                cv2.addWeighted(overlay, 0.35, canvas, 0.65, 0, dst=canvas)
                # Red outline
                cv2.polylines(canvas, [disp_pts], True, _IGNORE_COLOR, 2)

        # Draw positive points (red dots)
        for px, py in self._sam_positive:
            dx, dy = self._raw_to_disp(px, py)
            cv2.circle(canvas, (dx, dy), 6, _IGNORE_COLOR, -1)
            cv2.circle(canvas, (dx, dy), 6, (255, 255, 255), 1)

        # Draw negative points (red dots with X)
        for px, py in self._sam_negative:
            dx, dy = self._raw_to_disp(px, py)
            cv2.circle(canvas, (dx, dy), 6, (0, 0, 255), -1)
            cv2.circle(canvas, (dx, dy), 6, (255, 255, 255), 1)
            cv2.line(canvas, (dx-4, dy-4), (dx+4, dy+4), (255, 255, 255), 1)
            cv2.line(canvas, (dx-4, dy+4), (dx+4, dy-4), (255, 255, 255), 1)

        # Cursor dot (hide if outside video frame)
        if self._cursor_in_frame:
            cx, cy = self._cursor_disp
            cv2.circle(canvas, (cx, cy), 7, _IGNORE_COLOR, -1)
            cv2.circle(canvas, (cx, cy), 8, (255, 255, 255), 1)

        # Show score info
        if self._sam_scores is not None:
            score = self._sam_scores[self._sam_active_idx]
            txt = f"SAM {self._sam_active_idx+1}/3 (IoU={score:.2f})"
            h = canvas.shape[0]
            cv2.putText(canvas, txt, (8, h - 12),
                        _FONT, 0.45, (200, 200, 200), 1, cv2.LINE_AA)

    def _draw_in_progress(self, canvas):
        """Draw the polygon currently being drawn, plus cursor indicator."""
        if self.draw_mode is None:
            return

        is_manual_ignore = (self.editor_mode == "ignore"
                            and self.ignore_sub_mode == "manual")

        # Pick the drawing colour
        if self.draw_mode == "ignore":
            color = _IGNORE_COLOR
        else:
            # Use pending-polygon colour if already committed, else next available
            pending = self.zone_label_registry.get(self._PENDING)
            if pending:
                color = tuple(pending["color"])
            else:
                color = self._next_zone_color()

        cx, cy = self._cursor_disp

        # Show a dot at the cursor to signal "waiting for click" (hide if outside frame)
        if self._cursor_in_frame:
            cv2.circle(canvas, (cx, cy), 7, color, -1)
            cv2.circle(canvas, (cx, cy), 8, (255, 255, 255), 1)   # white outline
            if is_manual_ignore:
                cv2.putText(canvas, "M", (cx + 10, cy - 4),
                            _FONT, 0.45, _IGNORE_COLOR, 1, cv2.LINE_AA)

        if not self.current_polygon or self.panzoom.current_frame_display is None:
            return

        # Committed points
        disp_pts = []
        for rx, ry in self.current_polygon:
            dx, dy = self._raw_to_disp(rx, ry)
            disp_pts.append((dx, dy))
            cv2.circle(canvas, (dx, dy), 4, color, -1)

        if len(disp_pts) >= 2:
            pts_np = np.array(disp_pts, dtype=np.int32)
            cv2.polylines(canvas, [pts_np], isClosed=False,
                          color=(200, 200, 200), thickness=1)

        # Ghost line from last committed point to cursor
        if self._cursor_in_frame:
            cv2.line(canvas, disp_pts[-1], (cx, cy),
                     (100, 200, 100), 1, cv2.LINE_AA)

    def _draw_status_bar(self, canvas):
        pass  # status bar removed

    def _draw_text_input(self, canvas):
        ti = self._text_input
        h, w = canvas.shape[:2]

        MARGIN = 8
        box_w  = min(360, w - MARGIN * 2)
        box_h  = 72

        # Find anchor polygon for positioning
        ref_poly = None
        for poly in self.zone_polygons:
            if poly.get("label") == self._PENDING:
                ref_poly = poly
                break
        if ref_poly is None and self.selected_type == "zone" and self.selected_idx is not None:
            if self.selected_idx < len(self.zone_polygons):
                ref_poly = self.zone_polygons[self.selected_idx]

        poly_cx, poly_cy = w // 2, h // 2
        poly_top = poly_bottom = poly_cy
        if ref_poly is not None:
            disp_pts = self._map_points(ref_poly["points"])
            if disp_pts is not None and len(disp_pts) >= 3:
                poly_cx    = int(disp_pts[:, 0].mean())
                poly_cy    = int(disp_pts[:, 1].mean())
                poly_top   = int(disp_pts[:, 1].min())
                poly_bottom = int(disp_pts[:, 1].max())

        GAP = 6
        y0 = poly_bottom + GAP
        if y0 + box_h > h - MARGIN:
            y0 = poly_top - box_h - GAP
        x0 = poly_cx - box_w // 2
        x0 = max(MARGIN, min(w - box_w - MARGIN, x0))
        y0 = max(MARGIN, min(h - box_h - MARGIN, y0))

        roi  = canvas[y0:y0 + box_h, x0:x0 + box_w]
        dark = np.zeros_like(roi)
        dark[:] = (25, 25, 25)
        cv2.addWeighted(dark, 0.88, roi, 0.12, 0, dst=roi)
        canvas[y0:y0 + box_h, x0:x0 + box_w] = roi

        cv2.rectangle(canvas, (x0, y0), (x0 + box_w, y0 + box_h),
                      (100, 200, 255), 1)
        cv2.putText(canvas, ti.prompt, (x0 + 10, y0 + 22),
                    _FONT, 0.44, (160, 160, 160), 1, cv2.LINE_AA)

        cursor = "|" if int(time.time() * 2) % 2 == 0 else " "
        cv2.putText(canvas, ti.value + cursor, (x0 + 10, y0 + 54),
                    _FONT, 0.60, (255, 255, 255), 1, cv2.LINE_AA)

    def _draw_help_overlay(self, canvas):
        # Build context-dependent help rows
        if self.editor_mode == "ignore" and self.ignore_sub_mode == "sam":
            rows = [
                (None,        "IGNORE EDITOR (SAM)"),
                ("Left-click","add point (include)"),
                ("Right-click","add point (exclude)"),
                ("1 / 2 / 3", "switch mask candidate"),
                ("+ / -",     "adjust simplification"),
                ("Enter",     "accept polygon"),
                ("M",         "switch to manual mode"),
                ("Del",       "delete selected"),
                ("Dbl-click", "select polygon"),
                ("ESC",       "reset pts / exit"),
                ("H",         "toggle this help"),
            ]
        elif self.editor_mode == "ignore" and self.ignore_sub_mode == "manual":
            rows = [
                (None,        "IGNORE EDITOR (MANUAL)"),
                ("Left-click","add point"),
                ("Enter",     "close polygon"),
                ("Backspace", "undo last point"),
                ("M",         "switch to SAM mode"),
                ("Del",       "delete selected"),
                ("ESC",       "cancel / exit"),
                ("H",         "toggle this help"),
            ]
        elif self.editor_mode == "zone":
            rows = [
                (None,        "ZONE EDITOR"),
                ("Left-click","add point"),
                ("Enter",     "close polygon"),
                ("Backspace", "undo last point"),
                ("ESC",       "cancel / exit"),
                ("H",         "toggle this help"),
            ]
        else:
            rows = [
                (None,        "POLYGON EDITOR"),
                ("N",         "zone editor"),
                ("I",         "ignore editor (SAM)"),
                ("Dbl-click", "select polygon"),
                ("Del",       "delete selected"),
                ("W",         "change zone weight"),
                ("L",         "change zone label"),
                ("H",         "toggle this help"),
                ("ESC",       "deselect / exit"),
            ]
        pad     = 8
        line_h  = 18
        key_col = pad            # x for key text
        desc_x  = pad + 90       # fixed x where descriptions start
        panel_w = desc_x + 160
        panel_h = pad * 2 + line_h * len(rows)
        x0, y0  = 10, 10

        roi  = canvas[y0:y0 + panel_h, x0:x0 + panel_w]
        dark = roi.copy()
        dark[:] = (20, 20, 20)
        cv2.addWeighted(dark, 0.75, roi, 0.25, 0, dst=roi)
        canvas[y0:y0 + panel_h, x0:x0 + panel_w] = roi

        for i, (key, desc) in enumerate(rows):
            y = y0 + pad + line_h * (i + 1) - 2
            if key is None:
                # title row — centred, cyan
                cv2.putText(canvas, desc, (x0 + pad, y),
                            _FONT, 0.44, (0, 220, 255), 1, cv2.LINE_AA)
            else:
                cv2.putText(canvas, key,  (x0 + key_col, y),
                            _FONT, 0.36, (255, 200,  80), 1, cv2.LINE_AA)
                cv2.putText(canvas, desc, (x0 + desc_x,  y),
                            _FONT, 0.36, (210, 210, 210), 1, cv2.LINE_AA)

    # ── coordinate helpers ────────────────────────────────────────────────────

    def _disp_to_raw(self, x_disp, y_disp):
        """Display coords → raw (original resolution) coords."""
        rx, ry = self.panzoom._disp_to_original(x_disp, y_disp)
        return rx * self.raw_w / self.full_w, ry * self.raw_h / self.full_h

    def _raw_to_disp(self, raw_x, raw_y):
        """Raw coords → display coords."""
        rx = raw_x * self.full_w / self.raw_w
        ry = raw_y * self.full_h / self.raw_h
        return self.panzoom._original_to_disp(rx, ry)

    def _map_points(self, points_raw):
        """
        Project raw polygon points to display coords using current panzoom state.
        Returns np.int32 Nx2 or None if display is not ready.
        """
        if not points_raw or self.panzoom.current_frame_display is None:
            return None
        px, py, cw, ch = map(float, self.panzoom.current_crop)
        dh, dw = self.panzoom.current_frame_display.shape[:2]

        # Scale crop from rescaled space → raw space
        sx = self.raw_w / self.full_w
        sy = self.raw_h / self.full_h
        raw_px = px * sx
        raw_py = py * sy
        raw_cw = max(1.0, cw * sx)
        raw_ch = max(1.0, ch * sy)

        pts = np.array(points_raw, dtype=np.float32)
        pts[:, 0] = (pts[:, 0] - raw_px) * dw / raw_cw
        pts[:, 1] = (pts[:, 1] - raw_py) * dh / raw_ch
        return np.round(pts).astype(np.int32)

    # ── mask helpers ──────────────────────────────────────────────────────────

    def _rebuild_zone_mask(self):
        self.zone_mask[:] = 0
        for poly in self.zone_polygons:
            label = poly.get("label", "")
            if label == self._PENDING:
                continue
            self._ensure_zone_label(label)
            label_id = int(self.zone_label_registry[label]["id"])
            pts = np.array(poly["points"], dtype=np.int32)
            cv2.fillPoly(self.zone_mask, [pts], label_id)
        self.mask_dirty = True

    # ── label registry helpers ────────────────────────────────────────────────

    def _next_zone_color(self):
        """Return the first palette color not already used by any zone label."""
        used = {tuple(v["color"]) for v in self.zone_label_registry.values()
                if isinstance(v, dict) and "color" in v}
        for c in COLOR_PALETTE:
            if c not in used:
                return c
        # All palette colours taken — cycle with offset to at least vary
        return COLOR_PALETTE[len(used) % len(COLOR_PALETTE)]

    def _ensure_zone_label(self, label):
        if label not in self.zone_label_registry:
            new_id = self._next_zone_label_id()
            color  = self._next_zone_color()
            self.zone_label_registry[label] = {"id": int(new_id), "color": list(color)}

    def _next_zone_label_id(self):
        if not self.zone_label_registry:
            return 1
        ids = [v["id"] for v in self.zone_label_registry.values()
               if isinstance(v, dict) and "id" in v]
        return max(ids) + 1 if ids else 1

    # ── text drawing helpers ──────────────────────────────────────────────────

    @staticmethod
    def _put_text_shadowed(img, text, x, y, color):
        for dx, dy in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
            cv2.putText(img, text, (x + dx, y + dy),
                        _FONT, _FONT_SCALE, (0, 0, 0), _THICKNESS + 1, cv2.LINE_AA)
        cv2.putText(img, text, (x, y),
                    _FONT, _FONT_SCALE, color, _THICKNESS, cv2.LINE_AA)

    @staticmethod
    def _draw_zone_label(img, label, label_id, weight, disp_pts, color):
        pts = np.array(disp_pts, dtype=np.int32)
        m   = cv2.moments(pts)
        if m["m00"] != 0:
            cx = int(m["m10"] / m["m00"])
            cy = int(m["m01"] / m["m00"])
        else:
            cx, cy = int(pts[0, 0]), int(pts[0, 1])

        if label == PolygonEditor._PENDING:
            PolygonEditor._put_text_shadowed(img, "?", cx - 5, cy + 5, color)
        else:
            line1 = label
            line2 = f"w={weight:g}"
            (tw1, th), _ = cv2.getTextSize(line1, _FONT, _FONT_SCALE, _THICKNESS)
            (tw2,   _), _ = cv2.getTextSize(line2, _FONT, _FONT_SCALE, _THICKNESS)
            gap = 4
            y1 = cy - gap // 2
            y2 = cy + th + gap // 2
            PolygonEditor._put_text_shadowed(img, line1, cx - tw1 // 2, y1, color)
            PolygonEditor._put_text_shadowed(img, line2, cx - tw2 // 2, y2, color)
