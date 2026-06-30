import time
import cv2
import numpy as np
import json
import os
import subprocess

from utils import PanZoomProcessor, process_frame

# ---------- CONFIG ----------
VIDEO_SOURCE = "/home/pp/vlc-record-2026-02-10-11h33m18s-rtsp___10.199.240.230_axis-media_media.amp-.mp4"   # ← CHANGE to your RTSP URL or file path
POLYGON_FILE = "polygons.json"
MASK_FILE    = "polygon_mask.npy"

TARGET_FRACTION = 2 / 3
WIN = "Polygon Labeler"

COLOR_PALETTE = [
    (255,   0,   0),
    (  0, 255,   0),
    (  0,   0, 255),
    (255, 255,   0),
    (255,   0, 255),
    (  0, 255, 255),
    (255, 128,   0),
    (128,   0, 255),
    (  0, 128, 255),
    (128, 128,   0),
]
LABEL_FONT = cv2.FONT_HERSHEY_SIMPLEX
FONT_SCALE = 0.65
THICKNESS  = 1

# Key codes for Enter (regular + numpad)
_ENTER_MASKED = {13, 10, 141}
_ENTER_RAW    = {65421, 65293}


# ---------- ON-SCREEN TEXT INPUT ----------

class _TextInput:
    """Non-blocking on-screen text field; driven by the main cv2.waitKey loop."""

    def __init__(self, prompt, on_confirm, on_cancel, default=""):
        self.prompt     = prompt
        self.value      = default
        self.on_confirm = on_confirm
        self.on_cancel  = on_cancel

    def handle_key(self, key):
        k = key & 0xFF
        if k == 27:                                   # ESC → cancel
            self.on_cancel()
        elif k in _ENTER_MASKED or key in _ENTER_RAW: # Enter → confirm
            self.on_confirm(self.value)
        elif k in (8, 127):                           # Backspace / Del
            self.value = self.value[:-1]
        elif 32 <= k <= 126:                          # printable ASCII
            self.value += chr(k)
        elif 176 <= k <= 185:                         # KP_0 – KP_9 (masked 0xb0–0xb9)
            self.value += str(k - 176)
        elif k == 174:                                # KP_Decimal (masked 0xae)
            self.value += "."


# ---------- SCREEN HELPERS ----------

def get_screen_size():
    try:
        import tkinter as tk
        root = tk.Tk()
        root.withdraw()
        w, h = root.winfo_screenwidth(), root.winfo_screenheight()
        root.destroy()
        return w, h
    except Exception:
        pass
    try:
        import re
        out = subprocess.check_output(["xrandr"]).decode()
        for line in out.splitlines():
            if " connected" in line:
                m = re.search(r"(\d+)x(\d+)\+0\+0", line)
                if m:
                    return int(m.group(1)), int(m.group(2))
    except Exception:
        pass
    return 1920, 1080


def compute_display_size(video_w, video_h, screen_w, screen_h):
    scale = min(screen_w * TARGET_FRACTION / video_w,
                screen_h * TARGET_FRACTION / video_h)
    return int(video_w * scale), int(video_h * scale)


# ---------- MAIN CLASS ----------

class PolygonLabeler:

    _PENDING = "__pending__"

    def __init__(self):
        # Video
        self.cap     = None
        self.video_w = None
        self.video_h = None
        self.is_file = not str(VIDEO_SOURCE).lower().startswith("rtsp")
        self.disp_w  = None
        self.disp_h  = None

        # Pan/zoom
        self.panzoom = None

        # Polygon data
        self.polygons        = []
        self.label_registry  = {}
        self.mask            = None
        self.current_polygon = []
        self.selected_idx    = None

        # Mouse/UI state
        self._cursor_disp = (0, 0)
        self.help_visible = True
        self.should_exit  = False

        # Active text-input widget (None = no input in progress)
        self._text_input: _TextInput | None = None

    # ------------------------------------------------------------------ setup

    def setup(self):
        self.cap = cv2.VideoCapture(VIDEO_SOURCE)
        if not self.cap.isOpened():
            raise RuntimeError(f"Cannot open video source: {VIDEO_SOURCE}")

        ret, frame = self.cap.read()
        if not ret or frame is None:
            raise RuntimeError("Could not read first frame from video source.")

        self.video_h, self.video_w = frame.shape[:2]
        self.mask = np.zeros((self.video_h, self.video_w), dtype=np.uint8)

        screen_w, screen_h = get_screen_size()
        self.disp_w, self.disp_h = compute_display_size(
            self.video_w, self.video_h, screen_w, screen_h
        )

        self.panzoom = PanZoomProcessor(
            self.video_w, self.video_h,
            "__no_ignores__.pkl",
            True,
        )

        dummy = cv2.resize(frame, (self.disp_w, self.disp_h))
        self.panzoom.current_frame_display = dummy

        cv2.namedWindow(WIN, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(WIN, self.disp_w, self.disp_h)
        cv2.setMouseCallback(WIN, self._mouse_callback)

        self.load_data()

        print("""
--- Polygon Labeler (Pan/Zoom) ---
  Double left-click : start a new polygon (first point)
  Left-click        : add point (while drawing) / select polygon (while idle)
  Enter / C         : close polygon → label & weight typed on-screen
  ESC               : cancel drawing / deselect / exit
  Del               : delete selected polygon
  W                 : change weight of selected polygon
  L                 : change label of selected polygon
  R                 : reset view (zoom out fully)
  H                 : toggle help overlay
  Right-drag        : pan  |  Scroll wheel : zoom
----------------------------------
""")

    # ---------------------------------------------------------------- main loop

    def run(self):
        while True:
            ret, frame = self.cap.read()
            if not ret:
                if self.is_file:
                    self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    ret, frame = self.cap.read()
                if not ret:
                    break

            disp_frame, _ = process_frame(
                frame,
                self.panzoom.current_crop,
                self.disp_w, self.disp_h,
                (self.video_w, self.video_h),
            )
            self.panzoom.current_frame_display = disp_frame

            canvas = self._render(disp_frame)
            cv2.imshow(WIN, canvas)

            key = cv2.waitKey(30)
            if key != -1:
                if self._text_input is not None:
                    self._text_input.handle_key(key)
                else:
                    self._handle_key(key)

            if self.should_exit:
                break

        self.cap.release()
        cv2.destroyAllWindows()
        self.save_data()

    # --------------------------------------------------------------- mouse

    def _mouse_callback(self, event, x, y, flags, param=None):
        pz = self.panzoom

        # Pan/zoom always work, even during text input
        if event == cv2.EVENT_MOUSEMOVE:
            self._cursor_disp = (x, y)
            pz.pan_move(x, y)
        elif event == cv2.EVENT_MOUSEWHEEL:
            pz.zoom_at(x, y, flags)
        elif event == cv2.EVENT_RBUTTONDOWN:
            pz.pan_start_pt(x, y)
        elif event == cv2.EVENT_RBUTTONUP:
            pz.pan_end()

        # Left-click actions disabled while typing
        if self._text_input is not None:
            return

        if event == cv2.EVENT_LBUTTONDBLCLK:
            if pz.current_frame_display is not None and not self.current_polygon:
                self.selected_idx = None
                ox, oy = pz._disp_to_original(x, y)
                self.current_polygon.append((int(ox), int(oy)))

        elif event == cv2.EVENT_LBUTTONDOWN:
            if pz.current_frame_display is not None:
                ox, oy = pz._disp_to_original(x, y)
                if self.current_polygon:
                    self.current_polygon.append((int(ox), int(oy)))
                else:
                    self._select_polygon(ox, oy)

    # ---------------------------------------------------------------- keys

    def _handle_key(self, key):
        k = key & 0xFF

        if k == 27:  # ESC
            if self.current_polygon:
                self.current_polygon.clear()
            elif self.selected_idx is not None:
                self.selected_idx = None
            else:
                self.should_exit = True

        elif k in _ENTER_MASKED or key in _ENTER_RAW or k in (ord('c'), ord('C')):
            self._close_polygon()

        elif k in (127, 255) or key in (65535, 65439):  # Del / KP_Del
            self._delete_selected()

        elif k in (ord('w'), ord('W')):
            self._change_weight()

        elif k in (ord('l'), ord('L')):
            self._change_label()

        elif k in (ord('h'), ord('H')):
            self.help_visible = not self.help_visible

        elif k in (ord('r'), ord('R')):
            self.panzoom.reset_view()

    # --------------------------------------------------------- polygon ops

    def _close_polygon(self):
        if len(self.current_polygon) < 3:
            return

        # Commit with pending placeholder so the polygon renders as closed
        # immediately, before the user types the label.
        next_id = self._next_label_id()
        pending_color = list(COLOR_PALETTE[(next_id - 1) % len(COLOR_PALETTE)])
        self.label_registry[self._PENDING] = {"id": 0, "color": pending_color}
        self.polygons.append({
            "points": list(self.current_polygon),
            "label":  self._PENDING,
            "weight": 1.0,
        })
        self.current_polygon.clear()

        def _ask_weight(label_text):
            def on_confirm(text):
                weight = 1.0
                try:
                    weight = float(text) if text.strip() else 1.0
                except ValueError:
                    pass
                poly = self.polygons[-1]
                self._ensure_label(label_text)
                poly["label"]  = label_text
                poly["weight"] = weight
                self.label_registry.pop(self._PENDING, None)
                self._rebuild_mask()
                self.save_data()
                self._text_input = None

            def on_cancel():
                # ESC on weight → use default 1.0
                on_confirm("1")

            self._text_input = _TextInput(
                f"Weight for '{label_text}' (default 1):",
                on_confirm, on_cancel, default="1",
            )

        def on_label_confirm(text):
            label = text.strip()
            if not label:
                # Empty label → cancel polygon
                self.polygons.pop()
                self.label_registry.pop(self._PENDING, None)
                self._text_input = None
                return
            _ask_weight(label)

        def on_label_cancel():
            self.polygons.pop()
            self.label_registry.pop(self._PENDING, None)
            self._text_input = None

        self._text_input = _TextInput(
            f"Label for polygon {len(self.polygons)}:",
            on_label_confirm, on_label_cancel,
        )

    def _select_polygon(self, ox, oy):
        RADIUS_SQ = 30 ** 2
        best_i, best_d = None, float("inf")

        for i, poly in enumerate(self.polygons):
            pts = np.array(poly["points"], dtype=np.int32)
            cx, cy = self._centroid(pts)
            d = (ox - cx) ** 2 + (oy - cy) ** 2
            if d < RADIUS_SQ and d < best_d:
                best_d, best_i = d, i

        if best_i is None:
            for i, poly in enumerate(self.polygons):
                pts = np.array(poly["points"], dtype=np.float32)
                if cv2.pointPolygonTest(pts, (float(ox), float(oy)), False) >= 0:
                    best_i = i
                    break

        self.selected_idx = best_i

    def _delete_selected(self):
        if self.selected_idx is None:
            return
        self.polygons.pop(self.selected_idx)
        self.selected_idx = None
        self._rebuild_mask()
        self.save_data()

    def _change_weight(self):
        if self.selected_idx is None:
            return
        poly = self.polygons[self.selected_idx]
        old_w = float(poly.get("weight", 1.0))

        def on_confirm(text):
            try:
                poly["weight"] = float(text) if text.strip() else old_w
            except ValueError:
                poly["weight"] = old_w
            self.save_data()
            self._text_input = None

        def on_cancel():
            self._text_input = None

        self._text_input = _TextInput(
            f"Weight for '{poly['label']}' (current {old_w:g}):",
            on_confirm, on_cancel, default=f"{old_w:g}",
        )

    def _change_label(self):
        if self.selected_idx is None:
            return
        poly = self.polygons[self.selected_idx]
        old_label = poly["label"]

        def on_confirm(text):
            new_label = text.strip()
            if new_label and new_label != old_label:
                self._ensure_label(new_label)
                poly["label"] = new_label
                self._rebuild_mask()
                self.save_data()
            self._text_input = None

        def on_cancel():
            self._text_input = None

        self._text_input = _TextInput(
            f"Label (current '{old_label}'):",
            on_confirm, on_cancel, default=old_label,
        )

    # ---------------------------------------------------------------- render

    def _render(self, disp_frame):
        canvas = disp_frame.copy()
        self._draw_stored_polygons(canvas)
        self._draw_selection_highlight(canvas)
        self._draw_in_progress(canvas)
        self._draw_status_bar(canvas)
        if self._text_input is not None:
            self._draw_text_input(canvas)
        if self.help_visible:
            self._draw_help_overlay(canvas)
        return canvas

    def _draw_stored_polygons(self, canvas):
        if self.panzoom.current_frame_display is None:
            return

        overlay = canvas.copy()
        for i, poly in enumerate(self.polygons):
            if i == self.selected_idx:
                continue
            label = poly["label"]
            self._ensure_label(label)
            color = tuple(self.label_registry[label]["color"])
            disp_pts = self._map_points(poly["points"])
            if disp_pts is None or len(disp_pts) < 3:
                continue
            cv2.fillPoly(overlay, [disp_pts], color)
        cv2.addWeighted(overlay, 0.2, canvas, 0.8, 0, dst=canvas)

        for i, poly in enumerate(self.polygons):
            if i == self.selected_idx:
                continue
            label = poly["label"]
            weight = float(poly.get("weight", 1.0))
            self._ensure_label(label)
            info = self.label_registry[label]
            color = tuple(info["color"])
            label_id = int(info["id"])
            disp_pts = self._map_points(poly["points"])
            if disp_pts is None or len(disp_pts) < 3:
                continue
            cv2.polylines(canvas, [disp_pts], isClosed=True, color=color, thickness=2)
            self._draw_label_on(canvas, label, label_id, weight, disp_pts, color)

    def _draw_selection_highlight(self, canvas):
        if self.selected_idx is None or self.selected_idx >= len(self.polygons):
            return
        poly = self.polygons[self.selected_idx]
        label = poly["label"]
        weight = float(poly.get("weight", 1.0))
        self._ensure_label(label)
        info = self.label_registry[label]
        label_id = int(info["id"])
        disp_pts = self._map_points(poly["points"])
        if disp_pts is None or len(disp_pts) < 3:
            return
        cv2.polylines(canvas, [disp_pts], isClosed=True, color=(255, 255, 255), thickness=3)
        self._draw_label_on(canvas, label, label_id, weight, disp_pts, (255, 255, 255))

    def _draw_in_progress(self, canvas):
        if not self.current_polygon:
            return
        disp_pts = []
        for ox, oy in self.current_polygon:
            dx, dy = self.panzoom._original_to_disp(ox, oy)
            disp_pts.append((dx, dy))
            cv2.circle(canvas, (dx, dy), 4, (0, 255, 255), -1)

        if len(disp_pts) >= 2:
            pts_np = np.array(disp_pts, dtype=np.int32)
            cv2.polylines(canvas, [pts_np], isClosed=False, color=(200, 200, 200), thickness=1)

        cx, cy = self._cursor_disp
        cv2.line(canvas, disp_pts[-1], (cx, cy), (100, 200, 100), 1, cv2.LINE_AA)

    def _draw_status_bar(self, canvas):
        h, w = canvas.shape[:2]
        bar_h = 28
        cv2.rectangle(canvas, (0, h - bar_h), (w, h), (30, 30, 30), -1)

        pz = self.panzoom
        _, _, cw, _ = pz.current_crop
        zoom = self.video_w / float(cw)

        cx_d, cy_d = self._cursor_disp
        if pz.current_frame_display is not None:
            ox, oy = pz._disp_to_original(cx_d, cy_d)
        else:
            ox, oy = 0, 0

        if self._text_input is not None:
            mode = "INPUT"
        elif self.current_polygon:
            mode = f"DRAWING ({len(self.current_polygon)} pts)"
        elif self.selected_idx is not None and self.selected_idx < len(self.polygons):
            mode = f"SELECTED: {self.polygons[self.selected_idx]['label']}"
        else:
            mode = "IDLE"

        text = (f"{mode}   Zoom:{zoom:.1f}x   "
                f"Cursor:({int(ox)},{int(oy)})   "
                f"[Enter]=close  [H]=help  [R]=reset  [ESC]=exit")
        cv2.putText(canvas, text, (6, h - 8),
                    LABEL_FONT, 0.38, (200, 200, 200), 1, cv2.LINE_AA)

    def _draw_text_input(self, canvas):
        ti = self._text_input
        h, w = canvas.shape[:2]

        STATUS_BAR_H = 28
        MARGIN = 8
        box_w = min(360, w - MARGIN * 2)
        box_h = 72

        # Find the relevant polygon centroid in display coords so we can
        # place the box in whichever corner is farthest from it.
        ref_poly = None
        for poly in self.polygons:
            if poly["label"] == self._PENDING:
                ref_poly = poly
                break
        if ref_poly is None and self.selected_idx is not None and self.selected_idx < len(self.polygons):
            ref_poly = self.polygons[self.selected_idx]

        poly_cx, poly_cy = w // 2, h // 2
        if ref_poly is not None:
            disp_pts = self._map_points(ref_poly["points"])
            if disp_pts is not None and len(disp_pts) >= 3:
                poly_cx, poly_cy = self._centroid(disp_pts)

        # Anchor box just below (or above) the polygon's bounding box,
        # centred on the polygon centroid — so it reads as attached to it.
        GAP = 6
        if ref_poly is not None:
            disp_pts = self._map_points(ref_poly["points"])
            if disp_pts is not None and len(disp_pts) >= 3:
                poly_top    = int(disp_pts[:, 1].min())
                poly_bottom = int(disp_pts[:, 1].max())
            else:
                poly_top = poly_bottom = poly_cy
        else:
            poly_top = poly_bottom = poly_cy

        # Try below first, then above
        y0 = poly_bottom + GAP
        if y0 + box_h > h - STATUS_BAR_H - MARGIN:
            y0 = poly_top - box_h - GAP

        # Centre horizontally on centroid, then clamp within canvas
        x0 = poly_cx - box_w // 2
        x0 = max(MARGIN, min(w - box_w - MARGIN, x0))
        y0 = max(MARGIN, min(h - STATUS_BAR_H - box_h - MARGIN, y0))

        roi = canvas[y0:y0 + box_h, x0:x0 + box_w]
        dark = np.zeros_like(roi)
        dark[:] = (25, 25, 25)
        cv2.addWeighted(dark, 0.88, roi, 0.12, 0, dst=roi)
        canvas[y0:y0 + box_h, x0:x0 + box_w] = roi

        cv2.rectangle(canvas, (x0, y0), (x0 + box_w, y0 + box_h), (100, 200, 255), 1)

        # Prompt
        cv2.putText(canvas, ti.prompt, (x0 + 10, y0 + 22),
                    LABEL_FONT, 0.48, (160, 160, 160), 1, cv2.LINE_AA)

        # Value + blinking cursor
        cursor = "|" if int(time.time() * 2) % 2 == 0 else " "
        cv2.putText(canvas, ti.value + cursor, (x0 + 10, y0 + 54),
                    LABEL_FONT, 0.65, (255, 255, 255), 1, cv2.LINE_AA)

    def _draw_help_overlay(self, canvas):
        lines = [
            "KEY BINDINGS",
            "Dbl-click      start polygon",
            "Left-click     add point / select",
            "Enter / C      close polygon",
            "Del            delete selected",
            "W              change weight",
            "L              change label",
            "R              reset zoom/pan",
            "H              toggle this help",
            "Right-drag     pan",
            "Scroll wheel   zoom",
            "ESC            cancel / exit",
        ]
        pad, line_h = 10, 19
        panel_w = 270
        panel_h = pad * 2 + line_h * len(lines)
        x0, y0 = 10, 10

        roi = canvas[y0:y0 + panel_h, x0:x0 + panel_w]
        dark = roi.copy()
        dark[:] = (20, 20, 20)
        cv2.addWeighted(dark, 0.75, roi, 0.25, 0, dst=roi)
        canvas[y0:y0 + panel_h, x0:x0 + panel_w] = roi

        for i, line in enumerate(lines):
            color = (0, 220, 255) if i == 0 else (220, 220, 220)
            scale = 0.48 if i == 0 else 0.38
            cv2.putText(canvas, line,
                        (x0 + pad, y0 + pad + line_h * (i + 1) - 3),
                        LABEL_FONT, scale, color, 1, cv2.LINE_AA)

    # -------------------------------------------------- coordinate helpers

    def _map_points(self, points):
        if not points:
            return None
        pz = self.panzoom
        if pz.current_frame_display is None:
            return None
        px, py, cw, ch = map(int, pz.current_crop)
        dh, dw = pz.current_frame_display.shape[:2]
        cw = max(1, cw)
        ch = max(1, ch)
        sx = float(dw) / float(cw)
        sy = float(dh) / float(ch)
        pts = np.array(points, dtype=np.float32)
        pts[:, 0] = (pts[:, 0] - px) * sx
        pts[:, 1] = (pts[:, 1] - py) * sy
        return np.round(pts).astype(np.int32)

    # -------------------------------------------------------------- mask

    def _rebuild_mask(self):
        self.mask[:] = 0
        for poly in self.polygons:
            label = poly["label"]
            self._ensure_label(label)
            label_id = int(self.label_registry[label]["id"])
            pts = np.array(poly["points"], dtype=np.int32)
            cv2.fillPoly(self.mask, [pts], label_id)

    # -------------------------------------------------------------- data

    def load_data(self):
        if os.path.exists(POLYGON_FILE) and os.path.exists(MASK_FILE):
            with open(POLYGON_FILE, 'r') as f:
                data = json.load(f)
            self.polygons[:] = data.get("polygons", [])
            self.label_registry.clear()
            self.label_registry.update(data.get("labels", {}))
            for p in self.polygons:
                if "weight" not in p:
                    p["weight"] = 1.0
            mask_loaded = np.load(MASK_FILE)
            if mask_loaded.shape != (self.video_h, self.video_w):
                print("Warning: mask shape mismatch. Rebuilding from polygon points.")
                self._rebuild_mask()
            else:
                self.mask[:] = mask_loaded
            print(f"Loaded {len(self.polygons)} polygons.")
        else:
            print("No saved data found. Starting fresh.")

    def save_data(self):
        # Keep only labels in use, sorted by current ID for stable ordering
        used = {p["label"] for p in self.polygons}
        active = sorted(
            ((k, v) for k, v in self.label_registry.items() if k in used),
            key=lambda kv: kv[1]["id"],
        )
        # Reassign compact IDs: 1, 2, 3, …
        self.label_registry.clear()
        for new_id, (label, info) in enumerate(active, start=1):
            self.label_registry[label] = {"id": new_id, "color": info["color"]}
        # Rebuild mask so pixel values match the new IDs
        self._rebuild_mask()
        with open(POLYGON_FILE, 'w') as f:
            json.dump({"polygons": self.polygons, "labels": self.label_registry},
                      f, indent=2)
        np.save(MASK_FILE, self.mask)
        print(f"Saved {len(self.polygons)} polygons.")

    # ------------------------------------------------------------ utils

    def _next_label_id(self):
        if not self.label_registry:
            return 1
        return max(info["id"] for info in self.label_registry.values()) + 1

    def _ensure_label(self, label):
        if label not in self.label_registry:
            new_id = self._next_label_id()
            color = COLOR_PALETTE[(new_id - 1) % len(COLOR_PALETTE)]
            self.label_registry[label] = {"id": int(new_id), "color": list(color)}

    @staticmethod
    def _centroid(pts_int32):
        m = cv2.moments(pts_int32)
        if m["m00"] != 0:
            return int(m["m10"] / m["m00"]), int(m["m01"] / m["m00"])
        return int(pts_int32[0, 0]), int(pts_int32[0, 1])

    @staticmethod
    def _put_text_shadowed(img, text, x, y, color):
        for dx, dy in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
            cv2.putText(img, text, (x + dx, y + dy),
                        LABEL_FONT, FONT_SCALE, (0, 0, 0), THICKNESS + 1, cv2.LINE_AA)
        cv2.putText(img, text, (x, y),
                    LABEL_FONT, FONT_SCALE, color, THICKNESS, cv2.LINE_AA)

    @staticmethod
    def _draw_label_on(img, label, label_id, weight, disp_pts, color):
        pts = np.array(disp_pts, dtype=np.int32)
        cx, cy = PolygonLabeler._centroid(pts)

        if label == PolygonLabeler._PENDING:
            (tw, th), _ = cv2.getTextSize("?", LABEL_FONT, FONT_SCALE, THICKNESS)
            PolygonLabeler._put_text_shadowed(img, "?", cx - tw // 2, cy + th // 2, color)
        else:
            line1 = label
            line2 = f"w={weight:g}"
            (tw1, th), _ = cv2.getTextSize(line1, LABEL_FONT, FONT_SCALE, THICKNESS)
            (tw2,   _), _ = cv2.getTextSize(line2, LABEL_FONT, FONT_SCALE, THICKNESS)
            gap = 4
            y1 = cy - gap // 2
            y2 = cy + th + gap // 2
            PolygonLabeler._put_text_shadowed(img, line1, cx - tw1 // 2, y1, color)
            PolygonLabeler._put_text_shadowed(img, line2, cx - tw2 // 2, y2, color)


# ---------- ENTRY ----------

if __name__ == "__main__":
    labeler = PolygonLabeler()
    labeler.setup()
    labeler.run()
