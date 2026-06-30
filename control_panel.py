"""
OpenCV-native control panel sidebar for the ET tracker display.

Renders a vertical panel with display toggles, action buttons, and status
readouts. Designed to be hstacked to the right of the video frame.

Zero imports from ET modules — only cv2 and numpy.
"""
import time
import cv2
import numpy as np

_FONT = cv2.FONT_HERSHEY_SIMPLEX
_FONT_SMALL = cv2.FONT_HERSHEY_SIMPLEX
_SCALE = 0.45
_SCALE_TITLE = 0.50
_SCALE_HEADER = 0.45
_SCALE_STATUS = 0.40
_THICK = 1
_LINE = cv2.LINE_AA

_BG_COLOR = (30, 30, 30)
_TITLE_COLOR = (220, 200, 0)       # cyan-ish (BGR)
_HEADER_COLOR = (140, 140, 140)
_SEP_COLOR = (60, 60, 60)
_TEXT_COLOR = (200, 200, 200)
_HINT_COLOR = (100, 100, 100)
_HOVER_COLOR = (50, 50, 50)
_ON_COLOR = (0, 200, 0)
_OFF_COLOR = (80, 80, 80)
_BTN_BG = (45, 45, 45)
_BTN_BORDER = (80, 80, 80)
_STATUS_VALUE_COLOR = (180, 220, 180)

def _put_text_shadowed(img, text, x, y, color, scale=_SCALE, thickness=_THICK):
    """Draw text with a dark shadow for readability on any background."""
    cv2.putText(img, text, (x + 1, y + 1), _FONT, scale, (0, 0, 0), thickness + 1, cv2.LINE_8)
    cv2.putText(img, text, (x, y), _FONT, scale, color, thickness, _LINE)


class _PanelToggle:
    __slots__ = ('label', 'key_hint', 'action', 'state', 'y', 'h', 'indicator_rect')

    def __init__(self, label, key_hint, action):
        self.label = label
        self.key_hint = key_hint
        self.action = action        # action string returned on click
        self.state = False
        self.y = 0                  # set during layout
        self.h = 22                 # row height
        self.indicator_rect = (0, 0, 0, 0)  # (x1, y1, x2, y2) of indicator


class _PanelButton:
    __slots__ = ('label', 'key_hint', 'action', 'y', 'h', 'dynamic_label', '_rect')

    def __init__(self, label, key_hint, action, dynamic_label=False):
        self.label = label
        self.key_hint = key_hint
        self.action = action
        self.y = 0
        self.h = 26
        self.dynamic_label = dynamic_label  # if True, label may change
        self._rect = (0, 0, 0, 0)  # clickable region


class ControlPanel:
    """
    OpenCV-native control panel sidebar.

    Usage:
        panel = ControlPanel(250, display_height)
        # each frame:
        panel.update_toggles({...})
        panel.update_status({...})
        canvas = panel.render()
        combined = np.hstack([frame, canvas])
        cv2.imshow(win, combined)
        # mouse:
        if x >= display_width:
            action = panel.handle_mouse(event, x - display_width, y, flags)
    """

    def __init__(self, panel_width, panel_height, yolo_enabled=True):
        self._w = panel_width
        self._h = panel_height
        self._canvas = np.full((panel_height, panel_width, 3), _BG_COLOR, dtype=np.uint8)

        # Define toggles
        self._toggles = [
            _PanelToggle("Re-ID",           "R", "toggle_reid"),
            _PanelToggle("Explain Anomaly", "",  "toggle_explain_anomaly"),
            _PanelToggle("BB Details",      "M", "toggle_metadata"),
            _PanelToggle("Polygons",        "P", "toggle_polygons"),
            _PanelToggle("FG Mask",         "F", "toggle_fgmask"),
        ]
        if yolo_enabled:
            self._toggles.append(_PanelToggle("All YOLO", "U", "toggle_all_yolo"))
        self._toggles.append(_PanelToggle("Rec Non-BG", "A", "toggle_save_all"))
        self._toggles.append(_PanelToggle("More Controls...", "", "toggle_more_controls"))

        # Define action buttons
        self._buttons = [
            _PanelButton("Events Viewer",  "",      "open_events_viewer"),
        ]
        self._buttons += [
            _PanelButton("Save Clip",       "S",     "save_clip"),
            _PanelButton("Polygons Help",   "H",     "toggle_help"),
        ]

        # Status fields
        self._status = {}
        self._prev_status = {}

        # Toggle states cache
        self._prev_toggle_states = {}

        # Hover tracking
        self._hover_item = None     # reference to hovered toggle/button or None
        self._prev_hover = None

        # Dirty flags
        self._layout_dirty = True
        self._stats_dirty = True

        # Status region bounds (set during layout)
        self._status_y_start = 0
        self._status_y_end = 0

        # Toast message (temporary text at bottom)
        self._toast_text = None
        self._toast_expire = 0

        # Pre-compute layout positions
        self._compute_layout()

    def _compute_layout(self):
        """Compute y positions for all elements."""
        y = 10
        # Title
        self._title_y = y + 16
        y += 28

        # Separator
        self._sep1_y = y
        y += 10

        # "Display" header
        self._display_header_y = y + 14
        y += 22

        # Toggles
        for t in self._toggles:
            t.y = y
            sq_size = 12
            margin_left = 12
            t.indicator_rect = (margin_left, y + 4, margin_left + sq_size, y + 4 + sq_size)
            y += t.h

        y += 6
        self._sep2_y = y
        y += 10

        # "Actions" header
        self._actions_header_y = y + 14
        y += 22

        # Buttons
        for b in self._buttons:
            b.y = y
            margin = 8
            b._rect = (margin, y + 1, self._w - margin, y + b.h - 2)
            y += b.h + 3

        y += 4
        self._sep3_y = y
        y += 10

        # "Status" header
        self._status_header_y = y + 14
        y += 22

        self._status_y_start = y
        # Reserve space for status lines (up to 12 lines x 18px)
        self._status_y_end = y + 12 * 18 + 4

    @property
    def width(self):
        return self._w

    def update_toggles(self, state: dict):
        """
        Update toggle states. Keys:
            metadata, polygons, fgmask, all_yolo, save_all
        """
        changed = False
        action_to_key = {
            'toggle_reid': 'reid',
            'toggle_explain_anomaly': 'explain_anomaly',
            'toggle_metadata': 'metadata', 'toggle_polygons': 'polygons',
            'toggle_fgmask': 'fgmask', 'toggle_all_yolo': 'all_yolo',
            'toggle_save_all': 'save_all', 'toggle_more_controls': 'more_controls',
        }
        for t in self._toggles:
            key = action_to_key.get(t.action)
            if key is not None:
                val = state.get(key, False)
                if t.state != val:
                    t.state = val
                    changed = True

        if changed:
            self._layout_dirty = True

    def update_status(self, stats: dict):
        """
        Update status fields. Keys match display_utils.putMetaDataOnFrame:
            now, fps, fps_max, fps_max_mean, frame_id,
            new_detections, tracked_bbs, tracked_ocsort, track_time,
            documented, input_queue, clip_queue,
            crop_text, save_all_events, save_all_events_flag, calibrating
        """
        self._status_call_count = getattr(self, '_status_call_count', 0) + 1
        # Throttle status text rendering to every 3 frames (still 20+fps visual refresh)
        if self._status_call_count % 3 != 0 and not self._layout_dirty:
            return
        if stats != self._prev_status:
            self._prev_status = stats.copy()
            self._status = stats
            self._stats_dirty = True

    def handle_mouse(self, event, x, y, flags):
        """
        Handle mouse event in panel-local coordinates.
        Returns action string on click, or None.
        """
        action = None
        new_hover = None

        # Check toggles
        for t in self._toggles:
            if t.y <= y < t.y + t.h and 0 <= x < self._w:
                new_hover = t
                if event == cv2.EVENT_LBUTTONDOWN:
                    action = t.action
                break

        # Check buttons
        if new_hover is None:
            for b in self._buttons:
                rx1, ry1, rx2, ry2 = b._rect
                if ry1 <= y <= ry2 and rx1 <= x <= rx2:
                    new_hover = b
                    if event == cv2.EVENT_LBUTTONDOWN:
                        action = b.action
                    break

        if new_hover != self._prev_hover:
            self._prev_hover = new_hover
            self._hover_item = new_hover
            self._layout_dirty = True

        return action

    def show_message(self, text, duration=3.0):
        """Show a temporary message at the bottom of the panel."""
        self._toast_text = text
        self._toast_expire = time.monotonic() + duration
        self._layout_dirty = True

    def render(self):
        """Render the panel. Returns the canvas (reference, not copy)."""
        if self._layout_dirty:
            self._render_full()
            self._layout_dirty = False
            self._stats_dirty = False
        elif self._stats_dirty:
            self._render_status_only()
            self._stats_dirty = False
        return self._canvas

    def _render_full(self):
        """Full redraw of the entire panel."""
        c = self._canvas
        c[:] = _BG_COLOR

        # Title
        _put_text_shadowed(c, "CONTROLS", self._w // 2 - 42, self._title_y,
                           _TITLE_COLOR, _SCALE_TITLE, 1)

        # Separator 1
        cv2.line(c, (8, self._sep1_y), (self._w - 8, self._sep1_y), _SEP_COLOR, 1)

        # "Display" header
        _put_text_shadowed(c, "Display", 10, self._display_header_y,
                           _HEADER_COLOR, _SCALE_HEADER)

        # Toggles
        for t in self._toggles:
            # Hover highlight
            if t is self._hover_item:
                cv2.rectangle(c, (2, t.y), (self._w - 2, t.y + t.h), _HOVER_COLOR, -1)

            # Indicator square
            ix1, iy1, ix2, iy2 = t.indicator_rect
            color = _ON_COLOR if t.state else _OFF_COLOR
            if t.state:
                cv2.rectangle(c, (ix1, iy1), (ix2, iy2), color, -1)
            else:
                cv2.rectangle(c, (ix1, iy1), (ix2, iy2), color, 1)

            # Label
            _put_text_shadowed(c, t.label, ix2 + 8, iy2, _TEXT_COLOR)

            # Key hint
            hint_text = f"({t.key_hint})"
            (hw, _), _ = cv2.getTextSize(hint_text, _FONT, _SCALE, _THICK)
            _put_text_shadowed(c, hint_text, self._w - hw - 10, iy2, _HINT_COLOR)

        # Separator 2
        cv2.line(c, (8, self._sep2_y), (self._w - 8, self._sep2_y), _SEP_COLOR, 1)

        # "Actions" header
        _put_text_shadowed(c, "Actions", 10, self._actions_header_y,
                           _HEADER_COLOR, _SCALE_HEADER)

        # Buttons
        for b in self._buttons:
            rx1, ry1, rx2, ry2 = b._rect
            bg = _HOVER_COLOR if b is self._hover_item else _BTN_BG
            cv2.rectangle(c, (rx1, ry1), (rx2, ry2), bg, -1)
            cv2.rectangle(c, (rx1, ry1), (rx2, ry2), _BTN_BORDER, 1)

            # Button label (centered vertically)
            text_y = ry1 + (ry2 - ry1 + 10) // 2
            _put_text_shadowed(c, b.label, rx1 + 6, text_y, _TEXT_COLOR)

            # Key hint on the right
            (hw, _), _ = cv2.getTextSize(b.key_hint, _FONT, _SCALE, _THICK)
            _put_text_shadowed(c, b.key_hint, rx2 - hw - 6, text_y, _HINT_COLOR)

        # Separator 3
        cv2.line(c, (8, self._sep3_y), (self._w - 8, self._sep3_y), _SEP_COLOR, 1)

        # "Status" header
        _put_text_shadowed(c, "Status", 10, self._status_header_y,
                           _HEADER_COLOR, _SCALE_HEADER)

        # Status fields
        self._render_status_only()

        # Toast message at bottom
        self._render_toast()

    def _render_toast(self):
        """Draw temporary toast message at the bottom of the panel."""
        if self._toast_text and time.monotonic() >= self._toast_expire:
            self._toast_text = None
        if not self._toast_text:
            return
        c = self._canvas
        margin = 8
        y = self._h - 12
        # Dark background strip
        cv2.rectangle(c, (0, y - 18), (self._w, self._h), (20, 20, 60), -1)
        _put_text_shadowed(c, self._toast_text, margin, y, (0, 140, 255), _SCALE_STATUS)

    def _render_status_only(self):
        """Redraw only the status text region (cheap)."""
        c = self._canvas
        # Clear status region
        c[self._status_y_start:self._status_y_end, :] = _BG_COLOR

        s = self._status
        y = self._status_y_start + 14
        line_h = 18
        margin = 12

        green = _STATUS_VALUE_COLOR
        red = (0, 0, 255)

        # Datetime
        now = s.get('now')
        if now is not None:
            now_str = now.strftime("%m/%d/%Y, %H:%M:%S") if hasattr(now, 'strftime') else str(now)
            _put_text_shadowed(c, now_str, margin, y, green, _SCALE_STATUS)
            y += line_h

        # FPS
        fps = s.get('fps', 0)
        fps_max_mean = s.get('fps_max_mean', 0)
        _put_text_shadowed(c, f"FPS: {fps:.0f} ({fps_max_mean:03.0f})",
                           margin, y, green, _SCALE_STATUS)
        y += line_h

        # Frame
        _put_text_shadowed(c, f"Frame: {s.get('frame_id', 0)}", margin, y, green, _SCALE_STATUS)
        y += line_h

        # Total Tracked — matches: Total Tracked: {bbs} ({ocsort}/{time}msec)
        bbs = s.get('tracked_bbs', 0)
        ocsort = s.get('tracked_ocsort', 0)
        ttime = s.get('track_time', 0.0)
        _put_text_shadowed(c, f"Tracked: {bbs} ({ocsort}/{ttime:.1f}ms)",
                           margin, y, green, _SCALE_STATUS)
        y += line_h

        # Documented
        _put_text_shadowed(c, f"Documented: {s.get('documented', 0)}",
                           margin, y, green, _SCALE_STATUS)
        y += line_h

        # Input frames queue
        _put_text_shadowed(c, f"Input frames q: {s.get('input_queue', 0)}",
                           margin, y, green, _SCALE_STATUS)
        y += line_h

        # Conditional lines (red indicators)
        crop_text = s.get('crop_text')
        if crop_text:
            _put_text_shadowed(c, crop_text, margin, y, (0, 165, 255), _SCALE_STATUS)
            y += line_h

        if s.get('save_all_events', False):
            _put_text_shadowed(c, "Record all non-background!", margin, y, red, _SCALE_STATUS)
            y += line_h

        if s.get('save_all_events_flag', False):
            _put_text_shadowed(c, "Saving data", margin, y, red, _SCALE_STATUS)
            y += line_h

        if s.get('calibrating', False):
            _put_text_shadowed(c, "Calibrating thresholds!", margin, y, red, _SCALE_STATUS)
            y += line_h

        if s.get('skip_tracking', False):
            # Red dot + label
            cv2.circle(c, (margin + 6, y - 5), 6, red, -1)
            _put_text_shadowed(c, "Catching up...", margin + 18, y, red, _SCALE_STATUS)
            y += line_h

        # Redraw toast (status clear region overlaps the bottom)
        self._render_toast()
