"""
Sidebar panel for labelEvents — renders toggles, buttons, status info,
and classification report in a 2-column layout.  Designed to be np.hstack'd
to the right of the video frame, like control_panel.py in the main pipeline.

Zero ET-module imports — only cv2 / numpy / json / os / re.
"""
import cv2
import numpy as np
import json
import os
import re
import time

# ── Style constants (consistent with control_panel.py) ──────────────────
_FONT = cv2.FONT_HERSHEY_SIMPLEX
_SCALE = 0.50
_SCALE_HEADER = 0.50
_SCALE_STATUS = 0.45
_THICK = 1
_LINE = cv2.LINE_AA

_BG = (30, 30, 30)
_HEADER = (140, 140, 140)
_SEP = (60, 60, 60)
_TEXT = (200, 200, 200)
_HOVER = (50, 50, 50)
_ON = (0, 200, 0)
_OFF = (80, 80, 80)
_BTN_BG = (45, 45, 45)
_BTN_BD = (80, 80, 80)
_STATUS_VAL = (180, 220, 180)
_WARN = (0, 0, 255)

# Disabled (locked) button styling — clearly dimmer than _OFF/_BTN_BG so the
# difference between "off-but-clickable" and "locked" is visible.
_LOCK_TEXT = (90, 90, 90)
_LOCK_BG   = (35, 35, 35)
_LOCK_BD   = (55, 55, 55)
_LOCK_MARK = (60, 60, 60)

PANEL_WIDTH = 450
_COL_GAP = 10
_COL_W = (PANEL_WIDTH - _COL_GAP) // 2     # ~170 each
_LEFT_X = 0
_RIGHT_X = _COL_W + _COL_GAP

# Which sections go in which column
_LEFT_SECTIONS = {'nav', 'search_L', 'display'}
_RIGHT_SECTIONS = {'filter', 'search_R', 'class'}

_SEARCH_L_BTNS = {"Find Uniques", "Find Identicals", "Heatmap"}
_SEARCH_R_BTNS = {"ID search", "Prompt Search", "Video Synopsis", "ReID Watchlist"}


def _txt(img, s, x, y, color, scale=_SCALE, thick=_THICK):
    """Draw text with a dark shadow for readability."""
    cv2.putText(img, s, (x + 1, y + 1), _FONT, scale, (0, 0, 0), thick + 1, _LINE)
    cv2.putText(img, s, (x, y), _FONT, scale, color, thick, _LINE)


# ── Button class (backward-compat interface: .text, .toggled, .click) ────
class Button:
    def __init__(self, text, state, class_color):
        self.text = text
        self.toggled = state
        self.class_color = class_color      # BGR tuple or None
        self.count = None                   # event count (shown for class buttons)
        # panel layout (set by _compute_panel_layout)
        self.y = 0
        self.h = 22
        self._col_x = 0                    # column x offset
        self._col_w = PANEL_WIDTH           # column width
        self._rect = (0, 0, 0, 0)          # action btn clickable rect

    def click(self):
        self.toggled = not self.toggled


# ── Section classification ───────────────────────────────────────────────
SENSOR_BTN_PREFIX = "Sensor "

_NAV_NAMES = {"Select Folder", "Reload Data"}
_DISPLAY_NAMES = {
    "Explain Anomaly", "Classification Report",
    "Show labeled", "Misalignment Classes",
}
_FILTER_NAMES = {"Ended events", "Live events", "Not alerted", "ReID Spotted", "ReID only"}


def _section_of(name):
    if name in _NAV_NAMES or name.startswith(SENSOR_BTN_PREFIX):
        return 'nav'
    if name in _DISPLAY_NAMES:
        return 'display'
    if name in _FILTER_NAMES:
        return 'filter'
    if name in _SEARCH_L_BTNS:
        return 'search_L'
    if name in _SEARCH_R_BTNS:
        return 'search_R'
    return 'class'


def _kind_of(name):
    if name in _NAV_NAMES:
        return 'action'
    if name.startswith(SENSOR_BTN_PREFIX):
        return 'sensor'
    return 'toggle'


# ── Read classes.json ────────────────────────────────────────────────────
with open("classes.json", "r") as _f:
    classes_data = json.load(_f)
# VMD (unclassified detections) always gets green
classes_data.setdefault("VMD", {"color": [0, 255, 0]})

# ── Create buttons list ──────────────────────────────────────────────────
_button_data = [
    ("Select Folder",              False, None),
    ("Reload Data",                False, None),
    ("Find Uniques",               False, None),
    ("Find Identicals",            False, None),
    ("Heatmap",                    False, None),
    ("Explain Anomaly",            False, None),
    ("Classification Report",      False, None),
    ("Show labeled",               False, None),
    ("Misalignment Classes",       False, None),
    ("Ended events",               True,  None),
    ("Live events",                True,  None),
    ("Not alerted",                True,  None),
    ("ReID Spotted",               False, None),
    ("ReID only",                  False, None),
    ("ID search",                  False, None),
    ("Prompt Search",              False, None),
    ("Video Synopsis",                   False, None),
    ("ReID Watchlist",                      False, None),
]
buttons = [Button(t, s, c) for t, s, c in _button_data]


def set_class_buttons(class_names, class_counts=None):
    """Replace class-section buttons with buttons for the given class names.

    Colors come from classes.json for known classes, auto-generated for others.
    *class_counts*: optional dict mapping class name → event count.
    Preserves toggled state of existing class buttons so reloads don't reset filters.
    """
    prev_class_states = {b.text: b.toggled for b in buttons if _section_of(b.text) == 'class'}
    kept = [b for b in buttons if _section_of(b.text) != 'class']

    _AUTO_COLORS = [
        (0, 165, 255), (0, 255, 255), (255, 0, 255), (0, 128, 0),
        (255, 255, 0), (128, 0, 0), (0, 0, 128), (128, 128, 0),
    ]
    auto_i = 0
    for cn in class_names:
        if cn in classes_data:
            color = tuple(classes_data[cn]["color"])
        else:
            color = _AUTO_COLORS[auto_i % len(_AUTO_COLORS)]
            auto_i += 1
        # Background is noisy; off by default so the review starts on
        # interesting events. Other classes default on.
        _default_on = (cn != 'Background')
        btn = Button(cn, prev_class_states.get(cn, _default_on), color)
        if class_counts is not None and cn in class_counts:
            btn.count = class_counts[cn]
        kept.append(btn)

    buttons[:] = kept
    button_states.clear()
    for b in buttons:
        button_states[b.text] = b.toggled
    _compute_panel_layout()


def update_class_counts(class_counts):
    """Update event counts on existing class buttons and trigger redraw."""
    global _dirty
    for btn in buttons:
        if _section_of(btn.text) == 'class':
            btn.count = class_counts.get(btn.text, 0)
    _dirty = True


# ── Module-level state ───────────────────────────────────────────────────
_current_sensor_id = None
selected_results_dir = None
button_states = {b.text: b.toggled for b in buttons}

# Lock state: None = unlocked; set of button names = only those names are
# clickable. All other buttons render dimmed and ignore mouse clicks/hover.
_lock_allowed = None


def set_lock(allowed_buttons):
    """Lock the sidebar so only buttons whose names are in `allowed_buttons`
    accept clicks; everything else renders grayed-out. Pass `None` to unlock."""
    global _lock_allowed, _dirty, _hover_btn
    new = None if allowed_buttons is None else set(allowed_buttons)
    if new != _lock_allowed:
        _lock_allowed = new
        # Drop any hover state that points at a now-disabled button so the
        # next render doesn't paint a stale highlight under the cursor.
        if _hover_btn is not None and _is_locked(_hover_btn.text):
            _hover_btn = None
        _dirty = True


def _is_locked(name):
    return _lock_allowed is not None and name not in _lock_allowed

# ── Panel internals ──────────────────────────────────────────────────────
_layout_items = []          # btn objects with layout set
_section_headers = []       # [('header'|'sep', y, text, span), ...]
_hover_btn = None
_dirty = True
_canvas = None
_canvas_h = 0

# Dynamic content
_status_info = {}
_status_y_start = 0


def _compute_panel_layout():
    """Position all buttons in two columns + full-width status/report below.

    Layout is built top-down in three row-groups:
      1. Navigation (left) + Event Filters (right)
      2. Search — full-width header, split into 2 cols (search_L | search_R)
      3. Display (left) + Classes (right)
    """
    global _layout_items, _section_headers, _dirty
    global _status_y_start

    _layout_items = []
    _section_headers = []

    # Group buttons by section (preserving declaration order within each section)
    grouped = {s: [] for s in ('nav', 'filter', 'search_L', 'search_R', 'display', 'class')}
    for btn in buttons:
        sec = _section_of(btn.text)
        if sec in grouped:
            grouped[sec].append(btn)

    def _place_btn_left(btn, y):
        btn._col_x = _LEFT_X
        btn._col_w = _COL_W
        kind = _kind_of(btn.text)
        if kind == 'action':
            btn.h = 30
            btn.y = y
            m = 6
            btn._rect = (_LEFT_X + m, y + 1, _LEFT_X + _COL_W - m, y + btn.h - 2)
            return y + btn.h + 3
        btn.h = 26
        btn.y = y
        return y + btn.h

    def _place_btn_right(btn, y):
        btn._col_x = _RIGHT_X
        btn._col_w = _COL_W
        btn.h = 26
        btn.y = y
        return y + btn.h

    # ── Row group 1: nav (left) + filter (right) ─────────────────────────
    header_y = 8 + 12
    _section_headers.append(('header', header_y, 'Navigation', 'left'))
    _section_headers.append(('header', header_y, 'Event Filters', 'right'))
    y_left = y_right = header_y - 12 + 20

    for btn in grouped['nav']:
        y_left = _place_btn_left(btn, y_left)
        _layout_items.append(btn)
    for btn in grouped['filter']:
        y_right = _place_btn_right(btn, y_right)
        _layout_items.append(btn)

    # Gap above a separator line between two section groups (was 4).
    _SEC_GAP = 14

    # ── Row group 2: Search — full-width header, 2 cols below ────────────
    y_common = max(y_left, y_right) + _SEC_GAP
    _section_headers.append(('sep', y_common, None, 'full'))
    y_common += 8
    _section_headers.append(('header', y_common + 12, 'Search', 'full'))
    y_common += 20
    y_left = y_right = y_common

    for btn in grouped['search_L']:
        y_left = _place_btn_left(btn, y_left)
        _layout_items.append(btn)
    for btn in grouped['search_R']:
        y_right = _place_btn_right(btn, y_right)
        _layout_items.append(btn)

    # ── Row group 3: display (left) + class (right) ──────────────────────
    y_common = max(y_left, y_right) + _SEC_GAP
    _section_headers.append(('sep', y_common, None, 'left'))
    _section_headers.append(('sep', y_common, None, 'right'))
    y_common += 8
    header_y = y_common + 12
    _section_headers.append(('header', header_y, 'Display', 'left'))
    _section_headers.append(('header', header_y, 'Classes', 'right'))
    y_common += 20
    y_left = y_right = y_common

    for btn in grouped['display']:
        y_left = _place_btn_left(btn, y_left)
        _layout_items.append(btn)
    for btn in grouped['class']:
        y_right = _place_btn_right(btn, y_right)
        _layout_items.append(btn)

    # ── Full-width Status section ────────────────────────────────────────
    y = max(y_left, y_right) + _SEC_GAP
    _section_headers.append(('sep', y, None, 'full'))
    y += 8
    _section_headers.append(('header', y + 12, 'Status', 'full'))
    y += 20
    _status_y_start = y
    y += 6 * 22 + 16

    _dirty = True


_compute_panel_layout()


# ── Rendering ────────────────────────────────────────────────────────────

def _render_full(canvas):
    """Full redraw of the sidebar panel."""
    canvas[:] = _BG
    w = PANEL_WIDTH

    # Section headers & separators
    for tag, ypos, text, span in _section_headers:
        if span == 'left':
            sx, ex = _LEFT_X + 6, _LEFT_X + _COL_W - 6
            tx = _LEFT_X + 8
        elif span == 'right':
            sx, ex = _RIGHT_X + 6, _RIGHT_X + _COL_W - 6
            tx = _RIGHT_X + 8
        else:   # full
            sx, ex = 8, w - 8
            tx = 10

        if tag == 'sep':
            cv2.line(canvas, (sx, ypos), (ex, ypos), _SEP, 1)
        else:
            _txt(canvas, text, tx, ypos, _HEADER, _SCALE_HEADER)

    # Buttons
    for btn in _layout_items:
        kind = _kind_of(btn.text)
        locked = _is_locked(btn.text)
        is_hov = (btn is _hover_btn) and not locked
        cx = btn._col_x
        cw = btn._col_w
        text_color = _LOCK_TEXT if locked else _TEXT

        if kind == 'action':
            rx1, ry1, rx2, ry2 = btn._rect
            if locked:
                bg, bd = _LOCK_BG, _LOCK_BD
            else:
                bg, bd = (_HOVER if is_hov else _BTN_BG), _BTN_BD
            cv2.rectangle(canvas, (rx1, ry1), (rx2, ry2), bg, -1)
            cv2.rectangle(canvas, (rx1, ry1), (rx2, ry2), bd, 1)
            ty = ry1 + (ry2 - ry1 + 10) // 2
            _txt(canvas, btn.text, rx1 + 6, ty, text_color)

        elif kind == 'sensor':
            if is_hov:
                cv2.rectangle(canvas, (cx + 2, btn.y), (cx + cw - 2, btn.y + btn.h), _HOVER, -1)
            dot_cx = cx + 16
            dot_cy = btn.y + btn.h // 2
            ring_col = _LOCK_MARK if locked else (_ON if btn.toggled else _OFF)
            if btn.toggled:
                cv2.circle(canvas, (dot_cx, dot_cy), 7, ring_col, -1)
                cv2.circle(canvas, (dot_cx, dot_cy), 4, _BG, -1)
                cv2.circle(canvas, (dot_cx, dot_cy), 3, ring_col, -1)
            else:
                cv2.circle(canvas, (dot_cx, dot_cy), 7, ring_col, 1)
            _txt(canvas, btn.text, cx + 28, btn.y + btn.h - 6, text_color)

        else:   # toggle
            if is_hov:
                cv2.rectangle(canvas, (cx + 2, btn.y), (cx + cw - 2, btn.y + btn.h), _HOVER, -1)
            sq = 12
            ix1, iy1 = cx + 10, btn.y + 5
            ix2, iy2 = ix1 + sq, iy1 + sq
            color = _LOCK_MARK if locked else (_ON if btn.toggled else _OFF)
            if btn.toggled:
                cv2.rectangle(canvas, (ix1, iy1), (ix2, iy2), color, -1)
            else:
                cv2.rectangle(canvas, (ix1, iy1), (ix2, iy2), color, 1)
            # class color dot
            text_x = ix2 + 8
            if btn.class_color is not None:
                dot_cx = ix2 + 10
                dot_cy = (iy1 + iy2) // 2
                dot_col = _LOCK_MARK if locked else btn.class_color
                cv2.circle(canvas, (dot_cx, dot_cy), 5, dot_col, -1)
                text_x = dot_cx + 10
            label = f"{btn.text} ({btn.count})" if btn.count is not None else btn.text
            _txt(canvas, label, text_x, iy2, text_color)

    # Status section
    _render_status(canvas)


def _render_status(canvas):
    """Render dynamic status text."""
    s = _status_info
    y = _status_y_start + 16
    lh = 22
    mx = 12

    t_start = s.get('time_start') or ''
    t_end = s.get('time_end') or ''
    if t_start or t_end:
        parts_s = t_start.split(' ', 1) if t_start else ['', '']
        parts_e = t_end.split(' ', 1) if t_end else ['', '']
        time_s, date_s = (parts_s[0], parts_s[1]) if len(parts_s) == 2 else (t_start, '')
        time_e, date_e = (parts_e[0], parts_e[1]) if len(parts_e) == 2 else (t_end, '')

        w = PANEL_WIDTH
        sc = _SCALE_STATUS
        # Measure all pieces
        def _tw(txt): return cv2.getTextSize(txt, _FONT, sc, _THICK)[0][0]

        arrow_len = 40
        pad = 14

        left_w = max(_tw(date_s), _tw(time_s))
        right_w = max(_tw(date_e), _tw(time_e))
        total_w = left_w + pad + arrow_len + pad + right_w
        x0 = (w - total_w) // 2

        left_cx = x0 + left_w // 2
        right_cx = x0 + left_w + pad + arrow_len + pad + right_w // 2

        # Date row
        _txt(canvas, date_s, left_cx - _tw(date_s) // 2, y, _STATUS_VAL, sc)
        _txt(canvas, date_e, right_cx - _tw(date_e) // 2, y, _STATUS_VAL, sc)
        y += lh
        # Time row
        _txt(canvas, time_s, left_cx - _tw(time_s) // 2, y, _STATUS_VAL, sc)
        _txt(canvas, time_e, right_cx - _tw(time_e) // 2, y, _STATUS_VAL, sc)
        # Drawn arrow centered vertically between date and time rows
        arrow_cy = y - lh // 2
        ax1 = x0 + left_w + pad
        ax2 = ax1 + arrow_len
        tip = 6
        cv2.line(canvas, (ax1, arrow_cy), (ax2, arrow_cy), _HEADER, 1, _LINE)
        cv2.line(canvas, (ax2, arrow_cy), (ax2 - tip, arrow_cy - tip), _HEADER, 1, _LINE)
        cv2.line(canvas, (ax2, arrow_cy), (ax2 - tip, arrow_cy + tip), _HEADER, 1, _LINE)
        y += lh + 8

    def _center(txt):
        tw = cv2.getTextSize(txt, _FONT, _SCALE_STATUS, _THICK)[0][0]
        return (PANEL_WIDTH - tw) // 2

    # Synopsis output duration (only when synopsis mode is active and built).
    syn_dur = s.get('synopsis_duration_text')
    if syn_dur:
        _txt(canvas, syn_dur, _center(syn_dur), y, _STATUS_VAL, _SCALE_STATUS)
        y += lh

    # Events count (centered)
    n_events = s.get('num_events') or 0
    line2 = f"Showing {n_events} events"
    _txt(canvas, line2, _center(line2), y, _STATUS_VAL, _SCALE_STATUS)
    y += lh

    # Warning messages (centered)
    if s.get('show_misalignment', False):
        msg = "Showing misalignments!"
        _txt(canvas, msg, _center(msg), y, _WARN, _SCALE_STATUS)
        y += lh


# ── Progress bar ─────────────────────────────────────────────────────────
_progress_text = None
_progress_frac = 0.0


def set_progress(text, fraction):
    """Set progress bar state (fraction 0.0-1.0). Pass None to clear."""
    global _progress_text, _progress_frac, _dirty
    new_frac = max(0.0, min(1.0, fraction)) if text else 0.0
    # Dedup very small movements so we don't churn the panel for noise.
    # Bigger steps still come through; long phases like the synopsis
    # scheduler emit ~80 small-but-real ticks across a 25-point band.
    if text == _progress_text and abs(new_frac - _progress_frac) < 0.001:
        return
    _progress_text = text
    _progress_frac = new_frac
    _dirty = True


_PROGRESS_FILL = (0, 140, 255)
_PROGRESS_TROUGH = (60, 60, 60)


def draw_progress_bar(canvas, x, y, w, h, frac):
    """Draw a trough + orange fill rect. Used for both the panel bar and the
    cold-start loading splash so the visuals stay in sync."""
    cv2.rectangle(canvas, (x, y), (x + w, y + h), _PROGRESS_TROUGH, -1)
    fw = int(w * max(0.0, min(1.0, frac or 0.0)))
    if fw > 0:
        cv2.rectangle(canvas, (x, y), (x + fw, y + h), _PROGRESS_FILL, -1)


def render_loading_splash(canvas, text, frac):
    """Overlay a big centered label + progress bar onto an arbitrary BGR
    canvas. Used by eventsReview's cold-start blank frame before the
    sidebar panel has been laid out."""
    msg = text or "Loading..."
    tw = cv2.getTextSize(msg, _FONT, 0.9, 2)[0][0]
    cx = (canvas.shape[1] - tw) // 2
    cy = canvas.shape[0] // 2
    _txt(canvas, msg, cx, cy, (0, 200, 255), 0.9, 2)
    bar_w = canvas.shape[1] - 80
    draw_progress_bar(canvas, 40, cy + 24, bar_w, 10, frac)


def _render_progress(canvas):
    """Draw the progress bar flush against the bottom edge of the panel."""
    if not _progress_text:
        return
    bar_h = 10
    bottom_margin = 4
    y_bar_bot = canvas.shape[0] - bottom_margin
    y_bar_top = y_bar_bot - bar_h
    cv2.rectangle(canvas, (0, y_bar_top - 2),
                  (PANEL_WIDTH, canvas.shape[0]), (25, 25, 25), -1)
    draw_progress_bar(canvas, 6, y_bar_top, PANEL_WIDTH - 12, bar_h, _progress_frac)


# ── Toast message (temporary text at bottom of panel) ────────────────────
_toast_text = None
_toast_expire = 0


def show_toast(text, duration=3.0):
    """Show a temporary message at the bottom of the panel."""
    global _toast_text, _toast_expire, _dirty
    _toast_text = text
    _toast_expire = time.monotonic() + duration
    _dirty = True


def _render_toast(canvas):
    """Draw temporary toast message at the bottom of the panel."""
    global _toast_text, _dirty
    if _toast_text and time.monotonic() >= _toast_expire:
        _toast_text = None
        _dirty = True  # force full redraw to clear toast pixels
    if not _toast_text:
        return
    margin = 8
    y = canvas.shape[0] - 12
    cv2.rectangle(canvas, (0, y - 18), (PANEL_WIDTH, canvas.shape[0]), (20, 20, 60), -1)
    _txt(canvas, _toast_text, margin, y, (0, 140, 255), _SCALE_STATUS)


# ── Public API ───────────────────────────────────────────────────────────

def render_panel(panel_height):
    """Render and return the panel canvas (panel_height x PANEL_WIDTH x 3)."""
    global _canvas, _canvas_h, _dirty
    if _canvas is None or _canvas_h != panel_height:
        _canvas = np.full((panel_height, PANEL_WIDTH, 3), _BG, dtype=np.uint8)
        _canvas_h = panel_height
        _dirty = True
    if _dirty:
        _render_full(_canvas)
        _dirty = False
    _render_progress(_canvas)
    _render_toast(_canvas)
    return _canvas


def handle_panel_mouse(event, x, y, flags):
    """Handle mouse event in panel-local coordinates."""
    global _hover_btn, _dirty

    new_hover = None
    for btn in _layout_items:
        if btn.y <= y < btn.y + btn.h and btn._col_x <= x < btn._col_x + btn._col_w:
            # Locked buttons get no hover highlight and ignore clicks — they
            # render dimmed via _is_locked() in _render_full.
            if _is_locked(btn.text):
                break
            kind = _kind_of(btn.text)
            if kind == 'action':
                rx1, ry1, rx2, ry2 = btn._rect
                if ry1 <= y <= ry2 and rx1 <= x <= rx2:
                    new_hover = btn
            else:
                new_hover = btn
            if new_hover is not None:
                break

    if new_hover != _hover_btn:
        _hover_btn = new_hover
        _dirty = True

    if event == cv2.EVENT_LBUTTONDOWN and new_hover is not None:
        kind = _kind_of(new_hover.text)
        if kind == 'sensor':
            sid = int(new_hover.text.split()[-1])
            handle_sensor_radio_click(sid)
        else:
            # Toggle .toggled but NOT button_states —
            # labelEvents main loop detects the diff and syncs.
            new_hover.click()
        _dirty = True


def update_status(info):
    """
    Update the status section.  Keys:
        time_start, time_end, threshold, num_events,
        show_labeled (bool), show_misalignment (bool)
    """
    global _status_info, _dirty
    if info != _status_info:
        _status_info = info.copy()
        _dirty = True


def change_state(button_name, state):
    """Set a button's state externally (updates both .toggled and button_states)."""
    global _dirty
    for btn in buttons:
        if btn.text == button_name:
            if btn.toggled == state:
                return
            btn.toggled = state
            button_states[button_name] = state
            _dirty = True
            break


def toggle_state(button_name):
    """Toggle a button's state."""
    global _dirty
    for btn in buttons:
        if btn.text == button_name:
            btn.click()
            button_states[btn.text] = btn.toggled
            _dirty = True
            break


def set_button_count(button_name, count):
    """Set a button's count value (shown as 'ButtonText (N)')."""
    global _dirty
    for btn in buttons:
        if btn.text == button_name:
            if btn.count == count:
                return
            btn.count = count
            _dirty = True
            break


# ── Sensor helpers ───────────────────────────────────────────────────────

def list_sensor_ids(results_dir: str):
    """Return sorted sensor IDs found as sensor_<id> dirs."""
    ids = []
    if not results_dir or not os.path.isdir(results_dir):
        return ids
    for name in os.listdir(results_dir):
        m = re.match(r"sensor_(\d+)$", name)
        if m:
            ids.append(int(m.group(1)))
    return sorted(ids)


def set_selected_sensor_button(sensor_id: int):
    """Radio-group: select one sensor, deselect all others."""
    global _current_sensor_id, _dirty
    _current_sensor_id = int(sensor_id)
    for btn in buttons:
        if btn.text.startswith(SENSOR_BTN_PREFIX):
            sid = int(btn.text.split()[-1])
            new_state = (sid == _current_sensor_id)
            btn.toggled = new_state
            button_states[btn.text] = new_state
    _dirty = True


def handle_sensor_radio_click(clicked_sensor_id):
    set_selected_sensor_button(clicked_sensor_id)
    return clicked_sensor_id


def ensure_sensor_buttons(results_dir, selected_sensor_id=None,
                          insert_after_text="Reload Data"):
    """Rebuild sensor radio buttons from results_dir."""
    global _current_sensor_id

    sensor_ids = list_sensor_ids(results_dir)

    if selected_sensor_id is None:
        if _current_sensor_id in sensor_ids:
            selected = _current_sensor_id
        else:
            selected = sensor_ids[0] if sensor_ids else None
    else:
        sid = int(selected_sensor_id)
        selected = sid if sid in sensor_ids else (
            sensor_ids[0] if sensor_ids else None)

    # Remove old sensor buttons
    kept = [b for b in buttons if not b.text.startswith(SENSOR_BTN_PREFIX)]

    # Build new sensor buttons
    sensor_btns = []
    for sid in sensor_ids:
        t = f"{SENSOR_BTN_PREFIX}{sid}"
        state = (selected is not None and sid == selected)
        sensor_btns.append(Button(t, state, None))

    # Insert after target
    insert_idx = 0
    for i, b in enumerate(kept):
        if b.text == insert_after_text:
            insert_idx = i + 1
            break

    buttons[:] = kept[:insert_idx] + sensor_btns + kept[insert_idx:]

    button_states.clear()
    for b in buttons:
        button_states[b.text] = b.toggled

    if selected is not None:
        _current_sensor_id = selected

    _compute_panel_layout()


def setup_sensor_buttons(results_dir, selected_sensor_id):
    ensure_sensor_buttons(results_dir, selected_sensor_id)
