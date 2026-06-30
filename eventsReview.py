import warnings

from labelEventsHelper import _get_event_clip_ids

warnings.filterwarnings("ignore", message="The value of the smallest subnormal")


import atexit
import pickle
import queue
import subprocess
import threading
import time
import sys
import imutils
import pyautogui

from labelEventsHelper import *

from sklearn.metrics import classification_report

from collections import defaultdict, deque, Counter

import GUI_utils

import display_utils
import reid_alert_ui
from clip_prompt_window import clip_prompt_window
from Xlib import X, display

import tkinter as tk
from tkinter import filedialog

selected_results_dir = None

# Cap OpenCV's parallel-for thread pool. By default cv2 spawns one worker per
# core (28 on this machine), and every cv.resize / np.hstack / etc called in
# the main loop dispatches a burst across all of them. 4 is plenty for the
# sizes we hit here and eliminates the idle-time thread burn.
cv.setNumThreads(4)

# Previous-iteration overlay signature for the main-loop dirty check. Any
# visible overlay state change forces one re-render via _show_with_panel.
_last_overlay_sig = None

# open once
d = display.Display()
root = d.screen().root

THUMB_WIN_TITLE = "Event Thumb"
SHOW_THUMBNAILS = True
SHOW_REPORT = False
SHOW_TRACK_LINE = True
REPORT_WINDOW_OPEN = False

# Set to True to log per-section timings from drawEventsOnFrame + showFrame on
# each cache-miss paint. Outputs are aggregated and flushed every
# _PROFILE_FLUSH_EVERY frames so they don't flood stdout. Leave False in normal
# use; the per-call cost when False is just a bool check.
_PROFILE_DRAW = os.environ.get('ET_REID_BENCH') == '1' or os.environ.get('ET_AUTO_BENCH') == '1'
_profile_samples = []  # list of dicts; flushed every PROFILE_FLUSH_EVERY entries
_PROFILE_FLUSH_EVERY = 5


_thumb_initialized = False

def parse_clip_id(path):
    """
    clip_00000179.mp4 -> 179
    """
    base = os.path.basename(path)
    m = re.search(r'clip_(\d+)\.mp4$', base)
    return int(m.group(1)) if m else None

def json_path_for_id(clip_id: int):
    """
    JSON files are named like: 179  (no extension / or maybe .json)
    We'll try both.
    """
    p1 = os.path.join(JSON_DIR, f"{clip_id}.json")
    p2 = os.path.join(JSON_DIR, f"{clip_id}")
    return p1 if os.path.exists(p1) else p2

def read_first_frame(
    video_files,
    vid_file_index,
    direction=+1,
):
    """
    Read the first frame of the clip at vid_file_index.
    If unreadable, step in `direction` until a valid clip is found.

    A clip is considered "complete" only if BOTH exist:
      - <clip>.mp4 (non-empty)
      - <clip>.mp4.json (non-empty)

    Args:
        video_files (list[str]): sorted list of clip paths
        vid_file_index (int): starting index
        direction (int): +1 or -1

    Returns:
        vid_file_index (int): updated index of the readable clip
        frame0 (np.ndarray): first frame (BGR)
        total_frames (int)
        fps (float)
        window_title (str)

    Raises:
        RuntimeError if no readable clips exist
    """
    n = len(video_files)
    if n == 0:
        raise RuntimeError("No video files provided")

    start_i = vid_file_index

    for _ in range(n):
        video_path = video_files[vid_file_index]
        sidecar_json = video_path + ".json"  # e.g. clip_00000690.mp4.json

        # quick reject: mp4 must exist + non-empty, AND sidecar json must exist + non-empty
        if (
            os.path.isfile(video_path) and os.path.getsize(video_path) > 0 and
            os.path.isfile(sidecar_json) and os.path.getsize(sidecar_json) > 0
        ):
            cap = None
            try:
                cap = cv.VideoCapture(video_path)
                if cap.isOpened():
                    total_frames = int(cap.get(cv.CAP_PROP_FRAME_COUNT)) or 0
                    fps = float(cap.get(cv.CAP_PROP_FPS)) or 0.0

                    # try frame 0, then 1
                    cap.set(cv.CAP_PROP_POS_FRAMES, 0)
                    ret, frame0 = cap.read()
                    if not ret or frame0 is None:
                        cap.set(cv.CAP_PROP_POS_FRAMES, 1)
                        ret, frame0 = cap.read()

                    if ret and frame0 is not None:
                        fname = os.path.basename(video_path)
                        stem, _ = os.path.splitext(fname)
                        window_title = f"{stem} | static frame"
                        return vid_file_index, frame0, total_frames, fps, window_title
            except Exception:
                pass
            finally:
                try:
                    if cap is not None:
                        cap.release()
                except Exception:
                    pass

        # step forward/backward
        vid_file_index = (vid_file_index + direction) % n
        if vid_file_index == start_i:
            break

    raise RuntimeError("No readable clips found")


def read_static_jpg_frame(jpg_files, jpg_index, direction=+1):
    """Read the per-clip raw-resolution JPG at jpg_index. Returns BOTH the raw
    full-resolution image AND a canvas-sized copy matched to the clip-mp4
    `(width, height)` from its sidecar JSON.

    The dot-view layout (display_width/_height, cX/cY scaling) is calibrated
    against the canvas size, while `zoom_frame` reads from the raw image so
    digital zoom + window zoom (a/s) downsample once from raw — single
    high-quality cv.resize, no detail-losing upscale of a small canvas.

    If the sidecar is missing/malformed (e.g. clip mp4 hasn't been closed
    yet), the canvas image is the same array as the raw image.

    Steps `direction` until a readable JPG is found.

    Returns:
        jpg_index (int)
        raw_frame (np.ndarray) — BGR at the JPG's native (raw) resolution
        canvas_frame (np.ndarray) — BGR at clip-mp4 canvas dims
        window_title (str)
    """
    n = len(jpg_files)
    if n == 0:
        raise RuntimeError("No JPG files provided")

    # Fallback canvas dims when the per-clip sidecar is missing (e.g. mp4 never
    # finalized). Without this, raw 4K/1080p JPGs would dictate window size.
    fallback_w = fallback_h = None
    for _p in jpg_files:
        _sc = _p[:-4] + ".mp4.json"
        try:
            if os.path.isfile(_sc) and os.path.getsize(_sc) > 0:
                with open(_sc, "r") as _sf:
                    _m = json.load(_sf)
                fallback_w = int(_m.get("width") or 0) or None
                fallback_h = int(_m.get("height") or 0) or None
                if fallback_w and fallback_h:
                    break
        except Exception:
            continue

    start_i = jpg_index
    for _ in range(n):
        path = jpg_files[jpg_index]
        try:
            if os.path.isfile(path) and os.path.getsize(path) > 0:
                raw_frame = cv.imread(path, cv.IMREAD_COLOR)
                if raw_frame is not None:
                    sidecar = path[:-4] + ".mp4.json"
                    target_w = target_h = None
                    if os.path.isfile(sidecar) and os.path.getsize(sidecar) > 0:
                        try:
                            with open(sidecar, "r") as _sf:
                                _meta = json.load(_sf)
                            target_w = int(_meta.get("width") or 0) or None
                            target_h = int(_meta.get("height") or 0) or None
                        except Exception:
                            pass
                    if not (target_w and target_h):
                        target_w, target_h = fallback_w, fallback_h
                    if (target_w and target_h
                            and (raw_frame.shape[1] != target_w or raw_frame.shape[0] != target_h)):
                        canvas_frame = cv.resize(raw_frame, (target_w, target_h),
                                                 interpolation=cv.INTER_AREA)
                    else:
                        canvas_frame = raw_frame
                    fname = os.path.basename(path)
                    stem, _ = os.path.splitext(fname)
                    return jpg_index, raw_frame, canvas_frame, f"{stem} | static frame"
        except Exception:
            pass
        jpg_index = (jpg_index + direction) % n
        if jpg_index == start_i:
            break
    raise RuntimeError("No readable clip JPGs found")


# Popup-placement tunables: how far from the cursor a popup should sit,
# and the slack used when deciding whether a rect "covers" the cursor.
_POPUP_CURSOR_GAP = 40
_POPUP_Y_OFFSET = -50
_POPUP_CURSOR_MARGIN = 8
# Approximate thickness of window title bar + borders. cv.moveWindow sets
# the content-area origin, but the window manager won't let the title bar
# cross the top of the monitor, so include this pad when clamping so our
# math predicts where the window actually ends up.
_POPUP_DECORATION_PAD = 40

# True while playback is active AND the local-video + prompts block was
# flipped to the left side of the cursor (so the thumbnail needs to swap
# to the right side to avoid colliding with it). Set by play_local_video
# during init, cleared on teardown.
_playback_displaced = False

# Screen-coord rect (x, y, w, h) of the playback popup (video + optional
# prompts panel as one combined rect). Set by play_local_video at init,
# cleared on teardown. Used so the "exited image area" close-check also
# fires when the cursor lands on the popup itself — otherwise a fast move
# that overshoots onto a popup clamped over the main image would leave
# playback running because the cursor is still inside the main rect.
_popup_rect = None

# Screen-coord rect (x, y, w, h) of the thumbnail window. Same purpose as
# _popup_rect but for THUMB_WIN_TITLE — a fast cursor move can overshoot
# onto the thumb while still inside the main image rect, so the close-check
# also needs to fire when the cursor lands on the thumb.
_thumb_rect = None

# Cached list of monitor rects in virtual-desktop coordinates:
# [(x, y, w, h), ...]. Populated lazily via `xrandr --query` and kept for
# the life of the process. If the user replugs a monitor mid-session they
# can restart eventsReview.py.
_monitors_cache = None


def _get_monitors():
    """Return a list of (x, y, w, h) rects for every connected monitor,
    in virtual-desktop (root window) coordinates. Parses `xrandr --query`
    because python-xlib's randr.get_crtc_info is unreliable on this host
    (AttributeError on every CRTC). Falls back to the root window geometry
    if xrandr isn't available."""
    global _monitors_cache
    if _monitors_cache is not None:
        return _monitors_cache
    monitors = []
    try:
        out = subprocess.check_output(
            ['xrandr', '--query'], text=True, stderr=subprocess.DEVNULL, timeout=2)
        for line in out.splitlines():
            m = re.match(r'^\S+\s+connected\s+(?:primary\s+)?(\d+)x(\d+)\+(\d+)\+(\d+)', line)
            if m:
                w, h, x, y = (int(g) for g in m.groups())
                monitors.append((x, y, w, h))
    except Exception:
        pass
    if not monitors:
        try:
            geom = root.get_geometry()
            monitors = [(0, 0, int(geom.width), int(geom.height))]
        except Exception:
            monitors = [(0, 0, 1920, 1080)]
    _monitors_cache = monitors
    return monitors


def _monitor_for_point(px, py):
    """Return (x, y, w, h) of the monitor containing (px, py), or the
    first monitor if the point is outside every known monitor."""
    mons = _get_monitors()
    for x, y, w, h in mons:
        if x <= px < x + w and y <= py < y + h:
            return x, y, w, h
    return mons[0]


def _clamp_to_monitor(x, y, w, h, mon):
    """Clamp rect (x, y, w, h) so it fits within monitor rect `mon` and
    leaves room at the top for the window-manager decoration."""
    mx_off, my_off, mw, mh = mon
    top_limit = my_off + _POPUP_DECORATION_PAD
    x = max(mx_off, min(x, mx_off + max(0, mw - w)))
    y = max(top_limit, min(y, my_off + max(0, mh - h)))
    return x, y


def show_thumb_window(img_bgr, gap_px=40):
    """Show the thumbnail at original size. Placed on the opposite side of
    the cursor from the local-video popup: default is right edge gap_px
    left of the cursor, but when the playback block was flipped to the
    cursor's left the thumb swaps to `gap_px` right of the cursor. The
    final position is clamped to the cursor's current monitor so it never
    drifts onto a different screen."""
    global _thumb_initialized, _thumb_rect
    if img_bgr is None:
        return

    first_show = not _thumb_initialized
    if first_show:
        cv.namedWindow(THUMB_WIN_TITLE, cv.WINDOW_AUTOSIZE)

    cv.imshow(THUMB_WIN_TITLE, img_bgr)
    if first_show:
        cv.waitKey(1)  # pump events so window size is known
        try:
            h, w = img_bgr.shape[:2]
            mx, my = pyautogui.position()
            x = mx + gap_px if _playback_displaced else mx - w - gap_px
            y = my + _POPUP_Y_OFFSET
            x, y = _clamp_to_monitor(x, y, w, h, _monitor_for_point(mx, my))
            cv.moveWindow(THUMB_WIN_TITLE, x, y)
            _thumb_rect = (x, y, w, h)
        except Exception:
            pass
        _thumb_initialized = True
        _raise_windows_by_name(THUMB_WIN_TITLE)


def _safe_read_thumb(path, max_w=180):
    """Read and resize the thumbnail (BGR). Return None if missing."""
    if not os.path.exists(path):
        return None
    img = cv.imread(path, cv.IMREAD_COLOR)
    if img is None:
        return None
    h, w = img.shape[:2]
    if w > max_w:
        new_w = max_w
        new_h = int(h * (new_w / w))
        img = cv.resize(img, (new_w, new_h), interpolation=cv.INTER_AREA)
    return img


_playback_warmup_done = False


def _xlib_walk_for_wid(root_w, name):
    """Recursive variant of `_find_window_by_name` that returns the int X11
    window id instead of a Window object. Lets a worker thread populate the
    cache without sharing a Display across threads (the main display rebinds
    the id via `create_resource_object` later)."""
    for w in root_w.query_tree().children:
        try:
            if w.get_wm_name() == name:
                return int(w.id)
        except Exception:
            continue
        sub = _xlib_walk_for_wid(w, name)
        if sub is not None:
            return sub
    return None


def _warmup_playback_caches(sample_mp4, video_window_name):
    """Pay the one-time costs that the first hover-triggered local playback
    would otherwise eat:
      1. The X11 tree walk used by `get_window_rect('Video')` — by far the
         largest contributor (~1.7 s on a busy desktop).
      2. libavcodec / H.264 decoder init (`cv.VideoCapture` + first read).
      3. pyautogui's Xlib lazy import.
    Runs on a daemon thread so startup isn't blocked. The Xlib walk uses a
    fresh `Display` (python-xlib's Display objects aren't thread-safe), and
    only the resolved window id (an int) is stashed for the main thread."""
    global _playback_warmup_done
    if _playback_warmup_done:
        return
    try:
        # 1. Pre-resolve the 'Video' window's X11 id via a fresh Display.
        if video_window_name and video_window_name not in _window_id_cache:
            try:
                _d2 = display.Display()
                _r2 = _d2.screen().root
                _wid = _xlib_walk_for_wid(_r2, video_window_name)
                if _wid is not None:
                    _window_id_cache[video_window_name] = _wid
                _d2.close()
            except Exception:
                pass

        # 2. Codec init.
        if sample_mp4 and os.path.exists(sample_mp4):
            _cap = cv.VideoCapture(sample_mp4)
            if _cap.isOpened():
                _cap.read()
            _cap.release()

        # 3. pyautogui lazy import.
        try:
            pyautogui.position()
        except Exception:
            pass
    except Exception:
        pass
    finally:
        _playback_warmup_done = True


def _best_existing_parent(path):
    p = os.path.abspath(path)
    while not os.path.isdir(p):
        newp = os.path.dirname(p)
        if newp == p:  # root
            break
        p = newp
    return p if os.path.isdir(p) else os.path.expanduser("~")


def set_results_paths(base_dir, sensor_id):
    global resultsDir, sensor_dir, dataFolder, jsonFolder
    resultsDir = base_dir  # e.g. .../outResults/realTime

    sensor_dir = os.path.join(resultsDir, f"sensor_{int(sensor_id)}")
    dataFolder = os.path.join(sensor_dir, "Data")
    jsonFolder = os.path.join(sensor_dir, "Events_History_Data")


class _FolderPickerDialog:
    """Tk folder chooser where a single click on a folder selects it.
    Double-click enters the folder, OK confirms current selection."""

    def __init__(self, initial_dir, title):
        self.result = None
        self.current_dir = os.path.abspath(initial_dir)
        self.selected_path = self.current_dir

        self.root = tk.Tk()
        self.root.title(title)
        self.root.geometry("700x400")

        path_frame = tk.Frame(self.root)
        path_frame.pack(fill='x', padx=8, pady=(8, 4))
        tk.Label(path_frame, text='Directory:').pack(side='left')
        self.path_var = tk.StringVar(value=self.current_dir)
        path_entry = tk.Entry(path_frame, textvariable=self.path_var)
        path_entry.pack(side='left', fill='x', expand=True, padx=4)
        path_entry.bind('<Return>', lambda e: self._goto_path())
        tk.Button(path_frame, text='Up', command=self._go_up).pack(side='left')

        list_frame = tk.Frame(self.root)
        list_frame.pack(fill='both', expand=True, padx=8, pady=4)
        scrollbar = tk.Scrollbar(list_frame)
        scrollbar.pack(side='right', fill='y')
        self.listbox = tk.Listbox(list_frame, yscrollcommand=scrollbar.set,
                                  activestyle='dotbox')
        self.listbox.pack(side='left', fill='both', expand=True)
        scrollbar.config(command=self.listbox.yview)
        self.listbox.bind('<<ListboxSelect>>', lambda e: self._on_select())
        self.listbox.bind('<Double-Button-1>', lambda e: self._enter_selected())
        self.listbox.bind('<Return>', lambda e: self._enter_selected())

        sel_frame = tk.Frame(self.root)
        sel_frame.pack(fill='x', padx=8, pady=4)
        tk.Label(sel_frame, text='Selection:').pack(side='left')
        self.sel_var = tk.StringVar(value=self.selected_path)
        tk.Entry(sel_frame, textvariable=self.sel_var).pack(
            side='left', fill='x', expand=True, padx=4)

        btn_frame = tk.Frame(self.root)
        btn_frame.pack(fill='x', padx=8, pady=(4, 8))
        tk.Button(btn_frame, text='OK', command=self._ok, width=10,
                  default='active').pack(side='right')
        tk.Button(btn_frame, text='Cancel', command=self._cancel,
                  width=10).pack(side='right', padx=4)

        self.root.bind('<Escape>', lambda e: self._cancel())
        self.root.protocol('WM_DELETE_WINDOW', self._cancel)
        self._populate()

    def _populate(self):
        self.listbox.delete(0, tk.END)
        self.path_var.set(self.current_dir)
        self.selected_path = self.current_dir
        self.sel_var.set(self.selected_path)
        try:
            entries = sorted(
                (e for e in os.listdir(self.current_dir)
                 if os.path.isdir(os.path.join(self.current_dir, e))),
                key=str.lower)
        except OSError:
            entries = []
        for e in entries:
            self.listbox.insert(tk.END, e)

    def _on_select(self):
        sel = self.listbox.curselection()
        if sel:
            name = self.listbox.get(sel[0])
            self.selected_path = os.path.join(self.current_dir, name)
        else:
            self.selected_path = self.current_dir
        self.sel_var.set(self.selected_path)

    def _enter_selected(self):
        sel = self.listbox.curselection()
        if not sel:
            return
        new_dir = os.path.join(self.current_dir, self.listbox.get(sel[0]))
        if os.path.isdir(new_dir):
            self.current_dir = new_dir
            self._populate()

    def _go_up(self):
        parent = os.path.dirname(self.current_dir)
        if parent and parent != self.current_dir:
            self.current_dir = parent
            self._populate()

    def _goto_path(self):
        p = os.path.expanduser(self.path_var.get().strip())
        if os.path.isdir(p):
            self.current_dir = os.path.abspath(p)
            self._populate()

    def _ok(self):
        candidate = os.path.expanduser(self.sel_var.get().strip())
        if os.path.isdir(candidate):
            self.result = os.path.abspath(candidate)
            self.root.destroy()

    def _cancel(self):
        self.result = None
        self.root.destroy()

    def show(self):
        self.root.mainloop()
        return self.result


def pick_results_dir():
    """Open chooser at the default parent of outResults/realTime and
    return a VALID path or None. Never commit invalid choices."""
    global selected_results_dir

    # Always start at the *parent* of the expected realTime folder
    default_parent = os.path.dirname(os.path.join(mainFolder, 'outResults', 'realTime'))
    # If that parent doesn't exist, fall back to the best existing parent (or ~)
    try:
        default_parent = _best_existing_parent(default_parent)
    except Exception:
        default_parent = os.path.expanduser("~")

    path = _FolderPickerDialog(
        default_parent,
        "Select results folder").show()

    if not path:
        return None  # canceled

    selected_results_dir = path
    return path


def _raise_windows_by_name(*names):
    """Raise specific named windows to front (without affecting main window z-order)."""
    try:
        from Xlib.protocol.event import ClientMessage
        d = display.Display()
        r = d.screen().root
        wids = r.get_full_property(d.intern_atom('_NET_CLIENT_LIST'), X.AnyPropertyType)
        if wids is None:
            return
        name_set = set(names)
        for wid_int in wids.value:
            w = d.create_resource_object('window', wid_int)
            try:
                wm_name = w.get_wm_name()
                if wm_name in name_set:
                    evt = ClientMessage(
                        window=w,
                        client_type=d.intern_atom('_NET_ACTIVE_WINDOW'),
                        data=(32, [1, X.CurrentTime, 0, 0, 0]))
                    r.send_event(evt, event_mask=X.SubstructureRedirectMask | X.SubstructureNotifyMask)
            except Exception:
                continue
        d.flush()
    except Exception:
        pass


def _find_window_by_name(root, name):
    for w in root.query_tree().children:
        try:
            if w.get_wm_name() == name:
                return w
        except Exception as e:
            # log it so you can debug later, but keep looping
            # print(f"Unexpected error in window scan: {e}")
            continue
        sub = _find_window_by_name(w, name)
        if sub:
            return sub
    return None


_window_handle_cache = {}  # {win_name: xlib window handle}
_window_id_cache = {}      # {win_name: int X11 window id} — fillable from a worker thread


def get_window_rect(win_name):
    # Cache the xlib window handle by name — `_find_window_by_name` recursively
    # walks the root window tree and costs ~1.7 s on a busy desktop (was the
    # entire delay before the first hover-triggered playback). The handle is
    # stable for the lifetime of the OpenCV window, so we only walk the tree
    # once (and re-walk on failure in case the window was recreated).
    w = _window_handle_cache.get(win_name)
    if w is not None:
        try:
            geom = w.get_geometry()
            tc = w.translate_coords(root, 0, 0)
            return -tc.x, -tc.y, geom.width, geom.height
        except Exception:
            _window_handle_cache.pop(win_name, None)

    # If a startup warmup resolved the window's X11 id from a worker thread,
    # rebind it onto the main display here — that converts the cheap int
    # lookup into a Window object without re-walking the tree.
    wid = _window_id_cache.get(win_name)
    if wid is not None:
        try:
            w = d.create_resource_object('window', wid)
            _window_handle_cache[win_name] = w
            geom = w.get_geometry()
            tc = w.translate_coords(root, 0, 0)
            return -tc.x, -tc.y, geom.width, geom.height
        except Exception:
            _window_id_cache.pop(win_name, None)
            _window_handle_cache.pop(win_name, None)

    w = _find_window_by_name(root, win_name)
    if w is None:
        raise RuntimeError(f"Window '{win_name}' not found")
    _window_handle_cache[win_name] = w

    geom = w.get_geometry()
    tc = w.translate_coords(root, 0, 0)
    return -tc.x, -tc.y, geom.width, geom.height


def is_mouse_in_window(x, y, w, h):
    ptr = root.query_pointer()
    mx, my = ptr.root_x, ptr.root_y
    return (x <= mx <= x + w) and (y <= my <= y + h)


def _popup_anchor(w, h, mx, my, prefer='right'):
    """Return (x, y, displaced) for a popup sized (w, h) placed near
    cursor (mx, my) so the cursor isn't inside the rect and the rect
    fits on the monitor containing the cursor. `displaced` is True iff
    the popup ended up on the opposite horizontal side of the cursor
    from `prefer`.

    The cursor-outside guarantee is load-bearing: the popup is a
    separate X window, so a popup that opened under the cursor would
    swallow small mouse moves and the main-window 'exited image area'
    check would never fire to close hover-triggered playback.
    """
    mon = _monitor_for_point(mx, my)

    def _clamp(cx, cy):
        return _clamp_to_monitor(cx, cy, w, h, mon)

    def _covers(cx, cy):
        m = _POPUP_CURSOR_MARGIN
        return (cx - m) <= mx <= (cx + w + m) and \
               (cy - m) <= my <= (cy + h + m)

    def _side_x(side):
        return mx + _POPUP_CURSOR_GAP if side == 'right' else mx - _POPUP_CURSOR_GAP - w

    sides = ('right', 'left') if prefer == 'right' else ('left', 'right')
    for side in sides:
        cx, cy = _clamp(_side_x(side), my + _POPUP_Y_OFFSET)
        if not _covers(cx, cy):
            return cx, cy, side != prefer

    # Popup wider than either half of the monitor — fall back to below,
    # then above the cursor.
    for cy in (my + abs(_POPUP_Y_OFFSET) + _POPUP_CURSOR_MARGIN, my - h - _POPUP_CURSOR_MARGIN):
        cx, cy = _clamp(mx - w // 2, cy)
        if not _covers(cx, cy):
            return cx, cy, True

    cx, cy = _clamp(_side_x(prefer), my + _POPUP_Y_OFFSET)
    return cx, cy, True


class DataFrameHistory:
    """Diff-based undo/redo for User Class labels.

    Each history entry stores only the OIDs that changed and their previous
    User Class values, so saving a label is O(K) for K changed rows instead
    of O(N) for the whole 500K-row column copy."""

    def __init__(self):
        # entries: (oids: list, old_values: list, new_label: str)
        self.history = defaultdict(lambda: deque(maxlen=10))
        self.redo_stack = defaultdict(lambda: deque(maxlen=10))

    def save_diff(self, ch_number, oids, old_values, new_label):
        if not oids:
            return
        self.history[ch_number].append((list(oids), list(old_values), new_label))
        self.redo_stack[ch_number].clear()

    def undo(self, ch_number, df):
        if not self.history[ch_number]:
            return df, []
        _t0 = time.perf_counter()
        oids, old_values, new_label = self.history[ch_number].pop()
        self.redo_stack[ch_number].append((oids, old_values, new_label))
        oid_arr = _col_np(df, 'Object ID')
        user_class_arr = _col_np(df, 'User Class')
        _t1 = time.perf_counter()
        if len(oids) == 1:
            sel_mask = (oid_arr == oids[0])
        else:
            sel_mask = np.isin(oid_arr, oids)
        _t2 = time.perf_counter()
        idx = np.flatnonzero(sel_mask)
        if idx.size:
            if len(oids) == 1:
                user_class_arr[idx] = old_values[0]
            else:
                oid_to_old = dict(zip(oids, old_values))
                for i in idx:
                    user_class_arr[i] = oid_to_old[oid_arr[i]]
        _t3 = time.perf_counter()
        if _PROFILE_DRAW:
            print(f"[undo] N={len(oids)} setup={(_t1-_t0)*1000:.1f}ms mask={(_t2-_t1)*1000:.1f}ms write={(_t3-_t2)*1000:.1f}ms total={(_t3-_t0)*1000:.1f}ms", flush=True)
        return df, oids

    def redo(self, ch_number, df):
        if not self.redo_stack[ch_number]:
            return df, []
        _t0 = time.perf_counter()
        oids, old_values, new_label = self.redo_stack[ch_number].pop()
        self.history[ch_number].append((oids, old_values, new_label))
        oid_arr = _col_np(df, 'Object ID')
        user_class_arr = _col_np(df, 'User Class')
        _t1 = time.perf_counter()
        if len(oids) == 1:
            sel_mask = (oid_arr == oids[0])
        else:
            sel_mask = np.isin(oid_arr, oids)
        _t2 = time.perf_counter()
        idx = np.flatnonzero(sel_mask)
        if idx.size:
            user_class_arr[idx] = new_label
        _t3 = time.perf_counter()
        if _PROFILE_DRAW:
            print(f"[redo] N={len(oids)} setup={(_t1-_t0)*1000:.1f}ms mask={(_t2-_t1)*1000:.1f}ms write={(_t3-_t2)*1000:.1f}ms total={(_t3-_t0)*1000:.1f}ms", flush=True)
        return df, oids


def reverse_roi_transform(roi_start, roi_end):
    original_x_start = int(roi_start[0] / (scale_image_x * zoom / 100) + cropped_image_x1)
    original_y_start = int(roi_start[1] / (scale_image_y * zoom / 100) + cropped_image_y1)

    original_x_end = int(roi_end[0] / (scale_image_x * zoom / 100) + cropped_image_x1)
    original_y_end = int(roi_end[1] / (scale_image_y * zoom / 100) + cropped_image_y1)

    return original_x_start, original_y_start, original_x_end, original_y_end


def transform_tuples(coord_tuples):
    global cropped_image_x1, cropped_image_y1, scale_image_x, scale_image_y

    transformed_tuples = []
    for (x_1, y_1, x_2, y_2) in coord_tuples:
        # Apply cropping and scaling transformations
        x1_new = int((x_1 - cropped_image_x1) * scale_image_x * zoom / 100)
        y1_new = int((y_1 - cropped_image_y1) * scale_image_y * zoom / 100)
        x2_new = int((x_2 - cropped_image_x1) * scale_image_x * zoom / 100)
        y2_new = int((y_2 - cropped_image_y1) * scale_image_y * zoom / 100)

        # Append the transformed tuple
        transformed_tuples.append((x1_new, y1_new, x2_new, y2_new))

    return transformed_tuples


def point_in_rectangle(point, rect):
    """Check if a point is inside a rectangle."""
    original_x = point[0] / (scale_image_x * zoom / 100) + cropped_image_x1
    original_y = point[1] / (scale_image_y * zoom / 100) + cropped_image_y1
    x1, y1, x2, y2 = rect
    x_min, x_max = min(x1, x2), max(x1, x2)
    y_min, y_max = min(y1, y2), max(y1, y2)
    return x_min <= original_x <= x_max and y_min <= original_y <= y_max


def draw_all_ignore_rectangles(img, highlight_index=-1):
    """Draw all rectangles on the image, highlighting the selected one."""

    global cropped_image
    img_copy = img.copy()

    transformed_tuple = transform_tuples(ignore_rectangles)

    for i, (x1, y1, x2, y2) in enumerate(transformed_tuple):
        color = (0, 0, 255)
        line_width = 2
        if i == highlight_index:
            line_width = 5
        cv.rectangle(img_copy, (x1, y1), (x2, y2), color, line_width)
    return img_copy


def update_window_title(win_title):
    windowTitle = f'{win_title}'
    cv.setWindowTitle('Video', windowTitle)

    return


def print_text_in_center(image, text, font_scale, font_thickness):
    return
    # if text == 'nan':
    #     return

    # Get the size of the image
    image_height, image_width = image.shape[:2]

    # Choose a font
    font = cv.FONT_HERSHEY_SIMPLEX

    if isinstance(text, float) and np.isnan(text):
        text = 'nan'

    # Calculate the size of the text
    text_size = cv.getTextSize(text, font, font_scale, font_thickness)[0]

    # Calculate the position to center the text
    text_x = (image_width - text_size[0]) // 2
    text_y = (image_height + text_size[1]) // 2

    # Add the text to the image
    cv.putText(image, text, (text_x, text_y), font, font_scale, (0, 255, 0), font_thickness)


_INTERNAL_COLS = {"_cX_work", "_cY_work", "_partition_idx",
                  "_ReID_Chain_num", "_OID_float", "eventDateTime"}


def _prepare_df_for_disk(df, copy=True):
    """Restore raw coords from work columns and drop internal columns."""
    out = df.copy() if copy else df
    if "_cX_work" in out.columns and "_cY_work" in out.columns:
        out["cX"] = out["_cX_work"].round().astype(int)
        out["cY"] = out["_cY_work"].round().astype(int)
    # The in-memory User/Predicted Class columns use _NA_SENTINEL instead of
    # NaN (so .to_numpy() stays a zero-copy view). Restore NaN before CSV
    # serialization — the sentinel contains a null byte which to_csv can't
    # escape, and writing it to disk would also persist the placeholder.
    for _col in ('User Class', 'Predicted Class'):
        if _col in out.columns:
            # `.replace(...).infer_objects(copy=False)` silences the pandas
            # 3.x downcasting deprecation without changing semantics.
            out[_col] = out[_col].replace(_NA_SENTINEL, np.nan).infer_objects(copy=False)
    cols_drop = [c for c in _INTERNAL_COLS if c in out.columns]
    if cols_drop:
        out = out.drop(columns=cols_drop)
    return out


# Background partition saver: wake-on-dirty daemon that coalesces rapid label
# presses into a single per-partition CSV write.
_save_lock = threading.Lock()
_save_wake = threading.Event()
_save_idle = threading.Event()
_save_idle.set()
_dirty_partitions: set = set()
_save_ctx = {'df': None, 'paths': None, 'flag_path': None}


_SAVE_DEBOUNCE_SECS = 2.0  # wait for quiet period before writing; keeps the
                           # save thread off the GIL while the user is spamming
                           # label/undo/redo keys. Longer is safer against
                           # freezes but delays on-disk durability.


def _save_worker():
    while True:
        _save_wake.wait()
        # Debounce: keep draining `_save_wake` signals until no new dirty flag
        # arrives for `_SAVE_DEBOUNCE_SECS`. Rapid-fire label keypresses each
        # call `_mark_partitions_dirty` which sets `_save_wake`; this loop
        # coalesces them so the main thread paints without GIL contention.
        while True:
            _save_wake.clear()
            if not _save_wake.wait(timeout=_SAVE_DEBOUNCE_SECS):
                break

        with _save_lock:
            if not _dirty_partitions:
                _save_idle.set()
                continue
            to_write = set(_dirty_partitions)
            _dirty_partitions.clear()
            ctx_df = _save_ctx['df']
            ctx_paths = _save_ctx['paths']
            ctx_flag = _save_ctx['flag_path']
            _save_idle.clear()

        if ctx_df is None or not ctx_paths:
            with _save_lock:
                _save_idle.set()
            continue

        # Column-wise snapshot: extract each column once as a numpy array,
        # then do cheap fancy indexing per partition. This replaces 140
        # DataFrame.iloc[rows].copy() calls (which copy every column for
        # every partition — ~100ms each for object dtype cols) with one pass
        # that scales with total columns × rows, not partitions × columns.
        _t_idx = time.perf_counter()
        n_parts = len(ctx_paths)
        # Pre-compute partition -> row-index map once and cache on df.attrs.
        # `_partition_idx` values are assigned at load time and don't change.
        part_rows = ctx_df.attrs.get('_partition_rows_cache')
        if part_rows is None:
            pidx_arr = ctx_df['_partition_idx'].to_numpy()
            order = np.argsort(pidx_arr, kind='stable')
            sorted_pidx = pidx_arr[order]
            starts = np.searchsorted(sorted_pidx, np.arange(n_parts + 1))
            part_rows = {
                int(k): order[int(starts[k]):int(starts[k+1])]
                for k in range(n_parts)
                if int(starts[k+1]) > int(starts[k])
            }
            ctx_df.attrs['_partition_rows_cache'] = part_rows

        # Extract column arrays ONCE for this save batch. Needed cols only.
        out_cols = [c for c in ctx_df.columns if c not in _INTERNAL_COLS]
        col_arrs = {c: ctx_df[c].to_numpy() for c in out_cols}
        # Restore raw cX/cY from work columns (matches _prepare_df_for_disk).
        if '_cX_work' in ctx_df.columns and '_cY_work' in ctx_df.columns:
            col_arrs['cX'] = np.round(ctx_df['_cX_work'].to_numpy()).astype(np.int64)
            col_arrs['cY'] = np.round(ctx_df['_cY_work'].to_numpy()).astype(np.int64)

        snapshots = []
        for pidx in to_write:
            if pidx >= n_parts:
                continue
            rows = part_rows.get(int(pidx))
            if rows is None or len(rows) == 0:
                continue
            # Build per-partition dict of sliced column arrays. Fancy indexing
            # on numpy is fast even for object columns; pandas DataFrame from
            # a dict of equal-length arrays is a cheap wrapper.
            data = {}
            for c in out_cols:
                sub = col_arrs[c][rows]
                if c in ('User Class', 'Predicted Class'):
                    mask = sub == _NA_SENTINEL
                    if mask.any():
                        sub = sub.astype(object, copy=True)
                        sub[mask] = np.nan
                data[c] = sub
            part_df = pd.DataFrame(data)
            snapshots.append((pidx, part_df, ctx_paths[pidx]))
        if _PROFILE_DRAW:
            print(f"[save_worker] built {len(snapshots)} snapshots in {(time.perf_counter()-_t_idx)*1000:.1f}ms", flush=True)

        failed = set()
        for pidx, part_df, path in snapshots:
            try:
                _tmp = path + '.tmp'
                part_df.to_csv(_tmp, index=False)
                os.replace(_tmp, path)
            except Exception as exc:
                print(f"[save_worker] failed to write partition {pidx}: {exc}")
                failed.add(pidx)

        if ctx_flag:
            try:
                open(ctx_flag, 'w').close()
            except OSError:
                pass

        with _save_lock:
            if failed:
                _dirty_partitions.update(failed)
            if not _dirty_partitions:
                _save_idle.set()


def _mark_partitions_dirty(df, object_ids=None):
    if df is None or '_partition_idx' not in df.columns:
        return
    _t0 = time.perf_counter() if _PROFILE_DRAW else 0.0
    pidx_arr = _col_np(df, '_partition_idx')
    if object_ids is None:
        sub = pidx_arr
    else:
        if not len(object_ids):
            return
        oid_arr = _col_np(df, 'Object ID')
        if len(object_ids) == 1:
            sel = (oid_arr == object_ids[0])
        else:
            sel = np.isin(oid_arr, list(object_ids))
        sub = pidx_arr[sel]
    if sub.dtype.kind == 'f':
        sub = sub[~np.isnan(sub)]
    pidxs = np.unique(sub.astype(np.int64)).tolist()
    if _PROFILE_DRAW:
        _t1 = time.perf_counter()
        n_oids = len(object_ids) if object_ids is not None else -1
        print(f"[mark_dirty] N_oids={n_oids} N_parts={len(pidxs)} took={(_t1-_t0)*1000:.1f}ms", flush=True)
    if not pidxs:
        return
    with _save_lock:
        _dirty_partitions.update(pidxs)
        _save_idle.clear()
    _save_wake.set()


def _update_save_context(df, paths, flag_path):
    with _save_lock:
        _save_ctx['df'] = df
        _save_ctx['paths'] = paths
        _save_ctx['flag_path'] = flag_path
        _dirty_partitions.clear()


def flush_pending_saves(timeout=5.0):
    with _save_lock:
        if _dirty_partitions:
            _save_wake.set()
    return _save_idle.wait(timeout)


_save_thread = threading.Thread(target=_save_worker, name='eventsReview-saver', daemon=True)
_save_thread.start()
atexit.register(lambda: flush_pending_saves(timeout=5.0))


def get_ch_id(file_path):
    match_id = re.search(r'_ID_(\d+)', file_path)
    match_channel = re.search(r'_Ch(\d+)\.', file_path)

    id_number = int(match_id.group(1)) if match_id else None
    ch_number = match_channel.group(1) if match_channel else None

    return id_number, ch_number


def zoom_frame(frame):
    global zoom_factor, pivot_x, pivot_y, cropped_image, x1, y1, x2, y2, image
    global cropped_image_x1, cropped_image_y1, scale_image_x, scale_image_y, static_frame, display_width, display_height
    global static_frame_raw, zoom

    # Crop math stays in canvas (static_frame) coords so the rest of the
    # codebase — dot positions, hover, ROI, chain arrows — keeps working
    # against the same coordinate space.
    canvas = static_frame
    if zoom_factor == 1:
        pivot_x, pivot_y = canvas.shape[1] // 2, canvas.shape[0] // 2

    cropped_half_width = int(canvas.shape[1] / (2 * zoom_factor))
    cropped_half_height = int(canvas.shape[0] / (2 * zoom_factor))

    x1 = max(0, int(pivot_x - cropped_half_width))
    x2 = min(canvas.shape[1], int(pivot_x + cropped_half_width))
    y1 = max(0, int(pivot_y - cropped_half_height))
    y2 = min(canvas.shape[0], int(pivot_y + cropped_half_height))

    # Keep `cropped_image` in canvas coords — used by the mouse/ROI math
    # below to convert click positions back to static_frame coordinates.
    cropped_image = canvas[y1:y2, x1:x2]
    scale_image_x = display_width / (x2 - x1)
    scale_image_y = display_height / (y2 - y1)
    cropped_image_x1 = x1
    cropped_image_y1 = y1

    # Pixel source: the full-resolution raw JPG when we have it, else the
    # canvas image (legacy mp4 first-frame path).
    src = static_frame_raw if static_frame_raw is not None else canvas
    if src is canvas:
        src_crop = cropped_image
    else:
        ry = src.shape[0] / canvas.shape[0]
        rx = src.shape[1] / canvas.shape[1]
        sx1 = max(0, int(round(x1 * rx)))
        sy1 = max(0, int(round(y1 * ry)))
        sx2 = min(src.shape[1], int(round(x2 * rx)))
        sy2 = min(src.shape[0], int(round(y2 * ry)))
        src_crop = src[sy1:sy2, sx1:sx2]
        if src_crop.size == 0:
            src_crop = cropped_image  # safety fallback

    # Resize directly to the FINAL output size (display × window-zoom). The
    # imutils.resize step in showFrame() will detect the matching shape and
    # skip — single high-quality downsample from raw, end-to-end.
    zoom_scale = max(1e-3, zoom / 100.0)
    out_w = max(1, int(round(display_width * zoom_scale)))
    out_h = max(1, int(round(display_height * zoom_scale)))
    interp = cv.INTER_AREA if (out_w * out_h) <= (src_crop.shape[1] * src_crop.shape[0]) else cv.INTER_LINEAR
    image = cv.resize(src_crop, (out_w, out_h), interpolation=interp)

    return image



# Cached resized frame with dots already drawn (avoids redrawing during ROI drag)
_cached_frame_with_dots = None

# Bumped on any mutation of df (label writes, undo/redo, reload, ignore-rect
# changes) so the filter-signature cache invalidates.
_df_version = 0

# Precomputed chain-hide bool mask. Stored as a module global rather than on
# `df.attrs` because numpy arrays in df.attrs trip pandas concat's
# `attrs == attrs` comparison. Reset on data reload.
_chain_hide_mask = None

_last_filter_sig = None
_cached_filtered_df = None
_cached_filtered_df_w_dup = None
_cached_num_filtered_events = 0
# Row indices into df for the current ReID view (None = not in ReID mode).
# Set on every drawEventsOnFrame call when ReID is active. ROI selection and
# any other consumer that needs the cluster's row identity reads this.
_reid_view_idx = None

# Dot source arrays extracted once per cache miss from the LOD-culled
# filtered_df. drawEventsOnFrame does the LOD cull before calling
# `_cache_dot_source_arrays`, so these arrays are already the small subset
# that gets drawn directly via cv.circle.
_dot_src = None

_DISPLAY_CELL_PX = 10  # one visible dot per ~10 display pixels at current zoom
_HOVER_CELL = 32       # source-coord cell size for the hover spatial index

# Source-coord LOD cell size from the last drawEventsOnFrame run. Recorded so
# `_fast_drop_from_cache` can re-run LOD on the patched filter cache without
# needing viewport globals.
_lod_cell_src_x = None
_lod_cell_src_y = None

_cached_hover_grid = None
_cached_hover_cx = None
_cached_hover_cy = None
_cached_hover_oid = None
_cached_hover_score = None
_cached_hover_count = None  # per-row: # of events the LOD step folded together


def _bump_df_version():
    global _df_version
    _df_version += 1


# Cache of numpy views for stable df columns. Keyed by id(df) + col so it
# invalidates automatically when df is replaced. Callers MUST treat the
# returned array as read-only (mutating it would race with other callers that
# may have the same cached view). Cleared on reload via clearing the dict.
_col_np_cache = {}


def _col_np(df, col):
    """Return a cached numpy view of `df[col]`. Read-only."""
    key = (id(df), col)
    cached = _col_np_cache.get(key)
    if cached is not None:
        return cached
    arr = df[col].to_numpy()
    _col_np_cache[key] = arr
    return arr


def _invalidate_col_np_cache():
    _col_np_cache.clear()


def _fast_label_path_eligible():
    """True when labeling/redoing always hides the row from the current view.
    Only then can we patch caches in place and skip the full filter rebuild.

    Off for: ReID active, ID filter, show-labeled / show-misalignment /
    Re-ID Chain modes — those modes change row-set semantics on label.
    """
    if _reid_finder.active:
        return False
    if event_ids_filter.strip() != "":
        return False
    if show_labeled or show_misalignment_classes:
        return False
    if GUI_utils.button_states.get('Re-ID Chain', False):
        return False
    return True


def _fast_drop_from_cache(oids):
    """Drop rows matching oids from the filter cache, then re-run LOD so cells
    that lost their representative surface a fresh one — hover "+N" becomes
    "+N-1" instead of the whole cell disappearing.

    Used by label/redo fast path so the next paint can cache-hit with the
    patched state instead of triggering a full drawEventsOnFrame rebuild.
    Caller must guarantee `_fast_label_path_eligible()` was True.
    """
    global _dot_src, _cached_filtered_df, _cached_filtered_df_w_dup, _cached_num_filtered_events
    global _cached_hover_grid, _cached_hover_cx, _cached_hover_cy
    global _cached_hover_oid, _cached_hover_score, _cached_hover_count

    if not oids:
        return
    oid_arr = np.asarray(list(oids))
    _t0 = time.perf_counter() if _PROFILE_DRAW else 0.0

    # Patch the filter cache — LOD rebuild below derives from it.
    if _cached_filtered_df is not None and 'Object ID' in _cached_filtered_df.columns and len(_cached_filtered_df) > 0:
        fdf_oids = _cached_filtered_df['Object ID'].to_numpy()
        fdf_keep = ~np.isin(fdf_oids, oid_arr)
        if not fdf_keep.all():
            _cached_filtered_df = _cached_filtered_df.iloc[fdf_keep]
            _cached_filtered_df_w_dup = _cached_filtered_df
            _cached_num_filtered_events = len(_cached_filtered_df)

    if (_cached_filtered_df is None or len(_cached_filtered_df) == 0
            or not _lod_cell_src_x or not _lod_cell_src_y):
        _dot_src = None
        _cached_hover_grid = {}
        _cached_hover_cx = np.empty(0, dtype=np.float64)
        _cached_hover_cy = np.empty(0, dtype=np.float64)
        _cached_hover_oid = np.empty(0)
        _cached_hover_score = np.empty(0)
        _cached_hover_count = np.empty(0, dtype=np.int64)
    else:
        fcx = _cached_filtered_df['cX'].to_numpy(dtype=np.float64, copy=False)
        fcy = _cached_filtered_df['cY'].to_numpy(dtype=np.float64, copy=False)
        qx = np.floor(fcx / _lod_cell_src_x).astype(np.int32)
        qy = np.floor(fcy / _lod_cell_src_y).astype(np.int32)
        keys = qx.astype(np.uint32) * np.uint32(1 << 16) + qy.astype(np.uint32)
        _, lod_first_idx_in_fdf, lod_counts = np.unique(keys, return_index=True, return_counts=True)
        lod_fdf = _cached_filtered_df.iloc[lod_first_idx_in_fdf]
        _cache_dot_source_arrays(fdf=lod_fdf)
        _build_hover_index(fdf=lod_fdf)
        _cached_hover_count = lod_counts.astype(np.int64, copy=False)

    if _PROFILE_DRAW:
        print(f"[fast_drop] N_oids={len(oids)} took={(time.perf_counter()-_t0)*1000:.1f}ms", flush=True)


def _resolved_color(cls):
    """BGR color for a class label, or None if the class is unknown / Ambiguous / NaN.
    Callers decide what default to use."""
    if cls is None or cls == 'Ambiguous' or cls not in colors:
        return None
    if isinstance(cls, float) and np.isnan(cls):
        return None
    return colors[cls]


def _show_with_panel(frame):
    """Show frame with the sidebar panel hstacked to the right."""
    # ReID alert UI overlay (selection halos / modal box / banner / message).
    # The overlay mutates the frame in place; defensive copy so we don't
    # pollute caller-owned buffers (notably `displayed_frame`).
    try:
        if reid_alert_ui.should_paint():
            frame = frame.copy()
            reid_alert_ui.render_overlay(frame)
    except Exception as _e:
        print(f"[reid_alert_ui] overlay error: {_e!r}")
    panel = GUI_utils.render_panel(frame.shape[0])
    combined = np.hstack([frame, panel])
    cv.imshow('Video', combined)


def _redraw_dot_view_now():
    """Force an immediate redraw of the dot view + alert overlay. Called from
    the mouse callback so selection halos appear/disappear on the released-
    click frame instead of waiting for the next mouse-move/timer tick."""
    if displayed_frame is not None:
        _show_with_panel(displayed_frame.copy())


# ── Heatmap overlay ─────────────────────────────────────────────────────
# Density painted at canvas (static_frame) resolution so pan/zoom can
# crop+resize without losing source resolution. Each event contributes its
# full per-frame bbox-center trail (read from the JSON path_history), and
# each per-frame point is bucketed by its own per-frame polygon for
# per-polygon normalization. Per-event arrays are cached so filter changes
# are fast — only the first build pays the JSON read cost.
_heatmap_color = None        # BGR uint8 at canvas size
_heatmap_alpha = None        # uint8 alpha at canvas size
_heatmap_filter_sig = None   # last filter signature the heatmap was built for
_HEATMAP_BLEND = 0.65        # peak blend strength
_HEATMAP_MIN_SIGMA = 8.0     # smoothing radius in canvas pixels

# Path cache: oid -> (cx_canvas float32, cy_canvas float32, poly_code int32).
_event_path_cache = {}
# Polygon-name → small int code, shared across the whole cache so groups
# defined by codes line up across events. Reset alongside _event_path_cache.
_event_path_poly_codes = {}
_PATH_MISSING = (np.empty(0, dtype=np.float32),
                 np.empty(0, dtype=np.float32),
                 np.empty(0, dtype=np.int32))


def _invalidate_heatmap():
    global _heatmap_color, _heatmap_alpha, _heatmap_filter_sig
    _heatmap_color = None
    _heatmap_alpha = None
    _heatmap_filter_sig = None


def _reset_heatmap(sig):
    """Drop heatmap pixels but stamp the sig so we don't rebuild for an
    empty/no-data filter on every paint until the filter actually changes."""
    global _heatmap_color, _heatmap_alpha, _heatmap_filter_sig
    _heatmap_color = None
    _heatmap_alpha = None
    _heatmap_filter_sig = sig


def _invalidate_event_path_cache():
    """Called when df reloads — paths/coords may have changed (sensor switch,
    different org_frame_shape, etc.). Drop everything; re-read on next build."""
    global _event_path_cache, _event_path_poly_codes, _path_cache_disk_tried
    _event_path_cache = {}
    _event_path_poly_codes = {}
    _path_cache_disk_tried = False


# Disk persistence for the heatmap per-event path cache. The trail centers are
# projected into canvas coords, so the on-disk cache is keyed by a projection
# signature (canvas dims + org dims); a sensor switch or resolution change
# invalidates it. Lets the first Heatmap toggle of every session skip the
# (slow) per-event JSON reads once the cache has been built once.
_path_cache_disk_tried = False


def _heatmap_path_cache_path():
    try:
        return os.path.join(DATA_DIR, "_heatmap_path_cache.pkl")
    except Exception:
        return None


def _current_path_sig():
    ch = int(static_frame.shape[0]) if static_frame is not None else 0
    cw = int(static_frame.shape[1]) if static_frame is not None else 0
    oh = int(org_frame_shape[0]) if org_frame_shape else 0
    ow = int(org_frame_shape[1]) if org_frame_shape else 0
    return (ch, cw, oh, ow)


def _load_path_cache_from_disk():
    """Populate _event_path_cache / _event_path_poly_codes from disk when a
    cache exists whose projection signature matches the current canvas."""
    global _event_path_cache, _event_path_poly_codes
    if static_frame is None:
        return
    p = _heatmap_path_cache_path()
    if not p or not os.path.exists(p):
        return
    try:
        with open(p, "rb") as f:
            payload = pickle.load(f)
    except Exception:
        return
    if payload.get("sig") != _current_path_sig():
        return  # canvas/org dims changed → cached coords are stale
    paths = payload.get("paths")
    if not isinstance(paths, dict):
        return
    _event_path_poly_codes = dict(payload.get("poly_codes", {}))
    _event_path_cache = paths
    print(f"  Heatmap: restored {len(paths)} event paths from disk cache")


def _save_path_cache_to_disk():
    """Persist the current path cache so future sessions skip the JSON reads."""
    p = _heatmap_path_cache_path()
    if not p or static_frame is None:
        return
    try:
        payload = {"sig": _current_path_sig(),
                   "poly_codes": dict(_event_path_poly_codes),
                   "paths": dict(_event_path_cache)}
        tmp = p + ".tmp"
        with open(tmp, "wb") as f:
            pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(tmp, p)
    except Exception as _e:
        print(f"[WARN] heatmap path cache save failed: {_e}")


def _poly_code_for(name):
    """Intern a polygon name into a stable int code shared across the cache."""
    code = _event_path_poly_codes.get(name)
    if code is None:
        code = len(_event_path_poly_codes)
        _event_path_poly_codes[name] = code
    return code


def _read_event_path(oid):
    """Read a single event's JSON, return (cx_canvas, cy_canvas, poly_codes)
    as float32/float32/int32 numpy arrays. Returns the shared empty triple
    when the file is missing/unparseable/has no bbox data."""
    try:
        path = json_path_for_id(int(oid))
    except Exception:
        return _PATH_MISSING
    if not path or not os.path.exists(path):
        return _PATH_MISSING
    try:
        with open(path, 'r') as f:
            data = json.load(f)
    except Exception:
        return _PATH_MISSING

    ph = data.get('path_history', {}) or {}
    bb = ph.get('bbox', []) or []
    if not bb:
        return _PATH_MISSING

    bb_arr = np.asarray(bb, dtype=np.float32)
    if bb_arr.ndim != 2 or bb_arr.shape[1] < 4:
        return _PATH_MISSING

    # bbox coords live in org_frame_shape; project to canvas (static_frame).
    src_h = float(org_frame_shape[0]) if org_frame_shape and org_frame_shape[0] else 1.0
    src_w = float(org_frame_shape[1]) if org_frame_shape and org_frame_shape[1] else 1.0
    sx = static_frame.shape[1] / src_w if static_frame is not None else 1.0
    sy = static_frame.shape[0] / src_h if static_frame is not None else 1.0
    cx = ((bb_arr[:, 0] + bb_arr[:, 2]) * 0.5 * sx).astype(np.float32)
    cy = ((bb_arr[:, 1] + bb_arr[:, 3]) * 0.5 * sy).astype(np.float32)

    polys = ph.get('polygon', []) or []
    n = len(cx)
    # Pad / truncate so per-frame polygon length matches bb length.
    if len(polys) < n:
        polys = list(polys) + ['All'] * (n - len(polys))
    else:
        polys = polys[:n]
    poly_codes = np.fromiter(
        (_poly_code_for(str(p).strip()) for p in polys),
        dtype=np.int32, count=n,
    )
    return cx, cy, poly_codes


def _heatmap_progress(text, frac):
    """Pump the panel/progress bar during the slow JSON-load phase. Hoisted
    to module level so the per-paint call site doesn't allocate a closure."""
    GUI_utils.set_progress(text, frac)
    if displayed_frame is not None:
        _show_with_panel(displayed_frame)
        cv.waitKey(1)


def _ensure_path_cache(oids, progress_cb=None, persist=True):
    """Populate `_event_path_cache` for any oid in `oids` not yet loaded.
    Calls progress_cb(text, frac) periodically when there's real work.

    On first use per data generation, seeds the in-memory cache from the
    on-disk cache (instant) before reading any JSON. When `persist`, writes
    the cache back to disk after building new entries so the next session
    skips the JSON reads entirely."""
    global _path_cache_disk_tried
    if static_frame is None:
        return
    if not _path_cache_disk_tried:
        _path_cache_disk_tried = True
        _load_path_cache_from_disk()
    todo = [int(o) for o in oids if int(o) not in _event_path_cache]
    if not todo:
        return
    n = len(todo)
    show_progress = progress_cb is not None and n >= 50
    step = max(1, n // 100)
    for i, oid in enumerate(todo):
        _event_path_cache[oid] = _read_event_path(oid)
        if show_progress and (i % step == 0 or i == n - 1):
            progress_cb(f"Heatmap: loading paths {i+1}/{n}",
                        (i + 1) / float(n))
    if show_progress:
        progress_cb(None, 0)
    if persist:
        _save_path_cache_to_disk()


def _heatmap_filtered_oids():
    """OIDs of the events that should feed the heatmap, mirroring whatever
    filter the dot view is currently showing. Events the user labeled as
    'Ambiguous' (the ``` shortcut) are dropped — those are explicit
    "ignore for analysis" markers.

    For trajectory density, ReID aggregator rows (`Is ReID Event == 1`)
    carry no per-frame bbox of their own — only their chain parts do. So
    every visible aggregator is expanded into its chain part OIDs (members
    + originator), regardless of the Re-ID Chain explode toggle. Without
    this, the default (non-exploded) view contributes nothing for chained
    events because the aggregator's JSON path is empty."""
    if getattr(_reid_finder, 'active', False):
        if _reid_view_idx is None or len(_reid_view_idx) == 0:
            return np.empty(0, dtype=np.int64)
        oids = df['Object ID'].to_numpy()[_reid_view_idx]
        user_arr = (df['User Class'].to_numpy()[_reid_view_idx]
                    if 'User Class' in df.columns else None)
    else:
        fdf = filtered_df_w_dup
        if fdf is None or len(fdf) == 0:
            return np.empty(0, dtype=np.int64)
        oids = fdf['Object ID'].to_numpy()
        user_arr = fdf['User Class'].to_numpy() if 'User Class' in fdf.columns else None

    if user_arr is not None:
        oids = oids[user_arr != 'Ambiguous']

    if (len(oids) == 0
            or 'Is ReID Event' not in df.columns
            or '_ReID_Chain_num' not in df.columns):
        return oids

    _map = df.attrs.get('_oid_to_iloc')
    if _map is None:
        return oids

    # Resolve visible OIDs to df ilocs once via the cached map.
    ilocs = np.fromiter(
        (_map.get(int(o), -1) for o in oids),
        dtype=np.int64, count=len(oids),
    )
    valid = ilocs >= 0
    if not valid.all():
        ilocs = ilocs[valid]
        oids = oids[valid]
    if len(oids) == 0:
        return oids

    ire_full = _col_np(df, 'Is ReID Event')
    is_agg = (ire_full[ilocs] == 1)
    if not is_agg.any():
        return oids

    chain_full = _col_np(df, '_ReID_Chain_num')
    oid_float_full = (_col_np(df, '_OID_float') if '_OID_float' in df.columns
                      else _col_np(df, 'Object ID').astype(float))

    # Aggregator's chain id lives in _ReID_Chain_num; if it's NaN, fall back
    # to the aggregator's own OID float (originator-style chain id).
    agg_ilocs = ilocs[is_agg]
    agg_chain_ids = chain_full[agg_ilocs].astype(np.float64, copy=True)
    nan_mask = np.isnan(agg_chain_ids)
    if nan_mask.any():
        agg_chain_ids[nan_mask] = oid_float_full[agg_ilocs][nan_mask]
    agg_chain_ids = agg_chain_ids[~np.isnan(agg_chain_ids)]
    agg_chain_ids = np.unique(agg_chain_ids)

    if len(agg_chain_ids) == 0:
        # Nothing to expand into — drop the orphan aggregators.
        return oids[~is_agg]

    # Vectorized expand: rows whose chain num matches OR whose OID is a chain
    # originator, excluding aggregator rows themselves.
    in_chain = (np.isin(chain_full, agg_chain_ids)
                | np.isin(oid_float_full, agg_chain_ids))
    in_chain &= (ire_full != 1)
    chain_part_ilocs = np.flatnonzero(in_chain)

    # Apply the Ambiguous filter to expanded parts too, so chain-level
    # 'Ambiguous' labels still suppress their members from the heatmap.
    if 'User Class' in df.columns and len(chain_part_ilocs) > 0:
        uc_full = _col_np(df, 'User Class')
        chain_part_ilocs = chain_part_ilocs[uc_full[chain_part_ilocs] != 'Ambiguous']

    oid_full = _col_np(df, 'Object ID')
    chain_oids = oid_full[chain_part_ilocs]
    non_agg_oids = oids[~is_agg]

    if len(chain_oids) == 0:
        return non_agg_oids
    return np.unique(np.concatenate([non_agg_oids, chain_oids]))


def _build_heatmap_if_needed(progress_cb=None):
    """Rebuild heatmap when the filter signature changed since last build.
    No-op when the Heatmap toggle is off — we still keep a stale cache so a
    quick on→off→on toggle can avoid a rebuild when the filter hasn't moved.

    `progress_cb(text, frac)` shows a progress bar during the (slow) initial
    JSON path load. Subsequent rebuilds are fast cache hits."""
    global _heatmap_color, _heatmap_alpha, _heatmap_filter_sig
    if not GUI_utils.button_states.get('Heatmap', False):
        return
    if static_frame is None:
        return
    sig = _last_filter_sig
    if sig == _heatmap_filter_sig and _heatmap_color is not None:
        return

    H, W = static_frame.shape[:2]
    oids = _heatmap_filtered_oids()
    if len(oids) == 0:
        _reset_heatmap(sig)
        return

    _ensure_path_cache(oids, progress_cb=progress_cb)

    chunks_cx = []
    chunks_cy = []
    chunks_pc = []
    for oid in oids:
        cx_arr, cy_arr, pc_arr = _event_path_cache[oid]
        if len(cx_arr) == 0:
            continue
        chunks_cx.append(cx_arr)
        chunks_cy.append(cy_arr)
        chunks_pc.append(pc_arr)

    if not chunks_cx:
        _reset_heatmap(sig)
        return

    cx_all = np.concatenate(chunks_cx)
    cy_all = np.concatenate(chunks_cy)
    pc_all = np.concatenate(chunks_pc)

    # Pixel-quantize once; reuse per-group via boolean mask + bincount, which
    # is much faster than np.add.at on millions of points.
    xi_all = np.clip(cx_all.astype(np.int32), 0, W - 1)
    yi_all = np.clip(cy_all.astype(np.int32), 0, H - 1)
    flat_all = yi_all.astype(np.int64) * W + xi_all.astype(np.int64)

    sigma = max(_HEATMAP_MIN_SIGMA, min(W, H) / 80.0)
    k = max(3, int(sigma * 4) | 1)

    # Per-polygon (per-frame) normalization. Each unique polygon code's path
    # points form their own density, normalized to its own peak; combined via
    # per-pixel max so quiet zones aren't drowned by busy ones.
    unique_codes = np.unique(pc_all)
    accum = np.zeros((H, W), dtype=np.float32)
    px_total = W * H
    for code in unique_codes:
        sel = (pc_all == code)
        if not sel.any():
            continue
        flat_sel = flat_all[sel]
        counts = np.bincount(flat_sel, minlength=px_total).astype(np.float32)
        grid = counts.reshape(H, W)
        grid = cv.GaussianBlur(grid, (k, k), sigma)
        gmax = float(grid.max())
        if gmax > 0.0:
            grid /= gmax
            np.maximum(accum, grid, out=accum)

    if accum.max() <= 0.0:
        _reset_heatmap(sig)
        return

    norm_f = np.clip(accum, 0.0, 1.0)
    # Gamma < 1 lifts low-density tails so the spread is visible without
    # drowning the image in color.
    alpha = np.power(norm_f, 0.55)
    norm_u8 = (norm_f * 255.0).astype(np.uint8)
    color = cv.applyColorMap(norm_u8, cv.COLORMAP_JET)
    alpha_u8 = (alpha * 255.0).astype(np.uint8)
    _heatmap_color = color
    _heatmap_alpha = alpha_u8
    _heatmap_filter_sig = sig


def _apply_heatmap_overlay(frame):
    """Blend the canvas-resolution heatmap onto a frame already at final
    display size. Crops by the current pan/zoom rectangle so the heatmap
    follows the image one-to-one and is resampled from canvas-res source."""
    if not GUI_utils.button_states.get('Heatmap', False):
        return frame
    if _heatmap_color is None or _heatmap_alpha is None:
        return frame
    if x2 <= x1 or y2 <= y1:
        return frame
    # Cached heatmap from a previous canvas size — drop and let the next
    # drawEventsOnFrame rebuild against the current static_frame.
    if (static_frame is None
            or _heatmap_color.shape[:2] != static_frame.shape[:2]):
        return frame
    fh, fw = frame.shape[:2]
    Hc = _heatmap_color[y1:y2, x1:x2]
    Ac = _heatmap_alpha[y1:y2, x1:x2]
    if Hc.size == 0:
        return frame
    Hc_r = cv.resize(Hc, (fw, fh), interpolation=cv.INTER_LINEAR)
    Ac_r = cv.resize(Ac, (fw, fh), interpolation=cv.INTER_LINEAR)
    a = (Ac_r.astype(np.float32) * (_HEATMAP_BLEND / 255.0))[..., None]
    out = frame.astype(np.float32) * (1.0 - a) + Hc_r.astype(np.float32) * a
    return out.astype(np.uint8)


displayed_frame = None
_alert_ui_lbdown_consumed = False
_reload_blank_frame = None


_prewarm_last_text = [None]


def _prewarm_log(text, frac=None):
    """Console progress for --prewarm runs (one line per phase label, no cv2)."""
    if not text:
        return
    if text != _prewarm_last_text[0]:
        print(f"  [prewarm] {text}", flush=True)
        _prewarm_last_text[0] = text


def _do_prewarm():
    """Build and persist every heavy cross-session cache for the loaded sensor,
    then return. Invoked by `--prewarm`. Mirrors the GUI's own Prompt-Search /
    Find-Uniques / Find-Identicals build paths so the first use of each feature
    in a normal session is instant. Touches no cv2 windows."""
    # ---- CLIP: per-crop embeddings (.h5) + pooled shards (.npz) ----
    if getattr(_clip_finder, "_loaded", False):
        try:
            _prewarm_log("CLIP: loading model + cache")
            _clip_finder._ensure_clip_and_cache(progress_cb=_prewarm_log)
            _clip_finder._build_all_features(progress_cb=_prewarm_log)
            print("[prewarm] CLIP: embeddings + pooled shards ready", flush=True)
        except Exception as _e:
            print(f"[prewarm][WARN] CLIP build failed: {_e}", flush=True)
    else:
        print("[prewarm] CLIP finder not loaded (no Images/visualFeatures) — skipping",
              flush=True)

    # ---- ReID: adjacency + Find-Uniques + Find-Identicals (full history) ----
    if getattr(_reid_finder, "_loaded", False):
        for _mode in ("unique", "similar"):
            try:
                _reid_finder.active = True
                _reid_finder._mode = _mode
                _reid_finder._color_beta = 0
                _reid_finder._clear_find_similar()
                _reid_finder._reblend_pair_sims()
                _reid_finder.set_time_range(None, None)   # full history → disk cache
                _prewarm_log(f"ReID {_mode}: building clusters")
                _reid_finder._build_clusters(progress_cb=_prewarm_log)
                _reid_finder._update_seed()
                print(f"[prewarm] ReID {_mode}: {_reid_finder.cluster_count()} clusters",
                      flush=True)
            except Exception as _e:
                print(f"[prewarm][WARN] ReID {_mode} build failed: {_e}", flush=True)
        _reid_finder.deactivate()
    else:
        print("[prewarm] ReID finder not loaded (no visualFeatures) — skipping",
              flush=True)

    # ---- Heatmap: per-event trajectory path cache (disk-persisted) ----
    # static_frame / org_frame_shape aren't set yet at the prewarm hook (they
    # come from the first-clip read further down the load), so establish them
    # headlessly here purely to project trail centers into canvas coords.
    try:
        global org_frame_shape, static_frame, static_frame_raw
        # These globals aren't bound yet at the prewarm hook (they're set later
        # in the load), so assign them directly here — don't read-before-assign.
        try:
            with open(os.path.join(DATA_DIR, "frame_shape.pkl"), "rb") as _f:
                org_frame_shape = pickle.load(_f)
        except Exception as _e:
            org_frame_shape = None
            print(f"[prewarm] heatmap: no frame_shape.pkl ({_e})", flush=True)
        if globals().get('static_frame') is None:
            try:
                if sorted_jpg_files:
                    _ji, static_frame_raw, static_frame, _t = read_static_jpg_frame(
                        sorted_jpg_files, 0, direction=+1)
                elif sorted_video_files:
                    _vi, static_frame, _tf, _fp, _t = read_first_frame(
                        sorted_video_files, 0, direction=+1)
            except Exception as _e:
                print(f"[prewarm] heatmap: could not read canvas frame ({_e})",
                      flush=True)
        # The events dataframe is the loop-local `_dch` at the hook; global `df`
        # isn't bound until later in the load.
        _events_df = globals().get('_dch')
        if (globals().get('static_frame') is not None and org_frame_shape
                and _events_df is not None and 'Object ID' in _events_df.columns):
            _all_oids = [int(o) for o in _events_df['Object ID'].to_numpy()]
            _prewarm_log("Heatmap: building path cache")
            _ensure_path_cache(_all_oids, progress_cb=_prewarm_log, persist=True)
            print(f"[prewarm] Heatmap: {len(_event_path_cache)} event paths cached",
                  flush=True)
        else:
            print("[prewarm] Heatmap: no canvas frame / Object ID — skipping "
                  "(persists on first in-GUI Heatmap toggle)", flush=True)
    except Exception as _e:
        print(f"[prewarm][WARN] heatmap path cache failed: {_e}", flush=True)

    print("[prewarm] complete.", flush=True)


def _reload_progress(text, frac):
    """Update progress bar + pump GUI during reload. Falls back to a
    full-frame "Loading..." splash when the main video frame hasn't been
    rendered yet (cold start)."""
    global _reload_blank_frame
    if PREWARM:
        _prewarm_log(text, frac)
        return
    GUI_utils.set_progress(text, frac)
    _f = displayed_frame
    if _f is None:
        if _reload_blank_frame is None:
            _reload_blank_frame = np.zeros((480, 640, 3), dtype=np.uint8)
        _f = _reload_blank_frame
        _f.fill(0)
        GUI_utils.render_loading_splash(_f, text, frac)
    _show_with_panel(_f)
    cv.waitKey(1)


def _get_synopsis_panzoom(sess):
    """Lazily create / reuse a PanZoomProcessor sized to the synopsis canvas.
    Resets when the session's canvas dims change (new build)."""
    global _synopsis_panzoom, _synopsis_panzoom_canvas_hw
    canvas_h, canvas_w = sess.canvas_hw
    if (_synopsis_panzoom is None
            or _synopsis_panzoom_canvas_hw != (canvas_h, canvas_w)):
        _synopsis_panzoom = _SynopsisPanZoom(
            canvas_w, canvas_h,
            ignores_areas_file_path="__synopsis_no_ignore_file__",
            display_for_user=False,
        )
        _synopsis_panzoom_canvas_hw = (canvas_h, canvas_w)
    return _synopsis_panzoom


def _get_synopsis_chain_labels(sess):
    """Return event_id -> "(REID <chain_id>)" for tubes whose source event is
    part of a ReID chain (chain has ≥2 members in df). Pre-formatted with the
    parens so the compositor's per-frame loop just looks up the string.

    Chain key: `_ReID_Chain_num[iloc]` for children; the row's own OID for
    originators (NaN chain_num). Reuses `df.attrs['_all_chain_ids']` — the
    set of chain IDs that have at least one child — populated/cached here
    the same way as the chain-propagation paths in `eventsReview`.

    Cached on the session; built once per (re)build."""
    cached = getattr(sess, '_chain_labels', None)
    if cached is not None:
        return cached

    sess._chain_labels = {}
    if (df is None or '_ReID_Chain_num' not in df.columns
            or not sess.entries):
        return sess._chain_labels

    iloc_map = df.attrs.get('_oid_to_iloc')
    if iloc_map is None:
        return sess._chain_labels

    all_chain_ids = df.attrs.get('_all_chain_ids')
    if all_chain_ids is None:
        all_chain_ids = set(df['_ReID_Chain_num'].dropna().unique())
        df.attrs['_all_chain_ids'] = all_chain_ids
    if not all_chain_ids:
        return sess._chain_labels

    cn_arr = _col_np(df, '_ReID_Chain_num')
    labels: dict = {}
    for entry in sess.entries:
        eid = int(entry.tube.event_id)
        iloc = iloc_map.get(eid)
        if iloc is None:
            continue
        v = cn_arr[iloc]
        ckey = float(eid) if np.isnan(v) else float(v)
        if ckey not in all_chain_ids:
            continue
        labels[eid] = f"(REID {int(ckey)})"

    sess._chain_labels = labels
    return labels


def _render_synopsis_mode_frame():
    """Render one synopsis frame via render_frame() and show it. The build
    runs ONCE on button press (in the button handler); this function only
    renders. Returns the rendered frame (BGR), or None if no session yet."""
    global _synopsis_playhead, _synopsis_play_last_tick_s, _synopsis_render_ms_ema
    global _synopsis_loop_ms_ema, _synopsis_loop_last_t
    global _synopsis_playback_fps, _synopsis_playback_win_start, _synopsis_playback_win_frames

    if _synopsis_session is None:
        return None

    # Measure end-to-end loop interval — this is the fps the user actually
    # perceives. The render_frame() time alone is a poor proxy because
    # process_frame, cv.imshow, cv.waitKey and the panel composite all
    # happen outside this function but on the same hot path.
    _now_loop = time.perf_counter()
    if _synopsis_loop_last_t > 0:
        _dt_ms = (_now_loop - _synopsis_loop_last_t) * 1000.0
        _synopsis_loop_ms_ema = 0.9 * _synopsis_loop_ms_ema + 0.1 * _dt_ms
    _synopsis_loop_last_t = _now_loop

    sess = _synopsis_session
    _ensure_synopsis_trackbar(sess.total_frames)
    try:
        _cur_tb = cv.getTrackbarPos('Synopsis', 'Video')
        if _cur_tb != _synopsis_playhead:
            cv.setTrackbarPos('Synopsis', 'Video',
                              max(0, min(_synopsis_playhead, _synopsis_trackbar_max)))
    except Exception:
        pass

    if _synopsis_playing and sess.total_frames > 0:
        _now = time.perf_counter()
        _period = 1.0 / max(1.0, sess.fps)
        if _synopsis_play_last_tick_s <= 0.0:
            _synopsis_play_last_tick_s = _now
        if _synopsis_playback_win_start <= 0.0:
            _synopsis_playback_win_start = _now
            _synopsis_playback_win_frames = 0
        _elapsed = _now - _synopsis_play_last_tick_s
        if _elapsed >= _period:
            _adv = int(_elapsed / _period)
            _synopsis_playhead = (_synopsis_playhead + _adv) % sess.total_frames
            _synopsis_play_last_tick_s += _adv * _period
            _synopsis_playback_win_frames += _adv
            # If we've drifted >1s behind (e.g., paused/hidden), resync to avoid
            # a burst of catch-up advances on the next tick.
            if _now - _synopsis_play_last_tick_s > 1.0:
                _synopsis_play_last_tick_s = _now
        # Roll the playback-fps measurement window every ~0.5s.
        _win_dt = _now - _synopsis_playback_win_start
        if _win_dt >= 0.5:
            _synopsis_playback_fps = _synopsis_playback_win_frames / _win_dt
            _synopsis_playback_win_start = _now
            _synopsis_playback_win_frames = 0
    else:
        # Pause invalidates the window; resume will re-arm it.
        _synopsis_playback_win_start = 0.0
        _synopsis_playback_win_frames = 0

    f = max(0, min(_synopsis_playhead, sess.total_frames - 1))

    # Resolve the final display target up front so we can ask render_frame
    # to composite *directly* at that resolution. The renderer downscales
    # bg's panzoom-crop region to the target, projects every tube bbox into
    # output coords, and blends at the smaller size — far fewer pixels than
    # building a 1920×1080 composite and then downscaling here.
    if display_width and display_height:
        _zs = max(0.01, zoom / 100.0)
        _target_w = int(display_width * _zs)
        _target_h = int(display_height * _zs)
    else:
        _target_w = int(sess.canvas_hw[1])
        _target_h = int(sess.canvas_hw[0])

    pz = _get_synopsis_panzoom(sess)
    _t0 = time.perf_counter()
    frame = _synopsis_render_frame(
        f, sess.active_index[f], sess.bg,
        fps=sess.fps, total_frames=sess.total_frames,
        window_start_ts=sess.window_start_ts,
        window_end_ts=sess.window_end_ts,
        coord_scale=sess.coord_scale,
        feather_px=sess.feather_px,
        canvas_hw=sess.canvas_hw,
        use_mask=_synopsis_use_mask,
        mask_feather_px=getattr(sess, 'mask_feather_px', 20),
        output_crop=pz.current_crop,
        output_size=(_target_w, _target_h),
        event_chain_labels=_get_synopsis_chain_labels(sess),
    )
    _r_ms = (time.perf_counter() - _t0) * 1000.0
    _synopsis_render_ms_ema = 0.9 * _synopsis_render_ms_ema + 0.1 * _r_ms

    pz.current_frame_display = frame

    disp = frame.copy()
    if _SYNOPSIS_SHOW_HUD:
        _fps_txt = f"fps={_synopsis_playback_fps:.1f}"
        _H = disp.shape[0]
        cv.rectangle(disp, (0, _H - 22), (len(_fps_txt) * 9, _H), (0, 0, 0), -1)
        cv.putText(disp, _fps_txt, (6, _H - 6), cv.FONT_HERSHEY_SIMPLEX,
                   0.45, (255, 255, 255), 1, cv.LINE_AA)

    H, W = disp.shape[:2]
    try:
        cv.resizeWindow('Video', W + GUI_utils.PANEL_WIDTH, H)
    except Exception:
        pass
    _show_with_panel(disp)
    return disp


def showFrame(frame, plot_filtered_df=None):
    global selected_ignore_rectangle_index, _cached_frame_with_dots, roi_start, roi_end

    _sf_t0 = time.perf_counter() if _PROFILE_DRAW else 0.0
    (h, w) = frame.shape[:2]

    zoom_scale = zoom / 100.0
    # zoom_frame() now produces the bg at the final display size when a
    # raw-resolution source is available (high-detail path). Skip the legacy
    # upscale when the input is already at the target — only resize when the
    # input is at canvas size and still needs to grow to display × zoom_scale.
    target_w = max(1, int(round(display_width * zoom_scale))) if display_width else int(w * zoom_scale)
    if w != target_w:
        frame = imutils.resize(frame, width=int(w * zoom_scale))
    _sf_t_resize = time.perf_counter() if _PROFILE_DRAW else 0.0

    # Heatmap supersedes the dot view — when the toggle is on, paint heat only
    # so dense areas read clearly without dots fighting for the same pixels.
    frame = _apply_heatmap_overlay(frame)
    _heatmap_on = GUI_utils.button_states.get('Heatmap', False)

    if _heatmap_on:
        # Cache the heat-only frame so ROI drag (plot_filtered_df=None) reuses
        # it without falling back to a stale dots-overlay.
        _cached_frame_with_dots = frame.copy()
    elif plot_filtered_df is not None and showEventsPoints:
        _draw_dots_on_frame(frame)
        _draw_chain_arrows_on_frame(frame, zoom_scale)
        _cached_frame_with_dots = frame.copy()
    elif _cached_frame_with_dots is not None and showEventsPoints:
        # Reuse the last painted frame during ROI drag so dots stay put.
        frame = _cached_frame_with_dots.copy()
    _sf_t_draw = time.perf_counter() if _PROFILE_DRAW else 0.0

    (H, W) = frame.shape[:2]

    cv.resizeWindow('Video', W + GUI_utils.PANEL_WIDTH, H)

    frame = draw_all_ignore_rectangles(frame, highlight_index=selected_ignore_rectangle_index)

    if roi_drawing or roi_selected:
        # Re-project static-frame ROI coords back to display coords so the
        # box follows the new zoom/pan (roi_start/roi_end were captured at
        # LBUTTONUP and go stale on any zoom/pan change).
        if roi_selected and not roi_drawing:
            _div = zoom / 100.0
            roi_start = (int((ROI_start[0] - cropped_image_x1) * scale_image_x * _div),
                         int((ROI_start[1] - cropped_image_y1) * scale_image_y * _div))
            roi_end = (int((ROI_end[0] - cropped_image_x1) * scale_image_x * _div),
                       int((ROI_end[1] - cropped_image_y1) * scale_image_y * _div))
        cv.rectangle(frame, roi_start, roi_end, (0, 255, 0), 2)
        if roi_selected:
            text = f'{num_of_roi_events} events'
            font = cv.FONT_HERSHEY_SIMPLEX
            font_scale = 0.7
            thickness = 2
            margin = 4  # margin in pixels between the ROI and the text

            # Get the text size (width, height) and baseline.
            (text_width, text_height), baseline = cv.getTextSize(text, font, font_scale, thickness)

            frame_h, frame_w = frame.shape[:2]

            # Prefer above; fall back below; fall back to inside-top when the
            # ROI hugs both edges and there's no room outside.
            if roi_start[1] - margin - text_height >= 0:
                text_y = roi_start[1] - margin
            elif roi_end[1] + margin + text_height <= frame_h:
                text_y = roi_end[1] + text_height + margin
            else:
                text_y = roi_start[1] + text_height + margin

            x_position = roi_start[0]
            if x_position + text_width > frame_w:
                x_position = frame_w - text_width

            # Black outline for contrast against light backgrounds.
            cv.putText(frame, text, (x_position, text_y), font, font_scale,
                       (0, 0, 0), thickness + 3, cv.LINE_AA)
            cv.putText(frame, text, (x_position, text_y), font, font_scale,
                       (0, 255, 0), thickness, cv.LINE_AA)

    _show_with_panel(frame)

    if _PROFILE_DRAW and _profile_samples:
        _last = _profile_samples[-1]
        _last['show_resize'] = _sf_t_resize - _sf_t0
        _last['show_draw_dots'] = _sf_t_draw - _sf_t_resize
        _last['show_imshow'] = time.perf_counter() - _sf_t_draw
        _last['show_total'] = time.perf_counter() - _sf_t0

    return frame


def draw_roi(event, x, y, flags, param):
    global roi_start, roi_end, roi_drawing, roi_selected, roi_selected_events, num_of_roi_events, last_object_id, \
        playing_local_video, stop_local_video, _hover_event_id, _hover_count_text, _hover_count_pos, \
        zoom_factor, pivot_x, pivot_y, last_known_x, last_known_y, image, cropped_image, \
        x1, y1, x2, y2, right_button_down, x_ancor, y_ancor, pivot_x_ancor, pivot_y_ancor, holdFrame, showEventsPoints, \
        ROI_start, ROI_end, last_object_score, filtered_df, selected_ignore_rectangle_index, click_start_time, \
        reload_start_time, filtered_df_w_dup, pause_local_video, mouse_wheel_search, last_wheel_time, mousewheel_step_size, \
        static_frame, display_width, last_mouse_move_time, main_win_title, win_x, win_y, win_h, win_w, initiate_local_video, \
        local_event_window_created, _exit_confirm, _alert_ui_lbdown_consumed

    # Any mouse event on the main Video window → CLIP grid (if open) loses
    # its focus-follows-mouse claim. The main key loop uses this to decide
    # whether 'f' / 'g' / letters go to main shortcuts or to the grid's
    # text input.
    clip_prompt_window.mouse_over = False


    if _exit_confirm and event in (cv.EVENT_LBUTTONDOWN, cv.EVENT_RBUTTONDOWN, cv.EVENT_MBUTTONDOWN):
        _exit_confirm = False
        click_start_time = time.time()  # so LBUTTONUP sees near-zero duration → short-click path, no ROI
        return

    # ── Route to sidebar panel when click is in the panel area ──
    # Before the first video frame loads, display_width is None and the
    # cold-start splash (`_reload_blank_frame`) is 640 wide; fall back to
    # that so sidebar clicks (e.g. "Video Synopsis") still register.
    video_w = int(display_width * zoom / 100) if display_width else 640
    if video_w > 0 and x >= video_w:
        if not roi_drawing and not right_button_down:
            # Clear hover "+N" overlay — cursor left the image area, and no
            # MOUSEMOVE callback fires over the panel to clean it up itself.
            if _hover_count_text is not None:
                _hover_count_text = None
            GUI_utils.handle_panel_mouse(event, x - video_w, y, flags)
            return
        x = video_w - 1  # clamp during drag

    # No video loaded yet — the ROI / dot-hover / wheel-zoom paths below all
    # divide by display_width, so bail out instead of crashing.
    if not display_width:
        return

    reload_start_time = time.time()  # reset time for auto reload data (do that only when idle)

    # Synopsis mode owns its own interactions (trackbar + p/,/. keys). The
    # only canvas-side mouse events we honor are right-button drag (pan),
    # mouse wheel (zoom around cursor), and — when paused — hover on a tube
    # to play that event's local clip (mirror of the dot-hover dwell-play in
    # normal mode). ROI / dot-hover are still suppressed.
    if _synopsis_mode:
        if _synopsis_panzoom is not None:
            pz = _synopsis_panzoom
            if event == cv.EVENT_RBUTTONDOWN:
                pz.pan_start_pt(x, y)
                right_button_down = True
                holdFrame = False
            elif event == cv.EVENT_MOUSEMOVE and pz.panning:
                pz.pan_move(x, y)
                holdFrame = False
            elif event == cv.EVENT_RBUTTONUP:
                pz.pan_end()
                right_button_down = False
                holdFrame = False
            elif event == cv.EVENT_MOUSEWHEEL:
                # When a hover-triggered local clip is playing, the wheel
                # should scrub THAT clip (same UX as normal mode at the
                # MOUSEWHEEL branch below), not zoom the synopsis canvas.
                # Otherwise wheel-zoom on the canvas as before.
                if playing_local_video:
                    pause_local_video = True
                    try:
                        d = cv.getMouseWheelDelta(flags)
                    except Exception:
                        d = -120 if flags < 0 else 120
                    new_dir = -1 if d < 0 else 1
                    base_step = compute_wheel_step(event_lo, event_hi)
                    step = (WHEEL_STEP_SHIFT
                            if (flags & cv.EVENT_FLAG_SHIFTKEY)
                            else base_step)
                    if mouse_wheel_search == new_dir:
                        mousewheel_step_size += step
                    else:
                        mousewheel_step_size = step
                    mouse_wheel_search = new_dir
                else:
                    pz.zoom_at(x, y, flags)
                holdFrame = False
            elif event == cv.EVENT_MOUSEMOVE:
                # Hover-to-play: only when synopsis is paused, panzoom is
                # ready, and we have a built session. Throttle to ~50Hz.
                if (not _synopsis_playing
                        and _synopsis_session is not None
                        and pz.current_frame_display is not None):
                    if (time.time() - last_mouse_move_time) < 0.02:
                        return
                    last_mouse_move_time = time.time()
                    sess = _synopsis_session
                    cx, cy = pz._disp_to_original(x, y)
                    f_idx = max(0, min(_synopsis_playhead, sess.total_frames - 1))
                    _entry, _tube = _synopsis_tube_at_xy(sess, f_idx, cx, cy)
                    if _tube is not None:
                        eid = int(_tube.event_id)
                        if eid != _hover_event_id and not (
                                playing_local_video and pause_local_video):
                            _hover_event_id = eid
                            last_object_id = eid
                            last_object_score = float(_tube.score) if _tube.score is not None else 0.0
                            stop_local_video = False
                            initiate_local_video = True
                    else:
                        if _hover_event_id is not None or playing_local_video:
                            stop_local_video = True
                            last_object_id = None
                            _hover_event_id = None
        return

    divisor = zoom / 100

    # Only clear pending wheel-search on button clicks (not MOUSEMOVE / MOUSEWHEEL),
    # otherwise mouse jitter between scroll events cancels the seek.
    if event not in (cv.EVENT_MOUSEWHEEL, cv.EVENT_MOUSEMOVE):
        mouse_wheel_search = 0

    if event == cv.EVENT_LBUTTONDOWN:
        # Always reset click tracking — even on early returns — so a later
        # LBUTTONUP never reads stale roi_start / click_start_time and draws
        # a phantom ROI rectangle.
        click_start_time = time.time()
        roi_start = (x, y)
        roi_end = (x, y)
        # Reset the "this click landed on an alert-UI button" flag every press;
        # set below when handle_click consumes the LBUTTONDOWN.
        _alert_ui_lbdown_consumed = False

        # ReID alert UI — clickable buttons (panel / banner / popups).
        # Hit-test before anything else; consume click if on a button.
        if reid_alert_ui.handle_click(x, y):
            _alert_ui_lbdown_consumed = True
            roi_drawing = False
            roi_selected = False
            holdFrame = False
            # Refresh now so view-state changes (Edit-page halos for the
            # alert's saved OIDs, panel page swaps, etc.) appear without
            # waiting for the next mouse-move/timer tick.
            try:
                _redraw_dot_view_now()
            except Exception:
                pass
            return

        # In ReID-selection mode: track click but don't draw an ROI rectangle —
        # this is cherry-pick mode, drags are ignored.
        if reid_alert_ui.selecting_for_alert():
            roi_drawing = False
            roi_selected = False
            return

        roi_drawing = True
        roi_selected = False
        selected_ignore_rectangle_index = -1

    elif event == cv.EVENT_MOUSEMOVE and roi_drawing:
        selected_ignore_rectangle_index = -1
        roi_end = (x, y)
        if showEventsPoints:
            showFrame(frameWithEvents)

    elif event == cv.EVENT_MOUSEMOVE:

        if (time.time() - last_mouse_move_time) < 0.02:
            return
        last_mouse_move_time = time.time()

        # Update last known mouse position. Use display_width/_height (canvas
        # size) instead of image.shape — `image` may now be at the final
        # display size (display × zoom_scale) when zoom_frame downsamples
        # directly from raw, so referencing image.shape would double-count
        # zoom_scale on top of `divisor`.
        last_known_x = x / divisor / display_width * cropped_image.shape[1] + x1
        last_known_y = y / divisor / display_height * cropped_image.shape[0] + y1

        if right_button_down:
            # Calculate the difference in mouse position (in display coordinates)
            dx_display = x - x_ancor
            dy_display = y - y_ancor

            # Convert the display coordinate delta into the ROI (or static image) coordinate system
            # divisor (zoom/100) accounts for the extra scaling showFrame() applies
            dx = dx_display * (cropped_image.shape[1] / display_width) / divisor
            dy = dy_display * (cropped_image.shape[0] / display_height) / divisor

            temp_pivot_x = pivot_x_ancor - dx
            temp_pivot_y = pivot_y_ancor - dy

            # Determine half the width and height of the ROI in original coordinates
            half_roi_width = cropped_image.shape[1] // 2
            half_roi_height = cropped_image.shape[0] // 2

            # Ensure the new pivot (and the resulting ROI) stays within the static image boundaries.
            # Note: Here, use static_frame (or original image) dimensions rather than the display image.
            if temp_pivot_x + half_roi_width < static_frame.shape[1] and temp_pivot_x - half_roi_width > 0:
                pivot_x = temp_pivot_x

            if temp_pivot_y + half_roi_height < static_frame.shape[0] and temp_pivot_y - half_roi_height > 0:
                pivot_y = temp_pivot_y

            # Optionally: update flags and last known positions
            holdFrame = False
            showEventsPoints = True

        _row_idx, _closest_distance = _hover_query(last_known_x, last_known_y)

        if _row_idx is None:
            # Clear stale hover count so the main loop wipes the overlay
            # next tick (no nearest event → shouldn't keep showing a number).
            _hover_count_text = None
            return

        closest_object_id = _cached_hover_oid[_row_idx]
        closest_object_score = _cached_hover_score[_row_idx]
        same_pixel_object_count = int(_cached_hover_count[_row_idx]) if _cached_hover_count is not None else 1

        # Set a distance threshold (in cropped_image / canvas coords).
        # Use display_height (canvas) so the threshold isn't shrunk by the
        # zoom_scale baked into image.shape under the high-detail render path.
        distance_threshold = 10.0
        distance_threshold *= cropped_image.shape[0] / display_height

        if _closest_distance < distance_threshold:
            # Show "+N" = events folded into this LOD cell beyond the one
            # the dot itself represents. Hide entirely when the hover point
            # is a single event (no extras → nothing useful to display).
            if same_pixel_object_count > 1:
                _hover_count_text = f'+{same_pixel_object_count - 1}'
            else:
                _hover_count_text = None
            _hover_count_pos = (x - 6, y - 6)
            # Immediate visual feedback (no waitKeyEx — avoids nested event
            # processing that caused the multi-flash delay before playback).
            _tmp = displayed_frame.copy()
            # ReID top bar is composed in the main loop onto a separate copy,
            # not baked into displayed_frame — reapply it here so hover blits
            # don't wipe it out.
            if _reid_finder.active:
                _tmp = _reid_finder.draw(_tmp)
            if _hover_count_text is not None:
                cv.putText(_tmp, _hover_count_text, _hover_count_pos,
                           cv.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 5, cv.LINE_AA)
                cv.putText(_tmp, _hover_count_text, _hover_count_pos,
                           cv.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2, cv.LINE_AA)
            _show_with_panel(_tmp)

        if _closest_distance < distance_threshold and closest_object_id != _hover_event_id:
            # Don't switch events while the user is actively seeking (paused playback).
            # Mouse jitter during scrolling would otherwise undo chain navigation.
            if reid_alert_ui.suppress_playback():
                # Text input / confirm popup is up — don't start a clip,
                # otherwise its key handler steals our typed characters.
                stop_local_video = True
                _hover_event_id = closest_object_id
                last_object_id = closest_object_id
                last_object_score = closest_object_score
            elif not (playing_local_video and pause_local_video):
                _hover_event_id = closest_object_id
                last_object_id = closest_object_id
                last_object_score = closest_object_score
                stop_local_video = False
                initiate_local_video = True

        elif _closest_distance > distance_threshold:
            stop_local_video = True  # Stop the previous video playback
            last_object_id = None
            _hover_event_id = None
            _hover_count_text = None

    elif event == cv.EVENT_RBUTTONDOWN:
        right_button_down = True
        roi_selected = False
        x_ancor = x
        y_ancor = y
        pivot_x_ancor = pivot_x
        pivot_y_ancor = pivot_y

    elif event == cv.EVENT_RBUTTONUP:
        right_button_down = False

    elif event == cv.EVENT_MOUSEWHEEL:

        # If playing a local video, handle it separately.
        if playing_local_video:
            pause_local_video = True

            try:
                d = cv.getMouseWheelDelta(flags)
            except Exception:
                d = -120 if flags < 0 else 120

            new_dir = -1 if d < 0 else 1

            # Dynamic step from helper (event-bounded)
            base_step = compute_wheel_step(event_lo, event_hi)

            # Shift = fine control
            step = (
                WHEEL_STEP_SHIFT
                if (flags & cv.EVENT_FLAG_SHIFTKEY)
                else base_step
            )

            # Accumulate step when multiple wheel events fire in the same
            # direction before the key handler consumes them (fast scrolling).
            if mouse_wheel_search == new_dir:
                mousewheel_step_size += step
            else:
                mousewheel_step_size = step
            mouse_wheel_search = new_dir

        else:

            x = last_known_x
            y = last_known_y

            zoom_adjusment = 1.1

            # Zoom in
            if flags < 0:
                zoom_factor *= zoom_adjusment
                temp_pivot_x = x + (pivot_x - x) / zoom_adjusment
                temp_pivot_y = y + (pivot_y - y) / zoom_adjusment
            # Zoom out
            else:
                zoom_factor /= zoom_adjusment
                temp_pivot_x = x + (pivot_x - x) * zoom_adjusment
                temp_pivot_y = y + (pivot_y - y) * zoom_adjusment

            if 1 <= zoom_factor <= 10:
                pivot_x = temp_pivot_x
                pivot_y = temp_pivot_y
            else:
                zoom_factor = max(1.0, min(zoom_factor, 10.0))

            holdFrame = False
            showEventsPoints = True
            stop_local_video = True

    elif event == cv.EVENT_LBUTTONUP:

        click_duration = time.time() - click_start_time if 'click_start_time' in globals() else 1.0

        # ReID alert UI takes over click handling while in selection mode:
        # cherry-pick — short click toggles the dot under the cursor, drags
        # are ignored. Short-circuits find-similar / ROI / playback paths.
        if reid_alert_ui.selecting_for_alert():
            roi_drawing = False
            # Skip the toggle if this click landed on a UI button (e.g. the
            # "+ New alert" / "Continue" / "Cancel" rect). Without this, the
            # dot under the cursor at button-press time gets phantom-selected
            # because hover already cached `last_known_x/y` over a nearby dot.
            if click_duration <= 0.4 and not _alert_ui_lbdown_consumed:
                _row_idx, _ = _hover_query(last_known_x, last_known_y)
                if _row_idx is not None and _cached_hover_oid is not None:
                    reid_alert_ui.toggle_oid(int(_cached_hover_oid[_row_idx]))
            holdFrame = False
            # Force an immediate redraw so the yellow halo appears (or
            # disappears) on the released-click frame instead of waiting
            # for the next mouse-move/timer-tick.
            try:
                _redraw_dot_view_now()
            except Exception:
                pass
            return

        if click_duration <= 0.2:
            roi_drawing = False
            for i, rect in enumerate(ignore_rectangles):
                if point_in_rectangle((x, y), rect):
                    selected_ignore_rectangle_index = i
                    # print(f"Rectangle {selected_ignore_rectangle_index} selected")
                    break
            holdFrame = False
        else:
            roi_end = (x, y)
            roi_drawing = False

            if roi_start is None:
                return

            # Adjust the coordinates to ensure upper-left and lower-right points
            start = (min(roi_start[0], roi_end[0]), min(roi_start[1], roi_end[1]))
            end = (max(roi_start[0], roi_end[0]), max(roi_start[1], roi_end[1]))

            roi_start = start
            roi_end = end

            # Map mouse rect (display coords) → static_frame/canvas coords. Use
            # display_width/_height instead of image.shape so the math holds
            # whether `image` is at canvas size (legacy) or already at final
            # display size (raw-source path in zoom_frame).
            startX = start[0] / divisor / display_width * cropped_image.shape[1] + x1
            startY = start[1] / divisor / display_height * cropped_image.shape[0] + y1
            endX = end[0] / divisor / display_width * cropped_image.shape[1] + x1
            endY = end[1] / divisor / display_height * cropped_image.shape[0] + y1

            ROI_start = [startX, startY]
            ROI_end = [endX, endY]

            width = end[0] - start[0]
            height = end[1] - start[1]

            if width > 15 and height > 15:
                roi_selected = True

                update_roi_selected_events()
                holdFrame = False


def _get_chain_members_ordered(event_id):
    """Return Object IDs in the same chain as event_id, sorted by Start Frame.

    Excludes Re-ID aggregator rows (`Is ReID Event == 1`) from the result;
    those aren't real tracks. Relies on `_ReID_Chain_num` / `_OID_float` columns
    and the `_oid_to_iloc` attrs cache built once at data load."""
    if event_id is None or '_ReID_Chain_num' not in df.columns:
        return []

    _map = df.attrs.get('_oid_to_iloc')
    if _map is None:
        return []
    _self_iloc = _map.get(int(event_id))
    if _self_iloc is None:
        return []

    _cn_arr = df['_ReID_Chain_num'].to_numpy()
    _of_arr = df['_OID_float'].to_numpy()
    _ire_arr = df['Is ReID Event'].to_numpy() if 'Is ReID Event' in df.columns else None

    _self_chain = _cn_arr[_self_iloc]
    chain_id = float(_self_chain) if not (isinstance(_self_chain, float) and np.isnan(_self_chain)) else float(event_id)

    _chain_mask = (_cn_arr == chain_id)
    if _ire_arr is not None:
        _chain_mask &= (_ire_arr != 1)
    _member_ilocs = np.flatnonzero(_chain_mask).tolist()

    # Originator may not be in the chain-member set (it carries its own OID,
    # not a ReID Chain link), so look it up explicitly and union.
    _orig_iloc = _map.get(int(chain_id))
    if _orig_iloc is not None and _orig_iloc not in _member_ilocs:
        if _ire_arr is None or _ire_arr[_orig_iloc] != 1:
            _member_ilocs.append(_orig_iloc)

    if len(_member_ilocs) < 2 or 'Start Frame' not in df.columns:
        return []

    _sf_arr = df['Start Frame'].to_numpy()
    _seen_oids = set()
    _unique = []
    for _i in _member_ilocs:
        _oid_f = float(_of_arr[_i])
        if _oid_f in _seen_oids:
            continue
        _seen_oids.add(_oid_f)
        _unique.append((_oid_f, int(_sf_arr[_i])))
    if len(_unique) < 2:
        return []
    _unique.sort(key=lambda p: p[1])
    return [p[0] for p in _unique]


def _label_with_chain_propagation(df, target_oids, label):
    """Label target_oids plus every ReID-chain sibling they touch.

    Expands to rows whose `_ReID_Chain_num` matches a target's chain, and to
    rows whose chain id equals a target OID (target is a chain originator).
    Returns `(changed_oids, old_values)` for dirty-partition tracking and
    diff-based history.

    Uses numpy arrays directly because pandas Series ops on the full df
    (`==`, `.isin`) are ~5-10 ms each and add up at every label keypress.
    """
    _t0 = time.perf_counter() if _PROFILE_DRAW else 0.0
    oid_full = _col_np(df, 'Object ID')
    if len(target_oids) == 1:
        sel_mask = (oid_full == target_oids[0])
    else:
        sel_mask = np.isin(oid_full, target_oids)
    if not sel_mask.any():
        return [], []
    _t1 = time.perf_counter() if _PROFILE_DRAW else 0.0

    final_mask = sel_mask
    if '_ReID_Chain_num' in df.columns:
        all_chain_ids = df.attrs.get('_all_chain_ids')
        if all_chain_ids is None:
            all_chain_ids = set(df['_ReID_Chain_num'].dropna().unique())
            df.attrs['_all_chain_ids'] = all_chain_ids

        chain_num_full = _col_np(df, '_ReID_Chain_num')
        oid_float_full = _col_np(df, '_OID_float') if '_OID_float' in df.columns else oid_full.astype(float)

        _chain_ids_in_sel = chain_num_full[sel_mask]
        _chain_ids_in_sel = _chain_ids_in_sel[~np.isnan(_chain_ids_in_sel)]
        _sel_oid_floats = oid_float_full[sel_mask]
        all_targets = set(_chain_ids_in_sel.tolist()) | (set(_sel_oid_floats.tolist()) & all_chain_ids)
        if all_targets:
            _targets_list = list(all_targets)
            chain_mask = np.isin(chain_num_full, _targets_list) | np.isin(oid_float_full, _targets_list)
            final_mask = sel_mask | chain_mask
    _t2 = time.perf_counter() if _PROFILE_DRAW else 0.0

    # Capture (oid, old_value) pairs BEFORE writing so undo can restore them.
    final_indices = np.flatnonzero(final_mask)
    user_class_full = _col_np(df, 'User Class')
    changed_oids = oid_full[final_indices].tolist()
    old_values = user_class_full[final_indices].tolist()
    # Write directly into the cached numpy view — mutating in place avoids the
    # pandas SettingWithCopy / block-resolution overhead that `.loc[] = ` pays
    # on a mutated df. Downstream numpy readers (label_prop above, the filter
    # rebuild below) see the new values because the cached array IS the block.
    user_class_full[final_indices] = label
    if _PROFILE_DRAW:
        _t3 = time.perf_counter()
        print(f"[label_prop] N_in={len(target_oids)} N_out={len(changed_oids)} sel={(_t1-_t0)*1000:.1f}ms chain={(_t2-_t1)*1000:.1f}ms write={(_t3-_t2)*1000:.1f}ms total={(_t3-_t0)*1000:.1f}ms", flush=True)
    return changed_oids, old_values


def update_roi_selected_events():
    global ROI_start, ROI_end, roi_selected_events, num_of_roi_events, filtered_df_w_dup

    num_of_roi_events = 0
    if _reid_view_idx is not None and len(_reid_view_idx) > 0:
        # ReID mode: filtered_df_w_dup is a placeholder; use the cluster's
        # row indices in df + the live cached hover positions (which include
        # any spread-mode displacement).
        if _cached_hover_cx is None or len(_cached_hover_cx) == 0:
            return
        mask = ((_cached_hover_cx >= ROI_start[0]) & (_cached_hover_cx <= ROI_end[0]) &
                (_cached_hover_cy >= ROI_start[1]) & (_cached_hover_cy <= ROI_end[1]))
        sel_rows = _reid_view_idx[mask]
        if len(sel_rows) == 0:
            return
        roi_selected_events = df.iloc[sel_rows]
        num_of_roi_events = int(len(sel_rows))
        return
    if len(filtered_df_w_dup) > 0:
        roi_selected_events = filtered_df_w_dup[
            (filtered_df_w_dup['cX'] >= ROI_start[0]) & (filtered_df_w_dup['cX'] <= ROI_end[0]) &
            (filtered_df_w_dup['cY'] >= ROI_start[1]) & (filtered_df_w_dup['cY'] <= ROI_end[1])
            ]
        num_of_roi_events = len(roi_selected_events)


def play_local_video():
    global sensorId, nowStr, predictedLabel, frame_bboxes, localframeID, playing_local_video, LocalCap, \
        local_video_window_name, stop_local_video, localVideoLabel, last_object_score, detector_iter, start_frame, \
        pause_local_video, frame_step, detector_list, mouse_wheel_search, mousewheel_step_size, \
        inference_frames_index, class_list, BB_color, local_video_wait, line_width, \
        win_x, win_y, win_w, win_h, path_mapping, path_color, latest_thumb_event_id, latest_thumb_fid, latest_thumb_sensor_id, latest_thumb_img, _thumb_initialized, _playback_displaced, _popup_rect, _thumb_rect, \
        initiate_local_video, local_event_window_created, bb_by_fid, event_lo, event_hi, end_frame, last_mouse_move_time, target_ms, \
        _local_fps_last_t, _local_fps_frames, _local_fps_value, live_anom_by_fid, poly_by_fid, live_score_by_fid, \
        event_last_inf_fid, past_last_inference, last_inf, inference_frames_set, \
        event_class_confidence, clip_subclass_arr, majority_class_arr, majority_conf_arr, live_expl_by_fid, \
        prompt_freq_lines, _raise_pending, _local_event_title, reid_chain_trails, reid_chain_id, _reid_trail_colors, _reid_display_cache, _is_originator, last_object_id, \
        _reid_chain_navigating, _reid_chain_start_at_end, \
        reid_live_score_by_fid, reid_live_alert_by_fid, reid_live_expl_by_fid, \
        last_frame, _find_similar_pending_oid

    def _sync_last_inf_cache_to_fid(cur_fid: int):
        """
        After any seek/rewind/jump, recompute last_inf based on the nearest
        inference frame <= cur_fid (so we don't keep a "future" class/detector
        and we don't keep past_last_inference=True when rewinding).
        """
        global last_inf, past_last_inference, event_last_inf_fid
        global inference_frames_index, detector_list, class_list, clip_subclass_arr, majority_class_arr, majority_conf_arr

        if cur_fid is None or inference_frames_index is None or len(inference_frames_index) == 0:
            last_inf.update({"detector": "", "class": "", "majority_class": "", "majority_confidence": np.nan, "last_fid": None, "clip_subclass": ""})
            past_last_inference = False
            return

        # recompute past_last_inference correctly for this fid (important on rewind)
        past_last_inference = (event_last_inf_fid is not None and cur_fid >= event_last_inf_fid)

        # nearest previous (or equal) inference frame
        idx = np.where(inference_frames_index <= int(cur_fid))[0]
        if len(idx) == 0:
            last_inf.update({"detector": "", "class": "", "majority_class": "", "majority_confidence": np.nan, "last_fid": None, "clip_subclass": ""})
            return

        j = int(idx[-1])
        fid0 = int(inference_frames_index[j])

        det = detector_list[j] if detector_list is not None and len(detector_list) > j else ""
        cls = class_list[j] if class_list is not None and len(class_list) > j else ""
        sc = clip_subclass_arr[j] if clip_subclass_arr is not None and len(clip_subclass_arr) > j else ""
        mc = majority_class_arr[j] if majority_class_arr is not None and len(majority_class_arr) > j else ""
        mconf = float(majority_conf_arr[j]) if majority_conf_arr is not None and len(majority_conf_arr) > j else np.nan

        last_inf["detector"] = det if det is not None else ""
        last_inf["class"] = cls if cls is not None else ""
        last_inf["majority_class"] = mc if mc is not None else ""
        last_inf["majority_confidence"] = mconf
        last_inf["clip_subclass"] = sc if sc is not None else ""
        last_inf["last_fid"] = fid0

    # ReID alert text-input is up — kill any in-flight playback so its key
    # handler can't steal characters typed into the alert name/threshold field.
    if reid_alert_ui.suppress_playback():
        if playing_local_video:
            stop_local_video = True
        else:
            initiate_local_video = False
            return

    # If someone toggled initiate_local_video but we don't have an ID yet -> cancel the init.
    if initiate_local_video and last_object_id is None:
        initiate_local_video = False
        # print('Init local video was canceled')
        return

    # ── New‐video initialization ──
    if not right_button_down and initiate_local_video:
        # Per-event phase timings are off by default; set `ET_PLAY_PERF=1` in
        # the environment to print a `[PLAY_PERF ...]` line on every event.
        _PLAY_PERF = bool(os.environ.get('ET_PLAY_PERF'))
        _play_perf = {}
        _play_perf_t0 = time.perf_counter()
        _play_perf_last = [_play_perf_t0]
        def _pi(_name):
            if not _PLAY_PERF:
                return
            _now = time.perf_counter()
            _play_perf[_name] = (_now - _play_perf_last[0]) * 1000.0
            _play_perf_last[0] = _now

        # Reset per-playback caches so stale values from the previous event
        # don't leak into the frame loop of the new event.
        _reid_display_cache = None

        json_file_path = json_path_for_id(last_object_id)
        if not json_file_path or not os.path.exists(json_file_path):
            print(f"[LOCAL INIT FAIL] event={last_object_id} json missing", flush=True)
            initiate_local_video = False
            last_object_id = None
            return
        try:
            with open(json_file_path, "r") as f:
                data = json.load(f)
        except (json.JSONDecodeError, Exception) as e:
            print(f"[LOCAL INIT FAIL] event={last_object_id} corrupt json: {e}", flush=True)
            initiate_local_video = False
            last_object_id = None
            return
        _pi('json_load')

        # Re-ID aggregator event (is_reid_event + empty bbox): redirect or skip
        # Regular chain members (is_reid_event + non-empty bbox) play normally.
        _is_reid_event = data.get('path_history', {}).get('is_reid_event', False)
        _has_bbox = bool(data.get('path_history', {}).get('bbox', []))
        if _is_reid_event and not _has_bbox:
            if _reid_chain_navigating:
                # Chain-nav landed on aggregator — skip to next/prev member
                _chain = _get_chain_members_ordered(last_object_id)
                if _chain:
                    _idx = _chain.index(float(last_object_id)) if float(last_object_id) in _chain else -1
                    if _idx >= 0:
                        _direction = -1 if _reid_chain_start_at_end else 1
                        _next_idx = (_idx + _direction) % len(_chain)
                        last_object_id = int(_chain[_next_idx])
                        initiate_local_video = True
                        _reid_chain_navigating = True
                        return
                initiate_local_video = False
                last_object_id = None
                return
            else:
                # Direct click on aggregator — redirect to originator
                _reid_chain_id = data.get('path_history', {}).get('reid_chain_id')
                if _reid_chain_id is not None:
                    _first_part_id = int(_reid_chain_id)
                    _first_json = json_path_for_id(_first_part_id)
                    if _first_json and os.path.exists(_first_json):
                        last_object_id = _first_part_id
                        initiate_local_video = True
                        _reid_chain_navigating = True
                        return
                initiate_local_video = False
                last_object_id = None
                return

        start_frame = data['playbackStartFrame']
        end_frame = data['playbackEndFrame']
        predictedLabel = data['class']
        event_class_confidence = data.get('class_confidence', None)
        sensorId = data['sensorId']
        nowStr = data['nowStr']
        detector_list = np.array(list(data['path_history']['detector']))
        class_list = np.array(list(data['path_history']['class']))
        _cs_list = data.get('path_history', {}).get('clip_subclass', [])
        clip_subclass_arr = np.array(_cs_list) if _cs_list else None
        # Pre-compute prompt frequency summary for overlay
        if _cs_list:
            from collections import Counter as _Counter
            _labels = []
            for _sub, _det, _cls in zip(_cs_list, detector_list, class_list):
                if _sub:
                    _labels.append(f'{_cls}/{_sub}')
                else:
                    _labels.append(f'{_cls}/YOLO' if 'YOLO' in str(_det) else str(_cls))
            _prompt_counts = _Counter(_labels)
            _total = sum(_prompt_counts.values())
            prompt_freq_lines = [f'{p}: {c}/{_total}' for p, c in _prompt_counts.most_common()]
        else:
            prompt_freq_lines = []
        _mc_list = data.get('path_history', {}).get('majority_class', [])
        majority_class_arr = np.array(_mc_list) if _mc_list else None
        _mconf_list = data.get('path_history', {}).get('majority_confidence', [])
        majority_conf_arr = np.array(_mconf_list, dtype=np.float64) if _mconf_list else None
        inference_frames_index = np.array(list(data['path_history']['inference_frames']))
        inference_frames_set = set(map(int, inference_frames_index.tolist()))
        live_anom = np.array(list(data.get('path_history', {}).get('live_novelty', [])), dtype=np.int32)
        poly_list = data.get("path_history", {}).get("polygon", [])
        live_score = np.array(list(data.get('path_history', {}).get('live_score', [])), dtype=np.float32)
        live_explanation_list = data.get('path_history', {}).get('live_explanation', [])
        bb_list = data.get('path_history', {}).get('bbox', [])  # [[x1,y1,x2,y2,fid], ...]
        reid_chain_trails = data.get('path_history', {}).get('reid_chain_trails', [])
        reid_chain_id = data.get('path_history', {}).get('reid_chain_id', None)
        # (_is_reid_event redirect already handled above, before field reads)

        _is_originator = False
        _all_chain_ids_cached = df.attrs.get('_all_chain_ids')
        if _all_chain_ids_cached is not None:
            _is_originator = float(last_object_id) in _all_chain_ids_cached
        _pi('originator_check')

        # Load re-ID event's per-frame live scores, filtered to current part
        reid_live_score_by_fid = {}   # {frameID: score}
        reid_live_alert_by_fid = {}   # {frameID: 0/1}
        reid_live_expl_by_fid = {}    # {frameID: text}
        if reid_chain_id is not None or _is_originator:
            _chain_id_for_lookup = reid_chain_id or last_object_id
            _reid_eid_local = None
            _chain_agg_map_live = df.attrs.get('_chain_to_agg_iloc')
            _obj_arr_live = df.attrs.get('_col_arr:Object ID')
            if _chain_agg_map_live is not None and _obj_arr_live is not None:
                _agg_iloc_live = _chain_agg_map_live.get(float(_chain_id_for_lookup))
                if _agg_iloc_live is not None:
                    _reid_eid_local = int(_obj_arr_live[_agg_iloc_live])
            elif 'Is ReID Event' in df.columns and 'ReID Chain' in df.columns:
                _reid_rows = df[(df['Is ReID Event'].fillna(0) == 1) &
                                (pd.to_numeric(df['ReID Chain'], errors='coerce') == float(_chain_id_for_lookup))]
                if len(_reid_rows) > 0:
                    _reid_eid_local = int(_reid_rows.iloc[0]['Object ID'])
            if _reid_eid_local is not None:
                _rj = json_path_for_id(_reid_eid_local)
                if _rj and os.path.exists(_rj):
                    try:
                        with open(_rj, 'r') as _rf:
                            _rd = json.load(_rf)
                        _rph = _rd.get('path_history', {})
                        _rfids = _rph.get('reid_frame_ids', [])
                        _rscores = _rph.get('reid_live_scores', [])
                        _ralerts = _rph.get('reid_live_alerts', [])
                        _rexpls = _rph.get('reid_live_explanations', [])
                        _rparts = _rph.get('reid_frame_part_ids', [])
                        # Only load frames where the active part matches current event
                        for _i, _fid in enumerate(_rfids):
                            _part_id = _rparts[_i] if _i < len(_rparts) else 0
                            if _part_id == last_object_id or not _rparts:
                                reid_live_score_by_fid[int(_fid)] = _rscores[_i] if _i < len(_rscores) else np.nan
                                reid_live_alert_by_fid[int(_fid)] = _ralerts[_i] if _i < len(_ralerts) else 0
                                reid_live_expl_by_fid[int(_fid)] = _rexpls[_i] if _i < len(_rexpls) else ''
                    except Exception:
                        pass
        _pi('reid_live_scores_load')

        # Save match info BEFORE sibling loading appends entries without metrics
        _reid_match_info = {}
        if reid_chain_trails:
            _reid_match_info = reid_chain_trails[-1]  # last entry has this event's match metrics

        # Load sibling/future chain events' trails for full chain context
        if reid_chain_id is not None or reid_chain_trails or _is_originator:
            # Resolve chain_id: JSON field > CSV ReID Chain column > own ID (originator)
            _chain_id = reid_chain_id
            if _chain_id is None and '_ReID_Chain_num' in df.columns:
                _oid_map_sib = df.attrs.get('_oid_to_iloc')
                _self_iloc_sib = _oid_map_sib.get(int(last_object_id)) if _oid_map_sib is not None else None
                if _self_iloc_sib is not None:
                    _csv_chain = df['_ReID_Chain_num'].to_numpy()[_self_iloc_sib]
                    if not (isinstance(_csv_chain, float) and np.isnan(_csv_chain)):
                        _chain_id = float(_csv_chain)
            if _chain_id is None:
                _chain_id = last_object_id  # originator — own ID is the chain_id
            if '_ReID_Chain_num' in df.columns:
                _chain_num_arr_s = df['_ReID_Chain_num'].to_numpy()
                _sib_mask = (_chain_num_arr_s == float(_chain_id))
                _chain_members = df.loc[_sib_mask, 'Object ID'].tolist()
                _chain_members.append(float(_chain_id))  # include originator
                for _mid in _chain_members:
                    _mid = int(_mid)
                    if _mid == last_object_id:
                        continue  # skip self (already have own trail as dynamic)
                    _mjp = json_path_for_id(_mid)
                    if _mjp and os.path.exists(_mjp):
                        try:
                            with open(_mjp, 'r') as _mf:
                                _md = json.load(_mf)
                            _mbb = _md.get('path_history', {}).get('bbox', [])
                            if _mbb:
                                # Check if this trail is already in reid_chain_trails
                                # Compare first+last bbox coordinates (tolerant of decimation)
                                _already = False
                                _m_first = _mbb[0][:4]
                                _m_last = _mbb[-1][:4]
                                for _existing in reid_chain_trails:
                                    _eb = _existing.get('bboxes', [])
                                    if _eb and len(_eb) >= 1:
                                        _e_first = _eb[0][:4]
                                        _e_last = _eb[-1][:4]
                                        if (abs(_e_first[0] - _m_first[0]) < 5 and
                                            abs(_e_first[1] - _m_first[1]) < 5 and
                                            abs(_e_last[0] - _m_last[0]) < 5 and
                                            abs(_e_last[1] - _m_last[1]) < 5):
                                            _already = True
                                            break
                                if not _already:
                                    reid_chain_trails.append({'bboxes': _mbb, 'gap_bbox': None})
                        except Exception:
                            pass
        _pi('chain_siblings_load')

        # Per-trail colors, sorted by Start Frame. Numpy-mask path so we don't
        # materialize full df rows (`df[bool_mask]` copies every column).
        _reid_trail_colors = None
        if reid_chain_trails and 'Start Frame' in df.columns:
            _color_chain_id = reid_chain_id or last_object_id
            if 'ReID Chain' in df.columns and '_ReID_Chain_num' in df.columns and '_OID_float' in df.columns:
                _tc_target = float(_color_chain_id)
                _tc_cn = df['_ReID_Chain_num'].to_numpy()
                _tc_of = df['_OID_float'].to_numpy()
                _tc_sel = (_tc_cn == _tc_target) | (_tc_of == _tc_target)
                if 'Is ReID Event' in df.columns:
                    _tc_ire = df['Is ReID Event'].to_numpy()
                    _tc_sel &= (_tc_ire != 1)
                _tc_idx = np.flatnonzero(_tc_sel)
                if _tc_idx.size > 0:
                    _tc_sf = df['Start Frame'].to_numpy()
                    _tc_oid = df['_OID_float'].to_numpy()
                    # Deduplicate by Object ID (keep first iloc for each oid)
                    _seen_oids = set()
                    _dedup_idx = []
                    for _ii in _tc_idx:
                        _oid_val = _tc_oid[_ii]
                        if _oid_val in _seen_oids:
                            continue
                        _seen_oids.add(_oid_val)
                        _dedup_idx.append(int(_ii))
                    # Sort deduplicated indices by Start Frame
                    _dedup_idx.sort(key=lambda _i: int(_tc_sf[_i]))
                    _sorted_sfs = [int(_tc_sf[_i]) for _i in _dedup_idx]
                else:
                    _sorted_sfs = []
                if _sorted_sfs:
                    def _sf_color_idx(first_fid):
                        """Find position in sorted member Start Frames closest to first_fid."""
                        best_i, best_d = 0, abs(_sorted_sfs[0] - first_fid)
                        for i, sf in enumerate(_sorted_sfs[1:], 1):
                            d = abs(sf - first_fid)
                            if d < best_d:
                                best_i, best_d = i, d
                        return best_i
                    _reid_trail_colors = []
                    for _part in reid_chain_trails:
                        _bbs = _part.get('bboxes', [])
                        _ffid = int(_bbs[0][4]) if _bbs and len(_bbs[0]) > 4 else 0
                        _ci = _sf_color_idx(_ffid)
                        _reid_trail_colors.append(display_utils.REID_PART_COLORS[_ci % len(display_utils.REID_PART_COLORS)])
                    # Main trail color (current event)
                    _own_sf = int(bb_list[0][4]) if bb_list and len(bb_list[0]) > 4 else 0
                    _reid_trail_colors.append(display_utils.REID_PART_COLORS[_sf_color_idx(_own_sf) % len(display_utils.REID_PART_COLORS)])
        _pi('trail_colors')

        # bbox may include registration frame (1 extra entry vs per-update arrays)
        _n_bb = len(bb_list)
        if _n_bb > 0 and _n_bb == len(poly_list) + 1:
            poly_list = [poly_list[0] if poly_list else ''] + list(poly_list)
            live_anom = np.concatenate([[0], live_anom]) if len(live_anom) else np.zeros(_n_bb, dtype=np.int32)
            live_score = np.concatenate([[np.nan], live_score]) if len(live_score) else np.full(_n_bb, np.nan, dtype=np.float32)
            live_explanation_list = [''] + list(live_explanation_list)
        assert len(bb_list) == len(live_score) == len(poly_list) == len(live_anom), \
            f"Frame-aligned arrays are not the same length! bb={len(bb_list)} score={len(live_score)} poly={len(poly_list)} anom={len(live_anom)}"

        # ----- expire only after last inference frame -----
        if inference_frames_index is not None and len(inference_frames_index) > 0:
            event_last_inf_fid = int(np.max(inference_frames_index))
        else:
            event_last_inf_fid = None

        past_last_inference = False
        last_inf.update({"detector": "", "class": "", "majority_class": "", "majority_confidence": np.nan, "last_fid": None, "clip_subclass": ""})
        # -----------------------------------------------

        event_lo = int(start_frame)
        event_hi = int(end_frame)

        # For chain events, use tight bbox boundaries to avoid overlap between clips
        _is_chain_event = bool(reid_chain_id is not None or _is_originator)
        if _is_chain_event and bb_list:
            _bbox_first_fid = int(bb_list[0][4])
            _bbox_last_fid = int(bb_list[-1][4])
            event_lo = _bbox_first_fid
            event_hi = _bbox_last_fid

        bb_by_fid = {}
        live_score_by_fid = {}
        poly_by_fid = {}
        live_anom_by_fid = {}
        live_expl_by_fid = {}

        for i, (x1, y1, x2, y2, fid) in enumerate(bb_list):
            fid = int(fid)

            # bbox
            bb_by_fid[fid] = (int(x1), int(y1), int(x2), int(y2))

            # live_score
            if i < len(live_score) and np.isfinite(live_score[i]):
                live_score_by_fid[fid] = float(live_score[i])

            # polygon
            if i < len(poly_list):
                poly_by_fid[fid] = str(poly_list[i]).strip()

            # live novelty
            if i < len(live_anom):
                live_anom_by_fid[fid] = int(live_anom[i])

            # live explanation
            if i < len(live_explanation_list) and live_explanation_list[i]:
                live_expl_by_fid[fid] = str(live_explanation_list[i])

        # reset trajectory for this event
        path_mapping = {}

        BB_color = colors.get(predictedLabel, (0, 255, 0))

        path_color = (255, 0, 255)
        _pi('bb_by_fid_loop')

        # --------- Open VIRTUAL capture (multi-clip) ----------
        clip_ids_for_event = _get_event_clip_ids(df, objectID=last_object_id, fallback_clip_id=last_object_id)
        _pi('get_clip_ids')

        # LocalCap becomes VirtualClipCapture instead of cv.VideoCapture
        LocalCap = VirtualClipCapture(VIDEO_DIR, clip_ids_for_event)
        if not LocalCap.isOpened():
            playing_local_video = False
            LocalCap = None
            print(f'[PLAY_INIT FAIL] VirtualClipCapture not opened for clips={clip_ids_for_event}')
            return
        _pi('VirtualClipCapture_init')

        fps = LocalCap.get_fps(default=25.0)
        target_ms = 1000.0 / max(fps, 1e-6)

        # Seek to the FIRST frame of this event (global frame id)
        LocalCap.seek_global(event_lo)
        _pi('seek_global')

        # Read first frame for window sizing (IMPORTANT: keep fid consistent)
        fid_before = LocalCap.tell_global()
        ret, LocalFrame = LocalCap.read()
        if not ret or LocalFrame is None:
            # Retry: re-seek and read once more
            LocalCap.seek_global(event_lo)
            fid_before = LocalCap.tell_global()
            ret, LocalFrame = LocalCap.read()
        if not ret or LocalFrame is None:
            print(f"[LOCAL INIT FAIL] first read failed for event={last_object_id}", flush=True)
            playing_local_video = False
            LocalCap.release()
            LocalCap = None
            initiate_local_video = False
            last_object_id = None
            return
        _pi('first_read')
        localframeID = fid_before

        # org_frame_shape is (H,W) of ORIGINAL/WORKING coords saved in json
        src_h, src_w = int(org_frame_shape[0]), int(org_frame_shape[1])
        dst_h, dst_w = LocalFrame.shape[:2]

        # scale all bboxes once for this playback window size
        bb_by_fid_scaled = {}
        for fid_, (x1_, y1_, x2_, y2_) in bb_by_fid.items():
            bb_by_fid_scaled[fid_] = scale_xyxy(x1_, y1_, x2_, y2_, (src_w, src_h), (dst_w, dst_h))

        bb_by_fid = bb_by_fid_scaled
        _pi('scale_bboxes')

        # Scale reid_chain_trails from source to display resolution
        if reid_chain_trails and (src_w != dst_w or src_h != dst_h):
            scaled_trails = []
            for part in reid_chain_trails:
                sp = {}
                bbs = part.get('bboxes', [])
                if bbs:
                    sp['bboxes'] = [
                        list(scale_xyxy(int(b[0]), int(b[1]), int(b[2]), int(b[3]),
                                        (src_w, src_h), (dst_w, dst_h))) + list(b[4:])
                        for b in bbs
                    ]
                else:
                    sp['bboxes'] = []
                gb = part.get('gap_bbox')
                if gb:
                    sx1, sy1, sx2, sy2 = scale_xyxy(int(gb[0]), int(gb[1]), int(gb[2]), int(gb[3]),
                                                     (src_w, src_h), (dst_w, dst_h))
                    sp['gap_bbox'] = [sx1, sy1, sx2, sy2] + list(gb[4:])
                else:
                    sp['gap_bbox'] = None
                # Preserve match metrics
                for _mk in ('similarity', 'distance', 'gap_seconds'):
                    if _mk in part:
                        sp[_mk] = part[_mk]
                scaled_trails.append(sp)
            reid_chain_trails = scaled_trails
        _pi('scale_trails')

        # Prepare window
        local_video_window_name = 'Local Event'
        cv.namedWindow(local_video_window_name, cv.WINDOW_NORMAL)
        local_event_window_created = True
        _local_event_title = f'ID {last_object_id}  |  Ended Score {last_object_score}'
        cv.setWindowTitle(local_video_window_name, _local_event_title)
        H, W = LocalFrame.shape[:2]
        cv.resizeWindow(local_video_window_name, W, H)
        cv.imshow(local_video_window_name, LocalFrame)
        mx, my = pyautogui.position()

        if _thumb_initialized:
            cv.destroyWindow(THUMB_WIN_TITLE)
            _thumb_initialized = False
            _thumb_rect = None
        _playback_displaced = False
        _pi('window_create')

        # Build info lines for the prompts window
        # Structure: local event header + score, prompts, separator, re-ID chain info
        _local_info_lines = []
        _reid_info_lines = []
        if reid_chain_id is not None or _is_originator:
            _chain_id = reid_chain_id or last_object_id
            _chain = _get_chain_members_ordered(last_object_id)
            _part_num = _chain.index(float(last_object_id)) + 1 if _chain and float(last_object_id) in _chain else 0
            _total_parts = len(_chain) if _chain else 0

            # --- Local event info ---
            # Read individual cells via cached column arrays + `_oid_to_iloc`
            # rather than `df.iloc[i]`, which would allocate a full Series copy
            # and dominate init cost.
            _local_info_lines.append(f'ID {last_object_id}')
            _oid_map = df.attrs.get('_oid_to_iloc')
            _score_arr = df.attrs.get('_col_arr:Score')
            _novend_arr = df.attrs.get('_col_arr:Is Novelty (ended)')
            _novlive_arr = df.attrs.get('_col_arr:Is Novelty (live)')
            _obj_arr = df.attrs.get('_col_arr:Object ID')
            _chain_agg_map = df.attrs.get('_chain_to_agg_iloc')

            _self_iloc = _oid_map.get(int(last_object_id)) if _oid_map is not None else None
            if _self_iloc is not None:
                _local_score = _score_arr[_self_iloc] if _score_arr is not None else None
                _local_score_str = f'{float(_local_score):.3f}' if pd.notna(_local_score) else '?'
                _local_alerted = False
                if _novend_arr is not None and _novend_arr[_self_iloc] == 1:
                    _local_alerted = True
                elif _novlive_arr is not None and _novlive_arr[_self_iloc] == 1:
                    _local_alerted = True
                _local_info_lines.append(f'End Score: {_local_score_str}  {"ALERTED" if _local_alerted else ""}')

            # --- Re-ID chain info ---
            _reid_eid = None
            _agg_iloc = None
            if _chain_agg_map is not None:
                _agg_iloc = _chain_agg_map.get(float(_chain_id))
                if _agg_iloc is not None and _obj_arr is not None:
                    _reid_eid = int(_obj_arr[_agg_iloc])
            # Fall back to the O(N) filter only if the cache was never built.
            # If the cache IS populated but this chain has no aggregator row,
            # the fallback would just waste work returning empty.
            if _reid_eid is None and _chain_agg_map is None and 'Is ReID Event' in df.columns and 'ReID Chain' in df.columns:
                _reid_rows = df[(df['Is ReID Event'].fillna(0) == 1) &
                                (pd.to_numeric(df['ReID Chain'], errors='coerce') == float(_chain_id))]
                if len(_reid_rows) > 0:
                    _reid_eid = int(_reid_rows.iloc[0]['Object ID'])

            _eid_str = f'ReID {int(_chain_id)}'

            _reid_score_str = '?'
            _reid_alerted = False
            if _reid_eid is not None:
                _rr_iloc = _agg_iloc if _agg_iloc is not None else (_oid_map.get(int(_reid_eid)) if _oid_map is not None else None)
                if _rr_iloc is not None:
                    _rs = _score_arr[_rr_iloc] if _score_arr is not None else None
                    _reid_score_str = f'{float(_rs):.3f}' if pd.notna(_rs) else '?'
                    if _novend_arr is not None and _novend_arr[_rr_iloc] == 1:
                        _reid_alerted = True
                    elif _novlive_arr is not None and _novlive_arr[_rr_iloc] == 1:
                        _reid_alerted = True
                    # Cache the static reid display fields ONCE at init. The
                    # per-frame render path reads from `_reid_display_cache`;
                    # the old inline df filter was hit every frame and dropped
                    # chain playback to single-digit FPS.
                    _pc_arr = df.attrs.get('_col_arr:Predicted Class')
                    _cc_arr = df.attrs.get('_col_arr:Class Confidence')
                    _pc_val = _pc_arr[_rr_iloc] if _pc_arr is not None else None
                    _cc_val = _cc_arr[_rr_iloc] if _cc_arr is not None else None
                    _reid_display_cache = {
                        'class': str(_pc_val) if _pc_val is not None else '',
                        'conf': float(_cc_val) if _cc_val is not None and pd.notna(_cc_val) else 0.0,
                    }

            _reid_info_lines.append(f'{_eid_str}  (part {_part_num}/{_total_parts})')
            _reid_info_lines.append(f'End Score: {_reid_score_str}  {"ALERTED" if _reid_alerted else ""}')

            if _part_num > 1:
                _sim = _reid_match_info.get('similarity')
                _dist = _reid_match_info.get('distance')
                _gap = _reid_match_info.get('gap_seconds')
                _sim_str = f'{float(_sim):.2f}' if _sim is not None else '?'
                _dist_str = f'{float(_dist):.0f}' if _dist is not None else '?'
                _gap_str = f'{float(_gap):.1f}' if _gap is not None else '?'
                _reid_info_lines.append(f'Gap: {_gap_str}s  Sim: {_sim_str}  Dist: {_dist_str}px')

        # --- Combine: local header, prompts, separator, re-ID chain ---
        _NOTE_WIN = 'Prompts'
        _combined_lines = []
        if _local_info_lines:
            _combined_lines.extend(_local_info_lines)
        if prompt_freq_lines:
            _combined_lines.extend(prompt_freq_lines)
        if _reid_info_lines:
            if _combined_lines:
                _combined_lines.append('')  # separator
            _combined_lines.extend(_reid_info_lines)

        _pi('prompts_text_build')

        if _combined_lines:
            _note_font = cv.FONT_HERSHEY_SIMPLEX
            _note_scale = 0.38
            _note_thick = 1
            _note_pad = 8
            _note_lh = 18
            _note_border = 2
            _note_bg = (200, 240, 255)     # warm cream (BGR)
            _note_border_color = (140, 190, 200)  # muted tan (BGR)
            _note_fg = (0, 0, 0)           # black text

            max_tw = 0
            for ln in _combined_lines:
                (tw, _), _ = cv.getTextSize(ln, _note_font, _note_scale, _note_thick)
                max_tw = max(max_tw, tw)

            note_w = max_tw + _note_pad * 2 + _note_border * 2
            note_h = len(_combined_lines) * _note_lh + _note_pad * 2 + _note_border * 2
            note_img = np.full((note_h, note_w, 3), _note_border_color, dtype=np.uint8)
            # fill inner area with bg color
            note_img[_note_border:note_h - _note_border,
                     _note_border:note_w - _note_border] = _note_bg

            _reid_header_line = len(prompt_freq_lines) + (1 if prompt_freq_lines and _reid_info_lines else 0)
            for i, ln in enumerate(_combined_lines):
                x_pos = _note_border + _note_pad
                y_pos = _note_border + _note_pad + (i + 1) * _note_lh - 4
                cv.putText(note_img, ln, (x_pos, y_pos),
                           _note_font, _note_scale, _note_fg, _note_thick, cv.LINE_AA)

            # Place video + prompts as one rect so the anchor flips the
            # whole block to the other side if the combined width won't
            # fit — otherwise the prompts would clamp on top of the video.
            _combined_w = W + 10 + note_w
            _combined_h = max(H, note_h)
            _combined_x, _combined_y, _playback_displaced = _popup_anchor(
                _combined_w, _combined_h, mx, my, prefer='right')
            if _playback_displaced:
                _local_vid_x = _combined_x + _combined_w - W
                _note_x = _combined_x
            else:
                _local_vid_x = _combined_x
                _note_x = _combined_x + W + 10
            _local_vid_y = _combined_y
            _note_y = _combined_y
            cv.moveWindow(local_video_window_name, _local_vid_x, _local_vid_y)
            cv.namedWindow(_NOTE_WIN, cv.WINDOW_AUTOSIZE)
            cv.imshow(_NOTE_WIN, note_img)
            cv.moveWindow(_NOTE_WIN, _note_x, _note_y)
            _popup_rect = (_combined_x, _combined_y, _combined_w, _combined_h)
        else:
            _local_vid_x, _local_vid_y, _playback_displaced = _popup_anchor(
                W, H, mx, my, prefer='right')
            cv.moveWindow(local_video_window_name, _local_vid_x, _local_vid_y)
            _popup_rect = (_local_vid_x, _local_vid_y, W, H)
            try:
                cv.destroyWindow(_NOTE_WIN)
            except cv.error:
                pass

        _local_fps_last_t = time.perf_counter()
        _local_fps_frames = 0
        _local_fps_value = 0.0

        playing_local_video = True
        last_frame = LocalFrame.copy()
        if not _reid_chain_navigating:
            pause_local_video = False
        _reid_chain_navigating = False
        frame_step = False
        initiate_local_video = False

        # If navigating backward in chain, start at last frame of this event
        # and pre-populate path_mapping so the full trail is visible immediately
        if _reid_chain_start_at_end:
            _reid_chain_start_at_end = False
            LocalCap.seek_global(event_hi)
            localframeID = event_hi - 1
            # Pre-populate trail from all bbox positions
            for _fid, _bb in bb_by_fid.items():
                _cx = (_bb[0] + _bb[2]) // 2
                _cy = (_bb[1] + _bb[3]) // 2
                path_mapping[_fid] = (_cx, _cy)

        # Ensure at least one frame is displayed when chain-navigating while paused
        if pause_local_video:
            frame_step = True

        _raise_pending = True

        try:
            win_x, win_y, win_w, win_h = get_window_rect(main_win_title)
        except Exception:
            pass
        _pi('get_window_rect')
        if _PLAY_PERF:
            _total_ms = (time.perf_counter() - _play_perf_t0) * 1000.0
            _chain_tag = 'chain' if (reid_chain_id is not None or _is_originator) else 'non-chain'
            _phase_str = ' '.join(f'{k}={v:.0f}' for k, v in _play_perf.items())
            print(f'[PLAY_PERF {_chain_tag} oid={last_object_id}] total={_total_ms:.0f}ms | {_phase_str}', flush=True)
        # ------------------------------------------------------

    if not playing_local_video or LocalCap is None:
        return

    t_loop0 = time.perf_counter()

    if SHOW_LOCAL_FPS and playing_local_video:
        _local_fps_frames += 1
        now_t = time.perf_counter()
        dt = now_t - _local_fps_last_t
        if dt >= 0.5:  # update twice per second
            _local_fps_value = _local_fps_frames / dt
            _local_fps_frames = 0
            _local_fps_last_t = now_t

    # Stop if mouse leaves the *image area* of the main window — not the full
    # window rect. Anything wider (sidebar panel, trackbar strip, or the
    # floating 'Local Event' window positioned over main) would otherwise
    # leave playback running forever, because draw_roi's MOUSEMOVE hover
    # check doesn't fire in those regions.
    # Also stop if cursor lands ON the popup itself: a fast cursor move can
    # overshoot onto the popup, and when the popup was clamped to overlap
    # the main image rect the "exited image area" check would otherwise keep
    # firing True and leave playback running.
    if win_w > 1 and win_h > 1 and display_width and display_height:
        _vid_w = int(display_width * zoom / 100)
        _vid_h = int(display_height * zoom / 100)
        _tb_h = max(0, win_h - _vid_h)
        if not is_mouse_in_window(win_x, win_y + _tb_h, _vid_w, _vid_h):
            stop_local_video = True
        elif _popup_rect is not None and is_mouse_in_window(*_popup_rect):
            stop_local_video = True
        elif _thumb_rect is not None and is_mouse_in_window(*_thumb_rect):
            stop_local_video = True

    if not pause_local_video or frame_step:
        fid_before = LocalCap.tell_global()

        # fid_before is "next to read" position.
        # If we're about to read outside the event, wrap to event_lo.
        if event_lo is not None and event_hi is not None:
            if fid_before is None:
                fid_before = event_lo
                LocalCap.seek_global(event_lo)
                _sync_last_inf_cache_to_fid(event_lo)
            elif fid_before > event_hi:
                _chain = _get_chain_members_ordered(last_object_id)
                if _chain:
                    _idx = _chain.index(float(last_object_id)) if float(last_object_id) in _chain else -1
                    if _idx >= 0:
                        _next_idx = (_idx + 1) % len(_chain)
                        _next_id = int(_chain[_next_idx])
                        last_object_id = _next_id
                        stop_local_video = False
                        initiate_local_video = True
                        _reid_chain_navigating = True
                        return
                LocalCap.seek_global(event_lo)
                fid_before = event_lo
                _sync_last_inf_cache_to_fid(event_lo)
            elif fid_before < event_lo:
                LocalCap.seek_global(event_lo)
                fid_before = event_lo
                _sync_last_inf_cache_to_fid(event_lo)


        ret, LocalFrame = LocalCap.read()
        if ret:
            localframeID = fid_before
    else:
        ret = False

    # Teardown
    if stop_local_video:
        playing_local_video = False
        pause_local_video = False
        LocalCap.release()
        if local_event_window_created:
            cv.destroyWindow(local_video_window_name)
            local_event_window_created = False
        if _thumb_initialized:
            cv.destroyWindow(THUMB_WIN_TITLE)
            _thumb_initialized = False
        _playback_displaced = False
        _popup_rect = None
        _thumb_rect = None
        try:
            cv.destroyWindow('Prompts')
        except cv.error:
            pass
        _reid_display_cache = None
        return

    # Process frame
    if ret:
        last_frame = LocalFrame.copy()

        x1 = y1 = x2 = y2 = None
        if localframeID in bb_by_fid:
            x1, y1, x2, y2 = bb_by_fid[localframeID]

        # ---- update trajectory + draw via drawBBonFrame (pipeline-identical) ----
        _reid_fid_score = None
        _reid_fid_alert = False
        _reid_fid_expl = ''
        _reid_novelty = False

        if x1 is not None:
            cx = (x1 + x2) // 2
            cy = (y1 + y2) // 2
            path_mapping[localframeID] = (cx, cy)

            # If you rewound/jumped, prune future points
            for fid_rm in list(path_mapping.keys()):
                if fid_rm > localframeID:
                    del path_mapping[fid_rm]

            fid = int(localframeID)
            is_live_anom = int(live_anom_by_fid.get(fid, 0)) == 1

            # Update inference cache on actual inference frames
            if inference_frames_index is not None and fid in inference_frames_set:
                dets = detector_list[inference_frames_index == fid]
                cls = class_list[inference_frames_index == fid]
                if len(dets) > 0: last_inf["detector"] = dets[0]
                if len(cls) > 0: last_inf["class"] = cls[0]
                last_inf["last_fid"] = fid
                if majority_class_arr is not None:
                    mc = majority_class_arr[inference_frames_index == fid]
                    if len(mc) > 0: last_inf["majority_class"] = mc[0]
                if majority_conf_arr is not None:
                    mconf = majority_conf_arr[inference_frames_index == fid]
                    if len(mconf) > 0: last_inf["majority_confidence"] = float(mconf[0])
                if clip_subclass_arr is not None:
                    sc = clip_subclass_arr[inference_frames_index == fid]
                    if len(sc) > 0: last_inf["clip_subclass"] = sc[0]

            if event_last_inf_fid is not None and fid >= event_last_inf_fid:
                past_last_inference = True

            # Expire ONLY AFTER last inference (not between inference frames)
            if past_last_inference:
                if last_inf["last_fid"] is None or (fid - last_inf["last_fid"]) > INF_TTL_FRAMES:
                    last_inf.update({"detector": "", "class": "", "majority_class": "", "majority_confidence": np.nan, "last_fid": None, "clip_subclass": ""})

            # Re-ID live score lookup for current frame
            if reid_live_score_by_fid:
                _matching_fids = [f for f in reid_live_score_by_fid if f <= fid]
                if _matching_fids:
                    _nearest = max(_matching_fids)
                    _reid_fid_score = reid_live_score_by_fid.get(_nearest)
                    _reid_fid_alert = reid_live_alert_by_fid.get(_nearest, 0) == 1
                    _reid_fid_expl = reid_live_expl_by_fid.get(_nearest, '')
            _reid_novelty = _reid_fid_alert and (not last_inf.get("class") or last_inf.get("class") != 'Background')

            # --- Build text lines (pipeline order: index 0 = nearest BB) ---
            # Show re-ID display for entire chain trajectory (all parts)
            _is_chain_playback = reid_chain_id is not None or _is_originator
            if _is_chain_playback:
                # Re-ID class/confidence are static for one playback — MUST be
                # read from `_reid_display_cache` populated at init time. An
                # earlier version re-queried df every frame and the filter cost
                # collapsed the frame loop.
                _reid_class = _reid_display_cache.get('class', '') if _reid_display_cache else ''
                _reid_conf = _reid_display_cache.get('conf', 0.0) if _reid_display_cache else 0.0

                current_class = last_inf["majority_class"] or last_inf["class"] or _reid_class
                tracker_text = []
                # Line 0: per-frame majority class + confidence (like normal path)
                if current_class:
                    mconf = last_inf.get("majority_confidence", np.nan)
                    if np.isfinite(mconf):
                        cls_line = f'{current_class} ({mconf:.2f})'
                    else:
                        cls_line = f'{current_class} ({_reid_conf:.2f})' if _reid_class else current_class
                    tracker_text.append(cls_line)
                # Line 1: detector method (same as normal path / pipeline)
                if last_inf["detector"]:
                    tracker_text.append(last_inf["detector"])
                poly = poly_by_fid.get(fid, "")
                _score_str = f'{_reid_fid_score:.2f}' if (_reid_fid_score is not None and np.isfinite(_reid_fid_score)) else ''
                if poly:
                    tracker_text.append(f'{poly} ({_score_str})' if _score_str else f'{poly}')
                _cid_display = reid_chain_id or last_object_id
                _id_label = f'ReID {int(_cid_display)} (ID {last_object_id})'
                tracker_text.append(_id_label)
            else:
                # Normal standalone display
                current_class = last_inf["majority_class"] or last_inf["class"]
                tracker_text = []

                # Line 0: class + confidence + [clip subclass]
                if current_class:
                    mconf = last_inf.get("majority_confidence", np.nan)
                    if np.isfinite(mconf):
                        cls_line = f'{current_class} ({mconf:.2f})'
                    else:
                        cls_line = current_class
                    sub = last_inf.get("clip_subclass", "")
                    if sub:
                        cls_line += f' [{sub}]'
                    tracker_text.append(cls_line)

                # Line 1: detector method
                if last_inf["detector"]:
                    tracker_text.append(last_inf["detector"])

                # Line 2: polygon + novelty score
                poly = poly_by_fid.get(fid, "")
                ls = live_score_by_fid.get(fid, np.nan)
                if poly:
                    tracker_text.append(f'{poly} ({ls:.2f})')

                # Line 3: object ID
                tracker_text.append(f'ID {last_object_id}')

            if not tracker_text:
                tracker_text = ['']

            # Red novelty explanation — use re-ID explanation during chain playback
            if _is_chain_playback:
                expl_text = _reid_fid_expl if _reid_fid_alert else ''
                _show_expl = _reid_fid_alert and current_class != 'Background'
            else:
                expl_text = live_expl_by_fid.get(fid, "")
                _show_expl = bool(expl_text) and is_live_anom and current_class != 'Background'
            if SHOW_EXPLAIN_ANOMALY and _show_expl and expl_text:
                reason = expl_text.split(" -- ", 1)[1] if " -- " in expl_text else expl_text
                _WRAP = 40
                words = reason.split()
                reason_lines, _cur = [], ""
                for _w in words:
                    if _cur and len(_cur) + 1 + len(_w) > _WRAP:
                        reason_lines.append(_cur)
                        _cur = _w
                    else:
                        _cur = f"{_cur} {_w}" if _cur else _w
                if _cur:
                    reason_lines.append(_cur)
                if current_class and current_class != 'Unknown' and tracker_text:
                    reading = [f"{tracker_text[0]} {reason_lines[0]}"]
                    reading.extend(reason_lines[1:])
                    reading.reverse()
                    tracker_text[0:1] = [[(ln, (0, 0, 255), 0.40)] for ln in reading]
                else:
                    if reason_lines:
                        reason_lines[0] = reason_lines[0][:1].upper() + reason_lines[0][1:]
                    reason_lines.reverse()
                    tracker_text[0:0] = [[(ln, (0, 0, 255), 0.40)] for ln in reason_lines]

            # (re-ID score lookup already done above before BB text building)

            # BB color from per-frame class (changes as classification evolves)
            color = colors.get(current_class, BB_color) if current_class else BB_color

            # Build bboxList for trajectory drawing
            ids_sorted = sorted(path_mapping.keys())
            bboxList_for_draw = [
                [bb_by_fid[fk][0], bb_by_fid[fk][1], bb_by_fid[fk][2], bb_by_fid[fk][3], fk]
                for fk in ids_sorted if fk in bb_by_fid
            ]

            clip_h, clip_w = last_frame.shape[:2]
            display_utils.drawBBonFrame(
                last_frame, [x1, y1, x2, y2, fid], color, tracker_text,
                margin=0,
                crop=(0, 0, clip_w, clip_h),
                display_width=clip_w,
                bboxList=bboxList_for_draw,
                novelty_outline=((_reid_novelty if _is_chain_playback else is_live_anom) and current_class != 'Background'),
                reid_chain_trails=reid_chain_trails,
                reid_trail_colors=_reid_trail_colors,
            )

        if last_object_id is not None:
            # --- Thumb from Images/ if exists; else fallback to crop ---
            try:
                # If bbox missing this frame: DO NOT close the window.
                # Just keep showing the last cached thumb (if any).
                if x1 is None:
                    if _thumb_initialized and latest_thumb_img is not None:
                        show_thumb_window(latest_thumb_img)
                    # Important: do NOT reset latest_thumb_* here
                else:
                    # Need a new thumb only if event/frame/sensor changed
                    need_new = (
                            latest_thumb_event_id != last_object_id or
                            latest_thumb_fid != localframeID or
                            latest_thumb_sensor_id != sensorId or
                            latest_thumb_img is None
                    )

                    if need_new:
                        img = None

                        # 1) Try disk thumbs (EXACT match recommended)
                        if USE_IMAGES_THUMBS:
                            img = get_thumb_from_images(
                                int(last_object_id),
                                int(localframeID),
                                out_size=THUMB_SIZE
                            )

                        # 2) Fallback: crop from current frame
                        if img is None:
                            bbox = (x1, y1, x2, y2)
                            img = _safe_crop_thumb_from_frame(
                                LocalFrame if ret else None,
                                bbox,
                                out_size=THUMB_SIZE,
                                pad=3
                            )

                        # If we got a new image, show it and update cache.
                        # If not, keep the last image (don't close window).
                        if img is not None:
                            show_thumb_window(img)
                            latest_thumb_img = img
                            latest_thumb_event_id = last_object_id
                            latest_thumb_fid = localframeID
                            latest_thumb_sensor_id = sensorId
                        else:
                            # no new thumb -> keep showing previous one (if any)
                            if _thumb_initialized and latest_thumb_img is not None:
                                show_thumb_window(latest_thumb_img)

                    else:
                        # No need to refresh; optionally keep the window alive
                        if _thumb_initialized and latest_thumb_img is not None:
                            show_thumb_window(latest_thumb_img)

            except Exception:
                # Don't close window on occasional errors; keep last thumb if possible
                if _thumb_initialized and latest_thumb_img is not None:
                    show_thumb_window(latest_thumb_img)
                # Do NOT reset latest_thumb_* here

        # Overlay info
        sv = 22

        draw_text_bg(
            last_frame,
            nowStr,
            (7, sv * 1),
            cv.FONT_HERSHEY_SIMPLEX,
            0.5,
            (100, 255, 0),
            alpha=0.5
        )

        draw_text_bg(
            last_frame,
            f"Frame: {localframeID}",
            (7, sv * 2),
            cv.FONT_HERSHEY_SIMPLEX,
            0.5,
            (100, 255, 0),
            alpha=0.5
        )

        if SHOW_LOCAL_FPS and not pause_local_video:
            draw_text_bg(
                last_frame,
                f"FPS: {_local_fps_value:.0f}",
                (7, sv * 3),  # below your other 2 lines
                cv.FONT_HERSHEY_SIMPLEX,
                0.5,
                (100, 255, 0),
                alpha=0.5
            )

        cv.imshow(local_video_window_name, last_frame)

        if _raise_pending:
            cv.waitKey(1)  # pump so window is mapped
            _raise_windows_by_name(_local_event_title, 'Prompts')
            _raise_pending = False

        frame_step = False

    else:
        # Read failed — show last good frame if available
        if last_frame is not None:
            cv.imshow(local_video_window_name, last_frame)
        # End‐of‐video: auto‐loop forward
        if not pause_local_video:
            lo, hi = event_lo, event_hi
            LocalCap.seek_global(lo)
            localframeID = lo - 1
            path_mapping.clear()
            past_last_inference = False
            last_inf.update({"detector": "", "class": "", "majority_class": "", "majority_confidence": np.nan, "last_fid": None, "clip_subclass": ""})

        frame_step = False

    # Handle keys & mouse wheel
    elapsed_ms = (time.perf_counter() - t_loop0) * 1000.0
    wait_ms = 1 if pause_local_video else max(1, int(target_ms - elapsed_ms))
    # wait_ms = 15
    key = cv.waitKeyEx(wait_ms) & 0xFF

    if key == 27:  # Esc
        stop_local_video = True

    elif chr(key) in label_mapping:
        stop_local_video = True
        localVideoLabel = key

    elif key == 32:  # Space = pause/resume
        pause_local_video = not pause_local_video

    elif key == ord('f'):  # Find similar events to this one
        # Keep ID search lit through the overlay — the main loop snapshots
        # `event_ids_filter` to `_f_prev_filter` and restores it on 'f'-off,
        # so leaving the button on means the original ID filter comes back
        # cleanly when the user toggles the find-similar overlay off.
        if _reid_finder._loaded and last_object_id is not None:
            _find_similar_pending_oid = int(last_object_id)
            stop_local_video = True

    # Mouse wheel forward  (EVENT-BOUNDED)
    elif pause_local_video and (key == 83 or mouse_wheel_search == -1):
        if key == 83:
            mousewheel_step_size = 1
        mouse_wheel_search = 0
        frame_step = True

        lo, hi = event_lo, event_hi

        # Jump forward by N frames from the CURRENT displayed frame
        target = localframeID + mousewheel_step_size

        # At end of event: jump to next chain event, or wrap to first
        if target > hi:
            _chain = _get_chain_members_ordered(last_object_id)
            if _chain:
                _idx = _chain.index(float(last_object_id)) if float(last_object_id) in _chain else -1
                if _idx >= 0:
                    if localframeID >= hi:
                        # Already at the end — chain nav to next member
                        _next_idx = (_idx + 1) % len(_chain)
                        _next_id = int(_chain[_next_idx])
                        last_object_id = _next_id
                        stop_local_video = False
                        initiate_local_video = True
                        _reid_chain_navigating = True
                        return
                    else:
                        # Overshoot — clamp to end instead of jumping
                        target = hi
            if target > hi:
                target = lo  # non-chain wrap

        # Clamp just in case (safety)
        if target < lo:
            target = lo

        LocalCap.seek_global(target)

        # Next read will display 'target'
        localframeID = target - 1
        prune_path_after_seek(path_mapping, localframeID)
        _sync_last_inf_cache_to_fid(target)

    # Mouse wheel backward (EVENT-BOUNDED)
    elif pause_local_video and (key == 81 or mouse_wheel_search == 1):
        if key == 81:
            mousewheel_step_size = 1
        mouse_wheel_search = 0
        frame_step = True

        lo, hi = event_lo, event_hi

        # Jump backward from the CURRENT displayed frame
        target = localframeID - mousewheel_step_size

        # At start of event: jump to previous chain event, or wrap to last
        if target < lo:
            _chain = _get_chain_members_ordered(last_object_id)
            if _chain:
                _idx = _chain.index(float(last_object_id)) if float(last_object_id) in _chain else -1
                if _idx >= 0:
                    if localframeID <= lo:
                        # Already at the start — chain nav to previous member
                        _prev_idx = (_idx - 1) % len(_chain)
                        _prev_id = int(_chain[_prev_idx])
                        last_object_id = _prev_id
                        stop_local_video = False
                        initiate_local_video = True
                        _reid_chain_navigating = True
                        _reid_chain_start_at_end = True
                        return
                    else:
                        # Overshoot — clamp to start instead of jumping
                        target = lo
            if target < lo:
                target = hi  # non-chain wrap

        # Clamp just in case (safety)
        if target > hi:
            target = hi

        LocalCap.seek_global(target)

        # Next read will display 'target'
        localframeID = target - 1
        prune_path_after_seek(path_mapping, localframeID)
        _sync_last_inf_cache_to_fid(target)


def display_report_on_image(report):
    img_height = 300
    img_width = 600
    image = np.ones((img_height, img_width, 3), dtype=np.uint8) * 0

    report_lines = report.split('\n')
    word_rows = [line.split() for line in report_lines if line.strip()]
    word_rows[0].insert(0, "")
    word_rows[-3] = [word_rows[-3][0]] + ['', ''] + word_rows[-3][1:]
    word_rows[-2] = [' '.join(word_rows[-2][:2])] + word_rows[-2][2:]
    word_rows[-1] = [' '.join(word_rows[-1][:2])] + word_rows[-1][2:]
    word_rows.insert(-3, [''])

    num_columns = max(len(row) for row in word_rows)
    num_rows = len(word_rows)
    grid_width = 600
    grid_height = 250
    cell_width = grid_width // num_columns
    cell_height = grid_height // num_rows
    start_x = (img_width - grid_width) // 2
    start_y = (img_height - grid_height) // 2

    for i, row in enumerate(word_rows):
        for j, word in enumerate(row):
            (w, h), baseline = cv.getTextSize(word, cv.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            x_center = start_x + j * cell_width + (cell_width - w) // 2
            y_center = start_y + i * cell_height + (cell_height + h) // 2
            cv.putText(image, word, (x_center, y_center), cv.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv.LINE_AA)

    cv.imshow('Classification Report', image)

    global REPORT_WINDOW_OPEN
    REPORT_WINDOW_OPEN = True


def calcClassificationReport(temp_df):

    global SHOW_REPORT
    if not SHOW_REPORT:
        return

    # temp_df = temp_df[~temp_df['Predicted Class'].isna()]
    temp_df = temp_df[~temp_df['User Class'].isna()]
    temp_df = temp_df[temp_df['User Class'] != 'Ambiguous']
    # Exclude re-ID events from classification report
    if 'Is ReID Event' in temp_df.columns:
        temp_df = temp_df[temp_df['Is ReID Event'].fillna(0) != 1]

    temp_df['Predicted Class'] = temp_df['Predicted Class'].fillna('VMD')
    temp_df.loc[(temp_df['Predicted Class'] == 'VMD') & (temp_df['User Class'] != 'Background'), 'User Class'] = 'VMD'

    conditions = [(~((temp_df['cX'] >= x1) & (temp_df['cX'] <= x2) &
                     (temp_df['cY'] >= y1) & (temp_df['cY'] <= y2)))
                  for (x1, y1, x2, y2) in ignore_rectangles]

    if conditions:
        # Combine all rectangle conditions with a logical AND
        final_condition = pd.concat(conditions, axis=1).all(axis=1)

        # Apply the condition to filter the DataFrame
        temp_df = temp_df[final_condition]

    y_true = temp_df['User Class']
    y_pred = temp_df['Predicted Class']

    if len(y_true) == 0:
        return

    # Get all unique classes except 'VMD'
    unique_classes = [cls for cls in sorted(set(y_true).union(set(y_pred))) if cls != 'VMD']
    # Add 'VMD' as the last class
    if 'VMD' in y_true.values or 'VMD' in y_pred.values:
        unique_classes.append('VMD')

    # Generate the classification report with the custom class order
    report = classification_report(y_true, y_pred, labels=unique_classes, zero_division=0)

    display_report_on_image(report)


_DEFAULT_DOT_COLOR = (0, 255, 0)
# np.unique can't sort arrays that contain pd.NA (StringDtype missing marker)
# because NA's truthiness raises. Substitute this sentinel first.
_NA_SENTINEL = '__ET_NA__'


def _palette_lookup_arr(user_arr):
    """Return `(palette, valid)` for a numpy array of class labels.

    - `palette[i]`: BGR color for row i (default green for NaN / 'Ambiguous'
      / unknown classes).
    - `valid[i]`: True only when the class resolved to a real palette entry —
      callers that want to *skip* invalid rows (vs. paint them default) use
      this mask instead of re-deriving the same validity check.
    """
    if len(user_arr) == 0:
        return np.empty((0, 3), dtype=np.uint8), np.empty(0, dtype=bool)
    uniq, inv = np.unique(user_arr, return_inverse=True)
    palette = np.empty((len(uniq), 3), dtype=np.uint8)
    valid = np.zeros(len(uniq), dtype=bool)
    for i, key in enumerate(uniq):
        c = None if key == _NA_SENTINEL else _resolved_color(key)
        if c is None:
            palette[i] = _DEFAULT_DOT_COLOR
        else:
            palette[i] = c
            valid[i] = True
    return palette[inv], valid[inv]


def _cache_dot_source_arrays(lod_idx=None, fdf=None, cx_override=None, cy_override=None):
    """Populate `_dot_src` for the visible event subset.

    Three paths:
      • Fast (default mode + ID filter): pass `lod_idx` — indices into the
        module-global `df`. All columns are extracted from `df` (zero-copy
        views) and gathered via numpy fancy indexing.
      • Fast + spread (ReID Find Similar/Unique): pass `lod_idx` plus
        `cx_override`/`cy_override` — cluster row indices with cX/cY pre-
        spread to free hover cells. Other columns still come from df via
        the fast index path.
      • Slow (Re-ID Chain explode): pass `fdf` — a row-set-modified
        DataFrame. Falls back to per-column `.to_numpy()` on `fdf`.
    """
    global _dot_src

    if fdf is not None:
        # Slow path: extract from the sliced/modified DataFrame.
        n = len(fdf)
        if n == 0:
            _dot_src = None
            return
        cx_raw = fdf['cX'].to_numpy(dtype=np.float64, copy=False)
        cy_raw = fdf['cY'].to_numpy(dtype=np.float64, copy=False)
        if 'User Class' in fdf.columns:
            user_arr = fdf['User Class'].to_numpy()
        else:
            user_arr = np.full(n, _NA_SENTINEL, dtype=object)
        color_list, _ = _palette_lookup_arr(user_arr)
        is_ambig = (user_arr == 'Ambiguous')
        is_reid = (fdf['Is ReID Event'].to_numpy() == 1) if 'Is ReID Event' in fdf.columns else np.zeros(n, dtype=bool)
        origin_oid = getattr(_reid_finder, '_find_origin_oid', None)
        if origin_oid is not None and '_OID_float' in fdf.columns:
            is_origin = fdf['_OID_float'].to_numpy() == float(origin_oid)
        else:
            is_origin = np.zeros(n, dtype=bool)
        if show_predicted_class and 'Predicted Class' in fdf.columns:
            pred_palette, pred_valid = _palette_lookup_arr(fdf['Predicted Class'].to_numpy())
        else:
            pred_palette = None
            pred_valid = None
        oid = fdf['Object ID'].to_numpy() if 'Object ID' in fdf.columns else np.empty(n)
        score = fdf['Score'].to_numpy() if 'Score' in fdf.columns else np.zeros(n)
        if (GUI_utils.button_states.get("ReID Spotted", False)
                and 'ReID Alert' in fdf.columns):
            reid_alert = fdf['ReID Alert'].astype('string').fillna('').to_numpy()
        else:
            reid_alert = None
        _dot_src = {
            'cx_raw': cx_raw, 'cy_raw': cy_raw, 'color_list': color_list,
            'is_ambig': is_ambig, 'is_reid': is_reid, 'is_origin': is_origin,
            'pred_palette': pred_palette, 'pred_valid': pred_valid,
            'oid': oid, 'score': score, 'reid_alert': reid_alert,
        }
        return

    if lod_idx is None or len(lod_idx) == 0:
        _dot_src = None
        return
    n = len(lod_idx)

    if cx_override is not None:
        cx_raw = cx_override
        cy_raw = cy_override
    else:
        cx_raw = df['cX'].to_numpy(dtype=np.float64, copy=False)[lod_idx]
        cy_raw = df['cY'].to_numpy(dtype=np.float64, copy=False)[lod_idx]

    if 'User Class' in df.columns:
        user_arr = df['User Class'].to_numpy()[lod_idx]
    else:
        user_arr = np.full(n, _NA_SENTINEL, dtype=object)
    color_list, _ = _palette_lookup_arr(user_arr)
    is_ambig = (user_arr == 'Ambiguous')

    if 'Is ReID Event' in df.columns:
        is_reid = df['Is ReID Event'].to_numpy()[lod_idx] == 1
    else:
        is_reid = np.zeros(n, dtype=bool)

    origin_oid = getattr(_reid_finder, '_find_origin_oid', None)
    if origin_oid is not None and '_OID_float' in df.columns:
        is_origin = df['_OID_float'].to_numpy()[lod_idx] == float(origin_oid)
    else:
        is_origin = np.zeros(n, dtype=bool)

    if show_predicted_class and 'Predicted Class' in df.columns:
        pred_arr = df['Predicted Class'].to_numpy()[lod_idx]
        pred_palette, pred_valid = _palette_lookup_arr(pred_arr)
    else:
        pred_palette = None
        pred_valid = None

    oid = df['Object ID'].to_numpy()[lod_idx] if 'Object ID' in df.columns else np.empty(n)
    score = df['Score'].to_numpy()[lod_idx] if 'Score' in df.columns else np.zeros(n)

    # Only carry the ReID Alert strings into the render cache when the filter
    # is on — otherwise we'd allocate an object array per dot for nothing.
    if (GUI_utils.button_states.get("ReID Spotted", False)
            and 'ReID Alert' in df.columns):
        reid_alert = df['ReID Alert'].astype('string').fillna('').to_numpy()[lod_idx]
    else:
        reid_alert = None

    _dot_src = {
        'cx_raw': cx_raw,
        'cy_raw': cy_raw,
        'color_list': color_list,
        'is_ambig': is_ambig,
        'is_reid': is_reid,
        'is_origin': is_origin,
        'pred_palette': pred_palette,
        'pred_valid': pred_valid,
        'oid': oid,
        'score': score,
        'reid_alert': reid_alert,
    }


def _build_hover_index(lod_idx=None, lod_counts=None, fdf=None,
                       cx_override=None, cy_override=None):
    """Build the spatial grid + supporting arrays the hover handler queries.

    Mirrors `_cache_dot_source_arrays`: pass `lod_idx` (indices into `df`)
    for the fast path, plus optional `cx_override`/`cy_override` for ReID
    spread mode, or `fdf` for the chain explode slow path.
    """
    global _cached_hover_grid, _cached_hover_cx, _cached_hover_cy, \
        _cached_hover_oid, _cached_hover_score, _cached_hover_count

    if fdf is not None:
        n = len(fdf)
        _cached_hover_cx = fdf['cX'].to_numpy(dtype=np.float64, copy=False)
        _cached_hover_cy = fdf['cY'].to_numpy(dtype=np.float64, copy=False)
        _cached_hover_oid = fdf['Object ID'].to_numpy() if 'Object ID' in fdf.columns else np.empty(n)
        _cached_hover_score = fdf['Score'].to_numpy() if 'Score' in fdf.columns else np.zeros(n)
        _cached_hover_count = np.ones(n, dtype=np.int64)
    elif lod_idx is None or len(lod_idx) == 0:
        _cached_hover_grid = {}
        _cached_hover_cx = np.empty(0, dtype=np.float64)
        _cached_hover_cy = np.empty(0, dtype=np.float64)
        _cached_hover_oid = np.empty(0)
        _cached_hover_score = np.empty(0)
        _cached_hover_count = np.empty(0, dtype=np.int64)
        return
    else:
        n = len(lod_idx)
        # Fancy indexing already produces a contiguous copy.
        if cx_override is not None:
            _cached_hover_cx = cx_override
            _cached_hover_cy = cy_override
        else:
            _cached_hover_cx = df['cX'].to_numpy(dtype=np.float64, copy=False)[lod_idx]
            _cached_hover_cy = df['cY'].to_numpy(dtype=np.float64, copy=False)[lod_idx]
        _cached_hover_oid = df['Object ID'].to_numpy()[lod_idx] if 'Object ID' in df.columns else np.empty(n)
        _cached_hover_score = df['Score'].to_numpy()[lod_idx] if 'Score' in df.columns else np.zeros(n)
        if lod_counts is not None:
            _cached_hover_count = lod_counts.astype(np.int64, copy=False)
        else:
            _cached_hover_count = np.ones(n, dtype=np.int64)

    gx_arr = np.floor_divide(_cached_hover_cx, _HOVER_CELL).astype(np.int64)
    gy_arr = np.floor_divide(_cached_hover_cy, _HOVER_CELL).astype(np.int64)
    keys = (gx_arr.astype(np.uint64) << np.uint64(32)) + gy_arr.astype(np.uint64)
    order = np.argsort(keys, kind='stable')
    sorted_keys = keys[order]
    starts = np.r_[0, np.flatnonzero(sorted_keys[1:] != sorted_keys[:-1]) + 1]
    groups = np.split(order.astype(np.int32, copy=False), starts[1:])
    uniq = sorted_keys[starts]
    gx_uniq = (uniq >> np.uint64(32)).astype(np.int64)
    gy_uniq = (uniq & np.uint64(0xFFFFFFFF)).astype(np.int64)
    _cached_hover_grid = dict(zip(zip(gx_uniq.tolist(), gy_uniq.tolist()), groups))


def _draw_dots_on_frame(frame):
    """Draw the LOD-culled event dots onto the already-zoomed display frame.
    `_dot_src` is already the visible subset (LOD culling happened in
    drawEventsOnFrame), so this just transforms positions and stamps circles.

    Dots are z-sorted by importance (origin > re-id > pred-ringed > default)
    and each dot's fill+ring are drawn atomically, so ring outlines never
    bleed across neighboring fills.
    """
    if _dot_src is None:
        return

    vp_w = x2 - x1
    vp_h = y2 - y1
    if vp_w <= 0 or vp_h <= 0:
        return

    fh, fw = frame.shape[:2]
    sx = fw / vp_w
    sy = fh / vp_h

    cx_src = _dot_src['cx_raw']
    cy_src = _dot_src['cy_raw']
    dcx = np.rint((cx_src - x1) * sx).astype(np.int32)
    dcy = np.rint((cy_src - y1) * sy).astype(np.int32)
    in_bounds = (dcx >= 0) & (dcx < fw) & (dcy >= 0) & (dcy < fh)
    if not in_bounds.any():
        return

    color_list = _dot_src['color_list']
    is_ambig = _dot_src['is_ambig']
    is_reid = _dot_src['is_reid']
    is_origin = _dot_src['is_origin']
    pred_palette = _dot_src['pred_palette']
    pred_valid = _dot_src['pred_valid']
    # Stash {oid: (cx, cy)} for the alert overlay so it can paint selection
    # halos on top after each click — independent of the dot-cache lifecycle.
    oids_arr = _dot_src.get('oid')
    if oids_arr is not None and len(oids_arr) == len(dcx):
        try:
            reid_alert_ui.set_dot_positions(
                np.asarray(oids_arr, dtype=np.int64),
                dcx.astype(np.int32, copy=False),
                dcy.astype(np.int32, copy=False),
                in_bounds,
            )
        except Exception:
            pass

    n = len(dcx)
    priority = np.zeros(n, dtype=np.int8)
    if pred_valid is not None:
        priority[pred_valid] = 1
    priority[is_reid] = 2
    priority[is_origin] = 3

    order = np.argsort(priority, kind='stable')
    order = order[in_bounds[order]].tolist()

    # tolist() once is ~20× cheaper than per-iter int()/tuple() on each dot.
    dcx_list = dcx.tolist()
    dcy_list = dcy.tolist()
    color_tuples = [tuple(c.tolist()) for c in color_list]
    pred_color_tuples = ([tuple(c.tolist()) for c in pred_palette]
                         if pred_palette is not None else None)

    for i in order:
        cx_i = dcx_list[i]
        cy_i = dcy_list[i]
        col = color_tuples[i]

        if is_origin[i]:
            cv.circle(frame, (cx_i, cy_i), 6, col, -1)
            cv.circle(frame, (cx_i, cy_i), 10, (255, 255, 255), 2)
        elif is_reid[i]:
            cv.circle(frame, (cx_i, cy_i), 3, col, -1)
            cv.circle(frame, (cx_i, cy_i), 8, (220, 200, 50), 2)
        elif is_ambig[i]:
            cv.circle(frame, (cx_i, cy_i), 3, col, 1)
        else:
            cv.circle(frame, (cx_i, cy_i), 3, col, -1)

        if pred_color_tuples is not None and pred_valid[i]:
            cv.circle(frame, (cx_i, cy_i), 5, pred_color_tuples[i], 2)

    # Painted last so halo + label sit on top of all other dot rings.
    reid_alert_arr = _dot_src.get('reid_alert')
    if reid_alert_arr is not None:
        font = cv.FONT_HERSHEY_SIMPLEX
        font_scale = 0.45
        for i in order:
            s = reid_alert_arr[i]
            # Format is "name:score[;name:score…]"; require ':' so legacy
            # rows that ended up as "0" (pre-fix chain expansion) are skipped.
            if not s or ':' not in s:
                continue
            cx_i = dcx_list[i]
            cy_i = dcy_list[i]
            cv.circle(frame, (cx_i, cy_i), 9, (0, 255, 255), 2)
            first = s.split(';', 1)[0]
            name, _sep, score_str = first.rpartition(':')
            if len(name) > 18:
                name = name[:17] + '..'
            try:
                sim_text = f"sim={float(score_str):.2f}"
            except ValueError:
                sim_text = ''
            (tw, th), _ = cv.getTextSize(name, font, font_scale, 1)
            tx = cx_i - tw // 2
            ty = cy_i - 13
            if tx < 2:
                tx = 2
            elif tx + tw > fw - 2:
                tx = fw - tw - 2
            flipped = (ty - th < 2)
            if flipped:
                ty = cy_i + 22 + th
            cv.putText(frame, name, (tx, ty), font, font_scale,
                       (0, 0, 0), 3, cv.LINE_AA)
            cv.putText(frame, name, (tx, ty), font, font_scale,
                       (0, 255, 255), 1, cv.LINE_AA)
            if sim_text:
                (sw, sh), _ = cv.getTextSize(sim_text, font, font_scale, 1)
                sx = cx_i - sw // 2
                if sx < 2:
                    sx = 2
                elif sx + sw > fw - 2:
                    sx = fw - sw - 2
                sy = (ty + sh + 4) if flipped else (ty - th - 4)
                cv.putText(frame, sim_text, (sx, sy), font, font_scale,
                           (0, 0, 0), 3, cv.LINE_AA)
                cv.putText(frame, sim_text, (sx, sy), font, font_scale,
                           (0, 255, 255), 1, cv.LINE_AA)


def _draw_chain_arrows_on_frame(frame, zoom_scale):
    """Draw Re-ID chain arrows onto the already-zoomed display frame, using
    the viewport-transformed positions in `_reid_chain_arrows_all`."""
    if not _reid_chain_arrows_all:
        return
    ARROW_HEAD = 10
    ARROW_HALF_W = 4
    MIN_LEN = 8
    evt_line_color = (220, 200, 0)
    evt_head_color = (255, 255, 0)
    gap_line_color = (0, 180, 255)
    gap_head_color = (0, 220, 255)

    def _draw_arrow(frm, p1, p2, lc, hc):
        dx, dy = p2[0] - p1[0], p2[1] - p1[1]
        length = np.sqrt(dx * dx + dy * dy)
        if length < MIN_LEN:
            return
        ux, uy = dx / length, dy / length
        px_, py_ = -uy, ux
        head_len = min(ARROW_HEAD, length * 0.4)
        line_end = (int(p2[0] - ux * head_len), int(p2[1] - uy * head_len))
        cv.line(frm, p1, line_end, lc, 1, cv.LINE_AA)
        tip = p2
        left = (int(p2[0] - ux * head_len + px_ * ARROW_HALF_W),
                int(p2[1] - uy * head_len + py_ * ARROW_HALF_W))
        right = (int(p2[0] - ux * head_len - px_ * ARROW_HALF_W),
                 int(p2[1] - uy * head_len - py_ * ARROW_HALF_W))
        tri = np.array([tip, left, right], dtype=np.int32)
        cv.fillPoly(frm, [tri], hc)
        cv.polylines(frm, [tri], True, lc, 1, cv.LINE_AA)

    for _cid, _segs in _reid_chain_arrows_all.items():
        scaled = [((int(s[0] * zoom_scale), int(s[1] * zoom_scale)),
                   (int(e[0] * zoom_scale), int(e[1] * zoom_scale))) for s, e in _segs]
        for i, (s, e) in enumerate(scaled):
            _draw_arrow(frame, s, e, evt_line_color, evt_head_color)
            if i < len(scaled) - 1:
                _draw_arrow(frame, e, scaled[i + 1][0], gap_line_color, gap_head_color)


def _hover_query(mx, my):
    """Find the closest event to (mx, my) in cropped-image coords, restricted
    to events within the current viewport. Returns (row_idx, distance) or
    (None, inf)."""
    if _cached_hover_grid is None or _cached_hover_cx is None or len(_cached_hover_cx) == 0:
        return None, float('inf')
    cell = _HOVER_CELL
    gx = int(mx // cell)
    gy = int(my // cell)
    parts = []
    for dgx in (-1, 0, 1):
        for dgy in (-1, 0, 1):
            arr = _cached_hover_grid.get((gx + dgx, gy + dgy))
            if arr is not None and len(arr):
                parts.append(arr)
    if not parts:
        return None, float('inf')
    cand = parts[0] if len(parts) == 1 else np.concatenate(parts)
    cx_c = _cached_hover_cx[cand]
    cy_c = _cached_hover_cy[cand]
    vp_mask = (cx_c > x1) & (cx_c < x2) & (cy_c > y1) & (cy_c < y2)
    if not vp_mask.any():
        return None, float('inf')
    cand = cand[vp_mask]
    dx = _cached_hover_cx[cand] - mx
    dy = _cached_hover_cy[cand] - my
    d = np.hypot(dx, dy)
    j = int(np.argmin(d))
    return int(cand[j]), float(d[j])


# Columns that downstream drawEventsOnFrame code actually reads out of
# `filtered_df`. Slicing only these instead of the full 40-column df drops
# `filtered_df = df[m]` from ~40 ms to ~10 ms on a 52 K-row corpus — the
# dominant cost in every trackbar-tick redraw.
_FILTERED_DF_FAST_COLS = (
    'cX', 'cY', 'Object ID', '_OID_float',
    'User Class', 'Predicted Class',
    'Is ReID Event', 'ReID Chain', '_ReID_Chain_num',
    'Score',
    'startLocationX', 'startLocationY', 'endLocationX', 'endLocationY',
)


def _fast_slice_filtered(source_df, mask):
    """Build a thin DataFrame containing only the columns drawEventsOnFrame
    reads, by numpy-masking each column one at a time. Much faster than
    `df[mask]` which pays the full 40-column copy cost."""
    if mask is None:
        return source_df
    idx = np.flatnonzero(mask) if mask.dtype == bool else mask
    data = {}
    for _c in _FILTERED_DF_FAST_COLS:
        if _c in source_df.columns:
            data[_c] = source_df[_c].to_numpy()[idx]
    return pd.DataFrame(data)


def _compute_filter_sig():
    """Cache key for `_cached_filtered_df`."""
    try:
        _buttons_t = tuple(sorted(GUI_utils.button_states.items()))
    except Exception:
        _buttons_t = ()

    _reid_t = (
        getattr(_reid_finder, 'active', False),
        getattr(_reid_finder, '_mode', None),
        getattr(_reid_finder, '_cluster_idx', None),
        getattr(_reid_finder, '_threshold', None),
        getattr(_reid_finder, '_color_beta', None),
        getattr(_reid_finder, '_find_origin_oid', None),
    )

    # _reid_t already disambiguates clusters when active; skip hashing the
    # long OID string per trackbar tick.
    _filter_token = "" if _reid_finder.active else event_ids_filter

    # ReID alert pin: filtered_df now depends on which OIDs are pinned
    # (active selection or the alert open on the Edit page), so changing
    # the pinned set must bust the cache.
    _sel_t = tuple(sorted(reid_alert_ui.pinned_oids()))

    return hash((
        _df_version,
        trackbar_lower_ind, trackbar_upper_ind,
        min_lifetime_threshold, path_length_threshold,
        _filter_token,
        show_labeled, show_misalignment_classes, show_predicted_class,
        _buttons_t,
        _reid_t,
        _sel_t,
    ))


_MAX_SPIRAL_RING = 64
# Cap how many co-located events actually get spread per origin cell: the first
# lands at the origin, up to 4 more fan out. Beyond that, extras stay stacked at
# the origin so dense clusters don't grow into a weird extreme net of points.
_MAX_SPREAD_PER_CLUSTER = 5


def _build_spiral_offsets(max_ring):
    out = []
    for r in range(1, max_ring + 1):
        for dx in range(-r, r + 1):
            out.append((dx, -r))
        for dx in range(-r, r + 1):
            out.append((dx, r))
        for dy in range(-r + 1, r):
            out.append((-r, dy))
        for dy in range(-r + 1, r):
            out.append((r, dy))
    return tuple(out)


_SPIRAL_OFFSETS = _build_spiral_offsets(_MAX_SPIRAL_RING)


def _spread_xy_inplace(cx, cy, vp_w, vp_h, fw_post, fh_post,
                       origin_oid=None, oid_arr=None):
    """Numpy-only spread: relocates co-located cluster events to nearby empty
    grid cells so each is individually hoverable. Mutates cx/cy in-place.
    Returns True if anything moved. Same algorithm as the legacy DataFrame
    version, but skips ~135 ms of pandas materialization per call.
    """
    n = len(cx)
    if n <= 1 or vp_w <= 0 or vp_h <= 0 or fw_post <= 0 or fh_post <= 0:
        return False

    cell_sx = max(1.0, 12.0 * vp_w / fw_post)
    cell_sy = max(1.0, 12.0 * vp_h / fh_post)

    gx = np.floor(cx / cell_sx).astype(np.int64)
    gy = np.floor(cy / cell_sy).astype(np.int64)

    cell_key = (gx.astype(np.uint64) << np.uint64(32)) + gy.astype(np.uint64)
    _, first_idx = np.unique(cell_key, return_index=True)
    if len(first_idx) == n:
        return False  # every event lands in its own cell, nothing to relocate

    placed_mask = np.zeros(n, dtype=bool)
    placed_mask[first_idx] = True

    if origin_oid is not None and oid_arr is not None:
        _orig_matches = np.flatnonzero(oid_arr == origin_oid)
        if len(_orig_matches):
            origin_i = int(_orig_matches[0])
            if not placed_mask[origin_i]:
                same_cell = np.flatnonzero((gx == gx[origin_i]) & (gy == gy[origin_i]))
                for j in same_cell:
                    if placed_mask[j]:
                        placed_mask[j] = False
                        break
                placed_mask[origin_i] = True

    placed_idx = np.flatnonzero(placed_mask)
    occupied = set(zip(gx[placed_idx].tolist(), gy[placed_idx].tolist()))

    cluster_count = {}
    for j in placed_idx.tolist():
        cluster_count[(int(gx[j]), int(gy[j]))] = 1

    new_gx = gx.copy()
    new_gy = gy.copy()
    for i in np.flatnonzero(~placed_mask).tolist():
        ox, oy = int(gx[i]), int(gy[i])
        if cluster_count.get((ox, oy), 0) >= _MAX_SPREAD_PER_CLUSTER:
            continue
        for dx, dy in _SPIRAL_OFFSETS:
            cand = (ox + dx, oy + dy)
            if cand not in occupied:
                occupied.add(cand)
                new_gx[i], new_gy[i] = cand
                cluster_count[(ox, oy)] = cluster_count.get((ox, oy), 0) + 1
                break

    moved = (new_gx != gx) | (new_gy != gy)
    if not moved.any():
        return False

    cx[moved] = (new_gx[moved] + 0.5) * cell_sx
    cy[moved] = (new_gy[moved] + 0.5) * cell_sy
    return True


def _profile_flush():
    if not _profile_samples:
        return
    keys = list(_profile_samples[0].keys())
    print("\n[PROFILE] last", len(_profile_samples), "frames (median ms; sizes are raw):")
    import statistics as _st
    for k in keys:
        vals = [s.get(k, 0.0) for s in _profile_samples]
        if k.startswith('n_'):
            print(f"  {k:24s} median={int(_st.median(vals)):>8d}  max={int(max(vals)):>8d}")
        else:
            ms = [v * 1000 for v in vals]
            print(f"  {k:24s} median={_st.median(ms):6.2f}  max={max(ms):6.2f}  min={min(ms):6.2f}")
    _profile_samples.clear()


def drawEventsOnFrame(frame):
    global trackerbar_start_datetime, trackerbar_end_datetime, \
        trackerbar_start_datetime_str, trackerbar_end_datetime_str, \
        filtered_df, filtered_df_w_dup, num_filtered_events, \
        do_calcClassificationReport
    global _last_filter_sig, _cached_filtered_df, _cached_filtered_df_w_dup
    global _cached_num_filtered_events, _reid_view_idx
    global _reid_chain_arrows_all, _reid_chains_display_cache
    global _lod_cell_src_x, _lod_cell_src_y

    if len(video_datetime_list) == 0:
        trackerbar_start_datetime_str = trackerbar_end_datetime_str = ""
        filtered_df = df.iloc[0:0]
        filtered_df_w_dup = filtered_df.copy()
        num_filtered_events = 0
        return frame.copy(), filtered_df.copy()

    _max_idx = len(video_datetime_list) - 1
    trackerbar_start_datetime = pd.Timestamp(video_datetime_list[max(min(trackbar_lower_ind, _max_idx), 0)])
    trackerbar_end_datetime = pd.Timestamp(video_datetime_list[min(trackbar_upper_ind, _max_idx)])

    trackerbar_start_datetime_str = trackerbar_start_datetime.strftime("%H:%M:%S %d/%m/%Y")
    trackerbar_end_datetime_str = trackerbar_end_datetime.strftime("%H:%M:%S %d/%m/%Y")

    # Cache key includes viewport size + post-zoom display dimensions because
    # the LOD culling below depends on cell_src_x = _DISPLAY_CELL_PX * vp_w / fw.
    # Pan keeps vp_w/vp_h constant so it stays a cache hit; zoom changes them.
    _zoom_scale = zoom / 100.0
    _vp_w = x2 - x1
    _vp_h = y2 - y1
    # _fw_post / _fh_post = final displayed window size. Compute from
    # display_width × zoom_scale instead of frame.shape * zoom_scale —
    # frame may already carry zoom_scale on the high-detail render path.
    _fw_post = max(1, int(display_width * _zoom_scale))
    _fh_post = max(1, int(display_height * _zoom_scale))
    _sig = (_compute_filter_sig(), _vp_w, _vp_h, _fw_post, _fh_post)
    _sig_hit = (_sig == _last_filter_sig and _cached_filtered_df is not None)
    _prof = {} if _PROFILE_DRAW else None
    _t_enter = time.perf_counter() if _PROFILE_DRAW else 0.0

    if _sig_hit:
        filtered_df = _cached_filtered_df
        filtered_df_w_dup = _cached_filtered_df_w_dup
        num_filtered_events = _cached_num_filtered_events
        # SHOW_REPORT toggle sets this flag without bumping df_version, so the
        # cache-hit branch still has to honor it.
        if do_calcClassificationReport:
            calcClassificationReport(filtered_df)
            do_calcClassificationReport = False
        if _prof is not None:
            _prof['cache_hit'] = time.perf_counter() - _t_enter
    else:
        _last_filter_sig = _sig
        if _prof is not None:
            _t_pf = time.perf_counter()

        filtered_df = df
        m = None  # filter mask in numpy form, used for value_counts + LOD
        _m_pre_class = None  # snapshot of m before class-toggle filter (for counts)
        _reid_view_idx = None  # set when ReID is active (fast no-take path)
        _reid_cx_arr = None
        _reid_cy_arr = None
        if event_ids_filter != "":
            if _reid_finder.active:
                _reid_view_idx = _reid_finder.current_cluster_rows(df)
                # No df.take(): keep filtered_df as the full df. Downstream
                # ReID branches read row-indexed numpy arrays, not the slice.
                num_filtered_events = len(_reid_view_idx)
            else:
                raw = event_ids_filter.strip()

                # split on any non-digit characters, drop empties, cast to int
                ids = [int(tok) for tok in re.split(r'[^\d]+', raw) if tok]

                if ids:  # non-empty filter
                    m = np.isin(df['Object ID'].to_numpy(), ids)
                    filtered_df = _fast_slice_filtered(df, m)

        else:
            if _prof is not None:
                _t_st = time.perf_counter()
            # Build one combined boolean mask in pure numpy, slice once.
            # Operating on .to_numpy() arrays bypasses ~80% of pandas Series
            # wrapping overhead at 33K rows.
            _lt_arr = df['lifeTime'].to_numpy()
            _dt_arr = df['eventDateTime'].to_numpy()
            _pl_arr = df['pathLength'].to_numpy()
            m = (
                (_lt_arr >= min_lifetime_threshold) &
                (_dt_arr >= np.datetime64(trackerbar_start_datetime)) &
                (_dt_arr <= np.datetime64(trackerbar_end_datetime)) &
                (_pl_arr >= path_length_threshold)
            )

            _chain_explode_on = GUI_utils.button_states.get('Re-ID Chain', False)
            _chain_hide_arr = _chain_hide_mask if not _chain_explode_on else None
            if _chain_hide_arr is not None:
                m &= ~_chain_hide_arr

            _user_full = None
            if (not show_labeled and not show_misalignment_classes) or show_misalignment_classes:
                _user_full = df['User Class'].to_numpy()
            if not show_labeled and not show_misalignment_classes:
                m &= (_user_full == _NA_SENTINEL)
            elif show_misalignment_classes:
                _pred_full = df['Predicted Class'].to_numpy()
                m &= (
                    (_user_full != _NA_SENTINEL)
                    & (_pred_full != _NA_SENTINEL)
                    & (_user_full != 'Ambiguous')
                    & (_user_full != _pred_full)
                )

            # VMD (unclassified events) is always hidden on the main screen.
            _disabled_classes = [c for c in _data_classes if c != 'VMD' and not GUI_utils.button_states.get(c, True)]
            _enabled_classes = {c for c in _data_classes if c != 'VMD' and GUI_utils.button_states.get(c, True)}
            if _user_full is None:
                _user_full = df['User Class'].to_numpy()
            _user_enabled = np.isin(_user_full, list(_enabled_classes))
            _pred_full = df['Predicted Class'].to_numpy()
            # Snapshot the mask before the class-toggle filter so the displayed
            # per-class counts don't drop to zero when a class is deselected.
            _m_pre_class = m.copy()
            for _cls in _disabled_classes:
                m &= ((_pred_full != _cls) | _user_enabled)
            m &= ((_pred_full != _NA_SENTINEL) | _user_enabled)

            _ended_off = not GUI_utils.button_states.get("Ended events", True)
            _live_off = not GUI_utils.button_states.get("Live events", True)
            _alerted_off = not GUI_utils.button_states.get("Not alerted", True)
            if _ended_off or _live_off or _alerted_off:
                _ended_arr = df['Is Novelty (ended)'].to_numpy(na_value=0)
                _live_arr = df['Is Novelty (live)'].to_numpy(na_value=0)
                if _ended_off:
                    m &= (_ended_arr != 1)
                if _live_off:
                    m &= (_live_arr != 1)
                if _alerted_off:
                    m &= ~((_ended_arr == 0) & (_live_arr == 0))

            # ReID Spotted filter: when toggled on, restrict to events whose
            # 'ReID Alert' column carries a "name:score" pair (set by the live
            # pipeline at event-document time). Older rows from before the
            # column existed may carry stray "0" values from chain expansion;
            # the ":" check rejects those.
            if GUI_utils.button_states.get("ReID Spotted", False):
                if 'ReID Alert' in df.columns:
                    _ra = df['ReID Alert'].astype('string').fillna('').to_numpy()
                    _has_colon = np.array([':' in v for v in _ra], dtype=bool)
                    m &= _has_colon
                else:
                    # Column hasn't been written yet — nothing matches.
                    m &= np.zeros(len(df), dtype=bool)

            # ReID only filter: when toggled on, restrict to detections that
            # participate in a ReID — the aggregator row ('Is ReID Event' == 1)
            # plus chain members ('ReID Chain' set) and chain originators
            # ('_OID_float' in the set of chain ids). With the default chain-hide
            # behavior this leaves one dot per re-identified object; with the
            # Re-ID Chain explode toggle on, members/originators show too.
            if GUI_utils.button_states.get("ReID only", False):
                if 'Is ReID Event' in df.columns and 'ReID Chain' in df.columns:
                    _ire = df['Is ReID Event'].fillna(0).to_numpy() == 1
                    _reid_any = _ire | (df['ReID Chain'].notna().to_numpy() & ~_ire)
                    if '_OID_float' in df.columns:
                        _cids = df.attrs.get('_all_chain_ids')
                        if _cids is None and '_ReID_Chain_num' in df.columns:
                            _cids = set(df['_ReID_Chain_num'].dropna().unique())
                        if _cids:
                            _reid_any |= (df['_OID_float'].isin(_cids).to_numpy() & ~_ire)
                    m &= _reid_any
                else:
                    # ReID columns not present in this dataset — nothing matches.
                    m &= np.zeros(len(df), dtype=bool)

            # ReID alert pin: OR-in pinned OIDs (active selection or the
            # alert open on the Edit page) so no filter toggle can drop
            # them out of the dot view.
            _pinned_oids = reid_alert_ui.pinned_oids()
            if _pinned_oids:
                m |= np.isin(_col_np(df, 'Object ID'), list(_pinned_oids))

            if _prof is not None:
                _prof['m_combined_mask'] = time.perf_counter() - _t_st
                _t_st = time.perf_counter()
            filtered_df = _fast_slice_filtered(df, m)
            if _prof is not None:
                _prof['m_combined_slice'] = time.perf_counter() - _t_st

            if SHOW_REPORT:
                calcClassificationReport(filtered_df)
            do_calcClassificationReport = False

        # Re-ID Chain toggle: ONLY controls exploded chain view.
        _reid_chain_on = GUI_utils.button_states.get('Re-ID Chain', False)
        _has_reid_col = 'Is ReID Event' in filtered_df.columns
        _has_chain_col = 'ReID Chain' in filtered_df.columns
        _all_chain_ids = set()
        _has_chain_num = '_ReID_Chain_num' in df.columns
        _has_oid_float = '_OID_float' in df.columns
        _has_id_filter = event_ids_filter.strip() != ""

        if not _has_id_filter and _has_chain_col and _has_reid_col:
            _all_chain_ids = df.attrs.get('_all_chain_ids')
            if _all_chain_ids is None:
                _all_chain_ids = (
                    set(df['_ReID_Chain_num'].dropna().unique()) if _has_chain_num
                    else set(pd.to_numeric(df['ReID Chain'], errors='coerce').dropna().unique())
                )
                df.attrs['_all_chain_ids'] = _all_chain_ids

            # Skip the chain branch when stage1 already AND-ed in the
            # precomputed chain_hide_mask — the chain members and originators
            # are already gone from filtered_df at this point. Only the chain
            # explode mode (which sets _chain_hide_arr to None) needs the
            # heavy logic below.
            if _chain_hide_arr is None:
                _is_reid_event = filtered_df['Is ReID Event'].fillna(0).infer_objects(copy=False) == 1
                _is_chain_member = filtered_df['ReID Chain'].notna() & (filtered_df['ReID Chain'] != '') & ~_is_reid_event
                _oid_f = filtered_df['_OID_float'] if _has_oid_float else filtered_df['Object ID'].astype(float)
                _is_chain_originator = _oid_f.isin(_all_chain_ids) & ~_is_reid_event

                if _reid_chain_on:
                    _visible_reid = filtered_df[filtered_df['Is ReID Event'].fillna(0) == 1]
                    _visible_chain_ids = set(_visible_reid['ReID Chain'].dropna().astype(float).values)

                    filtered_df = filtered_df[~(_is_reid_event | _is_chain_member | _is_chain_originator)]

                    if _visible_chain_ids:
                        is_member = (df['_ReID_Chain_num'] if _has_chain_num else pd.to_numeric(df['ReID Chain'], errors='coerce')).isin(_visible_chain_ids)
                        is_origin = (df['_OID_float'] if _has_oid_float else df['Object ID'].astype(float)).isin(_visible_chain_ids)
                        _not_reid = df['Is ReID Event'].fillna(0) != 1
                        _chain_df = df[(is_member | is_origin) & _not_reid]
                        filtered_df = pd.concat([filtered_df, _chain_df]).drop_duplicates(subset=['Object ID'])
                else:
                    _hide = _is_chain_member | _is_chain_originator
                    filtered_df = filtered_df[~_hide]

        filtered_df_w_dup = filtered_df  # no copy needed: filtered_df is reassigned (not mutated) below

        num_filtered_events = len(filtered_df_w_dup)

        if _prof is not None:
            _t_vc = time.perf_counter()
        # sliced value_counts is 4-5 ms; Counter on numpy is <1 ms.
        # Count off the pre-class-toggle mask so deselecting a class keeps its
        # counter visible (other filters — time range, Live/Ended, ReID — still apply).
        _m_count = _m_pre_class if _m_pre_class is not None else m
        if not _reid_finder.active and 'Predicted Class' in df.columns and _m_count is not None:
            _pred_full = df['Predicted Class'].to_numpy()
            _pred_filt = _pred_full[_m_count]
            _counts = Counter(_pred_filt.tolist())
            _counts.pop(_NA_SENTINEL, None)
            GUI_utils.update_class_counts(dict(_counts))
        if _prof is not None:
            _prof['m_value_counts'] = time.perf_counter() - _t_vc

        if _prof is not None:
            _prof['miss_chain_branch'] = time.perf_counter() - _t_pf
            _t_pf = time.perf_counter()
        # Density-LOD culling: pick one representative per ~_DISPLAY_CELL_PX-sized
        # display cell. Modes that need every event (Find Similar spread, chain
        # explode, explicit ID filter) skip LOD entirely.
        _lod_counts = None
        _lod_first_idx = None
        _slow_path_fdf = None  # set by chain explode mode; triggers slow extract
        if _reid_finder.active:
            # Find Similar / Find Unique / 'F' mode: pull cX/cY for the cluster
            # row indices, spread collisions in-place on the numpy arrays, then
            # feed the regular fast lod_idx path with cx/cy overrides. No
            # df.take(), no fdf.assign() — both were ~50 ms each on 40K rows.
            if _reid_view_idx is not None and len(_reid_view_idx):
                _reid_cx_arr = df['cX'].to_numpy(dtype=np.float64, copy=False)[_reid_view_idx].copy()
                _reid_cy_arr = df['cY'].to_numpy(dtype=np.float64, copy=False)[_reid_view_idx].copy()
                _origin_oid = getattr(_reid_finder, '_find_origin_oid', None)
                _oid_arr_view = (df['Object ID'].to_numpy()[_reid_view_idx]
                                 if _origin_oid is not None else None)
                _spread_xy_inplace(
                    _reid_cx_arr, _reid_cy_arr, _vp_w, _vp_h, _fw_post, _fh_post,
                    origin_oid=_origin_oid, oid_arr=_oid_arr_view,
                )
            else:
                _reid_cx_arr = np.empty(0, dtype=np.float64)
                _reid_cy_arr = np.empty(0, dtype=np.float64)
            _lod_first_idx = _reid_view_idx if _reid_view_idx is not None else np.empty(0, dtype=np.int64)
        elif _has_id_filter:
            _lod_first_idx = np.flatnonzero(m) if m is not None else np.empty(0, dtype=np.int64)
        elif _reid_chain_on and _has_chain_col and _all_chain_ids:
            # Re-ID Chain explode view: preserve all chain rows so arrows render.
            _chain_mask = (filtered_df['_ReID_Chain_num'] if _has_chain_num else pd.to_numeric(filtered_df['ReID Chain'], errors='coerce')).notna() | \
                          (filtered_df['_OID_float'] if _has_oid_float else filtered_df['Object ID'].astype(float)).isin(_all_chain_ids)
            _non_chain = filtered_df[~_chain_mask].drop_duplicates(subset=['cX', 'cY'])
            filtered_df = pd.concat([_non_chain, filtered_df[_chain_mask]])
            _slow_path_fdf = filtered_df
        elif _vp_w > 0 and _vp_h > 0 and len(filtered_df) > 0:
            _cell_src_x = _DISPLAY_CELL_PX * _vp_w / _fw_post
            _cell_src_y = _DISPLAY_CELL_PX * _vp_h / _fh_post
            _lod_cell_src_x = _cell_src_x
            _lod_cell_src_y = _cell_src_y
            _m_indices = np.flatnonzero(m)
            # ReID alert pin: hoist pinned OIDs to the front so the
            # np.unique(return_index=True) below picks them as the LOD
            # cell rep (the visible "top" dot) when events stack in a cell.
            _pinned_oids = reid_alert_ui.pinned_oids()
            if _pinned_oids and len(_m_indices):
                _sel_mask = np.isin(_col_np(df, 'Object ID')[_m_indices], list(_pinned_oids))
                if _sel_mask.any() and not _sel_mask.all():
                    _m_indices = np.concatenate(
                        [_m_indices[_sel_mask], _m_indices[~_sel_mask]]
                    )
            _cx_filt = df['cX'].to_numpy(dtype=np.float64, copy=False)[_m_indices]
            _cy_filt = df['cY'].to_numpy(dtype=np.float64, copy=False)[_m_indices]
            _qx = np.floor(_cx_filt / _cell_src_x).astype(np.int32)
            _qy = np.floor(_cy_filt / _cell_src_y).astype(np.int32)
            _keys = _qx.astype(np.uint32) * np.uint32(1 << 16) + _qy.astype(np.uint32)
            _, _lod_first_idx_in_filt, _lod_counts = np.unique(_keys, return_index=True, return_counts=True)
            if _prof is not None:
                _prof['miss_lod_unique'] = time.perf_counter() - _t_pf
                _t_pf = time.perf_counter()
            # Compose: indices into the FULL df for the LOD representatives.
            _lod_first_idx = _m_indices[_lod_first_idx_in_filt]

        _reid_chains_display_cache = {}
        if _reid_chain_on and _has_chain_col:
            _has_loc = all(c in filtered_df.columns for c in ('startLocationX', 'startLocationY', 'endLocationX', 'endLocationY'))
            _loc_rx = static_frame.shape[1] / org_frame_shape[1] if org_frame_shape[1] else 1
            _loc_ry = static_frame.shape[0] / org_frame_shape[0] if org_frame_shape[0] else 1
            _all_id_seg = {}  # {oid: ((sx,sy),(ex,ey))}
            _chains = {}
            _oid_arr = filtered_df['_OID_float'].values if _has_oid_float else filtered_df['Object ID'].astype(float).values
            _cx_arr = filtered_df['cX'].values
            _cy_arr = filtered_df['cY'].values
            _chain_arr = filtered_df['_ReID_Chain_num'].values if _has_chain_num else pd.to_numeric(filtered_df['ReID Chain'], errors='coerce').values
            if _has_loc:
                _slx_arr = pd.to_numeric(filtered_df['startLocationX'], errors='coerce').values
                _sly_arr = pd.to_numeric(filtered_df['startLocationY'], errors='coerce').values
                _elx_arr = pd.to_numeric(filtered_df['endLocationX'], errors='coerce').values
                _ely_arr = pd.to_numeric(filtered_df['endLocationY'], errors='coerce').values
            for _i in range(len(_oid_arr)):
                _oid = _oid_arr[_i]
                if _has_loc and not (np.isnan(_slx_arr[_i]) or np.isnan(_elx_arr[_i])):
                    _s = (_slx_arr[_i] * _loc_rx, _sly_arr[_i] * _loc_ry)
                    _e = (_elx_arr[_i] * _loc_rx, _ely_arr[_i] * _loc_ry)
                else:
                    _s = (_cx_arr[_i], _cy_arr[_i])
                    _e = _s
                _all_id_seg[_oid] = (_s, _e)
                _cid_raw = _chain_arr[_i]
                if not np.isnan(_cid_raw):
                    _cid = _cid_raw
                    _chains.setdefault(_cid, set()).add(_oid)
                    _chains.setdefault(_cid, set()).add(_cid)

            _oid_start = dict(zip(
                df['_OID_float'] if _has_oid_float else df['Object ID'].astype(float),
                df['Start Frame']
            ))
            for _cid, _members in _chains.items():
                _sorted = sorted(_members, key=lambda m: int(_oid_start.get(m, 0)))
                _segs = [_all_id_seg[_m] for _m in _sorted if _m in _all_id_seg]
                if _segs:
                    _reid_chains_display_cache[_cid] = _segs

        # Cache the expensive filter state for the next call.
        _cached_filtered_df = filtered_df
        _cached_filtered_df_w_dup = filtered_df_w_dup
        _cached_num_filtered_events = num_filtered_events

        if _prof is not None:
            _prof['miss_filter+chain+lod'] = time.perf_counter() - _t_enter
            _prof['n_filt'] = num_filtered_events
            _prof['n_lod'] = len(_lod_first_idx) if _lod_first_idx is not None else num_filtered_events
            _t = time.perf_counter()
        if _slow_path_fdf is not None:
            _cache_dot_source_arrays(fdf=_slow_path_fdf)
            _build_hover_index(fdf=_slow_path_fdf)
        elif _reid_finder.active:
            _cache_dot_source_arrays(lod_idx=_lod_first_idx,
                                     cx_override=_reid_cx_arr, cy_override=_reid_cy_arr)
            _build_hover_index(lod_idx=_lod_first_idx,
                               cx_override=_reid_cx_arr, cy_override=_reid_cy_arr)
        else:
            _cache_dot_source_arrays(lod_idx=_lod_first_idx)
            _build_hover_index(lod_idx=_lod_first_idx, lod_counts=_lod_counts)
        if _prof is not None:
            _prof['miss_dot_src'] = time.perf_counter() - _t

    # Chain arrow viewport transform (cheap; runs every paint for pan/zoom).
    # Positions are stored in canvas (display_width/_height) coords; the
    # `* zoom_scale` step in _draw_chain_arrows_on_frame promotes them to
    # final display coords. Don't reference image.shape here — it now also
    # carries the zoom_scale on the high-detail render path.
    _reid_chain_arrows_all = {}
    if _reid_chains_display_cache:
        _sx = display_width / cropped_image.shape[1]
        _sy = display_height / cropped_image.shape[0]
        for _cid, _segs in _reid_chains_display_cache.items():
            _reid_chain_arrows_all[_cid] = [
                ((int((_s[0] - x1) * _sx), int((_s[1] - y1) * _sy)),
                 (int((_e[0] - x1) * _sx), int((_e[1] - y1) * _sy)))
                for _s, _e in _segs
            ]

    if roi_selected:
        update_roi_selected_events()

    _build_heatmap_if_needed(progress_cb=_heatmap_progress)

    if _prof is not None:
        _prof['draw_total'] = time.perf_counter() - _t_enter
        _profile_samples.append(_prof)
        if len(_profile_samples) >= _PROFILE_FLUSH_EVERY:
            _profile_flush()

    # Second return value is a non-None sentinel — showFrame only checks for
    # None to decide whether to draw dots; it doesn't read the data.
    return frame, True


trackerbar_start_datetime_str, trackerbar_end_datetime_str, min_lifetime_threshold = None, None, None
trackerbar_start_datetime, trackerbar_end_datetime = None, None

sensorId, nowStr, predictedLabel, frame_bboxes, localframeID, detector_iter = None, None, None, None, None, None

initiate_local_video = False

ROI_start = [np.nan, np.nan]
ROI_end = [np.nan, np.nan]

last_known_x = -1
last_known_y = -1
right_button_down = False

# globals

# --- Local player FPS overlay ---
SHOW_LOCAL_FPS = True
_local_fps_last_t = time.perf_counter()
_local_fps_frames = 0
_local_fps_value = 0.0

global zoom_factor, pivot_x, pivot_y, cropped_image, x1, y1, filtered_df, \
    filtered_df_w_dup, click_start_time, start_frame, \
    pause_local_video, frame_step, detector_list, mouse_wheel_search, \
    last_wheel_time, mousewheel_step_size, inference_frames_index, class_list, \
    BB_color, local_video_wait, static_frame, end_frame

global cropped_image_x1, cropped_image_y1, scale_image_x, scale_image_y, target_ms

playing_local_video = False
pause_local_video = False
stop_local_video = False
frame_step = False
last_frame = None
_find_similar_pending_oid = None  # None = no pending request, int = pending OID
# Snapshot of event_ids_filter captured when DINO 'f' (find-similar-to) is
# activated so the matching 'f'-toggle-off can restore whichever view was
# on top before — CLIP prompt-grid selection, Event ID text, DINO cluster,
# plain timeline, etc.
_f_prev_filter = None
# Snapshot of _ReIDFinder cluster-mode state captured when 'f' overlays a
# find-similar-to view on top of an active Find Uniques / Find Identicals
# cluster browse. None = 'f' entered from a non-ReID state; dict = restore
# the cluster view (button still lit) on 'f'-off.
_f_prev_reid_state = None
# 'f' overlay on top of synopsis: similars aren't visible inside the
# synopsis canvas, so we drop synopsis to the dot view for the duration
# of the overlay and resume the same playhead on 'f'-off.
_synopsis_f_overlay_active = False
_synopsis_f_saved_playhead = 0
_synopsis_f_saved_playing = False
# Snapshot of event_ids_filter captured when the CLIP prompt grid opens so
# closing it (via button, X, ESC, or 't') restores the pre-grid main-view
# filter rather than blanking it.
_grid_prev_filter = None
# Snapshot of an active CLIP Prompt Search captured when Video Synopsis is
# entered. Toggling synopsis off (or a build failure) consults this to
# re-open the grid with the same text + selections + filter so the user
# returns to the search view they came from instead of a blank timeline.
_synopsis_prev_search_state = None
# Last seen "non-OID" filter sig (trackbars + df version) used to detect when
# the prompt grid should refresh its results in response to a timeline filter
# change. Excludes event_ids_filter so picking thumbnails doesn't self-fire.
_last_clip_grid_filter_sig = None
# Debounce: refresh fires after the trackbar has been quiet for this long.
# Trackbar drags emit many sig changes per second, and even a single matmul
# + grid redraw stutters under that rate.
_CLIP_GRID_DEBOUNCE_S = 0.25
_clip_grid_pending_refresh_t = None
_hover_count_text = None


def _clip_grid_filter_sig():
    return hash((
        _df_version,
        trackbar_lower_ind, trackbar_upper_ind,
        min_lifetime_threshold, path_length_threshold,
    ))
_hover_count_pos = None
mouse_wheel_search = 0
mousewheel_step_size = 1

win_x = win_y = 0
win_w = win_h = 1

# --- Mouse wheel playback (constant speed + Shift fine) ---
WHEEL_STEP_NORMAL = 5   # frames per wheel notch (tune: 3/5/10)
WHEEL_STEP_SHIFT  = 1   # frames per notch when holding Shift

bb_by_fid = {}
path_mapping = {}
path_color = (255, 0, 255)

live_anom_by_fid = {}
poly_by_fid = {}
live_score_by_fid = {}
live_expl_by_fid = {}

# --- Inference overlay cache (to prevent flashing) ---
last_inf = {"detector": "", "class": "", "majority_class": "", "majority_confidence": np.nan, "last_fid": None, "clip_subclass": ""}
INF_TTL_FRAMES = 5  # show text up to N frames after last inference frame
event_last_inf_fid = None
past_last_inference = False
inference_frames_set = set()
event_class_confidence = None
clip_subclass_arr = None
majority_class_arr = None
majority_conf_arr = None
prompt_freq_lines = []
_raise_pending = False
_local_event_title = 'Local Event'
reid_chain_trails = []
reid_chain_id = None
_reid_trail_colors = None  # per-trail colors: [chain_trail_0_color, ..., main_trail_color]
_reid_display_cache = None  # {'class': str, 'conf': float}: static reid info hoisted out of frame loop
_is_originator = False
_reid_chain_arrows_all = {}
_reid_chains_display_cache = {}   # {chain_id: [((sx,sy),(ex,ey)), ...]} in display coords
_reid_chain_navigating = False
_reid_chain_start_at_end = False
reid_live_score_by_fid = {}
reid_live_alert_by_fid = {}
reid_live_expl_by_fid = {}  # when True, start playback at last frame


event_lo = None
event_hi = None
events_plot_df = None

local_event_window_created = False

# --- Thumbnail overlay state (global) ---
latest_thumb_img = None  # BGR uint8 image to overlay
latest_thumb_event_id = None  # which event this thumb corresponds to
latest_thumb_fid = None  # which frame id this thumb corresponds to
latest_thumb_sensor_id = None

last_mouse_move_time = time.time()

last_wheel_time = time.time()

selected_ignore_rectangle_index = -1  # Index of the selected rectangle

num_filtered_events = None

show_predicted_class = True
show_labeled = False
show_misalignment_classes = False

zoom_factor = 1.0

display_width = None  # will be set to frame's native width on first load
display_height = None
# Full-resolution copy of the JPG-based dot-view bg (None if loaded from mp4
# first-frame). zoom_frame crops from this when present so digital-zoom and
# window-zoom (a/s) downsample once from raw instead of upscaling a small canvas.
static_frame_raw = None

with open('classes.json', 'r') as file:
    data = json.load(file)

# Build the label_mapping dictionary
label_mapping = {info['key']: label for label, info in data.items()}

# Add the 'f' key with a value of np.nan
label_mapping['`'] = 'Ambiguous'
label_mapping['c'] = _NA_SENTINEL  # was pd.NA; sentinel keeps the column object dtype

_bp_override = os.environ.get('ET_BASEPATH_OVERRIDE')
if _bp_override:
    mainFolder = _bp_override
else:
    with open('basePath.txt', 'r') as file:
        mainFolder = file.readline().strip()

for key, value in label_mapping.items():
    print(f"{key}: {'<NA>' if value == _NA_SENTINEL else value}")

print('\nSpace - replaying the video clip')
print('Left/Right arrows - previous/next video | Up/Down arrows - next/previous channel')
print('z/x - decrease/increase playback fps')
print('a/s - zoom out/in')
print('q - toggle show only events not been classified by user')
print('w - toggle show misalignment classes')
print('i/d - add/delete ignore areas')
print('z/y - undo/redo')
print('Space bar - force reload updated data (auto every 2h)')
print('Mouse wheel / right button - zoom / pan')

# print('\nUse \'Ambiguous\' if event has ambiguity (such as 2 classes merged to the same video clip).')

# keep GUI_utils in sync
try:
    import GUI_utils

    GUI_utils.selected_results_dir = selected_results_dir
except Exception:
    pass

zoom = 161  # [percent]  (~5 steps of 1.1x so panel fits at startup)

showEventsPoints = True

ch_ind = 0

event_ids_filter = ""


class _EventIdInput:
    """On-screen text input for event ID filtering, drawn on the video frame."""

    def __init__(self):
        self.active = False
        self.text = ""

    def start(self):
        self.active = True
        self.text = ""

    def cancel(self):
        self.active = False
        self.text = ""

    @staticmethod
    def _clipboard_text():
        """Read text from clipboard via tkinter."""
        try:
            r = tk.Tk()
            r.withdraw()
            text = r.clipboard_get()
            r.destroy()
            return text
        except Exception:
            return ""

    def handle_key(self, raw_key):
        """Process a key press. Returns: 'confirm', 'cancel', or None.
        Accepts digits, any separator, backspace, and V to paste."""
        if raw_key == -1:
            return None
        key = raw_key & 0xFF
        if key == 27:  # ESC
            self.cancel()
            return 'cancel'
        if key == 13 or key == 0x8d:  # Enter / numpad Enter
            self.active = False
            return 'confirm'
        if key in (ord('v'), ord('V'), 22):  # V or Ctrl+V — paste from clipboard
            clip = self._clipboard_text()
            if clip:
                # keep only digits and commas from pasted text
                self.text += re.sub(r'[^\d]+', ',', clip).strip(',')
            return None
        if key == 8:  # Backspace
            self.text = self.text[:-1]
        # Numpad 0-9 → '0'-'9'
        elif 0xb0 <= key <= 0xb9:
            self.text += str(key - 0xb0)
        # Regular digits, comma, space only
        elif chr(key) in '0123456789, ':
            self.text += chr(key)
        return None

    def draw(self, frame):
        """Draw the input overlay on the frame."""
        if not self.active:
            return frame
        h, w = frame.shape[:2]
        overlay = frame.copy()
        bar_h = 40
        cv.rectangle(overlay, (0, 0), (w, bar_h), (0, 0, 0), -1)
        cv.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)
        cv.rectangle(frame, (0, bar_h - 1), (w, bar_h), (0, 200, 0), 1)
        prompt = "Event IDs: "
        display = prompt + self.text + "|"
        cv.putText(frame, display, (10, bar_h - 12),
                   cv.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 1, cv.LINE_AA)
        hint = "V=paste  Enter=confirm  ESC=cancel"
        (hw, _), _ = cv.getTextSize(hint, cv.FONT_HERSHEY_SIMPLEX, 0.4, 1)
        cv.putText(frame, hint, (w - hw - 10, bar_h - 12),
                   cv.FONT_HERSHEY_SIMPLEX, 0.4, (140, 140, 140), 1, cv.LINE_AA)
        return frame


_event_id_input = _EventIdInput()


_EMPTY_F32 = np.empty(0, dtype=np.float32)


class _LazyAdjCache:
    """Flat-array adjacency store with on-demand (oid -> sims, nb_list)
    materialization. Used when the adj cache is restored from .npz — the
    eager dict rebuild is ~2.5 s on 40 k events, but _update_seed only
    touches ~20 oids per call, so lazy materialization wins for the
    trackbar-scrub path while still supporting full iteration for
    _build_similar / _build_unique cold builds."""

    __slots__ = ('_oids_arr', '_offsets', '_sims', '_nbs', '_idx_of',
                 '_entry_cache', '_nbs_idx_flat')

    def __init__(self, oids, offsets, sims, nbs):
        self._oids_arr = oids
        self._offsets = offsets
        self._sims = sims
        self._nbs = nbs
        self._idx_of = {int(o): i for i, o in enumerate(oids.tolist())}
        self._entry_cache = {}
        self._nbs_idx_flat = None

    def flat_arrays(self):
        """Return raw (oids, offsets, sims, nbs) for vectorized consumers."""
        return self._oids_arr, self._offsets, self._sims, self._nbs

    @property
    def nbs_idx_flat(self):
        """Map every entry in _nbs to its index in _oids_arr. Computed lazily
        (one global searchsorted) and reused across all per-star lookups."""
        if self._nbs_idx_flat is None:
            self._nbs_idx_flat = np.searchsorted(self._oids_arr, self._nbs)
        return self._nbs_idx_flat

    def __contains__(self, oid):
        return int(oid) in self._idx_of

    def __getitem__(self, oid):
        key = int(oid)
        hit = self._entry_cache.get(key)
        if hit is not None:
            return hit
        i = self._idx_of[key]
        s, e = int(self._offsets[i]), int(self._offsets[i + 1])
        entry = (self._sims[s:e], self._nbs[s:e].tolist())
        self._entry_cache[key] = entry
        return entry

    def __len__(self):
        return len(self._idx_of)

    def __iter__(self):
        return iter(self._idx_of)

    def keys(self):
        return self._idx_of.keys()

    def items(self):
        offs = self._offsets
        sims = self._sims
        nbs = self._nbs
        for oid, i in self._idx_of.items():
            s, e = int(offs[i]), int(offs[i + 1])
            yield oid, (sims[s:e], nbs[s:e].tolist())

    def sims_only_iter(self):
        """Yield (oid, sims) without materializing the neighbor list.

        The degree-build loops in `_build_similar` / `_build_unique` only
        read `sims`, but `items()` always pays for `nbs[s:e].tolist()` per
        entry — millions of tiny Python list conversions on a large corpus,
        which on a 100k-event dataset can dominate the cluster-build time.
        """
        offs = self._offsets
        sims = self._sims
        for oid, i in self._idx_of.items():
            s, e = int(offs[i]), int(offs[i + 1])
            yield oid, sims[s:e]

    def get(self, oid, default=None):
        if int(oid) in self._idx_of:
            return self[oid]
        return default


def _scaled_progress(progress_cb, prefix, lo, hi):
    """Wrap a progress_cb so a callee that emits frac in [0, 1] reports
    `(f"{prefix}: {text}", lo + (hi - lo) * frac)` to the underlying cb.
    Returns None when progress_cb is None so callees can no-op cheaply."""
    if progress_cb is None:
        return None
    span = hi - lo
    return lambda text, frac: progress_cb(f"{prefix}: {text}", lo + span * frac)


# ── ReID Finder ─────────────────────────────────────────────────────────
class _ReIDFinder:
    """Find clusters of visually similar events using DINOv2 features."""

    _SIM_FLOOR = 0.55
    _MIN_GAP_MIN = 3.0
    _SKIP_CLASSES = {'Background', _NA_SENTINEL}
    _UNIQUE_TAU = 0.80          # star-clustering cosine threshold for Find Uniques
    _UNIQUE_MIN_SIZE = 2        # drop singletons — lone "rare" events are almost always noise
    _STAR_MERGE_OVERLAP = 0.95  # merge stars with >= this fraction overlap

    def __init__(self):
        self.active = False
        self._loaded = False
        self._mode = None  # 'unique' or 'similar'
        self._threshold = 90  # used by 'similar' mode only
        self._clusters = []
        self._cluster_idx = 0
        self._cluster_seed = None  # seed OID for tracking cluster across threshold changes
        self._pair_oid_a = np.array([], dtype=np.int64)
        self._pair_oid_b = np.array([], dtype=np.int64)
        self._pair_sim = np.array([], dtype=np.float32)
        self._pair_dino_sim = np.array([], dtype=np.float32)
        self._pair_color_sim = None
        self._oid_to_time = {}
        self._oid_to_cls = {}
        self._all_clusters = []
        self._cluster_thresh = {}
        self._unique_cache = None
        self._unique_cache_npairs = 0
        self._active_classes = set()
        self._info_cache = ""
        self._find_origin_oid = None  # int OID when in "find similar to this" mode
        self._find_origin_idx = None  # cached event indices for the chain query
        self._find_dino_sims = None  # cached per-event DINOv2 similarities to chain query
        self._find_color_sims = None # cached per-event color similarities to chain query
        self._find_sims = None       # cached blended per-event cosine similarities
        self._find_oids = None       # cached OID array
        self._find_chains = None     # cached chain_id per candidate OID
        self._find_keep = None       # cached non-excluded mask
        self._oid_to_chain = {}      # OID -> chain_id (ReID Chain value, or OID if no chain)
        self._chain_to_oids = {}     # chain_id -> list of member OIDs (inverse of _oid_to_chain)
        self._color_beta = 0         # Color Beta trackbar value (0–99)
        self._has_color = False      # whether loaded features include color dims
        self._vf_color = None        # (N, color_dim) normalized color features
        self._filter_str_cache = ""
        self._filter_str_key = None
        self._cluster_rows_cache = None
        self._cluster_rows_key = None
        # Activation-captured in-range OID set, or None for no range.
        self._in_range_oids = None
        # Cache key for the current range: None (full history) or (s_ns, e_ns).
        # Caches survive deactivation — the next activation with the same
        # range reuses them; a different range invalidates and rebuilds.
        self._range_key = None

    _CACHE_VERSION = "v2"
    _DINO_DIM = 384
    # Kill switch to force full rebuild on every rotation if incremental is
    # suspected of drift — remove once the incremental path has baked.
    _INCREMENTAL_LOAD = True
    # Skip rewriting load.pkl + adj.npz when the incremental delta is below
    # this many new events. Persistence is full-rewrite (~10s) regardless of
    # delta size; for typical launch-to-launch deltas (<1k events) the
    # rewrite costs more than just redoing the catch-up next launch.
    # Partition rotation forces a full-rebuild path that writes a fresh
    # snapshot, so the on-disk cache is never more than one partition stale.
    _PERSIST_DELTA_THRESHOLD = 1000

    @staticmethod
    def _l2_normalize_rows(x):
        n = np.linalg.norm(x, axis=1, keepdims=True)
        n[n == 0] = 1
        x /= n

    def _pair_chunks(self, feats_l, feats_r, oids_l, oids_r,
                     times_l, times_r, color_l=None, color_r=None,
                     symmetric=False):
        """Return (a_chunk, b_chunk, sim_chunk, csim_chunk | None) of pairs
        above SIM_FLOOR with time gap >= MIN_GAP_MIN. Returns None if no
        pair survives both filters. With symmetric=True, feats_l IS feats_r
        and the lower triangle is zeroed to avoid duplicates.
        """
        sim = feats_l @ feats_r.T
        if symmetric:
            sim[np.tril_indices(sim.shape[0])] = 0
        ii, jj = np.where(sim >= self._SIM_FLOOR)
        if len(ii) == 0:
            return None
        gaps = np.abs((times_l[ii] - times_r[jj]) / np.timedelta64(1, 'm')).astype(np.float32)
        keep = gaps >= self._MIN_GAP_MIN
        if not keep.any():
            return None
        ii, jj = ii[keep], jj[keep]
        sims = sim[ii, jj].astype(np.float32)
        if color_l is not None and color_r is not None:
            # Dot only the surviving pairs — cheaper than a full N×N color matmul.
            csims = np.einsum('ij,ij->i', color_l[ii], color_r[jj]).astype(np.float32)
        else:
            csims = None
        return oids_l[ii], oids_r[jj], sims, csims

    def _cache_dir(self, data_folder):
        return os.path.join(data_folder, "_reid_cache")

    def _vf_cache_key(self, data_folder, events_df):
        """Hash partition files excluding the latest (being-appended) one.

        The live pipeline continuously writes events into the latest
        partition, so including its size/mtime would invalidate the cache
        on every viewer launch. Older partitions are immutable once a new
        one rotates in, so hashing just those gives a stable key that
        survives normal live-system drift. New partition rotation (the
        coarse-grained change we care about) still invalidates correctly.

        Trade-off: clusters may be stale by up to one partition's worth of
        events (typically a few hundred). For the Find-Similar / Find-Unique
        use case — exploring historical clusters — this is acceptable.
        """
        import hashlib as _hl
        h = _hl.blake2b(digest_size=16)
        for sub in ("visualFeatures", "documentedEvents"):
            sub_dir = os.path.join(data_folder, sub)
            if not os.path.isdir(sub_dir):
                continue
            names = sorted(
                name for name in os.listdir(sub_dir) if name.startswith("part_")
            )
            if not names:
                continue
            # Skip the last partition (currently being appended to).
            stable_names = names[:-1]
            h.update(f"{sub}:n={len(names)}".encode())
            for name in stable_names:
                full = os.path.join(sub_dir, name)
                try:
                    st = os.stat(full)
                except OSError:
                    continue
                h.update(name.encode())
                h.update(str(st.st_size).encode())
            # Include just the NAME of the latest partition so cache keys
            # still rotate when a new partition is created.
            h.update(b"latest:")
            h.update(names[-1].encode())
        return h.hexdigest()

    def _vf_partition_meta(self, data_folder):
        """Snapshot of (sub, name, size) per partition, for cache diffing."""
        meta = []
        for sub in ("visualFeatures", "documentedEvents"):
            sub_dir = os.path.join(data_folder, sub)
            if not os.path.isdir(sub_dir):
                continue
            for name in sorted(os.listdir(sub_dir)):
                if not name.startswith("part_"):
                    continue
                try:
                    sz = os.stat(os.path.join(sub_dir, name)).st_size
                except OSError:
                    continue
                meta.append((sub, name, sz))
        return meta

    def _partition_diff(self, stored_meta, current_meta):
        """Returns (changed_vf_names, regression). regression=True means a
        partition shrank or disappeared and the caller must full-rebuild.
        """
        stored_map = {(s, n): sz for s, n, sz in stored_meta}
        current_map = {(s, n): sz for s, n, sz in current_meta}
        for key, old_sz in stored_map.items():
            cur = current_map.get(key)
            if cur is None or cur < old_sz:
                return [], True
        changed = []
        for (sub, name), cur_sz in current_map.items():
            old_sz = stored_map.get((sub, name))
            if sub != "visualFeatures":
                continue
            if old_sz is None or cur_sz > old_sz:
                changed.append(name)
        return sorted(changed), False

    def _cache_pkl_path(self, data_folder, key, name):
        return os.path.join(self._cache_dir(data_folder),
                            f"{self._CACHE_VERSION}_{key}_{name}.pkl")

    def _load_pkl(self, data_folder, key, name):
        path = self._cache_pkl_path(data_folder, key, name)
        if not os.path.isfile(path):
            return None
        try:
            with open(path, "rb") as f:
                return pickle.load(f)
        except Exception as _e:
            print(f"  ReID: {name} cache read failed ({type(_e).__name__}); rebuilding")
            return None

    def _newest_cache_file(self, data_folder, suffix):
        """Path of newest `_reid_cache/{_CACHE_VERSION}_*<suffix>` file, or None."""
        cache_dir = self._cache_dir(data_folder)
        prefix = f"{self._CACHE_VERSION}_"
        best_path, best_mt = None, -1.0
        try:
            entries = os.listdir(cache_dir)
        except OSError:
            return None
        for entry in entries:
            if not entry.startswith(prefix) or not entry.endswith(suffix):
                continue
            path = os.path.join(cache_dir, entry)
            try:
                mt = os.path.getmtime(path)
            except OSError:
                continue
            if mt > best_mt:
                best_mt, best_path = mt, path
        return best_path

    def _load_latest_load_pkl(self, data_folder):
        """Most-recent `*_load.pkl` payload regardless of key — lets incremental
        ingestion bootstrap from the prior snapshot after a key rotation.
        """
        path = self._newest_cache_file(data_folder, "_load.pkl")
        if path is None:
            return None
        try:
            with open(path, "rb") as f:
                return pickle.load(f)
        except Exception as _e:
            print(f"  ReID: latest load pickle read failed ({type(_e).__name__})")
            return None

    def _save_pkl(self, data_folder, key, name, payload):
        os.makedirs(self._cache_dir(data_folder), exist_ok=True)
        try:
            with open(self._cache_pkl_path(data_folder, key, name), "wb") as f:
                pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)
        except Exception as _e:
            print(f"  ReID: {name} cache write failed ({type(_e).__name__})")
            return
        if name == "load":
            self._purge_stale_cache_files(data_folder, key)

    def _purge_stale_cache_files(self, data_folder, current_key):
        """Drop cache files from prior keys. Derived caches (adj/unique/sim_t)
        are keyed to the same key as the load pickle, so they're invalidated
        in the same sweep.
        """
        cache_dir = self._cache_dir(data_folder)
        prefix = f"{self._CACHE_VERSION}_"
        try:
            entries = os.listdir(cache_dir)
        except OSError:
            return
        removed = 0
        for entry in entries:
            if not entry.startswith(prefix):
                continue
            if current_key in entry:
                continue
            try:
                os.remove(os.path.join(cache_dir, entry))
                removed += 1
            except OSError:
                pass
        if removed:
            print(f"  ReID: purged {removed} stale cache file(s)")

    def _reset_cluster_state(self):
        """Drop any in-memory clusters/find-origin state. Called on reload so
        a fresh build is forced the next time a ReID mode is activated."""
        self._all_clusters = []
        self._clusters = []
        self._cluster_idx = 0
        self._cluster_thresh = {}
        self._cluster_seed = None
        self._unique_cache = None
        self._unique_cache_npairs = 0
        # _oid_to_time has been rewritten, so any stashed _in_range_oids is
        # stale. Reset the range-key too so the next activation re-derives it.
        self._in_range_oids = None
        self._range_key = None
        self._active_classes = set()
        self._filter_str_key = None
        self._cluster_rows_key = None
        self._clear_find_similar()

    def _restore_state(self, state):
        """Restore pickled load() output back onto self."""
        self._pair_oid_a = state['pair_oid_a']
        self._pair_oid_b = state['pair_oid_b']
        # Sims are written as float16 on disk; promote back to float32 so
        # downstream matmuls / concatenation (e.g. _incremental_extend) stay
        # dtype-consistent. Older caches already in float32 pass through.
        _dino_sim = state['pair_dino_sim']
        if _dino_sim.dtype != np.float32:
            _dino_sim = _dino_sim.astype(np.float32)
        self._pair_dino_sim = _dino_sim
        _color_sim = state.get('pair_color_sim')
        if _color_sim is not None and _color_sim.dtype != np.float32:
            _color_sim = _color_sim.astype(np.float32)
        self._pair_color_sim = _color_sim
        self._pair_sim = self._pair_dino_sim
        self._oid_to_time = state['oid_to_time']
        self._oid_to_cls = state['oid_to_cls']
        self._vf_feats = state['vf_feats']
        self._vf_color = state.get('vf_color')
        self._has_color = self._vf_color is not None
        self._vf_event_oids = state['vf_event_oids']
        # vf_idx derived from vf_event_oids; chain_to_oids derived from
        # oid_to_chain. Both used to be pickled — rebuilding is cheaper than
        # deserializing N-entry dicts and keeps the cache pickle smaller.
        # Backwards-compat: fall back to a pickled copy if present.
        self._oid_to_chain = state['oid_to_chain']
        _vf_idx = state.get('vf_idx')
        if _vf_idx is None:
            _vf_idx = {int(o): i for i, o in enumerate(self._vf_event_oids)}
        self._vf_idx = _vf_idx
        _chain_to_oids = state.get('chain_to_oids')
        if _chain_to_oids is None:
            _chain_to_oids = defaultdict(list)
            for _o, _ch in self._oid_to_chain.items():
                _chain_to_oids[_ch].append(_o)
            _chain_to_oids = dict(_chain_to_oids)
        self._chain_to_oids = _chain_to_oids
        self._partition_meta = state.get('partition_meta', [])
        self._reset_cluster_state()
        self._adj_cache = None
        self._similar_cache = {}
        self._loaded = True

    def load(self, data_folder, events_df):
        """Load visual features, compute per-class cosine sim, cache pairs."""
        # Disk cache fast path: if partition metadata is unchanged, restore
        # from the pickle and skip the per-class O(N^2) matmul (40+ s on 40k
        # events, much worse at 1M).
        self._cache_key = self._vf_cache_key(data_folder, events_df)
        self._cached_data_folder = data_folder
        current_meta = self._vf_partition_meta(data_folder)
        _cached = self._load_pkl(data_folder, self._cache_key, "load")
        if _cached is not None:
            self._restore_state(_cached)
            print(f"  ReID: restored from disk cache ({len(self._pair_sim)} pairs)")
            if self._INCREMENTAL_LOAD:
                self._try_incremental_extend(data_folder, events_df, current_meta)
            return
        # Key changed — a partition rotated. Try incremental from the most
        # recent snapshot before falling through to full rebuild.
        if self._INCREMENTAL_LOAD:
            prior = self._load_latest_load_pkl(data_folder)
            if prior is not None and prior.get('partition_meta'):
                changed, regression = self._partition_diff(
                    prior['partition_meta'], current_meta)
                if not regression and changed:
                    self._restore_state(prior)
                    if self._incremental_extend(
                            data_folder, events_df, changed, current_meta):
                        return
                    self._reset_state_for_full_rebuild()
        import glob as _g
        vf_part_dir = os.path.join(data_folder, "visualFeatures")
        vf_parts = sorted(_g.glob(os.path.join(vf_part_dir, "part_*.csv"))) if os.path.isdir(vf_part_dir) else []
        vf_path = os.path.join(data_folder, "visualFeatures.csv")
        try:
            if vf_parts:
                _vf_dfs = [pd.read_csv(p) for p in vf_parts]
                _vf_dfs = [df for df in _vf_dfs if not df.empty]
                if not _vf_dfs:
                    print(f"  ReID: all {len(vf_parts)} visualFeatures partitions in "
                          f"{vf_part_dir!r} are empty — skipping load")
                    return
                vf_df = pd.concat(_vf_dfs, ignore_index=True)
            elif os.path.isfile(vf_path):
                vf_df = pd.read_csv(vf_path)
            else:
                print(f"  ReID: no visualFeatures partitions or CSV under "
                      f"{data_folder!r} — skipping load")
                return
        except (pd.errors.EmptyDataError, pd.errors.ParserError) as _e:
            print(f"  ReID: visualFeatures parse failed ({type(_e).__name__}) — skipping load")
            return
        if len(vf_df) < 2:
            print(f"  ReID: visualFeatures has only {len(vf_df)} row(s) — skipping load")
            return

        if 'View ID' not in vf_df.columns:
            print('\n  ReID: visualFeatures CSV missing View ID column (legacy format) — skipping load')
            return

        _DINO_DIM = self._DINO_DIM
        vf_oids_raw = vf_df['Object ID'].to_numpy(dtype=np.int64)
        vf_feats_raw = vf_df.iloc[:, 2:].to_numpy(dtype=np.float32)

        # Normalize raw DINOv2 rows so the per-event mean is a centroid of unit
        # vectors, not a norm-weighted blend. (Color rows are already unit-norm.)
        self._l2_normalize_rows(vf_feats_raw[:, :_DINO_DIM])

        # Collapse the K view-slot rows of each event into a single mean
        # fingerprint — closest match to legacy pre-multi-view behavior. Color rows
        # are identical across slots (replicated at save time), so the same mean
        # gives the per-event color back unchanged. sort=False preserves CSV order.
        _grp = pd.DataFrame(vf_feats_raw).groupby(vf_oids_raw, sort=False).mean()
        event_oids_arr = _grp.index.to_numpy(dtype=np.int64)
        combined = _grp.to_numpy(dtype=np.float32)

        vf_feats = combined[:, :_DINO_DIM].copy()
        self._l2_normalize_rows(vf_feats)
        if combined.shape[1] > _DINO_DIM:
            vf_color = combined[:, _DINO_DIM:].copy()
            self._l2_normalize_rows(vf_color)
            _color_msg = f" + color {vf_color.shape[1]}-d"
        else:
            vf_color = None
            _color_msg = ""
        print(f"  ReID: collapsed {len(vf_oids_raw)} view rows -> "
              f"{len(event_oids_arr)} events (DINOv2 {_DINO_DIM}-d{_color_msg})")

        vf_idx = {int(oid): i for i, oid in enumerate(event_oids_arr)}

        time_col = 'eventDateTime' if 'eventDateTime' in events_df.columns else 'dateTime'
        has_poly = ('start_polygon' in events_df.columns
                    and bool((events_df['start_polygon'] != 'All').any()))

        all_classes = events_df['Predicted Class'].dropna().unique()
        chunks_a, chunks_b, chunks_sim, chunks_csim = [], [], [], []
        oid_to_cls = {}
        # Pre-populate oid_to_time for every event (Find-Similar gap filter
        # needs times for all candidates, including those in skipped classes).
        _df_times = events_df[time_col].values
        if _df_times.dtype == object:
            _df_times = pd.to_datetime(pd.Series(_df_times)).values
        oid_to_time = {
            int(_oid_val): _t
            for _oid_val, _t in zip(events_df['Object ID'].values, _df_times)
        }

        _cls_list = [c for c in all_classes if c not in self._SKIP_CLASSES]
        _skip_reasons = []   # (cls, why, counts) tuples, printed once at end
        for _ci, cls in enumerate(_cls_list):
            print(f"\r  ReID: computing similarities for {cls} "
                  f"({_ci+1}/{len(_cls_list)})...    ", end="", flush=True)
            cls_only_mask = events_df['Predicted Class'] == cls
            n_cls = int(cls_only_mask.sum())
            cls_mask = cls_only_mask
            if has_poly:
                cls_mask = cls_mask & (events_df['start_polygon'] != 'All')
            n_after_poly = int(cls_mask.sum())
            grp = events_df.loc[cls_mask]

            if len(grp) < 2:
                _skip_reasons.append(
                    (cls, "polygon filter dropped events",
                     f"{n_cls} {cls} → {n_after_poly} after dropping start_polygon=='All'"))
                continue
            has_feat = np.array(
                [int(o) in vf_idx for o in grp['Object ID'].values], dtype=bool)
            grp = grp.loc[grp.index[has_feat]]
            if len(grp) < 2:
                _skip_reasons.append(
                    (cls, "no visualFeatures rows",
                     f"{n_after_poly} {cls} → {int(has_feat.sum())} have feature rows in vf_idx"))
                continue

            oids = grp['Object ID'].values.astype(np.int64)
            event_idx = np.array([vf_idx[int(o)] for o in oids], dtype=np.int64)
            features = vf_feats[event_idx]

            times = grp[time_col].values
            if times.dtype == object:
                times = pd.to_datetime(pd.Series(times)).values
            for o, t in zip(oids, times):
                oid_to_time[int(o)] = t
                oid_to_cls[int(o)] = cls

            color_feats = vf_color[event_idx] if vf_color is not None else None
            out = self._pair_chunks(
                features, features, oids, oids, times, times,
                color_l=color_feats, color_r=color_feats, symmetric=True,
            )
            if out is None:
                _skip_reasons.append(
                    (cls, "no pairs survived floor/gap filters",
                     f"{len(grp)} {cls} → 0 pairs at sim≥{self._SIM_FLOOR} "
                     f"AND time_gap≥{self._MIN_GAP_MIN}min"))
                continue
            a, b, s, cs = out
            chunks_a.append(a)
            chunks_b.append(b)
            chunks_sim.append(s)
            if cs is not None:
                chunks_csim.append(cs)
        if _cls_list:
            print()  # close the carriage-return progress line
        for _cls, _why, _counts in _skip_reasons:
            print(f"  ReID: skipped {_cls} ({_why}): {_counts}")

        if not chunks_a:
            print(f"  ReID: {len(_cls_list)} class(es) had no eligible pair "
                  f"groups ({len(vf_idx)} events total) — finder is empty")
            self._pair_oid_a = np.array([], dtype=np.int64)
            self._pair_oid_b = np.array([], dtype=np.int64)
            self._pair_dino_sim = np.array([], dtype=np.float32)
            self._pair_color_sim = None
            self._pair_sim = self._pair_dino_sim
            self._oid_to_time = oid_to_time
            self._oid_to_cls = oid_to_cls
            self._vf_feats = vf_feats
            self._vf_color = vf_color
            self._has_color = vf_color is not None
            self._vf_idx = vf_idx
            self._vf_event_oids = event_oids_arr
            self._oid_to_chain = {int(o): int(o) for o in event_oids_arr}
            self._chain_to_oids = {int(o): [int(o)] for o in event_oids_arr}
            self._partition_meta = self._vf_partition_meta(data_folder)
            self._reset_cluster_state()
            self._adj_cache = None
            self._similar_cache = {}
            self._loaded = True
            return

        self._pair_oid_a = np.concatenate(chunks_a)
        self._pair_oid_b = np.concatenate(chunks_b)
        self._pair_dino_sim = np.concatenate(chunks_sim)
        self._pair_color_sim = np.concatenate(chunks_csim) if chunks_csim else None
        self._pair_sim = self._pair_dino_sim
        self._oid_to_time = oid_to_time
        self._oid_to_cls = oid_to_cls
        self._vf_feats = vf_feats
        self._vf_color = vf_color
        self._has_color = vf_color is not None
        self._vf_idx = vf_idx
        self._vf_event_oids = event_oids_arr
        # OID -> chain_id mapping for Find-Similar chain exclusion / dedup.
        # chain_id = 'ReID Chain' value if set, else the OID itself (self-chain).
        oid_to_chain = {}
        if 'ReID Chain' in events_df.columns:
            _chain_col = pd.to_numeric(events_df['ReID Chain'], errors='coerce')
            for _oid_val, _ch_val in zip(events_df['Object ID'].values, _chain_col.values):
                _oid_i = int(_oid_val)
                oid_to_chain[_oid_i] = int(_ch_val) if pd.notna(_ch_val) else _oid_i
        else:
            for _oid_val in events_df['Object ID'].values:
                _oid_i = int(_oid_val)
                oid_to_chain[_oid_i] = _oid_i
        self._oid_to_chain = oid_to_chain
        chain_to_oids = defaultdict(list)
        for _o, _ch in oid_to_chain.items():
            chain_to_oids[_ch].append(_o)
        self._chain_to_oids = dict(chain_to_oids)
        self._partition_meta = self._vf_partition_meta(data_folder)
        self._reset_cluster_state()
        self._adj_cache = None
        self._similar_cache = {}
        self._loaded = True

        # Persist for next startup
        self._save_load_pickle(data_folder)

    def _save_load_pickle(self, data_folder):
        # Pair sims stored as float16: cosine values ∈ [-1, 1] and the only
        # consumers (threshold masks, relative sort) don't need more than ~3
        # decimal digits. Halves the on-disk footprint of the pair arrays.
        # vf_idx and chain_to_oids are derived (O(N)) from vf_event_oids /
        # oid_to_chain respectively — rebuilding at load is cheaper than
        # pickling N dict entries.
        _color_sim_f16 = (self._pair_color_sim.astype(np.float16, copy=False)
                          if self._pair_color_sim is not None else None)
        self._save_pkl(data_folder, self._cache_key, "load", {
            'pair_oid_a': self._pair_oid_a,
            'pair_oid_b': self._pair_oid_b,
            'pair_dino_sim': self._pair_dino_sim.astype(np.float16, copy=False),
            'pair_color_sim': _color_sim_f16,
            'oid_to_time': self._oid_to_time,
            'oid_to_cls': self._oid_to_cls,
            'vf_feats': self._vf_feats,
            'vf_color': self._vf_color,
            'vf_event_oids': self._vf_event_oids,
            'oid_to_chain': self._oid_to_chain,
            'partition_meta': self._partition_meta,
        })

    def _reset_state_for_full_rebuild(self):
        """Scrub the fields _restore_state touched so the full-rebuild path
        sees an empty finder after an incremental attempt fails.
        """
        self._pair_oid_a = np.array([], dtype=np.int64)
        self._pair_oid_b = np.array([], dtype=np.int64)
        self._pair_dino_sim = np.array([], dtype=np.float32)
        self._pair_color_sim = None
        self._pair_sim = self._pair_dino_sim
        self._oid_to_time = {}
        self._oid_to_cls = {}
        self._oid_to_chain = {}
        self._chain_to_oids = {}
        self._vf_feats = None
        self._vf_color = None
        self._has_color = False
        self._vf_idx = {}
        self._vf_event_oids = np.array([], dtype=np.int64)
        self._partition_meta = []
        self._adj_cache = None
        self._similar_cache = {}
        self._loaded = False

    def _try_incremental_extend(self, data_folder, events_df, current_meta):
        """The cache key ignores the tail partition's size by design, so a
        fast-path restore can still be missing tail appends — catch them up.
        """
        stored_meta = self._partition_meta or []
        if current_meta == stored_meta:
            return
        changed, regression = self._partition_diff(stored_meta, current_meta)
        if regression or not changed:
            return
        self._incremental_extend(data_folder, events_df, changed, current_meta)

    def _incremental_extend(self, data_folder, events_df, changed_vf_names, current_meta):
        """Extend the restored state with new events from the listed
        visualFeatures partitions. Per-class cost is O(M*N) instead of
        O(N^2). Returns True on success, False if the caller should fall
        back to a full rebuild.
        """
        vf_dir = os.path.join(data_folder, "visualFeatures")
        dfs = []
        for name in changed_vf_names:
            try:
                df = pd.read_csv(os.path.join(vf_dir, name))
            except (pd.errors.EmptyDataError, pd.errors.ParserError, OSError):
                return False
            if not df.empty:
                dfs.append(df)
        if not dfs:
            self._partition_meta = current_meta
            return True

        vf_df = pd.concat(dfs, ignore_index=True)
        if 'View ID' not in vf_df.columns:
            return False
        vf_df = vf_df.loc[~vf_df['Object ID'].isin(self._vf_idx)]
        if vf_df.empty:
            self._partition_meta = current_meta
            return True

        _DINO_DIM = self._DINO_DIM
        vf_oids_raw = vf_df['Object ID'].to_numpy(dtype=np.int64)
        vf_feats_raw = vf_df.iloc[:, 2:].to_numpy(dtype=np.float32)
        expected_cols = self._vf_feats.shape[1] + (
            self._vf_color.shape[1] if self._vf_color is not None else 0)
        if vf_feats_raw.shape[1] != expected_cols:
            print(f"  ReID: incremental feature-dim mismatch "
                  f"(got {vf_feats_raw.shape[1]}, expected {expected_cols})")
            return False

        self._l2_normalize_rows(vf_feats_raw[:, :_DINO_DIM])
        _grp = pd.DataFrame(vf_feats_raw).groupby(vf_oids_raw, sort=False).mean()
        new_event_oids = _grp.index.to_numpy(dtype=np.int64)
        combined = _grp.to_numpy(dtype=np.float32)

        new_feats = combined[:, :_DINO_DIM].copy()
        self._l2_normalize_rows(new_feats)
        if combined.shape[1] > _DINO_DIM:
            new_color = combined[:, _DINO_DIM:].copy()
            self._l2_normalize_rows(new_color)
        else:
            new_color = None
        if (new_color is None) != (self._vf_color is None):
            return False

        old_len = self._vf_feats.shape[0]
        self._vf_feats = np.concatenate([self._vf_feats, new_feats])
        if new_color is not None:
            self._vf_color = np.concatenate([self._vf_color, new_color])
        for i, oid in enumerate(new_event_oids):
            self._vf_idx[int(oid)] = old_len + i
        self._vf_event_oids = np.concatenate([self._vf_event_oids, new_event_oids])

        # Restrict events_df scans to the new OIDs — avoids O(total) rebuild
        # of oid_to_time and chain_to_oids on every reload.
        new_ev_df = events_df.loc[events_df['Object ID'].isin(new_event_oids)]
        time_col = 'eventDateTime' if 'eventDateTime' in events_df.columns else 'dateTime'
        has_poly = ('start_polygon' in events_df.columns
                    and bool((events_df['start_polygon'] != 'All').any()))
        new_times_col = new_ev_df[time_col].values
        if new_times_col.dtype == object:
            new_times_col = pd.to_datetime(pd.Series(new_times_col)).values
        for _oid_val, _t in zip(new_ev_df['Object ID'].values, new_times_col):
            self._oid_to_time[int(_oid_val)] = _t

        if 'ReID Chain' in new_ev_df.columns:
            _chain_col = pd.to_numeric(new_ev_df['ReID Chain'], errors='coerce')
            for _oid_val, _ch_val in zip(new_ev_df['Object ID'].values, _chain_col.values):
                _oid_i = int(_oid_val)
                _ch_i = int(_ch_val) if pd.notna(_ch_val) else _oid_i
                self._oid_to_chain[_oid_i] = _ch_i
                self._chain_to_oids.setdefault(_ch_i, []).append(_oid_i)
        else:
            for _oid_val in new_ev_df['Object ID'].values:
                _oid_i = int(_oid_val)
                self._oid_to_chain.setdefault(_oid_i, _oid_i)
                self._chain_to_oids.setdefault(_oid_i, []).append(_oid_i)

        chunks_a, chunks_b, chunks_sim, chunks_csim = [], [], [], []
        new_oids_arr = new_event_oids
        all_classes = new_ev_df['Predicted Class'].dropna().unique()
        _cls_list = [c for c in all_classes if c not in self._SKIP_CLASSES]
        have_color = self._vf_color is not None
        for cls in _cls_list:
            cls_mask = events_df['Predicted Class'] == cls
            if has_poly:
                cls_mask = cls_mask & (events_df['start_polygon'] != 'All')
            cls_oids_all = events_df.loc[cls_mask, 'Object ID'].to_numpy(dtype=np.int64)
            is_new = np.isin(cls_oids_all, new_oids_arr)
            if not is_new.any():
                continue
            has_feat = pd.Series(cls_oids_all).isin(self._vf_idx).to_numpy()
            if has_feat.sum() < 2:
                continue
            new_cls_oids = cls_oids_all[is_new & has_feat]
            old_cls_oids = cls_oids_all[has_feat & ~is_new]
            for o in cls_oids_all[has_feat]:
                self._oid_to_cls[int(o)] = cls

            new_idx = np.array([self._vf_idx[int(o)] for o in new_cls_oids], dtype=np.int64)
            new_cls_feats = self._vf_feats[new_idx]
            new_times = np.array([self._oid_to_time[int(o)] for o in new_cls_oids])
            new_color_cls = self._vf_color[new_idx] if have_color else None

            if len(old_cls_oids):
                old_idx = np.array([self._vf_idx[int(o)] for o in old_cls_oids], dtype=np.int64)
                old_cls_feats = self._vf_feats[old_idx]
                old_times = np.array([self._oid_to_time[int(o)] for o in old_cls_oids])
                old_color_cls = self._vf_color[old_idx] if have_color else None
                out = self._pair_chunks(
                    new_cls_feats, old_cls_feats, new_cls_oids, old_cls_oids,
                    new_times, old_times,
                    color_l=new_color_cls, color_r=old_color_cls, symmetric=False,
                )
                if out is not None:
                    a, b, s, cs = out
                    chunks_a.append(a); chunks_b.append(b); chunks_sim.append(s)
                    if cs is not None:
                        chunks_csim.append(cs)

            if len(new_cls_oids) >= 2:
                out = self._pair_chunks(
                    new_cls_feats, new_cls_feats, new_cls_oids, new_cls_oids,
                    new_times, new_times,
                    color_l=new_color_cls, color_r=new_color_cls, symmetric=True,
                )
                if out is not None:
                    a, b, s, cs = out
                    chunks_a.append(a); chunks_b.append(b); chunks_sim.append(s)
                    if cs is not None:
                        chunks_csim.append(cs)

        old_n_pairs = len(self._pair_oid_a)
        if chunks_a:
            self._pair_oid_a = np.concatenate([self._pair_oid_a] + chunks_a)
            self._pair_oid_b = np.concatenate([self._pair_oid_b] + chunks_b)
            self._pair_dino_sim = np.concatenate([self._pair_dino_sim] + chunks_sim)
            self._pair_sim = self._pair_dino_sim
            if have_color and chunks_csim:
                base = (self._pair_color_sim
                        if self._pair_color_sim is not None
                        else _EMPTY_F32)
                self._pair_color_sim = np.concatenate([base] + chunks_csim)

        # Persistence (_extend_adj_cache + _save_adj_npz + _save_load_pickle)
        # is full-rewrite, not incremental — ~10s regardless of delta size.
        # For tiny deltas it costs more than just redoing the catch-up next
        # launch. Partition rotation triggers a full-rebuild path that writes
        # a fresh snapshot, so staleness is bounded to one partition.
        if len(new_event_oids) < self._PERSIST_DELTA_THRESHOLD:
            self._similar_cache = {}
            self._reset_cluster_state()
            self._partition_meta = current_meta
            self._loaded = True
            print(f"  ReID: incremental +{len(new_event_oids)} events "
                  f"({len(self._pair_sim)} pairs total, persist deferred)")
            return True

        self._extend_adj_cache(
            self._pair_oid_a[old_n_pairs:],
            self._pair_oid_b[old_n_pairs:],
            self._pair_dino_sim[old_n_pairs:],
        )
        self._similar_cache = {}
        self._reset_cluster_state()
        self._partition_meta = current_meta
        self._loaded = True
        # Write adj before the load pickle: _save_load_pickle triggers the
        # stale-cache sweep, which deletes prior-key files. If we crashed
        # between saves with the inverse order, next boot would have pair
        # data but no adj, forcing a cold rebuild.
        if self._adj_cache is not None and self._color_beta == 0:
            self._save_adj_npz()
        self._save_load_pickle(data_folder)
        print(f"  ReID: incremental +{len(new_event_oids)} events "
              f"({len(self._pair_sim)} pairs total)")
        return True

    def set_threshold(self, val):
        """Update threshold for 'similar' mode and rebuild."""
        self._threshold = val
        if self._mode == 'similar':
            if self._find_origin_oid is not None:
                self._build_find_similar()
            else:
                self._build_similar(priority_oid=self._cluster_seed)

    def _build_clusters(self, progress_cb=None):
        """Build clusters using the active mode."""
        if self._find_origin_oid is not None:
            self._build_find_similar()
        elif self._mode == 'unique':
            self._build_unique(progress_cb=progress_cb)
        elif self._mode == 'similar':
            self._build_similar(progress_cb=progress_cb)

    def _build_find_similar(self):
        """Re-threshold cached similarities to origin event.
        Candidates in the origin's chain are excluded via _find_keep, and the
        remaining candidates are deduplicated by chain_id so each chain is
        represented by its highest-similarity member."""
        oid = self._find_origin_oid
        thresh = self._threshold / 100.0

        mask = (self._find_sims >= thresh) & self._find_keep
        cand_oids = self._find_oids[mask]
        cand_sims = self._find_sims[mask]
        cand_chains = self._find_chains[mask]

        # Per-chain dedup: sort by sim desc, keep first (highest-sim) per chain.
        if len(cand_oids) > 0:
            order = np.argsort(-cand_sims, kind='stable')
            cand_oids = cand_oids[order]
            cand_chains = cand_chains[order]
            seen = set()
            kept = []
            for _o, _ch in zip(cand_oids.tolist(), cand_chains.tolist()):
                if _ch in seen:
                    continue
                seen.add(_ch)
                kept.append(int(_o))
            similar_oids = kept
        else:
            similar_oids = []

        cluster = sorted([oid] + similar_oids)
        self._all_clusters = [cluster]
        self._clusters = [cluster]
        self._cluster_idx = 0
        self._refresh_info_cache()

    def _build_unique(self, progress_cb=None):
        """Star-clustering unique finder, ranked by external rarity.

        Per class (Background already excluded at pair-build time):
          1. Build greedy stars at cos >= _UNIQUE_TAU. A center claims every
             still-unclaimed neighbor above the threshold; no transitive hops,
             so the mainstream dense region forms one (or a few) non-rare stars
             instead of chaining into a giant connected component.
          2. Drop stars smaller than _UNIQUE_MIN_SIZE — a single event that is
             visually unlike everything else is almost always a tracking glitch,
             not a rare real phenomenon.
          3. Score each surviving star by external rarity:
                 rarity = 1 - median_over_members(
                     max cos to any non-cluster same-class event
                     with |t - t_member| >= _MIN_GAP_MIN
                 )
             A cluster is rare if its members are tight with each other AND
             collectively far from everything else.
          4. Sort globally by rarity descending. Cached until pairs change.
        """
        range_active = self._in_range_oids is not None

        if self._unique_cache is not None:
            self._all_clusters, self._cluster_thresh = self._unique_cache
            self._apply_class_filter()
            return

        # Disk cache only covers the full-history build.
        if not range_active and self._color_beta == 0:
            if progress_cb:
                progress_cb("ReID Unique: loading cache...", 0.05)
            _cached = self._load_pkl(self._cached_data_folder, self._cache_key, "unique")
            if _cached is not None:
                final_clusters, cluster_thresh = _cached
                self._unique_cache = (final_clusters, cluster_thresh)
                self._unique_cache_npairs = len(self._pair_sim)
                self._cluster_thresh = cluster_thresh
                self._all_clusters = final_clusters
                self._apply_class_filter()
                if progress_cb:
                    progress_cb(None, 0)
                return

        if progress_cb:
            progress_cb("ReID Unique: building adjacency...", 0.1)
        self._ensure_adj_cache(progress_cb=progress_cb)

        if progress_cb:
            progress_cb("ReID Unique: clustering...", 0.35)

        # _adj_cache neighbors are same-class (pairs are built per-class in load()), so stars are class-pure.
        raw_clusters, _ = self._greedy_star_build(
            self._UNIQUE_TAU, priority_oid=None,
            progress_cb=_scaled_progress(progress_cb, "ReID Unique", 0.35, 0.60),
        )
        stars = [sorted(c) for c in raw_clusters if len(c) >= self._UNIQUE_MIN_SIZE]

        if progress_cb:
            progress_cb("ReID Unique: scoring rarity...", 0.65)

        # One-pass class index; avoids rescanning _oid_to_cls per class below.
        # Rarity scoring compares stars to the same-class pool, so restricting
        # to in-range OIDs here is what makes "rarity within the window" work.
        in_range = self._in_range_oids  # None when no range filter
        cls_to_oids = defaultdict(list)
        for o, c in self._oid_to_cls.items():
            if o in self._vf_idx and (in_range is None or o in in_range):
                cls_to_oids[c].append(o)

        cls_to_stars = defaultdict(list)
        for si, star in enumerate(stars):
            cls_to_stars[self._oid_to_cls.get(star[0], '')].append(si)

        star_rarity = [0.0] * len(stars)
        min_gap_m = float(self._MIN_GAP_MIN)
        n_cls = max(1, len(cls_to_stars))
        for ci, (cls, star_indices) in enumerate(cls_to_stars.items()):
            if progress_cb:
                progress_cb(f"ReID Unique: scoring {cls}",
                            0.65 + 0.3 * ci / n_cls)

            cls_oids = cls_to_oids.get(cls, [])
            if not cls_oids:
                continue
            local_of = {int(o): i for i, o in enumerate(cls_oids)}
            cls_vf_idx = np.array([self._vf_idx[o] for o in cls_oids], dtype=np.int64)
            cls_feats = self._vf_feats[cls_vf_idx]
            cls_times_m = np.array(
                [self._oid_to_time[o] for o in cls_oids],
                dtype='datetime64[s]',
            ).astype(np.int64) / 60.0

            # Gather all member rows in one matmul per class.
            mem_rows = []
            star_ranges = []  # (star_idx, start, end, star_locals)
            for si in star_indices:
                star_locals = np.fromiter(
                    (local_of[o] for o in stars[si] if o in local_of),
                    dtype=np.int64,
                )
                if star_locals.size == 0:
                    continue
                start = len(mem_rows)
                mem_rows.extend(star_locals.tolist())
                star_ranges.append((si, start, start + int(star_locals.size), star_locals))
            if not mem_rows:
                continue

            mem_arr = np.array(mem_rows, dtype=np.int64)
            sim = cls_feats[mem_arr] @ cls_feats.T  # (M, Ncls)
            for row_i, local in enumerate(mem_arr):
                tq = cls_times_m[local]
                sim[row_i, np.abs(cls_times_m - tq) < min_gap_m] = -np.inf

            # Greedy claim leaves stars disjoint, so each row in `sim` belongs to
            # exactly one star — mask self-cluster in place, no per-star copy.
            for si, start, end, star_locals in star_ranges:
                sim[start:end, star_locals] = -np.inf
                best_ext = sim[start:end].max(axis=1)
                finite = best_ext[np.isfinite(best_ext)]
                if finite.size == 0:
                    star_rarity[si] = 1.0
                else:
                    star_rarity[si] = float(1.0 - np.median(finite))

        # Rank globally by rarity desc. _cluster_thresh is reused to store rarity*100 in unique mode.
        order = sorted(range(len(stars)), key=lambda i: -star_rarity[i])
        final_clusters = [stars[i] for i in order]
        self._cluster_thresh = {
            stars[i][0]: int(round(star_rarity[i] * 100)) for i in order
        }

        if progress_cb:
            progress_cb(None, 0)
        print(f"\r  ReID Unique: {len(final_clusters)} star clusters "
              f"(tau {self._UNIQUE_TAU}, min-size {self._UNIQUE_MIN_SIZE}).{' ' * 20}")

        self._unique_cache = (final_clusters, self._cluster_thresh)
        self._unique_cache_npairs = len(self._pair_sim)
        self._all_clusters = final_clusters
        if self._color_beta == 0 and not range_active:
            self._save_pkl(self._cached_data_folder, self._cache_key, "unique",
                           (final_clusters, self._cluster_thresh))
        self._apply_class_filter()

    def _adj_npz_path(self):
        return os.path.join(
            self._cache_dir(self._cached_data_folder),
            f"{self._CACHE_VERSION}_{self._cache_key}_adj.npz")

    def _try_load_adj_npz(self):
        return self._load_adj_from_path(self._adj_npz_path())

    def _try_load_latest_adj_npz(self):
        """Load the most-recent `_adj.npz` regardless of cache key — used by
        incremental after a rotation, when the adj was written under the
        prior key but still matches the restored pair table.
        """
        path = self._newest_cache_file(self._cached_data_folder, "_adj.npz")
        if path is None:
            return False
        return self._load_adj_from_path(path)

    def _load_adj_from_path(self, path):
        try:
            z = np.load(path)
            self._adj_cache = _LazyAdjCache(z['oids'], z['offsets'], z['sims'], z['nbs'])
            return True
        except FileNotFoundError:
            return False
        except Exception as _e:
            print(f"  ReID: adj cache read failed ({type(_e).__name__})")
            return False

    def _extend_adj_cache(self, new_a, new_b, new_s):
        """Append new pair edges to an existing adj cache so Find-Similar
        can skip the cold rebuild. No-op if no prior adj exists (Find-Similar
        will still build from the pair table on first click).
        """
        if self._color_beta != 0 or len(new_a) == 0:
            return
        if self._adj_cache is None and not self._try_load_latest_adj_npz():
            return
        if not isinstance(self._adj_cache, dict):
            self._adj_cache = dict(self._adj_cache.items())

        new_edges = defaultdict(list)
        for a, b, s in zip(new_a.tolist(), new_b.tolist(), new_s.tolist()):
            a, b, s = int(a), int(b), float(s)
            new_edges[a].append((s, b))
            new_edges[b].append((s, a))

        for oid, edges in new_edges.items():
            old = self._adj_cache.get(oid)
            old_sims, old_nbs = old if old else (_EMPTY_F32, [])
            edge_sims = np.fromiter((s for s, _ in edges), dtype=np.float32, count=len(edges))
            edge_nbs = [nb for _, nb in edges]
            all_sims = np.concatenate([old_sims, edge_sims])
            all_nbs = list(old_nbs) + edge_nbs
            order = np.argsort(-all_sims, kind='stable')
            self._adj_cache[oid] = (all_sims[order], [all_nbs[i] for i in order])

    def _save_adj_npz(self):
        if not self._adj_cache:
            return
        lazy = self._ensure_lazy_adj()
        self._save_adj_npz_flat(*lazy.flat_arrays())

    def _ensure_adj_cache(self, progress_cb=None):
        """Build sorted adjacency once as a flat-CSR _LazyAdjCache.

        Each undirected pair (a,b,s) is expanded to two directed edges, then a
        single np.lexsort orders all edges by (src ASC, sim DESC) so within
        each src group neighbors are already sorted by descending sim. Group
        offsets come from np.unique. No Python-level loop over the pair table.

        When _in_range_oids is set, only pairs with both endpoints in range
        are used and the npz cache is neither read nor written (full-history
        cache would overcount neighbors outside the active range).
        """
        if self._adj_cache is not None:
            return
        range_active = self._in_range_oids is not None
        # Disk fast path: only valid when beta=0 and no range filter (otherwise
        # pair sims have been blended with color, or the cached adjacency
        # covers OIDs outside the active range).
        if not range_active and self._color_beta == 0:
            if progress_cb:
                progress_cb("ReID: loading adjacency cache...", 0.1)
            if self._try_load_adj_npz():
                return
        if range_active:
            in_range_arr = np.fromiter(self._in_range_oids, dtype=np.int64,
                                       count=len(self._in_range_oids))
            mask = (np.isin(self._pair_oid_a, in_range_arr) &
                    np.isin(self._pair_oid_b, in_range_arr))
            pa = self._pair_oid_a[mask]
            pb = self._pair_oid_b[mask]
            ps = self._pair_sim[mask]
        else:
            pa, pb, ps = self._pair_oid_a, self._pair_oid_b, self._pair_sim

        if len(ps) == 0:
            self._adj_cache = _LazyAdjCache(
                np.empty(0, dtype=np.int64),
                np.zeros(1, dtype=np.int64),
                np.empty(0, dtype=np.float32),
                np.empty(0, dtype=np.int64),
            )
            return

        if progress_cb:
            progress_cb("ReID Similar: expanding edges...", 0.15)
        src = np.concatenate([pa, pb]).astype(np.int64, copy=False)
        dst = np.concatenate([pb, pa]).astype(np.int64, copy=False)
        sim = np.concatenate([ps, ps]).astype(np.float32, copy=False)

        if progress_cb:
            progress_cb("ReID Similar: sorting edges...", 0.40)
        # lexsort: last key is primary. Sort by src ASC, then sim DESC within group.
        order = np.lexsort((-sim, src))
        src = src[order]
        sim_sorted = sim[order]
        nbs_sorted = dst[order]
        del dst, sim, order

        if progress_cb:
            progress_cb("ReID Similar: building offsets...", 0.85)
        unique_oids, group_starts = np.unique(src, return_index=True)
        offsets = np.empty(len(unique_oids) + 1, dtype=np.int64)
        offsets[:-1] = group_starts
        offsets[-1] = len(src)

        self._adj_cache = _LazyAdjCache(unique_oids, offsets, sim_sorted, nbs_sorted)

        if self._color_beta == 0 and not range_active:
            self._save_adj_npz_flat(unique_oids, offsets, sim_sorted, nbs_sorted)

    def _save_adj_npz_flat(self, oids, offsets, sims_flat, nbs_flat):
        os.makedirs(self._cache_dir(self._cached_data_folder), exist_ok=True)
        try:
            np.savez(self._adj_npz_path(),
                     oids=oids, offsets=offsets, sims=sims_flat, nbs=nbs_flat)
        except Exception as _e:
            print(f"  ReID: adj cache write failed ({type(_e).__name__})")

    def _ensure_lazy_adj(self):
        """Promote a dict adj cache to _LazyAdjCache. No-op if already lazy.
        Dict form only appears post-_extend_adj_cache; this consolidates it
        back to the canonical CSR form so all downstream consumers see one
        type."""
        adj = self._adj_cache
        if isinstance(adj, _LazyAdjCache):
            return adj
        n_oids = len(adj)
        oids_arr = np.fromiter(adj.keys(), dtype=np.int64, count=n_oids)
        oids_arr.sort()
        degrees = np.fromiter(
            (len(adj[int(o)][0]) for o in oids_arr),
            dtype=np.int64, count=n_oids)
        offsets = np.empty(n_oids + 1, dtype=np.int64)
        offsets[0] = 0
        np.cumsum(degrees, out=offsets[1:])
        total = int(offsets[-1])
        sims = np.empty(total, dtype=np.float32)
        nbs = np.empty(total, dtype=np.int64)
        for i, o in enumerate(oids_arr.tolist()):
            s, e = int(offsets[i]), int(offsets[i + 1])
            v_sims, v_nbs = adj[int(o)]
            sims[s:e] = v_sims
            nbs[s:e] = v_nbs
        lazy = _LazyAdjCache(oids_arr, offsets, sims, nbs)
        self._adj_cache = lazy
        return lazy

    def _greedy_star_build(self, threshold, priority_oid=None, progress_cb=None):
        """Vectorized greedy star clustering on the current adj cache.

        Returns (clusters, cluster_scores). Each cluster is a list of OIDs
        with the center at index 0. cluster_scores[i] is the average edge
        sim from the center to its claimed members (0.0 for centers with
        no above-threshold neighbors).

        Centers are processed in (degree DESC, oid DESC) order — same
        tiebreaker as the legacy `degrees.sort(reverse=True)`.

        progress_cb is called with frac in [0, 1]; the caller scales/labels.
        """
        adj = self._ensure_lazy_adj()
        oids_arr, offsets, sims_flat, nbs_flat = adj.flat_arrays()
        nbs_idx_flat = adj.nbs_idx_flat  # one global searchsorted, cached
        n_oids = len(oids_arr)
        if n_oids == 0:
            return [], []

        if progress_cb:
            progress_cb("ranking degrees...", 0.10)

        # Sims are sorted DESC within each group, so above-threshold entries
        # are the prefix of each slice. Cumulative count + diff gives every
        # cutoff in one O(N) pass — no Python loop, no per-oid searchsorted.
        above = (sims_flat >= threshold)
        cum = np.empty(len(sims_flat) + 1, dtype=np.int64)
        cum[0] = 0
        np.cumsum(above, dtype=np.int64, out=cum[1:])
        cutoffs_arr = cum[offsets[1:]] - cum[offsets[:-1]]

        # (degree DESC, oid DESC) — last lexsort key is primary.
        deg_order = np.lexsort((-oids_arr, -cutoffs_arr))

        if progress_cb:
            progress_cb("clustering...", 0.20)

        claimed_mask = np.zeros(n_oids, dtype=bool)
        clusters = []
        cluster_scores = []

        def _claim_star(center_idx):
            cutoff = int(cutoffs_arr[center_idx])
            center_oid = int(oids_arr[center_idx])
            if cutoff == 0:
                claimed_mask[center_idx] = True
                return [center_oid], 0.0
            s = int(offsets[center_idx])
            nb_idx = nbs_idx_flat[s:s + cutoff]
            sim_arr = sims_flat[s:s + cutoff]
            keep = ~claimed_mask[nb_idx]
            claimed_mask[center_idx] = True
            if not keep.any():
                return [center_oid], 0.0
            kept_idx = nb_idx[keep]
            kept_sims = sim_arr[keep]
            claimed_mask[kept_idx] = True
            members = [center_oid] + oids_arr[kept_idx].tolist()
            avg_sim = float(kept_sims.sum()) / float(len(kept_idx))
            return members, avg_sim

        if priority_oid is not None:
            pi = int(np.searchsorted(oids_arr, priority_oid))
            if pi < n_oids and int(oids_arr[pi]) == priority_oid:
                members, avg_sim = _claim_star(pi)
                clusters.append(members)
                cluster_scores.append(avg_sim)

        n_active = int((cutoffs_arr > 0).sum())
        if n_active > 0:
            _step = max(1, n_active // 50)
            done = 0
            for ci in deg_order:
                if cutoffs_arr[ci] == 0:
                    break  # sorted desc — remaining all have cutoff 0
                if claimed_mask[ci]:
                    continue
                members, avg_sim = _claim_star(int(ci))
                clusters.append(members)
                cluster_scores.append(avg_sim)
                if progress_cb and (done % _step) == 0:
                    progress_cb("clustering...", 0.20 + 0.75 * done / n_active)
                done += 1

        return clusters, cluster_scores

    def _build_similar(self, priority_oid=None, progress_cb=None):
        """Greedy star clusters at current threshold — highest-degree center claims neighbors.
        If priority_oid is set, its cluster is built first so it never loses members."""
        if progress_cb:
            progress_cb("ReID Similar: starting...", 0.02)

        range_active = self._in_range_oids is not None

        # Disk fast path: skip both adj build AND clustering when we have a
        # cached cluster list for this threshold/beta. Only valid for the
        # default priority (None), beta=0, AND no range filter.
        if priority_oid is None and self._color_beta == 0 and not range_active:
            _disk_name = f"sim_t{int(self._threshold)}"
            if progress_cb:
                progress_cb("ReID Similar: loading cache...", 0.05)
            _cached = self._load_pkl(self._cached_data_folder, self._cache_key, _disk_name)
            if _cached is not None:
                self._all_clusters = _cached
                self._similar_cache[(self._threshold, None)] = _cached
                self._apply_class_filter()
                if progress_cb:
                    progress_cb(None, 0)
                return

        # Checked before adj build so a cache hit skips that work.
        cache_key = (self._threshold, priority_oid)
        if cache_key in self._similar_cache:
            self._all_clusters = self._similar_cache[cache_key]
            self._apply_class_filter()
            if progress_cb:
                progress_cb(None, 0)
            return

        self._ensure_adj_cache(progress_cb=progress_cb)

        if progress_cb:
            progress_cb("ReID Similar: clustering...", 0.05)

        self._cluster_thresh = {}
        threshold = self._threshold / 100.0

        clusters, cluster_scores = self._greedy_star_build(
            threshold, priority_oid=priority_oid,
            progress_cb=_scaled_progress(progress_cb, "ReID Similar", 0.05, 0.95),
        )

        # Sort by similarity descending, then size descending
        order = sorted(range(len(clusters)),
                       key=lambda i: (-cluster_scores[i], -len(clusters[i])))
        clusters = [clusters[i] for i in order]

        # Cap cache size.
        if len(self._similar_cache) > 16:
            oldest = list(self._similar_cache.keys())[:len(self._similar_cache) - 8]
            for k in oldest:
                del self._similar_cache[k]
        self._similar_cache[cache_key] = clusters
        self._all_clusters = clusters
        # Disk persistence only for full-history builds.
        if priority_oid is None and self._color_beta == 0 and not range_active:
            self._save_pkl(self._cached_data_folder, self._cache_key,
                           f"sim_t{int(self._threshold)}", clusters)
        self._apply_class_filter()
        if progress_cb:
            progress_cb(None, 0)

    def _update_seed(self):
        """Compute and cache the seed OID for the current cluster — the first element
        of the most-similar pair.  Called when the user navigates to a new cluster."""
        if not self._clusters or self._cluster_idx >= len(self._clusters):
            self._cluster_seed = None
            return
        cl = self._clusters[self._cluster_idx]
        if len(cl) < 2:
            self._cluster_seed = cl[0]
            return
        self._ensure_adj_cache()
        best_sim, best_oid = -1.0, cl[0]
        cl_set = set(cl)
        for a in cl:
            if a not in self._adj_cache:
                continue
            a_sims, nb_oids = self._adj_cache[a]
            for j in range(len(nb_oids)):
                if a_sims[j] <= best_sim:
                    break  # sorted desc: can't beat current best
                if nb_oids[j] in cl_set:
                    best_sim = a_sims[j]
                    best_oid = a
                    break
        self._cluster_seed = best_oid

    def find_cluster_by_oid(self, oid):
        """Return the index in self._clusters that contains oid, or 0."""
        for i, cl in enumerate(self._clusters):
            if oid in cl:
                return i
        return 0

    def _apply_class_filter(self):
        """Filter clusters by active class buttons."""
        active = {
            b.text for b in GUI_utils.buttons
            if b.class_color is not None and GUI_utils.button_states.get(b.text, True)
        }
        self._active_classes = active
        if self._find_origin_oid is not None:
            return  # find-similar-to mode shows all classes
        self._clusters = [c for c in self._all_clusters
                          if self._oid_to_cls.get(c[0], '') in active]
        self._cluster_idx = min(self._cluster_idx, max(len(self._clusters) - 1, 0))
        self._refresh_info_cache()

    def set_time_range(self, start_ts, end_ts):
        """Restrict cluster build to events with times in [start_ts, end_ts],
        or pass (None, None) for full history. No-op when the range is
        unchanged from the prior call, so deactivate→reactivate with the
        same range reuses the cached build."""
        if start_ts is None or end_ts is None:
            new_key = None
        else:
            s = np.datetime64(pd.Timestamp(start_ts), 'ns')
            e = np.datetime64(pd.Timestamp(end_ts), 'ns')
            if e < s:
                s, e = e, s
            new_key = (s, e)
        if new_key == self._range_key:
            return

        if new_key is None:
            self._in_range_oids = None
        else:
            s, e = new_key
            self._in_range_oids = {o for o, t in self._oid_to_time.items()
                                   if s <= t <= e}
        self._range_key = new_key
        self._adj_cache = None
        self._unique_cache = None
        self._similar_cache = {}

    def check_class_filter(self):
        """Re-check active classes. Returns True if visible clusters changed."""
        active = {
            b.text for b in GUI_utils.buttons
            if b.class_color is not None and GUI_utils.button_states.get(b.text, True)
        }
        if active != self._active_classes:
            old_n = len(self._clusters)
            self._apply_class_filter()
            return len(self._clusters) != old_n
        return False

    def class_cluster_counts(self):
        """Return dict of class → cluster count (all classes)."""
        counts = defaultdict(int)
        for c in self._all_clusters:
            cls = self._oid_to_cls.get(c[0], '')
            counts[cls] += 1
        return dict(counts)

    def cluster_count(self):
        return len(self._clusters)

    def current_filter_str(self):
        if not self._clusters:
            return "-1"
        key = (id(self._clusters), self._cluster_idx)
        if self._filter_str_key != key:
            self._filter_str_cache = " ".join(str(o) for o in self._clusters[self._cluster_idx])
            self._filter_str_key = key
        return self._filter_str_cache

    def current_cluster_rows(self, events_df):
        """Return cached df row indices for the active cluster's OIDs."""
        if not self._clusters:
            return np.empty(0, dtype=np.int64)
        # _df_version (not id(oid_map)) avoids id-reuse aliasing after GC.
        key = (_df_version, id(self._clusters), self._cluster_idx)
        if self._cluster_rows_key != key:
            oid_map = events_df.attrs.get('_oid_to_iloc')
            cl = self._clusters[self._cluster_idx]
            if oid_map:
                rows = [oid_map[int(o)] for o in cl if int(o) in oid_map]
            else:
                _oid_arr = events_df['Object ID'].to_numpy()
                rows = np.flatnonzero(np.isin(_oid_arr, np.asarray(cl, dtype=_oid_arr.dtype))).tolist()
            self._cluster_rows_cache = np.asarray(rows, dtype=np.int64)
            self._cluster_rows_key = key
        return self._cluster_rows_cache

    def _refresh_info_cache(self):
        """Rebuild cached info text (call when cluster_idx or clusters change)."""
        if not self._clusters:
            if self._find_origin_oid is not None:
                self._info_cache = f"No similar events found for event {self._find_origin_oid}"
            else:
                self._info_cache = "No ReID clusters found"
            return
        cl = self._clusters[self._cluster_idx]
        n = len(cl)
        cls = self._oid_to_cls.get(cl[0], "?")
        cl_times = [self._oid_to_time[o] for o in cl if o in self._oid_to_time]
        if len(cl_times) >= 2:
            span = float((max(cl_times) - min(cl_times)) / np.timedelta64(1, 'm'))
            if span < 120:
                span_str = f"{span:.0f}min"
            elif span < 1440:
                span_str = f"{span / 60:.1f}h"
            else:
                span_str = f"{span / 1440:.1f}d"
        else:
            span_str = "?"
        show_n = min(n, 4)
        ids_str = ", ".join(str(o) for o in cl[:show_n])
        if n > show_n:
            ids_str += f" +{n - show_n} more"
        thresh_str = ""
        if self._mode == 'unique':
            rarity_v = self._cluster_thresh.get(cl[0])
            if rarity_v is not None:
                thresh_str = f" | rarity {rarity_v}"
        elif self._mode == 'similar':
            thresh_str = f" | thresh {self._threshold}"
        if self._find_origin_oid is not None:
            self._info_cache = (f"Similar to event {self._find_origin_oid} | "
                                f"{cls} | {n} events | span {span_str}{thresh_str} | {ids_str}")
        else:
            self._info_cache = (f"Cluster {self._cluster_idx + 1}/{len(self._clusters)} | "
                                f"{cls} | {n} events | span {span_str}{thresh_str} | {ids_str}")

    def draw(self, frame):
        if not self.active:
            return frame
        w = frame.shape[1]
        bar_h = 36
        # Darken only the top bar region (avoids full-frame copy)
        roi = frame[:bar_h]
        overlay = roi.copy()
        cv.rectangle(overlay, (0, 0), (w, bar_h), (0, 0, 0), -1)
        cv.addWeighted(overlay, 0.7, roi, 0.3, 0, roi)
        cv.rectangle(frame, (0, bar_h - 1), (w, bar_h), (0, 180, 255), 1)
        cv.putText(frame, self._info_cache, (10, bar_h - 10),
                   cv.FONT_HERSHEY_SIMPLEX, 0.50, (0, 200, 255), 1, cv.LINE_AA)
        return frame

    @property
    def active_button_name(self):
        return "Find Uniques" if self._mode == 'unique' else "Find Identicals"

    def _compute_component_sims(self):
        """Compute per-event DINOv2/color similarities to the chain, cache both.
        Score for each candidate = max cosine sim against any chain member, so the
        press-F threshold means the same thing as a Find-Similarities pair sim
        (which is also computed event-vs-event). Called once on mode entry; beta
        changes only re-blend the cached scalars."""
        chain_idx = self._find_origin_idx
        dino_chain = self._vf_feats[chain_idx]
        self._find_dino_sims = (self._vf_feats @ dino_chain.T).max(axis=1)
        if self._vf_color is not None:
            color_chain = self._vf_color[chain_idx]
            self._find_color_sims = (self._vf_color @ color_chain.T).max(axis=1)
        else:
            self._find_color_sims = None

    def _recompute_find_sims(self):
        """Blend cached dino/color sims with current beta. O(N) per beta change."""
        if self._find_origin_idx is None:
            return
        if self._find_dino_sims is None:
            self._compute_component_sims()
        beta = self._color_beta / 100.0
        if beta > 0 and self._find_color_sims is not None:
            self._find_sims = ((1.0 - beta) * self._find_dino_sims +
                               beta * self._find_color_sims)
        else:
            self._find_sims = self._find_dino_sims
        self._build_find_similar()

    def _reblend_pair_sims(self):
        """Reblend pre-computed pair sims with current beta. Invalidates
        derived caches only when the sim array is actually rebuilt."""
        beta = self._color_beta / 100.0
        prev_sim = self._pair_sim
        if beta > 0 and self._pair_color_sim is not None:
            self._pair_sim = ((1.0 - beta) * self._pair_dino_sim +
                              beta * self._pair_color_sim)
        else:
            self._pair_sim = self._pair_dino_sim  # no copy needed — never mutated in place
        if prev_sim is not self._pair_sim:
            self._adj_cache = None
            self._similar_cache = {}
            self._unique_cache = None

    def set_color_beta(self, val):
        self._color_beta = val
        if self._find_origin_oid is not None:
            self._reblend_pair_sims()
            self._recompute_find_sims()
        elif self._mode == 'similar':
            self._reblend_pair_sims()
            self._build_similar(priority_oid=self._cluster_seed)

    def find_similar_to(self, origin_oid):
        """Enter 'find similar to this event' mode — show only the cluster containing origin_oid.
        Events in the origin's ReID chain are hidden (they're the same event by definition),
        and results are deduplicated by chain so each chain contributes at most one event."""
        oid = int(origin_oid)
        if not self._loaded or oid not in self._vf_idx:
            return False

        # Gather the per-event fingerprints of every event in the origin's ReID
        # chain, so a query on the pre-turn part of a human's walk can also be
        # matched against candidates that share a post-turn view.
        origin_chain = self._oid_to_chain.get(oid, oid)
        chain_oids = list(self._chain_to_oids.get(origin_chain, ()))
        if oid not in chain_oids:
            chain_oids.append(oid)
        chain_idx = [self._vf_idx[o] for o in chain_oids if o in self._vf_idx]
        if not chain_idx:
            return False  # should be unreachable: oid is in _vf_idx by the guard above

        self._find_origin_oid = oid
        self._mode = 'similar'
        self.active = True

        self._find_origin_idx = np.array(chain_idx, dtype=np.int64)
        self._find_oids = self._vf_event_oids

        self._find_chains = np.array(
            [self._oid_to_chain.get(int(o), int(o)) for o in self._find_oids],
            dtype=np.int64,
        )
        self._find_keep = self._find_chains != origin_chain

        # Minimum-gap filter: exclude candidates within _MIN_GAP_MIN minutes of
        # ANY chain member (not just the origin event), matching the chain-wide
        # query. Mirrors the gap rule in the Find-Similarities pair builder.
        chain_times = np.array(
            [self._oid_to_time[o] for o in chain_oids if o in self._oid_to_time],
            dtype='datetime64[ns]',
        )
        if len(chain_times) > 0:
            cand_times = np.array(
                [self._oid_to_time.get(int(o), np.datetime64('NaT', 'ns'))
                 for o in self._find_oids],
                dtype='datetime64[ns]',
            )
            min_gap = np.timedelta64(int(self._MIN_GAP_MIN * 60), 's')
            # Broadcast: min over chain times of |cand - chain_t|.
            # NaT comparisons return False → unknown-time candidates are kept.
            gaps = np.abs(cand_times[:, None] - chain_times[None, :]).min(axis=1)
            self._find_keep &= ~(gaps < min_gap)

        self._recompute_find_sims()
        return True

    def _clear_find_similar(self):
        """Clear find-similar-to state without changing active/button state."""
        self._find_origin_oid = None
        self._find_origin_idx = None
        self._find_dino_sims = None
        self._find_color_sims = None
        self._find_sims = self._find_oids = self._find_keep = None
        self._find_chains = None

    def deactivate(self, update_button=True):
        """Stop the ReID finder. By default also resets the Find Uniques /
        Find Identicals panel buttons — pass update_button=False when the
        ReID cluster workflow itself is still live (e.g. 'f' overlays a
        find-similar-to-event view on top and the original button should
        stay lit until 'f' is pressed a second time to exit)."""
        self.active = False
        self._cluster_seed = None
        self._clear_find_similar()
        # _range_key and caches are preserved so the next activation with
        # the same range reuses the cached build; set_time_range invalidates
        # only when the new range differs.
        if update_button:
            for btn in ("Find Uniques", "Find Identicals"):
                GUI_utils.change_state(btn, False)
                GUI_utils.set_button_count(btn, None)


_reid_finder = _ReIDFinder()


# ── CLIP Similar Finder ────────────────────────────────────────────────────
class _CLIPSimilarFinder:
    """Find category/attribute-similar events using CLIP image features.

    Sibling to _ReIDFinder. Where DINOv2 finds the *same* object, CLIP finds
    events that are *semantically* alike (e.g. all humans with a long gun).
    CLIP features are extracted on demand and cached incrementally to HDF5,
    so first use is slow but subsequent queries are instant.
    """

    _SKIP_CLASSES = {'Background', _NA_SENTINEL}
    _N_CROPS = 5
    # Threshold is in tenths-of-a-percent (int) so the trackbar supports
    # 0.1% steps: 0 → 0.0%, 999 → 99.9%. Fractional sim = _threshold/1000.
    # Dynamic init (search_by_text / find_similar_to) picks a value that
    # yields ≥1 match; the user can drag down to 0 to see everything.
    _THRESH_MIN = 0
    _THRESH_MAX = 999
    _MAX_CLUSTER_SIZE = 500  # cap filter-string length for very permissive thresholds

    def __init__(self):
        self.active = False
        self._loaded = False
        self._mode = None                 # None or 'text'
        self._threshold = 750  # 75.0% in tenths-of-percent
        self._clusters = []
        self._cluster_idx = 0
        self._oid_to_cls = {}
        self._info_cache = ""

        # Populated on first encode:
        self._clf = None                  # lazy CLIPClassifier
        self._cache = None                # lazy EmbeddingCache
        self._shard_store = None          # lazy ClipPooledShardStore
        self._shards_loaded = False
        self._feats = None                # (N, 512) pooled L2-normalized per event
        self._feat_oids = None            # (N,) int64 OID for each row of _feats
        self._oid_to_feat_idx = {}
        self._oid_to_partition = {}
        self._valid_oids_arr = np.empty((0,), dtype=np.int64)

        # Text-prompt mode cache (so threshold drag is a plain threshold, no re-encode):
        self._text_prompt = ""            # last non-empty prompt (for re-open prefill)
        self._text_embedding = None       # (512,) L2-normalized text feature
        self._text_sims = None            # (N,) cosine sim to text embedding
        self._text_oids = None            # (N,) OIDs aligned to _text_sims

        self._data_folder = None
        self._images_dir = None
        self._sensor_id = None

        # filter_str cache
        self._filter_str_cache = ""
        self._filter_str_key = None

    def load(self, data_folder, events_df, images_dir, sensor_id):
        """Lightweight load — just builds an oid -> class map so Background
        events can be filtered. No CLIP model or HDF5 work here; those are
        lazy on first query."""
        # On folder switch the encoded features and open HDF5 belong to the
        # previous folder. Skipping this drop would serve stale OIDs.
        if data_folder != self._data_folder:
            if self._cache is not None:
                try:
                    self._cache.close()
                except Exception:
                    pass
            self._cache = None
            self._shard_store = None
            self._shards_loaded = False
            self._feats = None
            self._feat_oids = None
            self._oid_to_feat_idx = {}
            self._text_embedding = None
            self._text_sims = None
            self._text_oids = None

        self._data_folder = data_folder
        self._images_dir = images_dir
        self._sensor_id = sensor_id

        oids = events_df['Object ID'].values
        classes = events_df.get('Predicted Class')
        if classes is not None:
            self._oid_to_cls = {int(o): (c if isinstance(c, str) else '')
                                for o, c in zip(oids, classes.values)}
        else:
            self._oid_to_cls = {}

        # Map oid -> source partition so newly-encoded pooled vectors can be
        # written back to the correct clip_pooled/part_NNNN.npz shard. Falls
        # back to partition 0 for legacy single-CSV layouts.
        if '_partition_idx' in events_df.columns:
            self._oid_to_partition = {
                int(o): int(p) for o, p in zip(
                    oids, events_df['_partition_idx'].values)
            }
        else:
            self._oid_to_partition = {int(o): 0 for o in oids}

        bg = self._SKIP_CLASSES
        self._valid_oids_arr = np.fromiter(
            (o for o, c in self._oid_to_cls.items() if c not in bg),
            dtype=np.int64,
        )
        self._valid_oids_arr.sort()

        self._loaded = True

    def _ensure_clip_and_cache(self, progress_cb=None):
        """Lazy-load CLIP model + open HDF5 cache on first use."""
        if self._clf is not None and self._cache is not None:
            return
        if progress_cb:
            progress_cb("CLIP: loading model...", 0.02)
        from clip_utils import CLIPClassifier
        from config_loader import load_config, per_sensor
        from clip_similar_embedding_cache import EmbeddingCache, _preprocess_hash

        cfg = load_config()
        clip_prompts = per_sensor(cfg, "clip_prompts", self._sensor_id)
        try:
            clip_model_name = per_sensor(cfg, "clip_model", self._sensor_id)
        except AttributeError:
            clip_model_name = 'ViT-B-32'
        try:
            clip_pretrained = per_sensor(cfg, "clip_pretrained", self._sensor_id)
        except AttributeError:
            clip_pretrained = 'openai'
        try:
            clip_force_modality = per_sensor(cfg, "clip_force_modality", self._sensor_id)
        except AttributeError:
            clip_force_modality = 'visible'

        import torch
        device = "cuda" if torch.cuda.is_available() else "cpu"
        self._clf = CLIPClassifier(
            model_name=clip_model_name, pretrained=clip_pretrained,
            device=device, prompts=clip_prompts,
            force_modality=clip_force_modality,
        )

        if progress_cb:
            progress_cb("CLIP: opening cache...", 0.05)
        h5_path = os.path.join(self._data_folder, "clip_similar_embeddings.h5")
        feature_dim = int(getattr(self._clf, "feature_dim", 512))
        preprocess_hash = _preprocess_hash(self._clf)
        self._cache = EmbeddingCache(
            h5_path=h5_path,
            images_dir=self._images_dir,
            model_name=clip_model_name,
            pretrained=clip_pretrained,
            force_modality=clip_force_modality,
            preprocess_hash=preprocess_hash,
            feature_dim=feature_dim,
        )

        from clip_pooled_shard_store import ClipPooledShardStore
        shard_dir = os.path.join(self._data_folder, "clip_pooled")
        self._shard_store = ClipPooledShardStore(
            base_dir=shard_dir,
            model_name=clip_model_name,
            pretrained=clip_pretrained,
            force_modality=clip_force_modality,
            preprocess_hash=preprocess_hash,
            feature_dim=feature_dim,
        )

    _CHUNK_EVENTS = 5000   # progress granularity for cache reads / encodes

    def _encode_and_pool(self, oids_to_compute, progress_cb=None):
        """Return dict {oid: pooled_512} for `oids_to_compute`, encoding any
        crops missing from the HDF5 cache in batched GPU passes.

        Chunked so warm-cache loads still fire per-chunk progress (one call to
        get_or_compute is opaque: it does one big fancy-index HDF5 read and
        doesn't tick `progress_cb` when all events are cache hits).
        """
        if not oids_to_compute:
            return {}

        oids_list = list(oids_to_compute)
        total_events = len(oids_list)
        out = {}

        if progress_cb:
            progress_cb(f"CLIP: reading cached features 0/{total_events}", 0.10)

        for chunk_start in range(0, total_events, self._CHUNK_EVENTS):
            chunk = oids_list[chunk_start:chunk_start + self._CHUNK_EVENTS]
            chunk_len = len(chunk)

            def _enc_cb(done, total, _cs=chunk_start, _cl=chunk_len):
                if progress_cb and total > 0:
                    # Map per-chunk encoding progress into this chunk's slice
                    # of the overall [0.10, 0.90] range.
                    frac_in_chunk = done / total
                    overall = (_cs + frac_in_chunk * _cl) / total_events
                    progress_cb(f"CLIP: encoding crops {done}/{total}",
                                0.10 + 0.80 * overall)

            per_event = self._cache.get_or_compute(
                chunk, self._clf,
                n_crops=self._N_CROPS, progress_cb=_enc_cb,
            )
            for oid, mat in per_event.items():
                if mat is None or mat.size == 0:
                    continue
                pooled = mat.mean(axis=0).astype(np.float32)
                n = float(np.linalg.norm(pooled))
                if n > 0:
                    pooled /= n
                out[int(oid)] = pooled

            if progress_cb:
                done = min(total_events, chunk_start + chunk_len)
                progress_cb(
                    f"CLIP: reading cached features {done}/{total_events}",
                    0.10 + 0.80 * (done / total_events))

        return out

    def _apply_background_filter(self, oids):
        bg = self._SKIP_CLASSES
        oid_to_cls = self._oid_to_cls
        return [int(o) for o in oids if oid_to_cls.get(int(o), '') not in bg]

    def set_threshold(self, v):
        v = max(self._THRESH_MIN, min(self._THRESH_MAX, int(v)))
        if v == self._threshold:
            return
        self._threshold = v
        self._build_text_results()
        self._refresh_info_cache()

    def _merge_pooled(self, pooled_map):
        """Append newly-computed pooled vectors to the in-memory matrix."""
        new_oids = np.asarray(list(pooled_map.keys()), dtype=np.int64)
        new_vecs = np.stack([pooled_map[int(o)] for o in new_oids]).astype(np.float32)
        self._extend_feats(new_oids, new_vecs)

    def _extend_feats(self, new_oids: np.ndarray, new_vecs: np.ndarray):
        """Append rows to (_feats, _feat_oids, _oid_to_feat_idx) incrementally."""
        if self._feats is None:
            base = 0
            self._feats = new_vecs
            self._feat_oids = new_oids
        else:
            base = self._feats.shape[0]
            self._feats = np.vstack([self._feats, new_vecs])
            self._feat_oids = np.concatenate([self._feat_oids, new_oids])
        for i, o in enumerate(new_oids):
            self._oid_to_feat_idx[int(o)] = base + i

    def _invalidate_filter_str(self):
        self._filter_str_key = None

    def _clear_find_similar(self):
        self._text_embedding = None
        self._text_sims = None
        self._text_oids = None
        # _text_prompt is preserved for re-open prefill, even across deactivate.
        self._mode = None
        self._clusters = []
        self._cluster_idx = 0
        self._invalidate_filter_str()

    def deactivate(self):
        """Stop the CLIP text-prompt finder and reset its panel button.
        Callers that are only clearing internal state (keeping the Prompt
        Search workflow live, e.g. 'f' overlaying a seed search on an open
        grid) should call `_clear_find_similar()` directly instead."""
        self.active = False
        self._clear_find_similar()
        GUI_utils.change_state("Prompt Search", False)
        GUI_utils.set_button_count("Prompt Search", None)

    def _load_shards_into_feats(self, progress_cb=None):
        """Bulk-load valid pooled vectors from the npz shards into _feats."""
        if progress_cb:
            progress_cb("CLIP: loading pooled shards...", 0.06)
        shard_oids, shard_feats = self._shard_store.load_all()
        if not shard_oids.size:
            return
        # Vectorized membership test against the precomputed valid set.
        # A shard may carry events from a wider previous session or events
        # that have since been classified as Background.
        keep = np.isin(shard_oids, self._valid_oids_arr, assume_unique=False)
        if not keep.any():
            return
        kept_oids = shard_oids[keep].astype(np.int64, copy=False)
        kept_feats = shard_feats[keep].astype(np.float32, copy=False)
        self._extend_feats(kept_oids, kept_feats)

    def _build_all_features(self, progress_cb=None):
        """Encode every non-Background event. Three layers, fastest first:
          1) clip_pooled/part_NNNN.npz shards — one mean-pooled vector per
             event, loaded in bulk via np.load (skips per-event listdir +
             per-crop HDF5 reads).
          2) per-crop HDF5 cache — pool on the fly for any oid the shards
             don't cover.
          3) GPU encode — only for oids missing from the HDF5 too.
        Newly pooled vectors are appended to the shards so the next session
        skips straight to step 1."""
        if not self._shards_loaded and self._shard_store is not None:
            self._load_shards_into_feats(progress_cb=progress_cb)
            self._shards_loaded = True

        all_oids = list(self._oid_to_cls.keys())
        non_bg = self._apply_background_filter(all_oids)
        need = [o for o in non_bg if o not in self._oid_to_feat_idx]
        if not need:
            return
        pooled = self._encode_and_pool(need, progress_cb=progress_cb)
        if not pooled:
            return
        self._merge_pooled(pooled)
        if self._shard_store is None:
            return
        new_oids = np.asarray(list(pooled.keys()), dtype=np.int64)
        new_feats = np.stack(
            [pooled[int(o)] for o in new_oids]
        ).astype(np.float16)
        try:
            self._shard_store.append_grouped(
                self._oid_to_partition, new_oids, new_feats)
        except Exception as exc:
            print(f"[CLIP] shard append failed: {exc}", flush=True)

    # ─── text-prompt search (Phase 2) ───────────────────────────────────────

    def search_by_text(self, prompt, progress_cb=None, top_k=5,
                       allowed_oids=None):
        """Run a natural-language query. Returns True on success.

        Ensures the full feature matrix is built (warmup is a no-op if the
        user already pressed Prompt Search), encodes the text prompt via
        CLIP, computes cosine sims, and filters to the top matches.

        `allowed_oids`: optional iterable of OIDs to scope the result to —
        a snapshot of the timeline's active filters (start/end, lifetime,
        class buttons, …) taken at the moment of the search. The dynamic
        top-k threshold is computed on the masked subset so a narrow time
        window doesn't pick a threshold that nothing in-window meets.
        """
        prompt = (prompt or "").strip()
        if not prompt or not self._loaded:
            return False

        self._ensure_clip_and_cache(progress_cb=progress_cb)
        self._build_all_features(progress_cb=progress_cb)
        if self._feats is None or self._feats.shape[0] < 1:
            return False

        if progress_cb:
            progress_cb("CLIP: encoding prompt...", 0.95)

        # Raw query — no surveillance prefix. The classification pipeline
        # prefixes short descriptors like "person"/"car" to anchor them as
        # surveillance photos; a descriptive free-text query is already
        # content-rich, and prefixing drags the embedding toward generic
        # surveillance-photo semantics and dilutes the specific detail.
        # Matches seed_search.encode_text on the clip-prompt-tuner branch.
        # Cache the embedding so reactive refresh_results() calls (one per
        # filter tick) skip the GPU round trip when the prompt is unchanged.
        if (self._text_embedding is not None
                and prompt == self._text_prompt):
            text_vec = self._text_embedding
        else:
            text_feats = self._clf._encode_prompts_flat([prompt])  # (1, 512), normalized
            text_vec = text_feats[0].detach().cpu().numpy().astype(np.float32)
            # Defensive re-normalize (in case the upstream implementation changes).
            n = float(np.linalg.norm(text_vec))
            if n > 0:
                text_vec = text_vec / n

        sims = (self._feats @ text_vec).astype(np.float32)
        feat_oids = self._feat_oids

        # Snapshot-scope to the timeline's active filters, if provided.
        if allowed_oids is not None:
            allow_arr = np.asarray(list(allowed_oids), dtype=np.int64)
            if allow_arr.size:
                mask = np.isin(feat_oids, allow_arr)
                sims = sims[mask]
                feat_oids = feat_oids[mask]
            else:
                sims = sims[:0]
                feat_oids = feat_oids[:0]

        self._text_prompt = prompt
        self._text_embedding = text_vec
        self._text_sims = sims
        self._text_oids = feat_oids
        self._mode = 'text'

        # Dynamic initial threshold: top_k-th highest sim (forces ~top_k matches).
        sims_sorted = np.sort(sims)[::-1]
        if sims_sorted.size >= top_k:
            _init = int(np.floor(float(sims_sorted[top_k - 1]) * 1000))
        elif sims_sorted.size >= 1:
            _init = int(np.floor(float(sims_sorted[-1]) * 1000))
        else:
            _init = self._THRESH_MAX
        self._threshold = max(self._THRESH_MIN, min(self._THRESH_MAX, _init))

        self.active = True
        self._cluster_idx = 0
        self._build_text_results()
        self._refresh_info_cache()
        if progress_cb:
            progress_cb(None, 0.0)
        return True

    def _build_text_results(self):
        """Threshold the cached text sims and build the result list."""
        thresh = self._threshold / 1000.0
        oids = self._text_oids
        sims = self._text_sims
        if oids is None or sims is None:
            self._clusters = []
            self._invalidate_filter_str()
            return
        mask = sims >= thresh
        if not mask.any():
            self._clusters = []
            self._invalidate_filter_str()
            return
        kept_oids = oids[mask]
        kept_sims = sims[mask]
        # Sort by sim desc.
        order = np.argsort(-kept_sims)
        ordered = [int(o) for o in kept_oids[order]]
        if len(ordered) > self._MAX_CLUSTER_SIZE:
            ordered = ordered[:self._MAX_CLUSTER_SIZE]
        self._clusters = [ordered]
        self._cluster_idx = 0
        self._invalidate_filter_str()

    def cluster_count(self):
        return len(self._clusters)

    def current_filter_str(self):
        if not self._clusters:
            return "-1"
        key = (id(self._clusters), self._cluster_idx)
        if self._filter_str_key != key:
            self._filter_str_cache = " ".join(str(o) for o in self._clusters[self._cluster_idx])
            self._filter_str_key = key
        return self._filter_str_cache

    def _refresh_info_cache(self):
        if not self._clusters:
            if self._mode == 'text':
                self._info_cache = (f'No matches for "{self._text_prompt}" '
                                    f"at thresh {self._threshold / 10.0:.1f}")
            else:
                self._info_cache = ""
            return
        cl = self._clusters[0]
        n = len(cl)
        show_n = min(n, 4)
        ids_str = ", ".join(str(o) for o in cl[:show_n])
        if n > show_n:
            ids_str += f" +{n - show_n} more"
        self._info_cache = (f'CLIP text: "{self._text_prompt}" | {n} events | '
                            f"thresh {self._threshold / 10.0:.1f} | {ids_str}")

    def draw(self, frame):
        """Overlay a status bar at the top of the main video window."""
        if not self.active or not self._info_cache:
            return frame
        w = frame.shape[1]
        bar_h = 26
        overlay = frame[:bar_h].copy()
        cv.rectangle(overlay, (0, 0), (w, bar_h), (40, 25, 70), -1)
        roi = frame[:bar_h]
        cv.addWeighted(overlay, 0.7, roi, 0.3, 0, roi)
        cv.rectangle(frame, (0, bar_h - 1), (w, bar_h), (255, 120, 200), 1)
        cv.putText(frame, self._info_cache, (10, bar_h - 10),
                   cv.FONT_HERSHEY_SIMPLEX, 0.50, (255, 180, 230), 1, cv.LINE_AA)
        return frame


_clip_finder = _CLIPSimilarFinder()


def _filtered_oids_snapshot():
    """Snapshot Object IDs that pass the timeline's active filters.

    Reads `df` directly and applies the trackbar filters (start/end time,
    min lifetime, min path length). Bypasses `event_ids_filter` because
    while the prompt grid is open the OID-filter is "-1" (no selection)
    or a tiny picked subset, neither of which represents what the user
    means by "the current view".
    """
    try:
        if df is None or 'Object ID' not in df.columns:
            return None
        if trackerbar_start_datetime is None or trackerbar_end_datetime is None:
            return pd.to_numeric(df['Object ID'], errors='coerce') \
                .dropna().astype('int64').to_numpy()
        _dt = df['eventDateTime'].to_numpy()
        _lt = df['lifeTime'].to_numpy()
        _pl = df['pathLength'].to_numpy()
        m = (
            (_dt >= np.datetime64(trackerbar_start_datetime))
            & (_dt <= np.datetime64(trackerbar_end_datetime))
            & (_lt >= (min_lifetime_threshold or 0))
            & (_pl >= (path_length_threshold or 0))
        )
        return pd.to_numeric(df['Object ID'][m], errors='coerce') \
            .dropna().astype('int64').to_numpy()
    except Exception:
        return None


# ── Video Synopsis integration ───────────────────────────────────────────
# Mirrors `synopsis_viewer.py`'s flow: an upfront build (tubes -> averaged
# bg plate -> dense schedule -> active_index) on button press, then per-tick
# render via render_frame(). No SynopsisPlayer / lazy lookahead / clips-bg.
from synopsis_viewer import (
    build_session as _synopsis_build_session,
    _draw_hud as _synopsis_draw_hud,
)
from video_synopsis.compositor import (
    render_frame as _synopsis_render_frame,
    get_crop_cache as _synopsis_get_crop_cache,
    get_mask_cache as _synopsis_get_mask_cache,
)
from video_synopsis.tubes import close_stale_caches as _close_stale_tube_caches
from utils import PanZoomProcessor as _SynopsisPanZoom, process_frame as _synopsis_process_frame

_synopsis_session = None                # type: Optional[SynopsisSession]
_synopsis_mode = False                  # toggled by the "Video Synopsis" sidebar button
_synopsis_playhead = 0                  # current synopsis frame index
_synopsis_playing = False               # True = auto-advance each main-loop tick
_synopsis_last_build_filter_sig = None  # filter_sig of the build held in _synopsis_session
_synopsis_play_last_tick_s = 0.0        # wall-clock of last playhead advance
# Real playback fps = playhead advances per wall-clock second. Sampled in a
# 0.5s window so the HUD reflects whether wall-clock playback matches sess.fps.
_synopsis_playback_fps = 0.0
_synopsis_playback_win_start = 0.0
_synopsis_playback_win_frames = 0
_synopsis_render_ms_ema = 10.0          # EMA of render_frame() ms (kept for diag)
# EMA of the *full loop interval* between successive _render_synopsis_mode_frame
# calls — what the user perceives as playback fps. Includes pan/zoom resize,
# cv.imshow, cv.waitKey, dot-redraws, etc. The render-only EMA above can run
# 5-10x faster than this, so reporting it as "fps" is misleading.
_synopsis_loop_ms_ema = 40.0
_synopsis_loop_last_t = 0.0
_synopsis_trackbar_ready = False        # True after cv trackbar 'Synopsis' exists
_synopsis_trackbar_max = 1              # current max value of trackbar
_synopsis_panzoom = None                # PanZoomProcessor for synopsis canvas; rebuilt per session
_synopsis_panzoom_canvas_hw = None      # (h, w) the panzoom was created for, to detect session changes
_SYNOPSIS_SHOW_HUD = True               # bottom-left PLAY/PAUSE/fps/tubes overlay (debug-only)
_synopsis_use_mask = True               # 'm' toggles silhouette mask vs rect-feather alpha


def _resolve_chunks_dir_for_synopsis(sensor_id):
    """Locate raw-stream chunks dir for the averaged bg plate. Mirrors
    `synopsis_viewer.py`'s --chunks-dir resolution: cfg.synopsis_chunks_dir,
    then videoSources[sid].source, then well-known defaults."""
    import os as _os
    try:
        from config_loader import load_config as _load_cfg, per_sensor as _per_sensor
        _cfg = _load_cfg()
        try:
            _d = _per_sensor(_cfg, 'synopsis_chunks_dir', sensor_id)
            if isinstance(_d, str) and _os.path.isdir(_d):
                return _d
        except AttributeError:
            pass
        try:
            _vs = _per_sensor(_cfg, 'videoSource', sensor_id)
            _raw = _vs.get('source') if isinstance(_vs, dict) else None
            if isinstance(_raw, list) and _raw:
                _raw = _raw[0]
            if isinstance(_raw, str):
                if _os.path.isdir(_raw):
                    return _raw
                _p = _os.path.dirname(_raw)
                if _os.path.isdir(_p):
                    return _p
        except Exception:
            pass
    except Exception:
        pass
    for _cand in ('/home/pp/Documents/stream_recordings_axis',
                  '/home/pp/Documents/stream_recordings'):
        if _os.path.isdir(_cand):
            return _cand
    return None


def _build_synopsis_session_for_current_filters():
    """Synchronous build using current eventsReview filter state. Pumps the
    side panel via GUI_utils.set_progress / show_toast. Stores the result in
    `_synopsis_session` and returns it (or None on failure)."""
    global _synopsis_session, _synopsis_last_build_filter_sig
    sig = _compute_filter_sig()
    try:
        t_start = pd.Timestamp(trackerbar_start_datetime).to_pydatetime()
        t_end = pd.Timestamp(trackerbar_end_datetime).to_pydatetime()
    except Exception as _e:
        GUI_utils.show_toast(f"Synopsis: bad time range ({_e})", duration=4.0)
        return None
    if t_end <= t_start:
        GUI_utils.show_toast("Synopsis: empty time range", duration=4.0)
        return None

    # `filtered_df` is a thin slice from `_fast_slice_filtered` with only
    # ~14 draw-relevant columns — no eventDateTime/dateTime. The synopsis
    # build needs time + class + ReID columns, so rebuild a full-column
    # slice from `df` keyed by the visible Object IDs.
    if filtered_df is not None and 'Object ID' in filtered_df.columns \
            and 'Object ID' in df.columns:
        _oids = pd.to_numeric(filtered_df['Object ID'], errors='coerce') \
            .dropna().astype('int64').unique()
        _full = pd.to_numeric(df['Object ID'], errors='coerce')
        _mask = _full.isin(_oids)

        # Re-ID aggregate rows (Is ReID Event == 1) carry no per-frame
        # artifacts — only their *parts* (Is ReID Event == 0 with the same
        # ReID Chain) do, and those parts have different Object IDs that
        # the visibility filter hides by default. Pull them in explicitly
        # so build_tubes_from_events can assemble the merged chain tube.
        if 'Is ReID Event' in filtered_df.columns and 'ReID Chain' in filtered_df.columns \
                and 'Is ReID Event' in df.columns and 'ReID Chain' in df.columns:
            _vis_agg = filtered_df[filtered_df['Is ReID Event'].fillna(0) == 1]
            if not _vis_agg.empty:
                _chain_ids = pd.to_numeric(_vis_agg['ReID Chain'], errors='coerce') \
                    .dropna().astype('int64').unique()
                if len(_chain_ids):
                    _full_chain = pd.to_numeric(df['ReID Chain'], errors='coerce')
                    _full_not_agg = df['Is ReID Event'].fillna(0) != 1
                    # parts carry the chain id in ReID Chain; originator
                    # part has Object ID == chain id (its own ReID Chain
                    # is usually empty).
                    _mask = _mask | (_full_not_agg & (
                        _full_chain.isin(_chain_ids) | _full.isin(_chain_ids)))

        _fdf = df[_mask]
    else:
        _fdf = df

    # The build runs in a daemon thread so the main thread can keep pumping
    # cv.waitKey during the long numba schedule kernel (6+s for ~8k tubes,
    # which never calls progress_cb — Linux/Qt would otherwise mark the
    # window as Not Responding). The worker only writes progress text+frac
    # under a lock; the main loop below reads it, calls cv.imshow +
    # cv.waitKey, and updates the side-panel progress bar.
    import threading as _th
    _prog_lock = _th.Lock()
    _prog = {'text': 'Loading tubes...', 'frac': 0.05}
    _result = {'sess': None, 'err': None, 'done': False}

    def _pcb_bg(text, frac):
        with _prog_lock:
            _prog['text'] = text
            _prog['frac'] = frac

    # tqdm-shaped wrapper: build_tubes_from_events calls
    # `progress(iterable, desc=...)` and iterates the result. We pump the
    # shared progress dict every ~0.15s so the user sees a moving bar even
    # when each item is fast (~ms per tube load on a warm cache).
    def _make_tube_progress():
        class _GuiTqdm:
            def __init__(self, iterable, desc="", **_kw):
                self._it = list(iterable) if not hasattr(iterable, '__len__') else iterable
                self._n = len(self._it) if hasattr(self._it, '__len__') else 0
                self._desc = desc or "loading"
                self._last = 0.0
            def __iter__(self):
                for i, item in enumerate(self._it):
                    now = time.perf_counter()
                    if now - self._last > 0.15 or i == 0 or i + 1 == self._n:
                        self._last = now
                        if self._n:
                            f = (i + 1) / max(1, self._n)
                            # Keep tube progress mapped to the 0.05..0.4
                            # "loading" band so the bar walks smoothly into
                            # the "Building bg plate..." milestone.
                            _pcb_bg(f"{self._desc} {i+1}/{self._n}", 0.05 + 0.35 * f)
                        else:
                            _pcb_bg(self._desc, 0.05)
                    yield item
        return _GuiTqdm

    # Read the recorded clip fps from any clip_*.mp4.json sidecar so synopsis
    # playback runs at the natural source rate (mirrors how local clip playback
    # uses LocalCap.get_fps()). Falls back to 30 if no sidecar is available.
    _src_fps = 30.0
    try:
        _sidecar_glob = sorted(glob.glob(os.path.join(VIDEO_DIR, "clip_*.mp4.json")))
        if _sidecar_glob:
            with open(_sidecar_glob[0], "r") as _sf:
                _meta = json.load(_sf)
            _v = float(_meta.get("fps") or 0.0)
            if _v > 0.0:
                _src_fps = _v
    except Exception:
        pass

    def _worker():
        try:
            _result['sess'] = _synopsis_build_session(
                events_root=resultsDir,
                sensor_id=SINGLE_CHANNEL,
                df=_fdf,
                start=t_start,
                end=t_end,
                chunks_dir=_resolve_chunks_dir_for_synopsis(SINGLE_CHANNEL),
                progress_cb=_pcb_bg,
                tube_progress=_make_tube_progress(),
                # Render at the bg plate's native resolution so the
                # downstream pan/zoom + window-zoom chain only ever does a
                # single high-quality downsample to the display target.
                # The CLI default (0.5) is preserved for the standalone
                # synopsis_viewer entry point.
                canvas_scale=1.0,
                fps=_src_fps,
            )
        except Exception as e:
            import traceback as _tb_w
            _tb_w.print_exc()
            _result['err'] = e
        finally:
            _result['done'] = True

    _t0_build = time.perf_counter()
    _thread = _th.Thread(target=_worker, name="synopsis-build", daemon=True)
    _thread.start()

    # Main-thread pump loop: keep cv2 responsive while the worker builds and
    # show a clear "Building synopsis..." overlay on the Video area so the
    # user knows it's working. The schedule kernel emits progress every
    # CHUNK tubes (scheduler_numba.schedule_numba), and the spinner ticks
    # so the user sees the GUI is alive between callbacks.
    _build_canvas = None
    if displayed_frame is not None:
        _build_canvas = displayed_frame.copy()
    while not _result['done']:
        with _prog_lock:
            _txt = _prog['text']
            _frc = _prog['frac']
        _elapsed = time.perf_counter() - _t0_build
        _spin = "|/-\\"[int(_elapsed * 4) % 4]
        GUI_utils.set_progress(f"{_txt}  {_spin}", _frc)
        try:
            if _build_canvas is not None:
                _f = _build_canvas.copy()
                _msg = f"Building synopsis... {int(_frc * 100)}%"
                _sub = _txt
                H, W = _f.shape[:2]
                _strip_h = 90
                _y0 = max(0, H // 2 - _strip_h // 2)
                _overlay = _f[_y0:_y0 + _strip_h, :].copy()
                _overlay[:] = 0
                cv.addWeighted(_overlay, 0.65, _f[_y0:_y0 + _strip_h, :], 0.35,
                               0, _f[_y0:_y0 + _strip_h, :])
                _tw1 = cv.getTextSize(_msg, cv.FONT_HERSHEY_SIMPLEX, 0.9, 2)[0][0]
                _tw2 = cv.getTextSize(_sub, cv.FONT_HERSHEY_SIMPLEX, 0.55, 1)[0][0]
                cv.putText(_f, _msg, ((W - _tw1) // 2, _y0 + 36),
                           cv.FONT_HERSHEY_SIMPLEX, 0.9, (0, 200, 255), 2, cv.LINE_AA)
                cv.putText(_f, _sub, ((W - _tw2) // 2, _y0 + 68),
                           cv.FONT_HERSHEY_SIMPLEX, 0.55, (220, 220, 220), 1, cv.LINE_AA)
                _show_with_panel(_f)
            cv.waitKey(50)
        except Exception:
            time.sleep(0.05)
    _thread.join(timeout=0.5)

    if _result['err'] is not None:
        import traceback as _tb
        _tb.print_exception(type(_result['err']), _result['err'], _result['err'].__traceback__)
        GUI_utils.show_toast(f"Synopsis build failed: {_result['err']}", duration=4.0)
        GUI_utils.set_progress(None, 0)
        return None
    sess = _result['sess']

    _synopsis_session = sess
    _synopsis_last_build_filter_sig = sig
    GUI_utils.set_progress(None, 0)
    return sess


def _on_synopsis_trackbar(val):
    """Callback for cv trackbar 'Synopsis' — just seeks; main loop renders."""
    global _synopsis_playhead, holdFrame
    _synopsis_playhead = int(val)
    holdFrame = False


def _ensure_synopsis_trackbar(total_frames):
    """Create the Synopsis trackbar once the Video window exists, keep its max in sync."""
    global _synopsis_trackbar_ready, _synopsis_trackbar_max
    try:
        if not _synopsis_trackbar_ready:
            cv.createTrackbar('Synopsis', 'Video', 0, max(1, total_frames - 1), _on_synopsis_trackbar)
            _synopsis_trackbar_ready = True
            _synopsis_trackbar_max = max(1, total_frames - 1)
            return
        new_max = max(1, total_frames - 1)
        if new_max != _synopsis_trackbar_max:
            cv.setTrackbarMax('Synopsis', 'Video', new_max)
            _synopsis_trackbar_max = new_max
    except Exception:
        # Window may not exist yet or trackbar was dropped by window rebuild.
        _synopsis_trackbar_ready = False


def _synopsis_tube_at_xy(sess, f, canvas_x, canvas_y):
    """Return the topmost (entry, tube) whose bbox at synopsis-frame `f`
    contains canvas-space point (canvas_x, canvas_y), else (None, None).
    Iterates active_index[f] in reverse so the last-rendered (top) tube wins
    on overlap — matches what the user actually sees."""
    if sess is None or sess.active_index is None:
        return None, None
    if f < 0 or f >= len(sess.active_index):
        return None, None
    cs = sess.coord_scale
    for entry, local_i in reversed(sess.active_index[f]):
        try:
            tf = entry.tube.frames[local_i]
        except (IndexError, AttributeError):
            continue
        x1, y1, x2, y2 = tf.bbox
        if (canvas_x >= x1 * cs and canvas_x <= x2 * cs
                and canvas_y >= y1 * cs and canvas_y <= y2 * cs):
            return entry, entry.tube
    return None, None


def on_change(value):
    global holdFrame
    holdFrame = False
    # print('Tracker move')


def _get_window_pos(win_name):
    """Get window frame position via Xlib (_NET_CLIENT_LIST). Returns (x, y) or None."""
    geom = _get_window_geom(win_name)
    return (geom[0], geom[1]) if geom else None


def _get_window_geom(win_name):
    """Get window outer-frame geometry via Xlib. Returns (x, y, w, h) or None.

    Unlike cv.getWindowImageRect (which reports the image area and, on some
    Qt builds, lags the actual hstack size), this queries the X server for
    the real frame position + the client area plus WM frame extents.
    """
    try:
        wids = root.get_full_property(d.intern_atom('_NET_CLIENT_LIST'), X.AnyPropertyType)
        if wids is None:
            return None
        for wid_int in wids.value:
            w = d.create_resource_object('window', wid_int)
            try:
                if w.get_wm_name() == win_name:
                    coords = w.translate_coords(root, 0, 0)
                    client_x, client_y = -coords.x, -coords.y
                    geom = w.get_geometry()
                    client_w, client_h = geom.width, geom.height
                    fe = w.get_full_property(d.intern_atom('_NET_FRAME_EXTENTS'), X.AnyPropertyType)
                    if fe:
                        left, right, top, bottom = fe.value[0], fe.value[1], fe.value[2], fe.value[3]
                    else:
                        left = right = top = bottom = 0
                    return (client_x - left,
                            client_y - top,
                            client_w + left + right,
                            client_h + top + bottom)
            except Exception:
                continue
    except Exception:
        pass
    return None


exist_trackBar = False

roi_start = None
roi_end = None

first_load_data = True
# Index into sorted_jpg_files for the dot-view background image. Persisted
# across reloads via the module-level binding (mirrors vid_file_index).
jpg_file_index = 0

with open('classes.json', 'r') as file:
    color_data = json.load(file)

colors = {cls: tuple(data.get('color', (0, 255, 0))) for cls, data in color_data.items()}
colors['Unknown'] = (0, 255, 0)

# ===================== SINGLE-CHANNEL MODE SETTINGS =====================
# --prewarm: build & persist all heavy caches headlessly, then exit (no GUI).
# --results <dir>: target a specific results folder (e.g. realTime_parking_long)
# instead of the default realTime, useful for prewarm automation.
PREWARM = '--prewarm' in sys.argv
_results_override = None
for _i, _a in enumerate(sys.argv[1:], 1):
    if _a == '--results' and _i < len(sys.argv) - 1:
        _results_override = sys.argv[_i + 1]
        break

# base results folder (realTime)
folderName = "realTime"
resultsDir = os.path.join(mainFolder, "outResults", folderName)

if _results_override:
    resultsDir = _results_override
    selected_results_dir = _results_override
    GUI_utils.selected_results_dir = _results_override
    if not os.path.isdir(resultsDir):
        print(f"--results folder not found: {resultsDir}")
        sys.exit(1)

# If the configured results folder is missing, prompt before reaching the
# lock block: os.open with O_CREAT fails when the parent dir doesn't exist,
# which the original bare except misreported as "already running".
if not os.path.isdir(resultsDir):
    print(f"Results folder not found: {resultsDir}\nOpening folder chooser…")
    picked = pick_results_dir()
    if not picked:
        print("No folder selected. Exiting.")
        sys.exit(0)
    resultsDir = picked
    selected_results_dir = picked
    GUI_utils.selected_results_dir = picked

# Single-instance lock — prevent multiple eventsReview processes
import fcntl
_lock_path = os.path.join(resultsDir, "_events_viewer.lock")
try:
    _lock_fd = os.open(_lock_path, os.O_CREAT | os.O_RDWR, 0o600)
except OSError as e:
    print(f"Could not open lock file at {_lock_path}: {e}")
    sys.exit(1)
try:
    fcntl.flock(_lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
except OSError:
    print("Events Viewer is already running.")
    sys.exit(0)
# Write our PID so the pipeline can find us
os.write(_lock_fd, str(os.getpid()).encode())
os.fsync(_lock_fd)

sensor_ids = list_sensor_ids(resultsDir)
if not sensor_ids:
    raise FileNotFoundError(f"No sensor_<id> folders found under: {resultsDir}")

# all_sensors_issues = verify_all_sensors_once(resultsDir, verbose=True)

# Accept --sensor <id> from pipeline launcher; fall back to first available
_sensor_arg = None
for _i, _a in enumerate(sys.argv[1:], 1):
    if _a == '--sensor' and _i < len(sys.argv) - 1:
        _sensor_arg = int(sys.argv[_i + 1])
        break
SINGLE_CHANNEL = _sensor_arg if _sensor_arg is not None and _sensor_arg in sensor_ids else sensor_ids[0]

# per-sensor folders (NEW structure)
SENSOR_DIR = os.path.join(resultsDir, f"sensor_{SINGLE_CHANNEL}")
VIDEO_DIR  = os.path.join(SENSOR_DIR, "video_clips")
JSON_DIR   = os.path.join(SENSOR_DIR, "Events_History_Data")
DATA_DIR   = os.path.join(SENSOR_DIR, "Data")

EVENTS_CSV_PATH = os.path.join(DATA_DIR, "documentedEvents.csv")  # legacy path
_events_partition_dir = os.path.join(DATA_DIR, "documentedEvents")
_viewer_saved_flag_path = os.path.join(DATA_DIR, "_viewer_saved.flag")
_has_partitions = os.path.isdir(_events_partition_dir) and any(
    f.startswith("part_") and f.endswith(".csv") for f in os.listdir(_events_partition_dir))
if not _has_partitions and not os.path.exists(EVENTS_CSV_PATH):
    raise FileNotFoundError(f"Missing documentedEvents for sensor_{SINGLE_CHANNEL}: {EVENTS_CSV_PATH}")

set_results_paths(resultsDir, SINGLE_CHANNEL)
init_images_thumbs(SENSOR_DIR)

GUI_utils.setup_sensor_buttons(resultsDir, SINGLE_CHANNEL)

# ReID real-time alert UI — shared cross-sensor file at <resultsDir>/reid_alerts.pkl
reid_alert_ui.init(os.path.join(resultsDir, "reid_alerts.pkl"), SINGLE_CHANNEL)
reid_alert_ui.set_finder(_reid_finder)

SHOW_EXPLAIN_ANOMALY = bool(GUI_utils.button_states.get("Explain Anomaly", False))
SHOW_REPORT = bool(GUI_utils.button_states.get("Classification Report", False))


_exit_confirm = False   # True after first ESC — waiting for confirmation
_sensor_switch = False  # True when reload is a sensor switch (skip save sync)

while True:

    # Cold-start: just open the window; the progress bar below will
    # render a loading splash via _reload_progress.
    if first_load_data and not PREWARM:
        cv.namedWindow("Video")
        _blank = np.zeros((480, 640, 3), dtype=np.uint8)
        _show_with_panel(_blank)
        cv.waitKey(1)

    # ===================== SINGLE-CHANNEL LOAD (NO SORT) =====================
    data_dict = {}
    filePath_dict = {}
    _invalidate_col_np_cache()
    _invalidate_event_path_cache()
    _invalidate_heatmap()

    _reload_progress("Waiting for pipeline flush...", 0.02)

    # Ask the pipeline process to flush data before we read (skip on sensor switch)
    if not _sensor_switch:
        _req_flag = os.path.join(DATA_DIR, "_request_save.flag")
        _done_flag = os.path.join(DATA_DIR, "_save_done.flag")
        # Clean up stale done flag
        try:
            os.remove(_done_flag)
        except FileNotFoundError:
            pass
        # Write request
        try:
            open(_req_flag, 'w').close()
        except OSError:
            pass
        # Wait for pipeline to finish saving (up to 3 s)
        for _i in range(30):
            if os.path.exists(_done_flag):
                try:
                    os.remove(_done_flag)
                except FileNotFoundError:
                    pass
                break
            time.sleep(0.1)
            _reload_progress("Waiting for pipeline flush...",
                             0.02 + 0.05 * (_i / 30.0))
        else:
            # Timed out — remove stale request so it doesn't trigger later
            try:
                os.remove(_req_flag)
            except FileNotFoundError:
                pass
    _sensor_switch = False

    _reload_progress("Reading event CSVs...", 0.08)

    # Load ONLY this channel CSV (from partitions or legacy single file)
    ch = str(SINGLE_CHANNEL)
    _pd_kwargs = dict(dtype={'User Class': 'string'}, on_bad_lines='skip')
    _df_loaded, _part_paths, _part_sizes = display_utils.load_events_csv_partitioned(DATA_DIR, **_pd_kwargs)
    data_dict[ch] = _df_loaded  # already has _partition_idx column
    # Ensure numeric columns aren't read as strings (can happen with mixed-format CSV rows)
    for _nc in ['pathLength', 'lifeTime', 'cX', 'cY', 'absVelocity', 'Score']:
        if _nc in data_dict[ch].columns:
            data_dict[ch][_nc] = pd.to_numeric(data_dict[ch][_nc], errors='coerce')
    # Sort by dateTime
    if 'dateTime' in data_dict[ch].columns:
        data_dict[ch]['dateTime'] = pd.to_datetime(data_dict[ch]['dateTime'], errors='coerce')
        data_dict[ch] = data_dict[ch].sort_values(by='dateTime', ascending=False).reset_index(drop=True)
    filePath_dict[ch] = _part_paths  # list of partition paths (or single legacy path)
    _update_save_context(data_dict[ch], _part_paths, _viewer_saved_flag_path)

    _reload_progress("Discovering classes...", 0.32)

    # ── Discover classes from data and rebuild sidebar buttons ──
    _pred = data_dict[ch]['Predicted Class'].dropna().unique().tolist() if 'Predicted Class' in data_dict[ch].columns else []
    _user = data_dict[ch]['User Class'].dropna().unique().tolist() if 'User Class' in data_dict[ch].columns else []
    _skip = {'Ambiguous', '', _NA_SENTINEL}
    _data_classes = sorted(set(_pred + _user) - _skip)
    # VMD events (Predicted Class == _NA_SENTINEL) are always hidden on the
    # main screen, so no VMD class button is created.
    _df = data_dict[ch]
    _class_counts = {}
    if 'Predicted Class' in _df.columns:
        _class_counts = _df['Predicted Class'].value_counts().to_dict()
        _class_counts.pop(_NA_SENTINEL, None)
    GUI_utils.set_class_buttons(_data_classes, _class_counts)
    # Sync colors from the freshly-built buttons for dot rendering
    for btn in GUI_utils.buttons:
        if btn.class_color is not None:
            colors[btn.text] = btn.class_color

    # Collect clips in this channel folder (no sorting)
    sorted_video_files = sorted(glob.glob(os.path.join(VIDEO_DIR, "clip_*.mp4")))
    if not sorted_video_files:
        raise FileNotFoundError(f"No clips found in {VIDEO_DIR}")
    # Per-clip raw-resolution JPGs (one per clip the live pipeline chose to
    # snapshot; sparse — see synopsis-prep memo). When present, these become
    # the dot-view background instead of decoding mp4 first-frames.
    sorted_jpg_files = sorted(glob.glob(os.path.join(VIDEO_DIR, "clip_*.jpg")))

    _reload_progress("Processing event columns...", 0.40)

    # Pre-compute expensive columns at load time (avoids repeated work on every redraw).
    # Always recompute on fresh CSV (read_csv produces a df without these columns).
    _dch = data_dict[ch]
    if 'eventDateTime' not in _dch.columns:
        _dch['eventDateTime'] = pd.to_datetime(_dch['dateTime'])
    if 'ReID Chain' in _dch.columns and '_ReID_Chain_num' not in _dch.columns:
        _dch['_ReID_Chain_num'] = pd.to_numeric(_dch['ReID Chain'], errors='coerce')
    # Clean orphaned ReID Chain tags: members whose chain has no aggregator row
    if 'ReID Chain' in _dch.columns and 'Is ReID Event' in _dch.columns:
        _agg_chains = set(_dch.loc[_dch['Is ReID Event'] == 1, '_ReID_Chain_num'].dropna())
        if _agg_chains:
            _chain_num = _dch['_ReID_Chain_num']
            _orphan = _chain_num.notna() & ~_chain_num.isin(_agg_chains)
            if _orphan.any():
                _dch.loc[_orphan, 'ReID Chain'] = float('nan')
                _dch.loc[_orphan, '_ReID_Chain_num'] = float('nan')
    if 'Object ID' in _dch.columns and '_OID_float' not in _dch.columns:
        _dch['_OID_float'] = _dch['Object ID'].astype(float)
    # Convert nullable / extension dtypes to plain numpy so `.to_numpy()`
    # returns zero-copy views instead of per-call materializations.
    if 'Is ReID Event' in _dch.columns:
        _dch['Is ReID Event'] = _dch['Is ReID Event'].fillna(0).astype(np.int8)
    if 'Is Novelty (ended)' in _dch.columns:
        _dch['Is Novelty (ended)'] = _dch['Is Novelty (ended)'].fillna(0).astype(np.int8)
    if 'Is Novelty (live)' in _dch.columns:
        _dch['Is Novelty (live)'] = _dch['Is Novelty (live)'].fillna(0).astype(np.int8)
    if 'User Class' in _dch.columns:
        # StringDtype + NaN → plain object with sentinel so .to_numpy() is
        # just a view (no per-call na_value iteration).
        _dch['User Class'] = _dch['User Class'].astype(object).fillna(_NA_SENTINEL)
    if 'Predicted Class' in _dch.columns:
        _dch['Predicted Class'] = _dch['Predicted Class'].astype(object).fillna(_NA_SENTINEL)
    video_datetime_list = np.sort(_dch['eventDateTime'].to_numpy())
    _reid_chains_display_cache = {}
    _dch.attrs.pop('_all_chain_ids', None)
    _chain_hide_mask = None
    # Precompute the chain-branch hide mask once. The chain id set is
    # immutable at runtime; without this cache `drawEventsOnFrame` would
    # rebuild ~3 boolean masks plus an `.isin(big_set)` on every cache miss
    # (~30-50 ms at 500 K rows).
    if 'ReID Chain' in _dch.columns and 'Is ReID Event' in _dch.columns and '_ReID_Chain_num' in _dch.columns and '_OID_float' in _dch.columns:
        _all_chain_ids = set(_dch['_ReID_Chain_num'].dropna().unique())
        _dch.attrs['_all_chain_ids'] = _all_chain_ids
        _is_reid_event = _dch['Is ReID Event'].fillna(0).to_numpy() == 1
        _is_chain_member = _dch['ReID Chain'].notna().to_numpy() & ~_is_reid_event
        _is_chain_originator = _dch['_OID_float'].isin(_all_chain_ids).to_numpy() & ~_is_reid_event
        _chain_hide_mask = _is_chain_member | _is_chain_originator

    _reload_progress("Building lookup indexes...", 0.55)

    _dch.attrs.pop('_oid_to_iloc', None)
    _dch.attrs.pop('_chain_to_agg_iloc', None)
    _dch.attrs.pop('_video_clips_arr', None)
    if 'Object ID' in _dch.columns:
        try:
            _oids_arr = _dch['Object ID'].to_numpy()
            _valid = ~pd.isna(_oids_arr)
            _oid_keys = _oids_arr[_valid].astype(np.int64, copy=False).tolist()
            _oid_vals = np.flatnonzero(_valid).tolist()
            _dch.attrs['_oid_to_iloc'] = dict(zip(_oid_keys, _oid_vals))
        except Exception:
            pass

    if '_ReID_Chain_num' in _dch.columns and 'Is ReID Event' in _dch.columns and 'Object ID' in _dch.columns:
        try:
            _chain_num_arr = _dch['_ReID_Chain_num'].to_numpy()
            _is_reid_arr = _dch['Is ReID Event'].to_numpy()
            _agg_mask = (_is_reid_arr == 1) & ~np.isnan(_chain_num_arr)
            _agg_ilocs = np.flatnonzero(_agg_mask)
            _chain_to_agg = {}
            for _i in _agg_ilocs:
                _cid = float(_chain_num_arr[_i])
                if _cid not in _chain_to_agg:
                    _chain_to_agg[_cid] = int(_i)
            _dch.attrs['_chain_to_agg_iloc'] = _chain_to_agg
        except Exception:
            pass

    if 'Video Clips' in _dch.columns:
        try:
            _dch.attrs['_video_clips_arr'] = _dch['Video Clips'].to_numpy()
        except Exception:
            pass

    # Cache hot-path columns so the playback-init path can read single cells
    # without allocating a fresh pd.Series. Object columns (`Predicted Class`,
    # `Class Confidence`) return a copy rather than a view, but caching still
    # beats `df.iat` on the one per-init access — `df.iat` has measurable
    # pandas overhead that dominates the saved-RAM tradeoff.
    for _col_name in ('Score', 'Is Novelty (ended)', 'Is Novelty (live)',
                      'Object ID', 'Predicted Class', 'Class Confidence'):
        if _col_name in _dch.columns:
            _dch.attrs[f'_col_arr:{_col_name}'] = _dch[_col_name].to_numpy()

    _bump_df_version()

    _reload_progress("Loading visual features...", 0.70)

    # Load ReID visual features (preserve active state across reloads)
    _reid_was_active = _reid_finder.active
    _reid_was_mode = _reid_finder._mode
    _reid_finder._loaded = False
    try:
        _reid_finder.load(DATA_DIR, _dch)
    except Exception as _e:
        print(f"[WARN] ReID finder load failed: {_e}")

    # CLIP finder load is cheap — just builds oid -> class/time/chain maps.
    # CLIP model + HDF5 cache are lazy-loaded on first query.
    try:
        _clip_finder.load(DATA_DIR, _dch,
                          images_dir=os.path.join(SENSOR_DIR, "Images"),
                          sensor_id=SINGLE_CHANNEL)
    except Exception as _e:
        print(f"[WARN] CLIP finder load failed: {_e}")

    # --prewarm: data + both finders are loaded; build every persistable
    # cache to disk, then exit before the interactive loop.
    if PREWARM:
        print(f"[prewarm] sensor {SINGLE_CHANNEL} @ {DATA_DIR}", flush=True)
        _do_prewarm()
        try:
            fcntl.flock(_lock_fd, fcntl.LOCK_UN)
        except Exception:
            pass
        sys.exit(0)

    # Rebuild clusters fresh after reload — load() wipes the in-memory list,
    # so the button's cluster_count would otherwise be 0 until the user re-clicks.
    if _reid_was_active and _reid_finder._loaded and _reid_was_mode is not None:
        _reid_finder.active = True
        _reid_finder._mode = _reid_was_mode
        _reid_finder._color_beta = 0

        def _reload_reid_progress(text, frac):
            # Map the 0..1 fraction from the ReID builder into the 0.80..0.98
            # slice of the overall reload progress.
            _reload_progress(text or "Rebuilding ReID clusters...",
                             0.80 + 0.18 * (frac or 0.0))

        _reload_progress("Rebuilding ReID clusters...", 0.80)
        _reid_finder._build_clusters(progress_cb=_reload_reid_progress)
        _reid_finder._update_seed()
        if _reid_finder.cluster_count() > 0:
            event_ids_filter = _reid_finder.current_filter_str()
            GUI_utils.set_button_count(_reid_finder.active_button_name, _reid_finder.cluster_count())
            GUI_utils.change_state(_reid_finder.active_button_name, True)
            GUI_utils.update_class_counts(_reid_finder.class_cluster_counts())
        else:
            _reid_finder.deactivate()
            event_ids_filter = ""
    else:
        _reid_finder.deactivate()

    # Keep the splash bar visible for the remaining init (window + trackbars +
    # first-clip open + first drawEventsOnFrame). Actual clear happens right
    # after the first showFrame call below, once `displayed_frame` is set.
    _reload_progress("Finalizing...", 0.99)

    # start at first clip (preserve position on reload)
    if first_load_data:
        vid_file_index = 0
        jpg_file_index = 0
    else:
        vid_file_index = min(vid_file_index, max(0, len(sorted_video_files) - 1))
        jpg_file_index = min(jpg_file_index, max(0, len(sorted_jpg_files) - 1))
    # =======================================================================

    maxDate = max(len(video_datetime_list), 1)
    maxLifetime = max(int(data_dict[ch]['lifeTime'].max()) + 1, 1) if 'lifeTime' in data_dict[ch].columns and data_dict[ch]['lifeTime'].notna().any() else 10
    maxPathLength = max(int(data_dict[ch]['pathLength'].max()) + 1, 1) if 'pathLength' in data_dict[ch].columns and data_dict[ch]['pathLength'].notna().any() else 100

    if first_load_data:
        delayTime = 10

        # Global variables to store ROI coordinates
        roi_drawing = False
        roi_selected = False

        roi_selected_events = None
        num_of_roi_events = 0

        last_object_id = None
        _hover_event_id = None
        _hover_count_text = None
        last_object_score = None

        localVideoLabel = None

        cv.namedWindow("Video")
        cv.setMouseCallback("Video", draw_roi)

        maxVelocity = 100

        # Default the time window to the last 24 hours of available events.
        if len(video_datetime_list) > 0:
            _cutoff = np.datetime64(pd.Timestamp(video_datetime_list[-1]) - pd.Timedelta(hours=24))
            _start_idx = int(np.searchsorted(video_datetime_list, _cutoff))
            _start_idx = max(0, min(_start_idx, maxDate))
        else:
            _start_idx = 0
        _center_idx = (_start_idx + maxDate) // 2

        cv.createTrackbar('Start Event', 'Video', _start_idx, maxDate, on_change)
        cv.createTrackbar('Scan Event', 'Video', _center_idx, maxDate, on_change)
        cv.createTrackbar('End Event', 'Video', maxDate, maxDate, on_change)
        cv.createTrackbar('Min Lifetime', 'Video', 0, maxLifetime, on_change)
        cv.createTrackbar('Path Length', 'Video', 0, maxPathLength, on_change)

        trackbar_lower_ind = _start_idx
        trackbar_upper_ind = maxDate
        trackbar_center_ind = _center_idx
        first_load_data = False

        video_path_queue = queue.Queue()
        playing_local_video = False
        LocalCap = None

        do_calcClassificationReport = False

        org_frame_shape_filename = os.path.join(dataFolder, "frame_shape.pkl")
        with open(org_frame_shape_filename, "rb") as f:
            org_frame_shape = pickle.load(f)

        GUI_utils.show_toast(f"Sensor {SINGLE_CHANNEL} loaded", duration=3.0)
        # Signal pipeline that viewer is ready
        try:
            open(os.path.join(resultsDir, "_viewer_ready.flag"), 'w').close()
        except OSError:
            pass

        # Warm the X11 tree walk for the 'Video' window (~1.7 s on a busy
        # desktop, which was the entire first-hover delay), plus libavcodec
        # and pyautogui. Runs on a daemon thread so startup isn't blocked.
        _warmup_sample = sorted_video_files[0] if sorted_video_files else None
        threading.Thread(
            target=_warmup_playback_caches,
            args=(_warmup_sample, "Video"),
            daemon=True,
            name='playback-warmup',
        ).start()
    else:
        # Reload org_frame_shape in case we switched sensor
        org_frame_shape_filename = os.path.join(dataFolder, "frame_shape.pkl")
        with open(org_frame_shape_filename, "rb") as f:
            org_frame_shape = pickle.load(f)

        # Reload: must destroy+recreate window (OpenCV GTK clamps setTrackbarPos to original max)
        trackbar_lower_ind = max(0, min(trackbar_lower_ind, maxDate))
        trackbar_upper_ind = maxDate
        trackbar_center_ind = (trackbar_lower_ind + trackbar_upper_ind) // 2
        _rebuild_video_window(reid_trackbars=_reid_finder.active)
        GUI_utils.show_toast(f"Sensor {SINGLE_CHANNEL} loaded", duration=3.0)

    reLoad = False

    firstVideo = True

    reload_start_time = time.time()

    history_manager = DataFrameHistory()

    while True:

        ch = str(SINGLE_CHANNEL)

        df = data_dict[ch]

        if '_cX_work' not in df.columns:
            df['_cX_work'] = df['cX'].astype(float)
            df['_cY_work'] = df['cY'].astype(float)

        ignores_file_path = os.path.join(dataFolder, f'ignore_areas.pkl')

        try:
            with open(ignores_file_path, 'rb') as f:
                ignore_rectangles = pickle.load(f)
        except FileNotFoundError:
            ignore_rectangles = []  # List to store rectangles as (x1, y1, x2, y2)

        calcClassificationReport(df)

        # Only show a "reading first clip" tick on cold start — once displayed_frame
        # is set, clip navigation shouldn't repaint the full-frame loading splash.
        if displayed_frame is None:
            _reload_progress("Reading first clip...", 0.995)

        # Prefer the per-clip raw JPGs (full resolution) for the dot view bg.
        # Fall back to the mp4 first-frame path if no JPGs are present (older
        # event data predating the live pipeline's JPG snapshots).
        if sorted_jpg_files:
            jpg_file_index, static_frame_raw, static_frame, main_win_title = read_static_jpg_frame(
                sorted_jpg_files, jpg_file_index, direction=+1)
            total_frames, _fps0 = 0, 0.0  # unused; kept for binding compatibility
        else:
            vid_file_index, static_frame, total_frames, _fps0, main_win_title = read_first_frame(
                sorted_video_files, vid_file_index, direction=+1)
            static_frame_raw = None  # legacy path: no separate raw source

        update_window_title(main_win_title)

        delay_ms = delayTime

        holdFrame = False

        GUI_utils.change_state("Reload Data", False)

        def _rebuild_video_window(reid_trackbars=False, synopsis_trackbars=False):
            """Destroy and recreate Video window. In ReID modes, only ReID trackbars
            are shown — the time/lifetime/path trackbars are bypassed by event_ids_filter
            and would have no effect, so they are hidden to avoid confusion. In synopsis
            mode, no trackbar is created here — `_ensure_synopsis_trackbar(total_frames)`
            adds the 'Synopsis' seek trackbar on the first synopsis-mode render tick once
            the build finishes and total_frames is known."""
            global _synopsis_trackbar_ready, _synopsis_trackbar_max, _playback_warmup_done
            _win_pos = _get_window_pos(main_win_title)
            cv.destroyWindow("Video"); cv.waitKey(1)
            cv.namedWindow("Video"); cv.setMouseCallback("Video", draw_roi)
            if _win_pos: cv.moveWindow("Video", *_win_pos)

            # Old X11 window id is gone — drop both caches and re-warm so
            # the next get_window_rect doesn't pay the ~1.7 s tree walk.
            _window_handle_cache.pop("Video", None)
            _window_id_cache.pop("Video", None)
            _playback_warmup_done = False
            threading.Thread(
                target=_warmup_playback_caches,
                args=(None, "Video"),
                daemon=True,
                name='playback-warmup',
            ).start()
            update_window_title(main_win_title)
            if synopsis_trackbars:
                _synopsis_trackbar_ready = False
                _synopsis_trackbar_max = 1
                return
            # Re-bind the synopsis trackbar bookkeeping when leaving synopsis mode
            # too — the destroyed window dropped the 'Synopsis' trackbar.
            _synopsis_trackbar_ready = False
            _synopsis_trackbar_max = 1
            if reid_trackbars and _clip_finder.active and not clip_prompt_window.active:
                # Max 999 gives 0.1% resolution on a trackbar that reads as
                # tenths-of-percent. In-code conversion: fractional sim = value/1000.
                # Skip in grid mode — selection drives the filter, not threshold.
                cv.createTrackbar('CLIP Thresh', 'Video',
                                  _clip_finder._threshold, 999, on_change)
            elif reid_trackbars and _reid_finder._loaded:
                if _reid_finder._find_origin_oid is None:
                    cv.createTrackbar('Cluster', 'Video', 0,
                                      max(_reid_finder.cluster_count() - 1, 1), on_change)
                if _reid_finder._mode == 'similar':
                    cv.createTrackbar('Threshold', 'Video',
                                      _reid_finder._threshold, 99, on_change)
            else:
                cv.createTrackbar('Start Event', 'Video', trackbar_lower_ind, maxDate, on_change)
                cv.createTrackbar('Scan Event', 'Video', trackbar_center_ind, maxDate, on_change)
                cv.createTrackbar('End Event', 'Video', trackbar_upper_ind, maxDate, on_change)
                cv.createTrackbar('Min Lifetime', 'Video', min(min_lifetime_threshold, maxLifetime), maxLifetime, on_change)
                cv.createTrackbar('Path Length', 'Video', min(path_length_threshold, maxPathLength), maxPathLength, on_change)

        def _close_prompt_grid():
            """Exit every mode pulled in by a grid session and restore the
            pre-grid filter. Shared teardown for the 5 close paths: panel
            button toggle-off, grid-internal ESC, main-window ESC,
            't' shortcut, and title-bar X."""
            global event_ids_filter, _grid_prev_filter, _f_prev_filter
            if clip_prompt_window.active:
                clip_prompt_window.close(clear_selection=True)
            if _clip_finder.active:
                _clip_finder.deactivate()
            reid_was_active = _reid_finder.active
            if reid_was_active:
                _reid_finder.deactivate()
            _f_prev_filter = None
            GUI_utils.change_state("Prompt Search", False)
            GUI_utils.set_button_count("Prompt Search", None)
            event_ids_filter = _grid_prev_filter if _grid_prev_filter is not None else ""
            _grid_prev_filter = None
            if reid_was_active:
                _rebuild_video_window(reid_trackbars=False)

        def _restore_synopsis_prev_search_state():
            """No-op when no snapshot is held."""
            global event_ids_filter, _grid_prev_filter, _synopsis_prev_search_state
            state = _synopsis_prev_search_state
            _synopsis_prev_search_state = None
            if not state or not _clip_finder._loaded:
                return
            try:
                _grid_prev_filter = state['grid_prev_filter']
                _vg = _get_window_geom(main_win_title)
                _grid_pos = ((_vg[0] + _vg[2] + 10, _vg[1])
                             if _vg else None)
                clip_prompt_window.open(
                    _clip_finder, prefill=state['text'],
                    pos=_grid_pos,
                    allowed_oids_provider=_filtered_oids_snapshot)
                if state['text'].strip():
                    clip_prompt_window.run_search()
                if state['selected']:
                    clip_prompt_window.selected.update(state['selected'])
                    clip_prompt_window.draw()
                GUI_utils.change_state("Prompt Search", True)
                GUI_utils.set_button_count(
                    "Prompt Search",
                    len(clip_prompt_window.selected) or None)
                event_ids_filter = clip_prompt_window.current_filter_str()
            except Exception:
                import traceback as _tb
                _tb.print_exc()

        # ─── PLAY_PERF simulation harness ──────────────────────────────────────
        # Run `PLAY_PERF_SIM=oid1,oid2,...` python eventsReview.py to drive
        # play_local_video() once per oid, capturing timing prints, then exit.
        _sim_env = os.environ.get('PLAY_PERF_SIM', '').strip()
        if _sim_env:
            os.environ['ET_PLAY_PERF'] = '1'  # the whole point of the sim is the timings
            _sim_oids = [int(x) for x in _sim_env.split(',') if x.strip()]
            print(f"[SIM] Driving play_local_video for {len(_sim_oids)} OIDs: {_sim_oids}", flush=True)
            # warm-up tick: ensures OpenCV windows are responsive
            cv.waitKey(1)
            for _sim_oid in _sim_oids:
                print(f"[SIM] --- oid={_sim_oid} ---", flush=True)
                last_object_id = _sim_oid
                initiate_local_video = True
                try:
                    play_local_video()
                except Exception as _sim_e:
                    import traceback
                    print(f"[SIM] INIT ERROR oid={_sim_oid}: {_sim_e}", flush=True)
                    traceback.print_exc()
                # Teardown (mirrors the stop_local_video path inside play_local_video)
                try:
                    stop_local_video = True
                    if playing_local_video:
                        play_local_video()
                except Exception:
                    pass
                # Hard reset remaining state so next iter starts clean
                playing_local_video = False
                pause_local_video = False
                stop_local_video = False
                initiate_local_video = False
                last_object_id = None
                if LocalCap is not None:
                    try:
                        LocalCap.release()
                    except Exception:
                        pass
                    LocalCap = None
                if local_event_window_created:
                    try:
                        cv.destroyWindow(local_video_window_name)
                    except cv.error:
                        pass
                    local_event_window_created = False
                try:
                    cv.destroyWindow('Prompts')
                except cv.error:
                    pass
                cv.waitKey(1)
            print("[SIM] done — exiting", flush=True)
            import sys
            sys.exit(0)

        while True:

            if time.time() - reload_start_time > 7200:  # reload data every 2 hours
                flush_pending_saves()
                reLoad = True
                break

            if GUI_utils._current_sensor_id is not None and GUI_utils._current_sensor_id != SINGLE_CHANNEL:
                _new_id = int(GUI_utils._current_sensor_id)
                _new_sensor_dir = os.path.join(resultsDir, f"sensor_{_new_id}")
                _new_data_dir = os.path.join(_new_sensor_dir, "Data")
                _new_csv = os.path.join(_new_data_dir, "documentedEvents.csv")
                _new_clips = os.path.join(_new_sensor_dir, "video_clips")

                _new_part_dir = os.path.join(_new_data_dir, "documentedEvents")
                _new_has_data = os.path.exists(_new_csv) or (
                    os.path.isdir(_new_part_dir) and any(
                        f.startswith("part_") for f in os.listdir(_new_part_dir)))
                if not _new_has_data or not glob.glob(os.path.join(_new_clips, "clip_*.mp4")):
                    GUI_utils.show_toast(f"Sensor {_new_id}: no data yet", duration=2.0)
                    GUI_utils.set_selected_sensor_button(SINGLE_CHANNEL)  # revert button + state
                else:
                    SINGLE_CHANNEL = _new_id
                    SENSOR_DIR = _new_sensor_dir
                    VIDEO_DIR = _new_clips
                    JSON_DIR = os.path.join(SENSOR_DIR, "Events_History_Data")
                    DATA_DIR = _new_data_dir
                    EVENTS_CSV_PATH = _new_csv
                    _viewer_saved_flag_path = os.path.join(DATA_DIR, "_viewer_saved.flag")

                    set_results_paths(resultsDir, SINGLE_CHANNEL)
                    init_images_thumbs(SENSOR_DIR)

                    flush_pending_saves()
                    _sensor_switch = True
                    reLoad = True
                    holdFrame = False
                    break

            changed_buttons = [
                btn.text for btn in GUI_utils.buttons
                if GUI_utils.button_states[btn.text] != btn.toggled
            ]

            # sync ONCE
            for t in changed_buttons:
                GUI_utils.button_states[t] = next(b.toggled for b in GUI_utils.buttons if b.text == t)
                stop_local_video = True

            # Cancel ID search input if button toggled off while input active
            if "ID search" in changed_buttons and _event_id_input.active:
                if not GUI_utils.button_states["ID search"]:
                    _event_id_input.cancel()
                    event_ids_filter = ""
                    holdFrame = False

            if "Explain Anomaly" in changed_buttons:
                SHOW_EXPLAIN_ANOMALY = bool(GUI_utils.button_states["Explain Anomaly"])

            if "Heatmap" in changed_buttons:
                if not GUI_utils.button_states["Heatmap"]:
                    _invalidate_heatmap()
                holdFrame = False

            if "Classification Report" in changed_buttons:
                SHOW_REPORT = bool(GUI_utils.button_states["Classification Report"])

                if SHOW_REPORT:
                    do_calcClassificationReport = True  # force-create report now
                    holdFrame = False  # force redraw so it runs
                else:
                    if REPORT_WINDOW_OPEN:
                        try:
                            cv.destroyWindow("Classification Report")
                            cv.waitKey(1)
                        except Exception:
                            pass
                        REPORT_WINDOW_OPEN = False

            for _reid_btn, _reid_mode in [("Find Uniques", "unique"),
                                          ("Find Identicals", "similar")]:
                if _reid_btn not in changed_buttons:
                    continue
                if GUI_utils.button_states[_reid_btn]:
                    if not _reid_finder._loaded:
                        GUI_utils.show_toast("No visual features data available", duration=3.0)
                        GUI_utils.change_state(_reid_btn, False)
                    else:
                        # Immediate "click registered" feedback. The work that
                        # follows (clear, mutual-exclusion teardown, reblend,
                        # cluster build) starts with no visible signal — the
                        # button doesn't repaint as toggled and the progress
                        # bar stays empty until the first _reid_progress tick
                        # below. waitKey(10) gives the WM enough budget to
                        # actually flush the panel; a single waitKey(1) on
                        # some Qt builds gets eaten before paint.
                        GUI_utils.set_progress(
                            f"ReID {_reid_mode.title()}: starting...", 0.01)
                        if displayed_frame is not None:
                            _show_with_panel(displayed_frame)
                        cv.waitKey(10)
                        _reid_finder._clear_find_similar()
                        # Deactivate the other mode if active
                        _other_btn = "Find Identicals" if _reid_mode == "unique" else "Find Uniques"
                        if GUI_utils.button_states.get(_other_btn, False):
                            GUI_utils.change_state(_other_btn, False)
                            GUI_utils.set_button_count(_other_btn, None)
                        # Mutual exclusion: turn off Prompt Search.
                        if GUI_utils.button_states.get("Prompt Search", False):
                            GUI_utils.change_state("Prompt Search", False)
                            GUI_utils.set_button_count("Prompt Search", None)
                            if clip_prompt_window.active:
                                clip_prompt_window.close(clear_selection=True)
                            if _clip_finder.active:
                                _clip_finder.deactivate()
                            _grid_prev_filter = None
                        _reid_finder.active = True
                        _reid_finder._mode = _reid_mode
                        _reid_finder._color_beta = 0

                        def _reid_progress(text, frac):
                            GUI_utils.set_progress(text, frac)
                            _show_with_panel(displayed_frame)
                            cv.waitKey(1)

                        # Each tick keeps the bar moving so the user knows
                        # something is happening during the pre-build setup.
                        _reid_progress(f"ReID {_reid_mode.title()}: blending...", 0.02)
                        _reid_finder._reblend_pair_sims()
                        # Sync the finder's range to the current trackbar
                        # state. set_time_range is a no-op when the key is
                        # unchanged, so same-range reactivation reuses the
                        # cached build; different range rebuilds.
                        _reid_progress(f"ReID {_reid_mode.title()}: time range...", 0.04)
                        _max_idx = len(video_datetime_list) - 1
                        if _max_idx >= 0 and (trackbar_lower_ind > 0 or
                                              trackbar_upper_ind < _max_idx):
                            _reid_finder.set_time_range(
                                video_datetime_list[max(min(trackbar_lower_ind, _max_idx), 0)],
                                video_datetime_list[min(trackbar_upper_ind, _max_idx)])
                        else:
                            _reid_finder.set_time_range(None, None)

                        _reid_progress(f"ReID {_reid_mode.title()}: building...", 0.06)
                        _reid_finder._build_clusters(progress_cb=_reid_progress)
                        _reid_finder._update_seed()
                        # Mutual exclusion: turn off ID search.
                        if GUI_utils.button_states.get("ID search", False):
                            if _event_id_input.active:
                                _event_id_input.cancel()
                            GUI_utils.change_state("ID search", False)
                        event_ids_filter = _reid_finder.current_filter_str()
                        _n_clusters = _reid_finder.cluster_count()
                        GUI_utils.set_button_count(_reid_btn, _n_clusters)
                        GUI_utils.update_class_counts(_reid_finder.class_cluster_counts())
                        _rebuild_video_window(reid_trackbars=True)
                        if _n_clusters == 0 and len(_reid_finder._pair_oid_a) == 0:
                            GUI_utils.show_toast(
                                "0 clusters — this folder has no class with "
                                "2+ events to compare (Background excluded)",
                                duration=5.0)
                        else:
                            GUI_utils.show_toast(
                                f"Found {_n_clusters} clusters", duration=3.0)
                        holdFrame = False
                else:
                    _reid_finder.deactivate()
                    event_ids_filter = ""
                    _rebuild_video_window(reid_trackbars=False)
                    holdFrame = False

            if "Prompt Search" in changed_buttons:
                if GUI_utils.button_states["Prompt Search"]:
                    # Warmup (if not already), then open the grid window.
                    # Selections there drive event_ids_filter on the main view.
                    if not _clip_finder._loaded:
                        GUI_utils.show_toast("CLIP finder not yet loaded", duration=3.0)
                        GUI_utils.change_state("Prompt Search", False)
                    else:
                        def _clip_warmup_progress(text, frac):
                            GUI_utils.set_progress(text, frac)
                            try:
                                _show_with_panel(displayed_frame)
                                cv.waitKey(1)
                            except Exception:
                                pass
                        try:
                            _clip_finder._ensure_clip_and_cache(
                                progress_cb=_clip_warmup_progress)
                            _clip_finder._build_all_features(
                                progress_cb=_clip_warmup_progress)
                            GUI_utils.set_progress(None, 0)
                            # Snapshot pre-grid filter so closing restores it.
                            _grid_prev_filter = event_ids_filter
                            # Mutual exclusion: turn off all other search modes.
                            for _b in ("Find Uniques", "Find Identicals"):
                                if GUI_utils.button_states.get(_b, False):
                                    GUI_utils.change_state(_b, False)
                                    GUI_utils.set_button_count(_b, None)
                            if _reid_finder.active:
                                _reid_finder.deactivate()
                                _rebuild_video_window(reid_trackbars=False)
                            if _clip_finder.active:
                                _clip_finder.deactivate()
                            if GUI_utils.button_states.get("ID search", False):
                                if _event_id_input.active:
                                    _event_id_input.cancel()
                                GUI_utils.change_state("ID search", False)
                            # Repaint the Video window so its real outer
                            # geometry is current — freshly rebuilt windows
                            # report stale sizes otherwise, and the grid
                            # lands on top of the Video composite.
                            if displayed_frame is not None:
                                _show_with_panel(displayed_frame)
                                cv.waitKey(1)
                            _vg = _get_window_geom(main_win_title)
                            _grid_pos = ((_vg[0] + _vg[2] + 10, _vg[1])
                                         if _vg else None)
                            clip_prompt_window.open(
                                _clip_finder, prefill=_clip_finder._text_prompt,
                                pos=_grid_pos,
                                allowed_oids_provider=_filtered_oids_snapshot)
                            # Empty main view until the user picks a result.
                            event_ids_filter = clip_prompt_window.current_filter_str()
                            holdFrame = False
                        except Exception as _e:
                            import traceback as _tb
                            _tb.print_exc()
                            GUI_utils.set_progress(None, 0)
                            GUI_utils.show_toast(
                                f"CLIP warmup failed: {_e}", duration=4.0)
                            GUI_utils.change_state("Prompt Search", False)
                else:
                    _close_prompt_grid()
                    holdFrame = False

            if "Video Synopsis" in changed_buttons:
                print(f"[Video Synopsis] button toggled -> {GUI_utils.button_states['Video Synopsis']}", flush=True)
                if GUI_utils.button_states["Video Synopsis"]:
                    # Snapshot an active Prompt Search BEFORE the teardown
                    # below kills the grid (clear_selection=True) and the
                    # finder. The synopsis-off path re-opens the grid from
                    # this so the user lands back in their search view.
                    if GUI_utils.button_states.get("Prompt Search", False):
                        _synopsis_prev_search_state = {
                            'text': clip_prompt_window.text,
                            'selected': set(clip_prompt_window.selected),
                            'grid_prev_filter': _grid_prev_filter,
                        }
                    else:
                        _synopsis_prev_search_state = None
                    # Mutual exclusion — close other search / matcher modes.
                    for _b in ("Find Uniques", "Find Identicals", "ID search", "Prompt Search"):
                        if GUI_utils.button_states.get(_b, False):
                            GUI_utils.change_state(_b, False)
                            GUI_utils.set_button_count(_b, None)
                    if clip_prompt_window.active:
                        clip_prompt_window.close(clear_selection=True)
                    if _reid_finder.active:
                        _reid_finder.deactivate()
                    if _clip_finder.active:
                        _clip_finder.deactivate()
                    _synopsis_mode = True
                    _synopsis_playhead = 0
                    # Drop any cached pan/zoom from a previous session so the
                    # new build starts at the full canvas. _get_synopsis_panzoom
                    # rebuilds it on demand once the new session is ready.
                    _synopsis_panzoom = None
                    _synopsis_panzoom_canvas_hw = None
                    # Build first, on the existing review window — the pump
                    # loop overlays "Building synopsis..." on the current
                    # displayed_frame. We only swap the window (which shows
                    # a brief flicker) once the build has succeeded and we
                    # actually need the Synopsis trackbar.
                    _build_synopsis_session_for_current_filters()
                    if _synopsis_session is not None:
                        # Build OK → switch to the synopsis-only window with
                        # the seek trackbar; auto-start playback.
                        _rebuild_video_window(synopsis_trackbars=True)
                        _synopsis_playing = True
                        _synopsis_play_last_tick_s = time.perf_counter()
                        # Lock the sidebar — only the Synopsis button itself
                        # is clickable while synopsis view is active. All
                        # filters / search / class toggles render dimmed so
                        # the user can't desync them from the built session.
                        GUI_utils.set_lock({"Video Synopsis"})
                    else:
                        # Build failed → revert to normal review mode and
                        # re-open Prompt Search if that's where we came from.
                        _synopsis_mode = False
                        GUI_utils.change_state("Video Synopsis", False)
                        _restore_synopsis_prev_search_state()
                    holdFrame = False
                else:
                    _synopsis_mode = False
                    _synopsis_playing = False
                    # Hover-triggered local clip from synopsis mode would
                    # otherwise outlive the mode; close it before swapping
                    # back to the normal review window.
                    stop_local_video = True
                    _hover_event_id = None
                    last_object_id = None
                    # Re-enable the rest of the sidebar.
                    GUI_utils.set_lock(None)
                    # Restore the normal time / lifetime / path trackbars.
                    _rebuild_video_window()
                    # If synopsis was entered from an active Prompt Search,
                    # re-open the grid with the saved state instead of
                    # leaving the user in a blank review.
                    _restore_synopsis_prev_search_state()
                    holdFrame = False

            try:
                # Allow trackbar polling while the prompt grid is open even
                # though `_clip_finder.active` is True post-search — the grid
                # listens for filter changes and refreshes its results.
                if (not _reid_finder.active and not _synopsis_mode
                        and (not _clip_finder.active
                             or clip_prompt_window.active)):
                    new_lower = max(0, min(cv.getTrackbarPos('Start Event', 'Video'), maxDate))
                    new_center = max(0, min(cv.getTrackbarPos('Scan Event', 'Video'), maxDate))
                    new_upper = max(1, min(cv.getTrackbarPos('End Event', 'Video'), maxDate))

                    # Detect which trackbar the user moved
                    center_moved = new_center != trackbar_center_ind
                    start_moved = new_lower != trackbar_lower_ind
                    end_moved = new_upper != trackbar_upper_ind

                    if center_moved and not start_moved and not end_moved:
                        # Slide the window: keep size, shift both start and end
                        half_window = (trackbar_upper_ind - trackbar_lower_ind) // 2
                        new_lower = max(0, new_center - half_window)
                        new_upper = min(maxDate, new_lower + 2 * half_window)
                        new_lower = max(0, new_upper - 2 * half_window)  # re-clamp if end hit max
                        new_center = (new_lower + new_upper) // 2
                        cv.setTrackbarPos('Start Event', 'Video', new_lower)
                        cv.setTrackbarPos('End Event', 'Video', new_upper)
                        cv.setTrackbarPos('Scan Event', 'Video', new_center)
                    else:
                        # Start or End moved: update center to match
                        if new_lower > new_upper:
                            new_lower = new_upper
                            cv.setTrackbarPos('Start Event', 'Video', new_lower)
                        new_center = (new_lower + new_upper) // 2
                        cv.setTrackbarPos('Scan Event', 'Video', new_center)

                    trackbar_lower_ind = new_lower
                    trackbar_upper_ind = new_upper
                    trackbar_center_ind = new_center

                    min_lifetime_threshold = cv.getTrackbarPos('Min Lifetime', 'Video')
                    path_length_threshold = cv.getTrackbarPos('Path Length', 'Video')

                # Reactive grid refresh: when the prompt window is open and a
                # timeline filter changed, re-rank against the new snapshot.
                # Debounced so a trackbar drag (many sig flips per second)
                # only fires the matmul once the user has settled.
                if clip_prompt_window.active:
                    _cur_grid_sig = _clip_grid_filter_sig()
                    _now_ts = time.time()
                    if _cur_grid_sig != _last_clip_grid_filter_sig:
                        _last_clip_grid_filter_sig = _cur_grid_sig
                        _clip_grid_pending_refresh_t = _now_ts
                    elif (_clip_grid_pending_refresh_t is not None
                          and _now_ts - _clip_grid_pending_refresh_t >= _CLIP_GRID_DEBOUNCE_S):
                        _clip_grid_pending_refresh_t = None
                        if clip_prompt_window.text.strip():
                            clip_prompt_window.refresh_results()
                            if clip_prompt_window.pop_selection_changed():
                                event_ids_filter = clip_prompt_window.current_filter_str()
                                GUI_utils.set_button_count(
                                    "Prompt Search",
                                    len(clip_prompt_window.selected) or None)
                                holdFrame = False
                else:
                    _last_clip_grid_filter_sig = None
                    _clip_grid_pending_refresh_t = None

                if _clip_finder.active and not clip_prompt_window.active:
                    _cf_thresh = max(_clip_finder._THRESH_MIN,
                                     min(_clip_finder._THRESH_MAX,
                                         cv.getTrackbarPos('CLIP Thresh', 'Video')))
                    if _cf_thresh != _clip_finder._threshold:
                        _clip_finder.set_threshold(_cf_thresh)
                        cv.setTrackbarPos('CLIP Thresh', 'Video', _cf_thresh)
                        GUI_utils.set_button_count(
                            "Prompt Search",
                            len(_clip_finder._clusters[0]) if _clip_finder._clusters else 0)
                    _cf_new = _clip_finder.current_filter_str()
                    if _cf_new != event_ids_filter:
                        event_ids_filter = _cf_new
                        holdFrame = False
                elif _reid_finder.active:
                    _rf_changed = False
                    # Threshold trackbar for 'similar' mode
                    if _reid_finder._mode == 'similar':
                        _rf_thresh = max(60, min(99, cv.getTrackbarPos('Threshold', 'Video')))
                        if _rf_thresh != _reid_finder._threshold:
                            _rf_seed = _reid_finder._cluster_seed
                            _reid_finder.set_threshold(_rf_thresh)
                            if _rf_seed is not None:
                                _reid_finder._cluster_idx = _reid_finder.find_cluster_by_oid(_rf_seed)
                                _reid_finder._refresh_info_cache()
                            cv.setTrackbarPos('Threshold', 'Video', _rf_thresh)
                            _rf_changed = True
                    # Check if class buttons changed
                    if _reid_finder.check_class_filter():
                        _rf_changed = True
                    if _rf_changed:
                        if _reid_finder._find_origin_oid is None:
                            _rf_cmax = max(_reid_finder.cluster_count() - 1, 1)
                            cv.setTrackbarMax('Cluster', 'Video', _rf_cmax)
                            cv.setTrackbarPos('Cluster', 'Video',
                                              min(_reid_finder._cluster_idx, _rf_cmax))
                        GUI_utils.set_button_count(_reid_finder.active_button_name,
                                                   _reid_finder.cluster_count())
                        # Update class button counts with cluster counts
                        GUI_utils.update_class_counts(_reid_finder.class_cluster_counts())
                    if _reid_finder._find_origin_oid is None:
                        _rf_max = max(_reid_finder.cluster_count() - 1, 1)
                        _rf_idx = min(cv.getTrackbarPos('Cluster', 'Video'), _rf_max)
                        if _rf_idx != _reid_finder._cluster_idx:
                            _reid_finder._cluster_idx = _rf_idx
                            if not _rf_changed:  # only update seed on manual cluster change
                                _reid_finder._update_seed()
                            _reid_finder._refresh_info_cache()
                    _rf_new = _reid_finder.current_filter_str()
                    if _rf_new != event_ids_filter:
                        event_ids_filter = _rf_new
                        holdFrame = False
            except cv.error:
                flush_pending_saves()
                sys.exit(0)

            if showEventsPoints:
                play_local_video()

            # "Find similar to this" triggered from playback
            if _find_similar_pending_oid is not None:
                _pending_oid = _find_similar_pending_oid
                _find_similar_pending_oid = None
                # Snapshot whichever filter was active so 'f'-off can restore it.
                _f_prev_filter = event_ids_filter
                # Deactivate any existing ReID button mode. Preserve the
                # Find Uniques / Find Identicals button state so the user
                # can press 'f' again to return to the cluster view — the
                # snapshot here is what 'f'-off consults to rebuild it.
                if _reid_finder.active:
                    _f_prev_reid_state = {
                        'mode': _reid_finder._mode,
                        'cluster_idx': _reid_finder._cluster_idx,
                        'cluster_seed': _reid_finder._cluster_seed,
                        'threshold': _reid_finder._threshold,
                        'color_beta': _reid_finder._color_beta,
                    }
                    _reid_finder.deactivate(update_button=False)
                else:
                    _f_prev_reid_state = None
                if _clip_finder.active:
                    # Keep the Prompt Search button lit — the grid (if open)
                    # is the primary workflow; 'f' is a transient overlay.
                    _clip_finder.active = False
                    _clip_finder._clear_find_similar()
                _reid_finder._color_beta = 0
                _reid_finder._threshold = 90
                _reid_finder._reblend_pair_sims()
                if _reid_finder.find_similar_to(_pending_oid):
                    # Find-similar dots aren't visible inside the synopsis
                    # canvas, so drop synopsis to the regular dot view for
                    # the duration of the overlay. 'f'-off restores it.
                    # Lock the entire sidebar (incl. Synopsis itself) so
                    # only 'f' can exit the overlay — clicking Synopsis
                    # mid-overlay would desync the held session.
                    if _synopsis_mode:
                        _synopsis_f_overlay_active = True
                        _synopsis_f_saved_playhead = _synopsis_playhead
                        _synopsis_f_saved_playing = _synopsis_playing
                        _synopsis_mode = False
                        _synopsis_playing = False
                        _hover_event_id = None
                        GUI_utils.set_lock(set())
                    event_ids_filter = _reid_finder.current_filter_str()
                    _rebuild_video_window(reid_trackbars=True)
                    n_sim = len(_reid_finder._clusters[0]) if _reid_finder._clusters else 0
                    GUI_utils.show_toast(
                        f"Found {n_sim} similar events to event {_pending_oid}", duration=3.0)
                    holdFrame = False
                else:
                    GUI_utils.show_toast(
                        "No visual features for this event", duration=3.0)

            if not playing_local_video:

                if firstVideo:
                    firstVideo = False

                    frame_height, frame_width, _ = static_frame.shape

                    display_width = frame_width
                    display_height = frame_height

                    # IMPORTANT: always scale from the original working coords (not from already-scaled values)
                    df['cX'] = (df['_cX_work'] / org_frame_shape[1] * frame_width).round().astype(int)
                    df['cY'] = (df['_cY_work'] / org_frame_shape[0] * frame_height).round().astype(int)

                    line_width = 2

                    if os.environ.get('ET_AUTO_BENCH') == '1':
                        print("\n[AUTO_BENCH] Running automated trackbar simulation...\n", flush=True)
                        min_lifetime_threshold = 0
                        path_length_threshold = 0
                        _bench_scenarios = [
                            ("Start/End wide", 0, maxDate, 0, 0),
                            ("Start/End narrow (10%)", 0, max(1, maxDate // 10), 0, 0),
                            ("Lifetime=10", 0, maxDate, 10, 0),
                            ("Lifetime=50", 0, maxDate, 50, 0),
                            ("PathLength=20", 0, maxDate, 0, 20),
                            ("PathLength=100", 0, maxDate, 0, 100),
                        ]
                        for _name, _t_lo, _t_hi, _lt, _pl in _bench_scenarios:
                            trackbar_lower_ind = _t_lo
                            trackbar_upper_ind = _t_hi
                            min_lifetime_threshold = _lt
                            path_length_threshold = _pl
                            _profile_samples.clear()
                            for _ in range(_PROFILE_FLUSH_EVERY):
                                _last_filter_sig = None  # force cache miss every paint
                                _fwe, _epd = drawEventsOnFrame(zoom_frame(static_frame))
                                showFrame(_fwe, _epd)
                            print(f"\n[AUTO_BENCH] === {_name} ===", flush=True)
                            _profile_flush()

                        # Label keypress simulation: write a label to one event
                        # then time the next-paint cache miss.
                        print("\n[AUTO_BENCH] === Label keypress (one event) ===", flush=True)
                        _label_oid = int(df['Object ID'].iloc[len(df) // 2])
                        _t_lab = time.perf_counter()
                        _label_with_chain_propagation(df, [_label_oid], 'Vehicle')
                        _bump_df_version()
                        _propagate_ms = (time.perf_counter() - _t_lab) * 1000
                        _profile_samples.clear()
                        for _ in range(_PROFILE_FLUSH_EVERY):
                            _last_filter_sig = None
                            _fwe, _epd = drawEventsOnFrame(zoom_frame(static_frame))
                            showFrame(_fwe, _epd)
                        print(f"  propagate={_propagate_ms:.2f}ms", flush=True)
                        _profile_flush()

                        print("\n[AUTO_BENCH] Done.\n", flush=True)
                        sys.exit(0)

                    if os.environ.get('ET_REID_BENCH') == '1':
                        import statistics as _bst
                        print(f"\n[REID_BENCH] events={len(df)}", flush=True)
                        if not _reid_finder._loaded:
                            print("[REID_BENCH] no visual features — abort", flush=True)
                            sys.exit(1)

                        def _bench_scrub(label, n_ticks=60):
                            global event_ids_filter, _last_filter_sig
                            n_clusters = _reid_finder.cluster_count()
                            if n_clusters == 0:
                                print(f"[REID_BENCH] {label}: no clusters", flush=True)
                                return
                            ticks = min(n_ticks, n_clusters)
                            print(f"[REID_BENCH] {label}: clusters={n_clusters}, scrubbing {ticks}", flush=True)
                            tick_ms = []
                            t_seed_ms = []
                            t_info_ms = []
                            t_filter_ms = []
                            t_draw_ms = []
                            sizes = []
                            _profile_samples.clear()
                            for i in range(ticks):
                                _reid_finder._cluster_idx = i % n_clusters
                                _t0 = time.perf_counter()
                                _reid_finder._update_seed()
                                _t1 = time.perf_counter()
                                _reid_finder._refresh_info_cache()
                                _t2 = time.perf_counter()
                                event_ids_filter = _reid_finder.current_filter_str()
                                _t3 = time.perf_counter()
                                _last_filter_sig = None  # force cache miss
                                _fwe, _epd = drawEventsOnFrame(zoom_frame(static_frame))
                                _t4 = time.perf_counter()
                                showFrame(_fwe, _epd)
                                _t5 = time.perf_counter()
                                t_seed_ms.append((_t1 - _t0) * 1000)
                                t_info_ms.append((_t2 - _t1) * 1000)
                                t_filter_ms.append((_t3 - _t2) * 1000)
                                t_draw_ms.append((_t4 - _t3) * 1000)
                                tick_ms.append((_t5 - _t0) * 1000)
                                sizes.append(len(_reid_finder._clusters[_reid_finder._cluster_idx]))

                            def _stats(name, vals):
                                vs = sorted(vals)
                                p50 = vs[len(vs) // 2]
                                p95 = vs[min(len(vs) - 1, int(len(vs) * 0.95))]
                                print(f"  {name:14s} med={p50:7.2f}ms  p95={p95:7.2f}ms  max={max(vs):7.2f}ms", flush=True)

                            print(f"  cluster sizes  med={int(_bst.median(sizes))}  max={max(sizes)}", flush=True)
                            _stats("update_seed", t_seed_ms)
                            _stats("refresh_info", t_info_ms)
                            _stats("filter_str", t_filter_ms)
                            _stats("draw+spread", t_draw_ms)
                            _stats("TOTAL/tick", tick_ms)
                            print(flush=True)
                            _profile_flush()

                        # Find Similar — measure activation as a whole (build + seed)
                        print("\n[REID_BENCH] === Find Identicals ===", flush=True)
                        _reid_finder.active = True
                        _reid_finder._mode = 'similar'
                        _reid_finder._color_beta = 0
                        _reid_finder._reblend_pair_sims()
                        _t = time.perf_counter()
                        _reid_finder._build_clusters()
                        _t_build = (time.perf_counter() - _t) * 1000
                        _reid_finder._update_seed()
                        _t_total = (time.perf_counter() - _t) * 1000
                        print(f"[REID_BENCH] activate_similar build={_t_build:.1f}ms total={_t_total:.1f}ms", flush=True)
                        _bench_scrub("Find Similar scrub")

                        # Find Unique
                        print("\n[REID_BENCH] === Find Uniques ===", flush=True)
                        _reid_finder._mode = 'unique'
                        _reid_finder._color_beta = 0
                        _reid_finder._reblend_pair_sims()
                        _t = time.perf_counter()
                        _reid_finder._build_clusters()
                        _t_build = (time.perf_counter() - _t) * 1000
                        _reid_finder._update_seed()
                        _t_total = (time.perf_counter() - _t) * 1000
                        print(f"[REID_BENCH] activate_unique build={_t_build:.1f}ms total={_t_total:.1f}ms", flush=True)
                        _bench_scrub("Find Unique scrub")

                        print("\n[REID_BENCH] Done.\n", flush=True)
                        sys.exit(0)

                delay_ms = 1  # 0

                # Compute current overlay signature to detect changes without
                # having to rebuild the frame when nothing visible moved.
                # Include GUI_utils state so panel hover + toast show up without
                # needing holdFrame toggles.
                _toast_visible = GUI_utils._toast_text is not None
                _overlay_sig_now = (
                    _reid_finder.active,
                    _reid_finder._cluster_idx if _reid_finder.active else None,
                    _clip_finder.active,
                    _clip_finder._info_cache if _clip_finder.active else '',
                    _hover_count_text,
                    _hover_count_pos if _hover_count_text is not None else None,
                    _event_id_input.active,
                    _event_id_input.text if _event_id_input.active else '',
                    clip_prompt_window.active,
                    _exit_confirm,
                    GUI_utils._dirty,  # panel hover / button state changed
                    _toast_visible,
                )

                if not holdFrame:
                    # Always run drawEventsOnFrame so the filter cache +
                    # filter_sig stay fresh for the synopsis player.
                    frameWithEvents, events_plot_df = drawEventsOnFrame(zoom_frame(static_frame))
                    holdFrame = True
                    if _synopsis_mode:
                        displayed_frame = _render_synopsis_mode_frame()
                    else:
                        displayed_frame = showFrame(frameWithEvents, events_plot_df)
                    _base_frame_dirty = True
                    GUI_utils.set_progress(None, 0)
                else:
                    _base_frame_dirty = False

                # Playback: force a redraw each tick while synopsis is playing
                # so the rate-limiter in _render_synopsis_mode_frame advances
                # the playhead at player.fps.
                if _synopsis_mode and _synopsis_playing:
                    holdFrame = False

                _syn_dur_text = None
                if _synopsis_mode and _synopsis_session is not None:
                    _syn_s = _synopsis_session.total_frames / max(1.0, _synopsis_session.fps)
                    _i = int(round(_syn_s))
                    if _i >= 3600:
                        _syn_dur_text = f"Synopsis: {_i//3600}h {(_i%3600)//60:02d}m {_i%60:02d}s"
                    elif _i >= 60:
                        _syn_dur_text = f"Synopsis: {_i//60}m {_i%60:02d}s"
                    else:
                        _syn_dur_text = f"Synopsis: {_i}s"

                GUI_utils.update_status({
                    'time_start': trackerbar_start_datetime_str,
                    'time_end': trackerbar_end_datetime_str,
                    'num_events': num_filtered_events,
                    'show_labeled': show_labeled,
                    'show_misalignment': show_misalignment_classes,
                    'synopsis_duration_text': _syn_dur_text,
                })

                # Re-render overlays only when something actually changed.
                # Base rebuild above already called _show_with_panel inside
                # showFrame. If no overlays are active and nothing changed,
                # skip everything below — cv.waitKeyEx keeps the UI responsive.
                _any_overlay = (_reid_finder.active or _clip_finder.active
                                or _hover_count_text is not None
                                or _event_id_input.active or _exit_confirm)
                _overlay_changed = _overlay_sig_now != _last_overlay_sig
                _panel_dirty = GUI_utils._dirty or _toast_visible

                # Redraw when overlays changed (covers the overlay-clear case
                # so stale hover text wipes), the panel is dirty, or the base
                # rebuilt with overlays still active.
                if _overlay_changed or _panel_dirty or (_any_overlay and _base_frame_dirty):
                    _work = displayed_frame.copy()
                    if _reid_finder.active:
                        _work = _reid_finder.draw(_work)
                    if _clip_finder.active and not clip_prompt_window.active:
                        _work = _clip_finder.draw(_work)
                    if _hover_count_text is not None:
                        cv.putText(_work, _hover_count_text, _hover_count_pos,
                                   cv.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 5, cv.LINE_AA)
                        cv.putText(_work, _hover_count_text, _hover_count_pos,
                                   cv.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2, cv.LINE_AA)
                    if _event_id_input.active:
                        _work = _event_id_input.draw(_work)
                    if _exit_confirm:
                        h, w = _work.shape[:2]
                        msg1 = "Press ESC again to exit"
                        msg2 = "Press any key or click to cancel"
                        font, scale, thick = cv.FONT_HERSHEY_SIMPLEX, 0.8, 2
                        (tw1, th1), _ = cv.getTextSize(msg1, font, scale, thick)
                        (tw2, th2), _ = cv.getTextSize(msg2, font, scale, thick)
                        pad, gap = 14, 8
                        box_w = max(tw1, tw2) + pad * 2
                        box_h = th1 + th2 + gap + pad * 2
                        bx = (w - box_w) // 2
                        by = (h - box_h) // 2
                        overlay = _work.copy()
                        cv.rectangle(overlay, (bx, by), (bx + box_w, by + box_h), (0, 0, 0), -1)
                        cv.addWeighted(overlay, 0.55, _work, 0.45, 0, _work)
                        cv.rectangle(_work, (bx, by), (bx + box_w, by + box_h), (0, 0, 220), 2)
                        cv.putText(_work, msg1,
                                   (bx + pad, by + pad + th1), font, scale, (0, 0, 220), thick, cv.LINE_AA)
                        cv.putText(_work, msg2,
                                   (bx + pad, by + pad + th1 + gap + th2), font, scale, (180, 180, 180), thick, cv.LINE_AA)
                    _show_with_panel(_work)
                _last_overlay_sig = _overlay_sig_now

                raw_key = cv.waitKeyEx(delay_ms)

                # Title-bar X close — mirror the Prompt-Search button-off path.
                if clip_prompt_window.was_closed_by_wm():
                    _close_prompt_grid()
                    holdFrame = False

                # Clicking the window's X button destroys it but leaves the
                # Python process alive, so the fcntl single-instance lock
                # would stay held until the zombie is manually killed and
                # relaunch would print "Events Viewer is already running".
                # Only exit when the window has been truly destroyed.
                # The GTK highgui backend does not implement WND_PROP_VISIBLE
                # (always -1, even for a live window), so use getWindowImageRect
                # instead: its width turns <0 once the window is gone. Works on
                # both the GTK and Qt builds.
                try:
                    if cv.getWindowImageRect('Video')[2] < 0:
                        sys.exit(0)
                except cv.error:
                    pass

                # Up/Down arrows: undo any native GTK trackbar movement
                if (raw_key & 0xFF) in (82, 84) and not _reid_finder.active:
                    cv.setTrackbarPos('Start Event', 'Video', trackbar_lower_ind)
                    cv.setTrackbarPos('Scan Event', 'Video', trackbar_center_ind)
                    cv.setTrackbarPos('End Event', 'Video', trackbar_upper_ind)

                    cv.setTrackbarPos('Min Lifetime', 'Video', min_lifetime_threshold)
                    cv.setTrackbarPos('Path Length', 'Video', path_length_threshold)

                # Route keys to ID search input when active
                if _event_id_input.active:
                    result = _event_id_input.handle_key(raw_key)
                    if result == 'confirm':
                        event_ids_filter = _event_id_input.text
                        holdFrame = False
                    elif result == 'cancel':
                        GUI_utils.change_state("ID search", False)
                        event_ids_filter = ""
                        holdFrame = False
                    continue

                # ReID Watchlist sidebar button: open/close the panel when the
                # toggle changes state.
                _reid_btn_on = bool(GUI_utils.button_states.get("ReID Watchlist", False))
                _reid_panel_on = bool(reid_alert_ui._panel_open)
                if _reid_btn_on and not _reid_panel_on:
                    reid_alert_ui.open_manage_modal()
                    holdFrame = False
                elif (not _reid_btn_on) and _reid_panel_on:
                    reid_alert_ui.close_manage_modal()
                    holdFrame = False

                # Route keys to ReID alert UI when its panel/banner is up,
                # or when an inline text-input is active (typing a name etc).
                if reid_alert_ui.is_modal():
                    if reid_alert_ui.handle_key(raw_key):
                        # Keep sidebar toggle in sync if the panel closed itself.
                        if not reid_alert_ui._panel_open and GUI_utils.button_states.get("ReID Watchlist", False):
                            GUI_utils.change_state("ReID Watchlist", False)
                        holdFrame = False
                        continue

                # Route keys to the CLIP grid window only when the mouse is
                # hovering over it (focus-follows-mouse). When the mouse is
                # on the main Video window, keys flow to the main keyboard
                # dispatch as normal — so shortcuts like 'f', 'g', letters
                # still work even while the grid is open behind them.
                if clip_prompt_window.active and clip_prompt_window.mouse_over:
                    clip_prompt_window.handle_key(raw_key)
                    # Grid closed itself (ESC inside the grid).
                    if not clip_prompt_window.active:
                        _close_prompt_grid()
                        holdFrame = False
                    elif clip_prompt_window.pop_selection_changed():
                        event_ids_filter = clip_prompt_window.current_filter_str()
                        GUI_utils.set_button_count(
                            "Prompt Search", len(clip_prompt_window.selected) or None)
                        holdFrame = False
                    continue
                # Selection changes from mouse clicks still propagate even
                # when the mouse left the grid (the click fires the grid's
                # mouse callback before the move-off event arrives).
                if clip_prompt_window.active and clip_prompt_window.pop_selection_changed():
                    event_ids_filter = clip_prompt_window.current_filter_str()
                    GUI_utils.set_button_count(
                        "Prompt Search", len(clip_prompt_window.selected) or None)
                    holdFrame = False

                keyboard = raw_key & 0xFF

                # Synopsis playback controls (only when synopsis mode is on).
                # These intercept so SPACE / arrows in synopsis don't trigger
                # the dot-mode behaviors below. ESC is handled by the regular
                # flow (toggle off the Synopsis button via the ESC->exit path).
                if _synopsis_mode and _synopsis_session is not None:
                    _sess = _synopsis_session
                    _consumed = False
                    # Space (32) or 'p' toggles play/pause.
                    if keyboard == 32 or keyboard == ord('p'):
                        _synopsis_playing = not _synopsis_playing
                        _synopsis_play_last_tick_s = time.perf_counter()
                        # Resuming playback while a hover-triggered local clip
                        # is open would leave it running unattended; tear it
                        # down so the synopsis takes the foreground cleanly.
                        if _synopsis_playing:
                            stop_local_video = True
                            _hover_event_id = None
                            last_object_id = None
                        holdFrame = False
                        _consumed = True
                    elif keyboard == ord(','):
                        _synopsis_playhead = max(0, _synopsis_playhead - 1)
                        holdFrame = False
                        _consumed = True
                    elif keyboard == ord('.'):
                        _synopsis_playhead = min(max(0, _sess.total_frames - 1),
                                                 _synopsis_playhead + 1)
                        holdFrame = False
                        _consumed = True
                    elif keyboard == ord('['):
                        step = int(round(_sess.fps))
                        _synopsis_playhead = max(0, _synopsis_playhead - step)
                        holdFrame = False
                        _consumed = True
                    elif keyboard == ord(']'):
                        step = int(round(_sess.fps))
                        _synopsis_playhead = min(max(0, _sess.total_frames - 1),
                                                 _synopsis_playhead + step)
                        holdFrame = False
                        _consumed = True
                    elif keyboard == ord('r') or keyboard == ord('R'):
                        if _synopsis_panzoom is not None:
                            _synopsis_panzoom.reset_view()
                            holdFrame = False
                            _consumed = True
                    elif keyboard == ord('m'):
                        _synopsis_use_mask = not _synopsis_use_mask
                        print(f"[Synopsis] use_mask -> {_synopsis_use_mask}", flush=True)
                        holdFrame = False
                        _consumed = True
                    elif keyboard == ord('a') or keyboard == ord('s'):
                        # 'a'/'s' would otherwise hit the dot-mode zoom path
                        # below, which calls showFrame() and stomps the
                        # synopsis canvas with the events-dot view. The
                        # synopsis renderer already sizes its output via the
                        # global `zoom`, so nudge it and force a re-render.
                        if keyboard == ord('a'):
                            zoom /= 1.1
                        else:
                            zoom *= 1.1
                        holdFrame = False
                        _consumed = True
                    if _consumed:
                        continue

                if keyboard == 27:
                    if _exit_confirm:
                        flush_pending_saves()
                        sys.exit()
                    elif clip_prompt_window.active:
                        # Grid open — close it (equivalent to toggling the
                        # Prompt Search button off) rather than starting the
                        # app-exit confirmation flow.
                        _close_prompt_grid()
                        holdFrame = False
                    elif roi_selected:
                        roi_selected = False
                        holdFrame = False
                    elif selected_ignore_rectangle_index != -1:
                        selected_ignore_rectangle_index = -1
                        holdFrame = False
                    else:
                        _exit_confirm = True
                elif _exit_confirm and raw_key != -1:
                    _exit_confirm = False
                elif keyboard == 82:  # Up arrow — next dot-view bg
                    if sorted_jpg_files:
                        jpg_file_index = (jpg_file_index + 1) % len(sorted_jpg_files)
                    else:
                        vid_file_index = step_to_existing_clip(sorted_video_files, vid_file_index, +1)
                    if not _reid_finder.active:
                        cv.setTrackbarPos('Start Event', 'Video', trackbar_lower_ind)
                        cv.setTrackbarPos('Scan Event', 'Video', trackbar_center_ind)
                        cv.setTrackbarPos('End Event', 'Video', trackbar_upper_ind)

                        cv.setTrackbarPos('Min Lifetime', 'Video', min_lifetime_threshold)
                        cv.setTrackbarPos('Path Length', 'Video', path_length_threshold)
                    firstVideo = True
                    break
                elif keyboard == 84:  # Down arrow — previous dot-view bg
                    if sorted_jpg_files:
                        jpg_file_index = (jpg_file_index - 1) % len(sorted_jpg_files)
                    else:
                        vid_file_index = step_to_existing_clip(sorted_video_files, vid_file_index, -1)
                    if not _reid_finder.active:
                        cv.setTrackbarPos('Start Event', 'Video', trackbar_lower_ind)
                        cv.setTrackbarPos('Scan Event', 'Video', trackbar_center_ind)
                        cv.setTrackbarPos('End Event', 'Video', trackbar_upper_ind)

                        cv.setTrackbarPos('Min Lifetime', 'Video', min_lifetime_threshold)
                        cv.setTrackbarPos('Path Length', 'Video', path_length_threshold)
                    firstVideo = True
                    break
                elif keyboard == 32 or "Reload Data" in changed_buttons:
                    flush_pending_saves()
                    reLoad = True
                    holdFrame = False
                    break
                elif "ID search" in changed_buttons:
                    filter_by_event_ID = GUI_utils.button_states["ID search"]
                    if filter_by_event_ID and not _event_id_input.active:
                        # Mutual exclusion: turn off other search modes.
                        for _b in ("Find Uniques", "Find Identicals"):
                            if GUI_utils.button_states.get(_b, False):
                                GUI_utils.change_state(_b, False)
                                GUI_utils.set_button_count(_b, None)
                        if _reid_finder.active:
                            _reid_finder.deactivate()
                            # Restore standard trackbars — otherwise the next
                            # loop reads 'Start Event' etc. from the ReID
                            # trackbar layout and raises cv.error, which the
                            # outer handler at line ~5801 turns into sys.exit.
                            _rebuild_video_window(reid_trackbars=False)
                        if GUI_utils.button_states.get("Prompt Search", False):
                            GUI_utils.change_state("Prompt Search", False)
                            GUI_utils.set_button_count("Prompt Search", None)
                            if clip_prompt_window.active:
                                clip_prompt_window.close(clear_selection=True)
                            if _clip_finder.active:
                                _clip_finder.deactivate()
                            _grid_prev_filter = None
                        _event_id_input.start()
                    else:
                        _event_id_input.cancel()
                        event_ids_filter = ""
                        GUI_utils.change_state("ID search", False)
                        holdFrame = False
                elif "Select Folder" in changed_buttons:
                    picked = pick_results_dir()
                    GUI_utils.change_state("Select Folder", False)

                    if picked:
                        flush_pending_saves()
                        selected_results_dir = picked
                        GUI_utils.selected_results_dir = picked

                        set_results_paths(picked, SINGLE_CHANNEL)

                        SENSOR_DIR = os.path.join(resultsDir, f"sensor_{SINGLE_CHANNEL}")
                        VIDEO_DIR = os.path.join(SENSOR_DIR, "video_clips")
                        JSON_DIR = os.path.join(SENSOR_DIR, "Events_History_Data")
                        DATA_DIR = os.path.join(SENSOR_DIR, "Data")
                        EVENTS_CSV_PATH = os.path.join(DATA_DIR, "documentedEvents.csv")
                        _viewer_saved_flag_path = os.path.join(DATA_DIR, "_viewer_saved.flag")

                        _synopsis_session = None
                        _synopsis_mode = False
                        _synopsis_playhead = 0
                        _synopsis_playing = False
                        _synopsis_panzoom = None
                        _synopsis_panzoom_canvas_hw = None
                        _synopsis_last_build_filter_sig = None
                        _synopsis_get_crop_cache().clear()
                        _synopsis_get_mask_cache().clear()
                        _close_stale_tube_caches(resultsDir)

                        init_images_thumbs(SENSOR_DIR)

                        reLoad = True
                        holdFrame = False
                        break
                    else:
                        holdFrame = False

                elif keyboard == 6 or (
                        (raw_key & (0x04000000 | 0x00040000))
                        and keyboard in (ord('f'), ord('F'))):
                    # Ctrl+F → toggle ID search button. MUST come before the
                    # plain 'f' handler — Ctrl+F still has masked byte 0x66,
                    # so without this ordering the plain-'f' branch swallows
                    # it. Detection mirrors clip_prompt_window.py's Ctrl+V:
                    #   • ASCII ACK (6) — plain OpenCV / terminal backends
                    #   • raw_key bit 0x04000000 — Qt::ControlModifier
                    #   • raw_key bit 0x00040000 — Xlib X.ControlMask (<<16)
                    #     on Linux Qt (raw 'f' = 0x00100066, Ctrl+F = 0x00140066).
                    # Click flips `toggled` only — main loop's changed_buttons
                    # diff (line ~7447) syncs button_states and runs the
                    # standard "ID search" handler at line ~8315.
                    for _btn in GUI_utils.buttons:
                        if _btn.text == "ID search":
                            _btn.click()
                            break
                    holdFrame = False
                elif chr(keyboard) == 'f':
                    # Toggle off find-similar-to mode; restore whatever filter
                    # was active when 'f' was pressed (CLIP selection, Event
                    # ID, DINO cluster, or blank).
                    if _reid_finder._find_origin_oid is not None:
                        if _f_prev_reid_state is not None:
                            # 'f' overlaid on Find Uniques / Find Identicals —
                            # restore the cluster-mode view (button is still
                            # lit because the pending-oid handler used
                            # update_button=False). _build_find_similar()
                            # overwrote _clusters / _all_clusters, so rebuild
                            # the original mode's clusters here.
                            _reid_finder._clear_find_similar()
                            _reid_finder._mode = _f_prev_reid_state['mode']
                            _reid_finder._threshold = _f_prev_reid_state['threshold']
                            _reid_finder._color_beta = _f_prev_reid_state['color_beta']
                            _reid_finder._reblend_pair_sims()
                            _reid_finder._build_clusters()
                            _prev_seed = _f_prev_reid_state['cluster_seed']
                            if _prev_seed is not None:
                                _reid_finder._cluster_idx = \
                                    _reid_finder.find_cluster_by_oid(_prev_seed)
                            else:
                                _reid_finder._cluster_idx = min(
                                    _f_prev_reid_state['cluster_idx'],
                                    max(_reid_finder.cluster_count() - 1, 0))
                            _reid_finder.active = True
                            _reid_finder._update_seed()
                            _reid_finder._refresh_info_cache()
                            event_ids_filter = _reid_finder.current_filter_str()
                            GUI_utils.set_button_count(
                                _reid_finder.active_button_name,
                                _reid_finder.cluster_count())
                            _rebuild_video_window(reid_trackbars=True)
                        else:
                            _reid_finder.deactivate()
                            event_ids_filter = _f_prev_filter if _f_prev_filter is not None else ""
                            # Skip the regular rebuild when 'f' was overlaying
                            # synopsis — we'll rebuild with synopsis trackbars
                            # below to avoid a double window flicker.
                            if not _synopsis_f_overlay_active:
                                _rebuild_video_window(reid_trackbars=False)
                        _f_prev_filter = None
                        _f_prev_reid_state = None

                        if _synopsis_f_overlay_active:
                            _synopsis_f_overlay_active = False
                            _synopsis_mode = True
                            _synopsis_playhead = _synopsis_f_saved_playhead
                            _synopsis_playing = _synopsis_f_saved_playing
                            _synopsis_play_last_tick_s = time.perf_counter()
                            _hover_event_id = None
                            GUI_utils.set_lock({"Video Synopsis"})
                            _rebuild_video_window(synopsis_trackbars=True)

                        holdFrame = False
                elif chr(keyboard) == 't':
                    # Quick-access: toggle the CLIP prompt grid window. Mirror
                    # the panel button so 't' and the button behave identically.
                    if clip_prompt_window.active:
                        _close_prompt_grid()
                        holdFrame = False
                    elif _clip_finder._loaded and _clip_finder._feats is not None:
                        _grid_prev_filter = event_ids_filter
                        _vg = _get_window_geom(main_win_title)
                        _grid_pos = ((_vg[0] + _vg[2] + 10, _vg[1])
                                     if _vg else None)
                        clip_prompt_window.open(
                            _clip_finder, prefill=_clip_finder._text_prompt,
                            pos=_grid_pos,
                            allowed_oids_provider=_filtered_oids_snapshot)
                        GUI_utils.change_state("Prompt Search", True)
                        event_ids_filter = clip_prompt_window.current_filter_str()
                        holdFrame = False
                    else:
                        GUI_utils.show_toast(
                            "Click 'Prompt Search' first to warm the CLIP cache",
                            duration=3.0)
                elif chr(keyboard) == 'x':
                    delayTime -= 1
                    if delayTime < 1:
                        delayTime = 1
                    main_win_title = update_window_title(update_window_title)
                elif chr(keyboard) == 'a':
                    zoom /= 1.1
                    # Re-crop from raw at the new size (single high-quality
                    # downsample). Skip drawEventsOnFrame's expensive refilter
                    # by reusing the cached dot source; showFrame redraws
                    # dots/arrows/ROI on the freshly-resized bg.
                    frameWithEvents = zoom_frame(static_frame)
                    displayed_frame = showFrame(frameWithEvents, events_plot_df)
                elif chr(keyboard) == 's':
                    zoom *= 1.1
                    frameWithEvents = zoom_frame(static_frame)
                    displayed_frame = showFrame(frameWithEvents, events_plot_df)
                elif chr(keyboard) == 'q' or "Show labeled" in changed_buttons:
                    show_labeled = not show_labeled
                    show_misalignment_classes = False
                    if not changed_buttons:
                        GUI_utils.change_state("Show labeled", show_labeled)
                    GUI_utils.change_state("Misalignment Classes", show_misalignment_classes)
                    holdFrame = False
                elif chr(keyboard) == 'w' or "Misalignment Classes" in changed_buttons:
                    show_misalignment_classes = not show_misalignment_classes
                    show_labeled = False
                    if not changed_buttons:
                        GUI_utils.change_state("Misalignment Classes", show_misalignment_classes)
                    GUI_utils.change_state("Show labeled", show_labeled)
                    holdFrame = False
                elif chr(keyboard) == 'i':
                    ignore_rectangles.append(reverse_roi_transform(roi_start, roi_end))
                    with open(ignores_file_path, 'wb') as f:
                        pickle.dump(ignore_rectangles, f)
                    roi_selected = False
                    do_calcClassificationReport = True
                    holdFrame = False
                    _bump_df_version()
                elif chr(keyboard) == 'd' and selected_ignore_rectangle_index != -1:
                    ignore_rectangles.pop(selected_ignore_rectangle_index)
                    with open(ignores_file_path, 'wb') as f:
                        pickle.dump(ignore_rectangles, f)
                    selected_ignore_rectangle_index = -1
                    do_calcClassificationReport = True
                    holdFrame = False
                    _bump_df_version()
                    # print(ignore_rectangles)
                elif chr(keyboard) == 'z':  # undo
                    df, _undo_oids = history_manager.undo(ch, df)
                    data_dict[ch] = df
                    _mark_partitions_dirty(df, _undo_oids)
                    do_calcClassificationReport = True
                    nextVid = False
                    holdFrame = False
                    _bump_df_version()
                    _invalidate_heatmap()
                elif chr(keyboard) == 'y':  # redo
                    df, _redo_oids = history_manager.redo(ch, df)
                    data_dict[ch] = df
                    if _redo_oids:
                        _mark_partitions_dirty(df, _redo_oids)
                        do_calcClassificationReport = True
                        nextVid = False
                        holdFrame = False
                        if _fast_label_path_eligible():
                            _fast_drop_from_cache(_redo_oids)
                        else:
                            _bump_df_version()
                        _invalidate_heatmap()
                elif chr(keyboard) in label_mapping or localVideoLabel is not None:
                    _changed_oids = []
                    _old_values = []
                    label = None
                    if localVideoLabel is not None:
                        label = label_mapping[chr(localVideoLabel)]
                        localVideoLabel = None
                        if last_object_id is not None:
                            _changed_oids, _old_values = _label_with_chain_propagation(df, [last_object_id], label)
                        nextVid = False
                        holdFrame = False
                    elif roi_selected:
                        label = label_mapping[chr(keyboard)]
                        # Read Object IDs directly from the ROI slice — the
                        # fast-slice filtered_df uses a reset index so looking
                        # up via `.index` in df would return wrong rows.
                        _target_oids = roi_selected_events['Object ID'].tolist()
                        _changed_oids, _old_values = _label_with_chain_propagation(df, _target_oids, label)
                        roi_selected = False
                        holdFrame = False
                        nextVid = False
                    else:
                        nextVid = False

                    if _changed_oids:
                        do_calcClassificationReport = True
                        _hover_count_text = None
                        history_manager.save_diff(ch, _changed_oids, _old_values, label)
                        data_dict[ch] = df
                        _mark_partitions_dirty(df, _changed_oids)
                        if _fast_label_path_eligible():
                            _fast_drop_from_cache(_changed_oids)
                        else:
                            _bump_df_version()
                        # Heatmap caches by filter sig; the fast-path keeps the
                        # sig stable, so without this an Ambiguous-ROI label
                        # wouldn't refresh the heat. The slow path also flows
                        # through here harmlessly — its sig already changed.
                        _invalidate_heatmap()

                else:
                    delay_ms = delayTime

                if changed_buttons:
                    holdFrame = False

        if reLoad:
            break
