"""qt_gui_utils.py — thin, safe wrappers for OpenCV's Qt highgui backend.

The project's OpenCV (4.10.0) is built with the **Qt5** GUI backend
(`cv2.getBuildInformation()` → ``GUI: QT5``).  Compared to the GTK backend, Qt
adds "widgets" drawn onto the highgui window itself:

* a toolbar (zoom / pan / save / properties) and a pixel-value status bar — these
  appear automatically on any ``WINDOW_GUI_EXPANDED`` window (and since
  ``WINDOW_GUI_EXPANDED == 0`` and we never set the ``WINDOW_GUI_NORMAL`` bit,
  every window is already "expanded");
* ``cv2.displayStatusBar(win, text, ms)`` — app text in the bottom status bar;
* ``cv2.displayOverlay(win, text, ms)`` — a transient banner over the image;
* ``cv2.createButton(...)``               — buttons in the Qt control panel.

The ``display*`` / ``createButton`` calls raise ``cv2.error`` ("The library is
compiled without QT support") on a GTK or headless OpenCV build.  Every wrapper
here is therefore guarded: on a non-Qt build they degrade to no-ops, and
``named_window()`` still creates an ordinary window.  That keeps a single source
tree working on machines whose OpenCV was built against GTK.
"""
from __future__ import annotations

import cv2

# WINDOW_GUI_EXPANDED is 0, so OR-ing it in is harmless even on builds that
# ignore it; getattr keeps this importable against an exotic build that lacks it.
_EXPANDED: int = getattr(cv2, "WINDOW_GUI_EXPANDED", 0)

# Tri-state cache for "are the Qt text widgets usable?":
#   None  -> not probed yet
#   True  -> displayStatusBar / displayOverlay work
#   False -> non-Qt build, calls would raise; skip them
_qt_ok: bool | None = None


def _gui_backend() -> str:
    """Return the upper-cased GUI backend name from the build info (e.g. 'QT5')."""
    try:
        for line in cv2.getBuildInformation().splitlines():
            if line.strip().startswith("GUI:"):
                return line.split(":", 1)[1].strip().upper()
    except Exception:
        pass
    return ""


def qt_available() -> bool:
    """True when the on-window Qt text widgets are usable.

    Probed once from the build information, then cached.  A later runtime failure
    of an actual ``display*`` call flips the cache to ``False`` (see below).
    """
    global _qt_ok
    if _qt_ok is None:
        _qt_ok = "QT" in _gui_backend()
    return _qt_ok


def named_window(name: str, flags: int | None = None) -> str:
    """``namedWindow`` that requests the expanded Qt chrome (toolbar + status bar).

    ``flags`` defaults to ``WINDOW_AUTOSIZE``; ``WINDOW_GUI_EXPANDED`` is always
    merged in.  Never raises — falls back to a bare ``namedWindow`` if the flagged
    call is rejected.  Returns ``name`` for convenient chaining.
    """
    if flags is None:
        flags = cv2.WINDOW_AUTOSIZE
    try:
        cv2.namedWindow(name, flags | _EXPANDED)
    except cv2.error:
        cv2.namedWindow(name)
    return name


def status_bar(name: str, text: str, delay_ms: int = 0) -> None:
    """Set the window's bottom status-bar text.  No-op on a non-Qt build."""
    global _qt_ok
    if not qt_available():
        return
    try:
        cv2.displayStatusBar(name, text, delay_ms)
    except AttributeError:
        _qt_ok = False   # API genuinely absent on this build → stop trying
    except cv2.error:
        pass             # transient (e.g. window not realized yet); keep Qt on


def overlay(name: str, text: str, delay_ms: int = 1500) -> None:
    """Flash a transient banner over the image (default 1.5 s).  No-op on non-Qt."""
    global _qt_ok
    if not qt_available():
        return
    try:
        cv2.displayOverlay(name, text, delay_ms)
    except AttributeError:
        _qt_ok = False   # API genuinely absent on this build → stop trying
    except cv2.error:
        pass             # transient (e.g. window not realized yet); keep Qt on
