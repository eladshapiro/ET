"""Grid-thumbnail CV window for CLIP Prompt Search in eventsReview.

Separate window with a text-prompt field at the top and a scrollable
grid of representative crop thumbnails below. Click a thumbnail to
toggle selection; only selected events appear on the main timeline
(empty before any are picked).
"""
from __future__ import annotations

import os
from collections import OrderedDict

import cv2 as cv
import numpy as np

try:
    import tkinter as tk
except Exception:
    tk = None

from labelEventsHelper import get_representative_thumb


class ClipPromptWindow:
    WIN = 'CLIP Prompt Search'

    COLS = 4
    ROWS_VISIBLE = 5
    THUMB_W = 234       # 180 × 1.3
    THUMB_H = 182       # 140 × 1.3
    CAPTION_H = 22
    PAD = 8
    TOP_BAR_H = 32
    TOP_K = 100
    _MAX_TEXT_LEN = 120
    # Wheel steps one row at a time and snaps the scroll to row boundaries,
    # so tiles are always aligned and you never end up with half a row at
    # the top or bottom of the viewport.

    # Scrollbar geometry (right side of the viewport).
    _SB_W = 12
    _SB_MARGIN = 4        # right margin
    _SB_TRACK = (50, 50, 50)
    _SB_THUMB = (130, 130, 130)
    _SB_THUMB_HOT = (180, 180, 200)
    _SB_THUMB_MIN_H = 24

    _BG = (30, 30, 30)
    _PANEL_BG = (45, 45, 45)
    _TEXT = (220, 220, 220)
    _TEXT_DIM = (150, 150, 150)
    _SELECTED = (80, 255, 80)
    _HOVER = (255, 180, 60)
    _BTN_BG = (70, 70, 70)
    _BTN_BD = (140, 140, 140)
    _WARN = (0, 0, 255)
    # Thumbnail cache: ~128 KB per ndarray (234×182×3). Cap to keep memory
    # bounded across long sessions with many prompt searches.
    _THUMB_CACHE_MAX = 256

    def __init__(self):
        self.active = False
        self.text = ""
        self.prompt_last = ""
        self.ranked: list[tuple[int, float]] = []
        self.selected: set[int] = set()
        self.scroll_y = 0   # pixels; continuous scroll
        self._thumb_cache: "OrderedDict[int, np.ndarray]" = OrderedDict()
        self._selection_changed = False
        self._finder = None
        # Optional callable returning the OIDs that pass the main timeline's
        # current filters. Sampled at search-time only, so changing filters
        # while the window is open does not re-shuffle results until the
        # next Enter — matches user expectation of a snapshot search.
        self._allowed_oids_provider = None
        # Focus-follows-mouse tracker: any mouse event on this window sets
        # this True; the main video window's callback clears it. The main
        # event loop uses the flag to decide whether to route keys to this
        # window's text input or to the main-window keyboard dispatch.
        self.mouse_over = False
        self._tile_rects: list[tuple[tuple[int, int, int, int], int]] = []
        self._searching = False
        self._hover_oid: int | None = None
        # Scrollbar drag state
        self._sb_track_rect = (0, 0, 0, 0)
        self._sb_thumb_rect = (0, 0, 0, 0)
        self._sb_dragging = False
        self._sb_drag_dy = 0  # mouse Y offset inside thumb at drag start

    # ── lifecycle ───────────────────────────────────────────────────────────

    def open(self, finder, prefill: str | None = None,
             pos: tuple[int, int] | None = None,
             anchor_window: str = 'Video',
             allowed_oids_provider=None):
        """Open or bring-to-focus the window with optional prompt prefill.

        `pos`: explicit (x, y) for the outer frame top-left. When given, the
        caller has already computed where the grid should land (typically
        via Xlib, which is more reliable than cv.getWindowImageRect).

        `anchor_window`: fallback anchor name. If `pos` is None, the grid
        queries cv.getWindowImageRect on this window and places itself to
        the right with a 10 px gap. Falls back silently on older builds.
        """
        self._finder = finder
        self._allowed_oids_provider = allowed_oids_provider
        self.text = prefill if prefill is not None else self.prompt_last
        self.active = True
        cv.namedWindow(self.WIN, cv.WINDOW_AUTOSIZE)
        cv.setMouseCallback(self.WIN, self._on_mouse)
        if pos is not None:
            try:
                cv.moveWindow(self.WIN, pos[0], pos[1])
            except cv.error:
                pass
        else:
            try:
                x, y, w, h = cv.getWindowImageRect(anchor_window)
                if w > 0 and h > 0:
                    cv.moveWindow(self.WIN, x + w + 10, y)
            except (cv.error, AttributeError):
                pass
        if not self.text:
            self.ranked = []
            self.scroll_y = 0
        self.draw()

    def close(self, clear_selection: bool = False):
        if self.active:
            try:
                cv.destroyWindow(self.WIN)
            except cv.error:
                pass
        self.active = False
        self._sb_dragging = False
        if clear_selection:
            self.selected.clear()
            self._selection_changed = True

    def was_closed_by_wm(self) -> bool:
        """Detect the user closing the window via the title-bar X button.

        OpenCV has no callback for WM close — we poll the visibility prop
        each tick. Returns True once (and flips self.active to False) when
        the window has been destroyed externally.
        """
        if not self.active:
            return False
        # GTK highgui lacks WND_PROP_VISIBLE (always -1, even when shown);
        # getWindowImageRect width turns <0 once the window is destroyed.
        # Works on both the GTK and Qt builds.
        try:
            alive = cv.getWindowImageRect(self.WIN)[2] > 0
        except cv.error:
            alive = False
        if not alive:
            # Window no longer exists / not visible — treat as closed.
            self.active = False
            self._sb_dragging = False
            self.selected.clear()
            self._selection_changed = True
            return True
        return False

    # ── search + selection ──────────────────────────────────────────────────

    def run_search(self, progress_cb=None):
        """Run finder.search_by_text, populate self.ranked from the finder's
        cached sims + oids. Returns True on success."""
        prompt = self.text.strip()
        if not prompt:
            # Pressing Enter on an empty prompt resets the grid to first-open
            # state — explicit user gesture, not a side-effect of editing.
            self.ranked = []
            self.scroll_y = 0
            if self.selected:
                self.selected.clear()
                self._selection_changed = True
            self.draw()
            return False
        if self._finder is None:
            return False
        self._searching = True
        self.draw()
        # Snapshot the timeline's filtered OIDs at the moment of search.
        # The main loop calls refresh_results() to re-run on filter changes.
        allowed_oids = None
        if self._allowed_oids_provider is not None:
            try:
                allowed_oids = self._allowed_oids_provider()
            except Exception:
                allowed_oids = None
        try:
            ok = self._finder.search_by_text(
                prompt, progress_cb=progress_cb, top_k=self.TOP_K,
                allowed_oids=allowed_oids)
        except Exception as e:
            import traceback as _tb
            _tb.print_exc()
            self._searching = False
            self.draw()
            return False
        self._searching = False
        self.prompt_last = prompt

        if not ok or self._finder._text_sims is None:
            self.ranked = []
            self.draw()
            return False

        sims = self._finder._text_sims
        oids = self._finder._text_oids
        order = np.argsort(-sims)[: self.TOP_K]
        self.ranked = [(int(oids[i]), float(sims[i])) for i in order]

        # Reset scroll + selection on a fresh query.
        self.scroll_y = 0
        self.selected.clear()
        self._selection_changed = True
        self.draw()
        return True

    def refresh_results(self) -> bool:
        """Re-run the current prompt against a fresh allowed-oids snapshot.

        Called by the main loop when timeline filters change while the
        window is open. Cheap (one matmul + sort over cached features).
        Preserves the user's selected picks; prunes any whose OIDs no
        longer survive the filter so the main timeline reflects the
        narrower view too. Returns True on success.
        """
        prompt = self.text.strip()
        if not prompt or self._finder is None:
            return False
        allowed_oids = None
        if self._allowed_oids_provider is not None:
            try:
                allowed_oids = self._allowed_oids_provider()
            except Exception:
                allowed_oids = None
        try:
            ok = self._finder.search_by_text(
                prompt, top_k=self.TOP_K, allowed_oids=allowed_oids)
        except Exception:
            import traceback as _tb
            _tb.print_exc()
            return False
        if not ok or self._finder._text_sims is None:
            self.ranked = []
            self.draw()
            return False
        sims = self._finder._text_sims
        oids = self._finder._text_oids
        order = np.argsort(-sims)[: self.TOP_K]
        self.ranked = [(int(oids[i]), float(sims[i])) for i in order]

        # Prune selections that no longer pass the filter.
        if self.selected:
            survivors = set(int(o) for o in oids.tolist())
            pruned = self.selected - survivors
            if pruned:
                self.selected -= pruned
                self._selection_changed = True

        self.scroll_y = 0
        self.draw()
        return True

    def current_filter_str(self) -> str:
        """OIDs to show on the main timeline. '-1' (no events) before any pick."""
        if not self.selected:
            return "-1"
        return " ".join(str(o) for o in sorted(self.selected))

    def pop_selection_changed(self) -> bool:
        if self._selection_changed:
            self._selection_changed = False
            return True
        return False

    def _toggle(self, oid: int):
        oid = int(oid)
        if oid in self.selected:
            self.selected.remove(oid)
        else:
            self.selected.add(oid)
        self._selection_changed = True

    # ── input handling ──────────────────────────────────────────────────────

    def handle_key(self, raw_key: int) -> bool:
        """Route a key. Returns True if the window handled/consumed it."""
        if not self.active or raw_key == -1:
            return False
        key = raw_key & 0xFF
        if key == 27:  # ESC — close window and clear selection (button-off parity)
            self.close(clear_selection=True)
            return True
        if key == 13 or key == 0x8d:  # Enter / numpad Enter
            self.run_search()
            return True
        if key == 8:  # Backspace
            self.text = self.text[:-1]
            self.draw()
            return True
        # Ctrl+V detection across OpenCV backends:
        #   • ASCII SYN (22) — plain OpenCV / some terminal-like backends
        #   • raw_key bit 0x04000000 — Qt::ControlModifier
        #   • raw_key bit 0x00040000 — Xlib X.ControlMask (<<16) on Linux Qt;
        #     e.g. plain 'v' arrives as 0x00100076 (NumLock only), Ctrl+V as
        #     0x00140076 (NumLock + Ctrl). Check the Ctrl bit explicitly so
        #     incidental modifier bits (NumLock, CapsLock) don't eat 'v'.
        _CTRL_BITS = 0x04000000 | 0x00040000
        if key == 22 or ((raw_key & _CTRL_BITS) and key in (ord('v'), ord('V'))):
            self._paste_from_clipboard()
            return True
        if 32 <= key <= 126 and len(self.text) < self._MAX_TEXT_LEN:
            self.text += chr(key)
            self.draw()
            return True
        # swallow unrecognized keys while window is focused so they don't
        # leak into the main event-list handler
        return True

    def _paste_from_clipboard(self):
        if tk is None:
            return
        try:
            r = tk.Tk()
            r.withdraw()
            clip = r.clipboard_get()
            r.destroy()
        except Exception:
            return
        if clip:
            # Replace any newlines with spaces so multi-line pastes stay one prompt.
            flat = clip.replace('\n', ' ').replace('\r', ' ')
            self.text = (self.text + flat)[: self._MAX_TEXT_LEN]
            self.draw()

    def _viewport_h(self) -> int:
        return (self.ROWS_VISIBLE * (self.THUMB_H + self.CAPTION_H)
                + (self.ROWS_VISIBLE + 1) * self.PAD)

    def _content_h(self) -> int:
        n_rows = (len(self.ranked) + self.COLS - 1) // self.COLS
        if n_rows <= 0:
            return 0
        stride = self.THUMB_H + self.CAPTION_H + self.PAD
        return n_rows * stride + self.PAD

    def _max_scroll(self) -> int:
        return max(0, self._content_h() - self._viewport_h())

    def _sb_thumb_from_scroll(self):
        """Return (thumb_y, thumb_h) for the scrollbar thumb given current scroll."""
        tx, ty, tw, th = self._sb_track_rect
        if th <= 0:
            return (0, 0)
        content_h = self._content_h()
        vp_h = self._viewport_h()
        if content_h <= vp_h or content_h == 0:
            return (ty, th)
        thumb_h = max(self._SB_THUMB_MIN_H, int(th * vp_h / content_h))
        max_scroll = self._max_scroll()
        if max_scroll <= 0:
            return (ty, thumb_h)
        frac = self.scroll_y / max_scroll
        thumb_y = ty + int(frac * (th - thumb_h))
        return (thumb_y, thumb_h)

    def _scroll_from_thumb_y(self, thumb_y):
        """Inverse of _sb_thumb_from_scroll: given a thumb-top y, return scroll_y."""
        tx, ty, tw, th = self._sb_track_rect
        max_scroll = self._max_scroll()
        _, thumb_h = self._sb_thumb_from_scroll()
        if th - thumb_h <= 0 or max_scroll <= 0:
            return 0
        frac = (thumb_y - ty) / (th - thumb_h)
        frac = max(0.0, min(1.0, frac))
        return int(round(frac * max_scroll))

    def _on_mouse(self, event, x, y, flags, param):
        # Any mouse event on this window (move/click/wheel) → we have focus.
        self.mouse_over = True
        if event == cv.EVENT_MOUSEWHEEL:
            # Unpack the wheel delta from flags (cv.getMouseWheelDelta isn't
            # in every opencv-python build) as a signed short.
            raw = (flags >> 16) & 0xFFFF
            delta = raw - 0x10000 if raw & 0x8000 else raw
            # Direction: wheel-up advances scroll_y (view goes deeper into
            # the results) — inverted from desktop default per user pref.
            step_sign = 1 if delta > 0 else -1 if delta < 0 else 0
            if step_sign == 0:
                return
            row_stride = self.THUMB_H + self.CAPTION_H + self.PAD
            # Snap current scroll to the nearest row, then jump one row.
            current_row = (self.scroll_y + row_stride // 2) // row_stride
            new_row = current_row + step_sign
            new_scroll = new_row * row_stride
            self.scroll_y = max(0, min(self._max_scroll(), int(new_scroll)))
            self.draw()
            return

        if event == cv.EVENT_MOUSEMOVE:
            # Scrollbar drag
            if self._sb_dragging:
                _, thumb_h = self._sb_thumb_from_scroll()
                new_thumb_y = y - self._sb_drag_dy
                self.scroll_y = self._scroll_from_thumb_y(new_thumb_y)
                self.draw()
                return
            # Track hover for tile highlighting.
            new_hover = None
            for (rx, ry, rw, rh), oid in self._tile_rects:
                if rx <= x < rx + rw and ry <= y < ry + rh:
                    new_hover = oid
                    break
            if new_hover != self._hover_oid:
                self._hover_oid = new_hover
                self.draw()
            return

        if event == cv.EVENT_LBUTTONUP:
            self._sb_dragging = False
            return

        if event != cv.EVENT_LBUTTONDOWN:
            return

        # Scrollbar interaction (track + thumb)
        tx, ty, tw, th = self._sb_track_rect
        if tw > 0 and tx <= x < tx + tw and ty <= y < ty + th:
            thumb_y, thumb_h = self._sb_thumb_from_scroll()
            if thumb_y <= y < thumb_y + thumb_h:
                # Click on thumb → start drag; remember offset within thumb.
                self._sb_dragging = True
                self._sb_drag_dy = y - thumb_y
            else:
                # Click on empty track → jump so thumb centers on the click.
                new_thumb_y = y - thumb_h // 2
                self.scroll_y = self._scroll_from_thumb_y(new_thumb_y)
                self._sb_dragging = True
                self._sb_drag_dy = thumb_h // 2
                self.draw()
            return

        # Tile hit-test
        for (rx, ry, rw, rh), oid in self._tile_rects:
            if rx <= x < rx + rw and ry <= y < ry + rh:
                self._toggle(oid)
                self.draw()
                return

    # ── rendering ───────────────────────────────────────────────────────────

    def _get_thumb(self, oid: int) -> np.ndarray | None:
        cached = self._thumb_cache.get(oid)
        if cached is not None:
            self._thumb_cache.move_to_end(oid)
            return cached
        thumb = get_representative_thumb(int(oid), out_size=(self.THUMB_W, self.THUMB_H))
        if thumb is None:
            # Placeholder gray tile with the OID on it.
            ph = np.full((self.THUMB_H, self.THUMB_W, 3), 50, dtype=np.uint8)
            cv.putText(ph, "no crop", (10, self.THUMB_H // 2 - 4),
                       cv.FONT_HERSHEY_SIMPLEX, 0.5, (140, 140, 140), 1, cv.LINE_AA)
            thumb = ph
        self._thumb_cache[oid] = thumb
        if len(self._thumb_cache) > self._THUMB_CACHE_MAX:
            self._thumb_cache.popitem(last=False)
        return thumb

    def draw(self):
        if not self.active:
            return
        # Reserve a vertical strip on the RIGHT for the scrollbar.
        sb_strip = self._SB_W + self._SB_MARGIN + self.PAD
        grid_w = self.COLS * self.THUMB_W + (self.COLS + 1) * self.PAD
        canvas_w = grid_w + sb_strip
        viewport_h = self._viewport_h()
        canvas_h = self.TOP_BAR_H + viewport_h
        canvas = np.full((canvas_h, canvas_w, 3), self._BG[0], dtype=np.uint8)
        canvas[:] = self._BG

        # ── Top bar: text input + key hint ────────────────────────────────
        cv.rectangle(canvas, (0, 0), (canvas_w, self.TOP_BAR_H), self._PANEL_BG, -1)
        cv.rectangle(canvas, (0, self.TOP_BAR_H - 1), (canvas_w, self.TOP_BAR_H),
                     (90, 90, 90), 1)

        input_text = 'Prompt: ' + self.text + '|'
        cv.putText(canvas, input_text, (12, 22),
                   cv.FONT_HERSHEY_SIMPLEX, 0.55, self._TEXT, 1, cv.LINE_AA)

        hint = 'Enter=search   Ctrl+V=paste   ESC=close   wheel=scroll'
        (hw, _), _ = cv.getTextSize(hint, cv.FONT_HERSHEY_SIMPLEX, 0.4, 1)
        cv.putText(canvas, hint, (canvas_w - hw - 12, 22),
                   cv.FONT_HERSHEY_SIMPLEX, 0.4, self._TEXT_DIM, 1, cv.LINE_AA)

        # ── Grid: render full content to a tall buffer, blit viewport slice
        self._tile_rects.clear()

        if not self.ranked:
            msg = "No results yet — type a prompt and press Enter."
            (tw, th), _ = cv.getTextSize(msg, cv.FONT_HERSHEY_SIMPLEX, 0.55, 1)
            cv.putText(canvas, msg,
                       ((canvas_w - tw) // 2, self.TOP_BAR_H + 80),
                       cv.FONT_HERSHEY_SIMPLEX, 0.55, self._TEXT_DIM, 1, cv.LINE_AA)
            cv.imshow(self.WIN, canvas)
            return

        # Clamp scroll_y to valid range (results may have shrunk).
        self.scroll_y = max(0, min(self.scroll_y, self._max_scroll()))

        content_h = self._content_h()
        content = np.full((content_h, canvas_w, 3), self._BG[0], dtype=np.uint8)
        content[:] = self._BG
        stride_y = self.THUMB_H + self.CAPTION_H + self.PAD

        tile_x0 = self.PAD  # left edge of first column (scrollbar lives on right)
        for idx, (oid, score) in enumerate(self.ranked):
            r = idx // self.COLS
            c = idx % self.COLS
            tx = tile_x0 + c * (self.THUMB_W + self.PAD)
            ty = self.PAD + r * stride_y

            thumb = self._get_thumb(oid)
            content[ty:ty + self.THUMB_H, tx:tx + self.THUMB_W] = thumb

            if oid in self.selected:
                color, thick = self._SELECTED, 3
            elif oid == self._hover_oid:
                color, thick = self._HOVER, 2
            else:
                color, thick = (90, 90, 90), 1
            cv.rectangle(content, (tx - 1, ty - 1),
                         (tx + self.THUMB_W + 1, ty + self.THUMB_H + 1),
                         color, thick)

            cap = f"{oid}  ({score:.3f})"
            cv.putText(content, cap,
                       (tx + 4, ty + self.THUMB_H + 16),
                       cv.FONT_HERSHEY_SIMPLEX, 0.42, self._TEXT, 1, cv.LINE_AA)

        # Blit the viewport slice into the canvas.
        src_top = self.scroll_y
        src_bot = min(src_top + viewport_h, content_h)
        actual_h = src_bot - src_top
        if actual_h > 0:
            canvas[self.TOP_BAR_H:self.TOP_BAR_H + actual_h] = content[src_top:src_bot]

        # Hit-test rects in SCREEN coords (including caption so clicks below
        # the thumbnail still register).
        for idx, (oid, _) in enumerate(self.ranked):
            r = idx // self.COLS
            c = idx % self.COLS
            tx = tile_x0 + c * (self.THUMB_W + self.PAD)
            ty_content = self.PAD + r * stride_y
            ty_screen = self.TOP_BAR_H + ty_content - self.scroll_y
            bot_screen = ty_screen + self.THUMB_H + self.CAPTION_H
            # Visible overlap with viewport?
            if bot_screen <= self.TOP_BAR_H or ty_screen >= canvas_h:
                continue
            hit_top = max(ty_screen, self.TOP_BAR_H)
            hit_bot = min(bot_screen, canvas_h)
            if hit_bot > hit_top:
                self._tile_rects.append(((tx, hit_top, self.THUMB_W,
                                          hit_bot - hit_top), oid))

        # ── Scrollbar on the right (drawn on top of the blitted viewport) ──
        sb_x = canvas_w - self._SB_MARGIN - self._SB_W
        self._sb_track_rect = (sb_x, self.TOP_BAR_H,
                               self._SB_W, viewport_h)
        tx, ty, tw, th = self._sb_track_rect
        cv.rectangle(canvas, (tx, ty), (tx + tw, ty + th), self._SB_TRACK, -1)
        thumb_y, thumb_h = self._sb_thumb_from_scroll()
        self._sb_thumb_rect = (tx, thumb_y, tw, thumb_h)
        if thumb_h > 0:
            color = self._SB_THUMB_HOT if self._sb_dragging else self._SB_THUMB
            cv.rectangle(canvas, (tx, thumb_y),
                         (tx + tw, thumb_y + thumb_h), color, -1)

        cv.imshow(self.WIN, canvas)


clip_prompt_window = ClipPromptWindow()
