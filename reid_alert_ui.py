"""ReID alert authoring UI — mouse-driven, persistent panel.

Layout when "ReID Watchlist" sidebar toggle is on:
  - Bottom-right panel: list of alerts, each row has [edit] [silence] [delete]
    buttons plus a "+ New alert" button at the top.
  - When picking events (creating or adding to an alert): a top banner shows
    selection count + [Continue] / [Cancel] buttons. Selected dots are ringed
    yellow on the main dot view (rendered by eventsReview).
  - Edit page replaces the list with [Rename] [Threshold] [+Add events]
    [-Remove events] [Done] buttons.
  - Rename / Threshold open an inline text-input box (typed via keyboard).

All clickable elements are rectangles registered each frame in `_button_rects`.
Hit-test from `draw_roi` calls `handle_click(x, y) -> bool`.
"""

import os
import time

import cv2 as cv
import numpy as np

from reid_alerts import ReIDAlertStore, make_alert


# ── inline text input (port of polygon_editor.py:_TextInput) ─────────────────

_ENTER_MASKED = {13, 10, 141}
_ENTER_RAW = {65421, 65293}


class _TextInput:
    def __init__(self, prompt, on_confirm, on_cancel, default=""):
        self.prompt = prompt
        self.value = default
        self.on_confirm = on_confirm
        self.on_cancel = on_cancel

    def handle_key(self, key):
        k = key & 0xFF
        if k == 27:
            self.on_cancel()
        elif k in _ENTER_MASKED or key in _ENTER_RAW:
            self.on_confirm(self.value)
        elif k in (8, 127):
            self.value = self.value[:-1]
        elif 32 <= k <= 126:
            self.value += chr(k)
        elif 176 <= k <= 185:
            self.value += str(k - 176)
        elif k == 174:
            self.value += "."


# ── module state ─────────────────────────────────────────────────────────────

_alerts_path = None
_sensor_id = None
_finder = None  # eventsReview _ReIDFinder

# Sidebar toggle drives this (set/unset by eventsReview)
_panel_open = False

# View on the panel: 'list' | 'edit' | 'remove_events' | 'confirm_delete'
_view = 'list'

# Selection mode flags
_selecting_for_new = False    # creating: top banner + list hidden
_adding_to_alert = None       # alert_id: appending events to existing alert

# When editing an existing alert, _editing_alert_id is the focused alert.
_editing_alert_id = None

# Inline text input (rename / threshold / new-name / new-threshold)
_text_input = None
# After name confirm during create-new, carry forward
_create_pending_name = None

# Source-event-to-remove focus (for the remove_events page)
# Confirm-delete state
_pending_delete_alert_id = None

# Selection (click to toggle in/out)
_selection = set()
# Snapshot of an alert's source OIDs at the moment "Edit gallery" was opened —
# used at Continue to diff against the new selection so we can add new events
# and remove un-ringed ones in a single pass.
_original_gallery_oids = frozenset()
# Source OIDs of the alert currently shown on the 'edit' page. Cached so the
# dot-view pin (halos + filter immunity + LOD priority) can paint these
# without reloading the alerts pickle on every frame.
_editing_alert_oids = frozenset()

# Click registry — repopulated every render
_button_rects = []  # list of ((x0, y0, x1, y1), callback)

# Dot-position cache, set from eventsReview's _draw_dots_on_frame each render.
# Used to paint selection halos as an overlay so they refresh immediately
# after a click without depending on the underlying dot rebuild.
_dot_oids = None       # np.ndarray int64
_dot_cx = None         # np.ndarray int32
_dot_cy = None         # np.ndarray int32
_dot_in_bounds = None  # np.ndarray bool

_DEFAULT_THRESHOLD = 0.92


# ── public api consumed by eventsReview ──────────────────────────────────────


def init(alerts_path, sensor_id):
    global _alerts_path, _sensor_id
    _alerts_path = alerts_path
    _sensor_id = int(sensor_id)


def set_finder(finder):
    global _finder
    _finder = finder


def set_dot_positions(oids, cx, cy, in_bounds):
    """Called by eventsReview._draw_dots_on_frame each render — stashes the
    visible dots so the overlay can paint selection halos on top."""
    global _dot_oids, _dot_cx, _dot_cy, _dot_in_bounds
    _dot_oids = oids
    _dot_cx = cx
    _dot_cy = cy
    _dot_in_bounds = in_bounds


def is_modal():
    """True while the panel is shown OR a banner is up OR a text-input is
    waiting for typing — the eventsReview code uses this to re-route keys
    here so 'f' typed in the alert name doesn't trigger Find Similars."""
    return (_panel_open
            or _selecting_for_new
            or _adding_to_alert is not None
            or _text_input is not None)


def should_paint():
    """Anything visible from this UI? Used by _show_with_panel to decide
    whether a defensive frame copy is needed before render_overlay mutates."""
    if _panel_open or _selecting_for_new or _adding_to_alert is not None:
        return True
    if _text_input is not None:
        return True
    if _selection:
        return True
    return False


def suppress_playback():
    """While a text input or confirm popup is up, hover-triggered local video
    playback must be blocked — its nested key handler would otherwise steal
    typed characters (e.g. 'f' triggering Find Similars)."""
    return _text_input is not None or _view == 'confirm_delete'


def selecting_for_alert():
    """Picking-mode flag (kept for backwards-compat with eventsReview hook).
    True whenever the user is actively choosing events."""
    return _selecting_for_new or _adding_to_alert is not None


def selection_count():
    return len(_selection)


def selection_oids():
    """OIDs that should be ringed yellow on the dot view."""
    return frozenset(_selection)


def pinned_oids():
    """OIDs that should be pinned on the dot view: yellow halos + immune to
    filter toggles + LOD cell-rep priority. Returns the in-progress
    selection while picking (new alert / editing gallery), or the
    editing alert's saved source OIDs while the Edit panel is open."""
    if _selecting_for_new or _adding_to_alert is not None:
        return frozenset(_selection)
    if _panel_open and _view == 'edit':
        return _editing_alert_oids
    return frozenset()


def open_manage_modal():
    """Compat shim: eventsReview calls this when the sidebar toggle goes on.
    Forces a clean state — any leftover selection, locked OIDs, transient
    text inputs, or in-flight create/edit data are wiped, so the panel
    always opens to a fresh list view."""
    global _panel_open, _view, _selecting_for_new, _adding_to_alert
    global _editing_alert_id, _text_input, _create_pending_name
    global _pending_delete_alert_id, _original_gallery_oids, _editing_alert_oids
    _panel_open = True
    _view = 'list'
    _selecting_for_new = False
    _adding_to_alert = None
    _editing_alert_id = None
    _text_input = None
    _create_pending_name = None
    _pending_delete_alert_id = None
    _original_gallery_oids = frozenset()
    _editing_alert_oids = frozenset()
    _selection.clear()


def close_manage_modal():
    """Compat shim: eventsReview calls this when the sidebar toggle goes off."""
    _reset_all()


def _reset_all():
    global _panel_open, _view, _selecting_for_new, _adding_to_alert
    global _editing_alert_id, _text_input, _create_pending_name
    global _pending_delete_alert_id, _original_gallery_oids, _editing_alert_oids
    _panel_open = False
    _view = 'list'
    _selecting_for_new = False
    _adding_to_alert = None
    _editing_alert_id = None
    _text_input = None
    _create_pending_name = None
    _pending_delete_alert_id = None
    _original_gallery_oids = frozenset()
    _editing_alert_oids = frozenset()
    _selection.clear()


# ── selection input (Ctrl+click / ROI) ───────────────────────────────────────


def toggle_oid(oid):
    """Click handler. Toggles membership of `oid` in the current selection.
    Only effective during picking mode (new alert or edit-gallery)."""
    if not selecting_for_alert():
        _flash("Click '+ New alert' or 'Edit gallery' first")
        return
    try:
        oid = int(oid)
    except (TypeError, ValueError):
        return
    if oid in _selection:
        _selection.remove(oid)
    else:
        _selection.add(oid)
    _flash(f"Selection: {len(_selection)} event(s)")


def add_oids(iterable):
    """Bulk-add helper (kept for backwards compat — currently unused)."""
    if not selecting_for_alert():
        return
    n0 = len(_selection)
    for oid in iterable:
        try:
            _selection.add(int(oid))
        except (TypeError, ValueError):
            continue
    if len(_selection) != n0:
        _flash(f"Selection: {len(_selection)} event(s)")


# ── data helpers ─────────────────────────────────────────────────────────────


def _load():
    return ReIDAlertStore.load(_alerts_path)


def _save(data):
    ReIDAlertStore.save(_alerts_path, data)


def _alerts():
    return _load().get('alerts', [])


def _alert_by_id(data, alert_id):
    for a in data.get('alerts', []):
        if a.get('alert_id') == alert_id:
            return a
    return None


def _flash(msg):
    # On-screen toast was removed; keep the stub so all call sites still
    # work and the action gets a console line for debugging.
    print(f"[reid_alert_ui] {msg}")


def _gallery_view_count(alert):
    n = 0
    for arr in alert.get('gallery', {}).values():
        if arr is None:
            continue
        a = np.asarray(arr)
        if a.ndim == 2:
            n += a.shape[0]
        elif a.ndim == 1:
            n += 1
    return n


_chain_inverse_cache = None  # (id(_oid_to_chain), dict[chain_id -> list[oid]])


def _chain_member_oids(oid):
    """Resolve `oid` to the full list of OIDs in its ReID chain.

    Aggregator rows in the dot view share their OID with the chain's
    originator, so a single click can stand in for several real tracks.
    Standalone events (no chain) and chain members both fall back to just
    their own OID via the self-mapping in `_oid_to_chain`.
    """
    global _chain_inverse_cache
    if _finder is None:
        return [int(oid)]
    o2c = getattr(_finder, '_oid_to_chain', None)
    if not o2c:
        return [int(oid)]
    cache_key = id(o2c)
    if _chain_inverse_cache is None or _chain_inverse_cache[0] != cache_key:
        inv = {}
        for _o, _c in o2c.items():
            inv.setdefault(int(_c), []).append(int(_o))
        _chain_inverse_cache = (cache_key, inv)
    chain_id = int(o2c.get(int(oid), int(oid)))
    return _chain_inverse_cache[1].get(chain_id, [int(oid)])


def _features_for_oid(oid):
    """Return an `(M, D)` L2-normalized feature matrix covering every chain
    member of `oid` that has features in `_vf_feats`. `M==0` collapses to
    `None` so callers can record the OID as missing."""
    if _finder is None:
        return None
    feats = getattr(_finder, '_vf_feats', None)
    idx = getattr(_finder, '_vf_idx', None)
    if feats is None or idx is None:
        return None
    rows = []
    for member_oid in _chain_member_oids(oid):
        i = idx.get(int(member_oid))
        if i is None:
            continue
        v = np.asarray(feats[i], dtype=np.float32).reshape(-1)
        n = float(np.linalg.norm(v))
        if n < 1e-8:
            continue
        rows.append(v / n)
    if not rows:
        return None
    return np.stack(rows, axis=0).astype(np.float32)


def _build_gallery(oids):
    gal = {}
    missing = []
    for oid in oids:
        v = _features_for_oid(oid)
        if v is None:
            missing.append(int(oid))
            continue
        gal[int(oid)] = v
    return gal, missing


# ── actions ──────────────────────────────────────────────────────────────────


def _start_new_alert():
    """User clicked '+ New alert' — enter selection mode."""
    global _selecting_for_new, _editing_alert_id, _adding_to_alert, _original_gallery_oids
    global _text_input, _create_pending_name
    _selecting_for_new = True
    _adding_to_alert = None
    _editing_alert_id = None
    _text_input = None
    _create_pending_name = None
    _original_gallery_oids = frozenset()
    _selection.clear()
    _flash("Click events on the dot view to add them, then click Continue")


def _cancel_new():
    global _selecting_for_new, _original_gallery_oids
    _selecting_for_new = False
    _original_gallery_oids = frozenset()
    _selection.clear()
    _flash("Cancelled new alert")


def _continue_new():
    """User clicked Continue — open name input, then threshold input, then save."""
    global _selecting_for_new, _text_input
    if not _selection:
        _flash("Pick at least one event first")
        return
    _selecting_for_new = False  # banner closes; modal-style input takes over
    _text_input = _TextInput(
        "Alert name",
        _on_new_name_confirm,
        _on_new_input_cancel,
    )


def _on_new_name_confirm(value):
    global _text_input, _create_pending_name
    name = value.strip()
    if not name:
        _flash("Name cannot be empty")
        return
    _create_pending_name = name
    _text_input = _TextInput(
        f"Threshold for '{name}' (0.0 to 1.0)",
        _on_new_thresh_confirm,
        _on_new_input_cancel,
        default=f"{_DEFAULT_THRESHOLD:.2f}",
    )


def _on_new_thresh_confirm(value):
    global _text_input, _create_pending_name
    try:
        thr = float(value)
    except ValueError:
        thr = _DEFAULT_THRESHOLD
    thr = max(0.0, min(1.0, thr))
    name = _create_pending_name or "(unnamed)"
    gal, missing = _build_gallery(_selection)
    if not gal:
        _flash("No features available for selected events; aborted")
        _text_input = None
        _create_pending_name = None
        _selection.clear()
        return
    src = [{'sensor_id': _sensor_id, 'object_id': int(o)} for o in gal.keys()]
    a = make_alert(name, thr, src, gal)
    data = _load()
    data.setdefault('alerts', []).append(a)
    _save(data)
    _selection.clear()
    msg = f"Created '{name}' with {_gallery_view_count(a)} view(s)"
    if missing:
        msg += f"; skipped {len(missing)}"
    _flash(msg)
    _text_input = None
    _create_pending_name = None


def _on_new_input_cancel():
    global _text_input, _create_pending_name, _selecting_for_new
    _text_input = None
    _create_pending_name = None
    _selection.clear()
    _selecting_for_new = False
    _flash("Cancelled")


# ----- edit -----

def _open_edit(alert_id):
    global _view, _editing_alert_id, _editing_alert_oids
    _editing_alert_id = alert_id
    _view = 'edit'
    _editing_alert_oids = _alert_source_oids(alert_id)


def _close_edit():
    global _view, _editing_alert_id, _editing_alert_oids
    _view = 'list'
    _editing_alert_id = None
    _editing_alert_oids = frozenset()


def _alert_source_oids(alert_id):
    a = _alert_by_id(_load(), alert_id)
    if a is None:
        return frozenset()
    return frozenset(int(s.get('object_id'))
                     for s in (a.get('source_events') or [])
                     if s.get('object_id') is not None)


def _start_rename(alert_id):
    global _text_input
    cur = _alert_by_id(_load(), alert_id)
    if cur is None:
        return
    _text_input = _TextInput(
        f"Rename '{cur.get('name','')}'",
        lambda v: _commit_rename(alert_id, v),
        lambda: _set_text_input(None),
        default=cur.get('name', ''),
    )


def _commit_rename(alert_id, value):
    global _text_input
    name = (value or "").strip()
    if not name:
        _flash("Name cannot be empty")
        return
    data = _load()
    a = _alert_by_id(data, alert_id)
    if a is None:
        _text_input = None
        return
    a['name'] = name
    a['modified'] = time.time()
    _save(data)
    _flash(f"Renamed to '{name}'")
    _text_input = None


def _start_set_threshold(alert_id):
    global _text_input
    cur = _alert_by_id(_load(), alert_id)
    if cur is None:
        return
    _text_input = _TextInput(
        f"Threshold for '{cur.get('name','')}' (0.0 to 1.0)",
        lambda v: _commit_threshold(alert_id, v),
        lambda: _set_text_input(None),
        default=f"{cur.get('threshold', _DEFAULT_THRESHOLD):.2f}",
    )


def _commit_threshold(alert_id, value):
    global _text_input
    try:
        thr = float(value)
    except ValueError:
        _flash("Bad threshold (must be a number)")
        return
    thr = max(0.0, min(1.0, thr))
    data = _load()
    a = _alert_by_id(data, alert_id)
    if a is None:
        _text_input = None
        return
    a['threshold'] = thr
    a['modified'] = time.time()
    _save(data)
    _flash(f"Threshold = {thr:.2f}")
    _text_input = None


def _set_text_input(value):
    global _text_input
    _text_input = value


def _toggle_silence(alert_id):
    data = _load()
    a = _alert_by_id(data, alert_id)
    if a is None:
        return
    a['silenced'] = not bool(a.get('silenced', False))
    a['modified'] = time.time()
    _save(data)
    _flash("Silenced" if a['silenced'] else "Un-silenced")


def _request_delete(alert_id):
    global _pending_delete_alert_id, _view
    _pending_delete_alert_id = alert_id
    _view = 'confirm_delete'


def _confirm_delete():
    global _view, _pending_delete_alert_id, _editing_alert_id
    if _pending_delete_alert_id is None:
        _view = 'list'
        return
    data = _load()
    data['alerts'] = [a for a in data.get('alerts', [])
                      if a.get('alert_id') != _pending_delete_alert_id]
    _save(data)
    _flash("Deleted")
    if _editing_alert_id == _pending_delete_alert_id:
        _editing_alert_id = None
    _pending_delete_alert_id = None
    _view = 'list'


def _cancel_delete():
    global _view, _pending_delete_alert_id
    _pending_delete_alert_id = None
    _view = 'list'


# ----- edit gallery (combined add + remove) -----

def _start_edit_gallery(alert_id):
    """Enter selection mode with the alert's current source events pre-selected.
    Clicking an unringed event adds it; clicking a ringed event removes it."""
    global _adding_to_alert, _original_gallery_oids
    cur = _alert_by_id(_load(), alert_id)
    if cur is None:
        return
    _adding_to_alert = alert_id
    src = cur.get('source_events', []) or []
    src_oids = {int(s.get('object_id', -1)) for s in src if s.get('object_id') is not None}
    _original_gallery_oids = frozenset(src_oids)
    _selection.clear()
    _selection.update(src_oids)
    _flash(f"Editing gallery: {len(_selection)} event(s). Click to add/remove.")


def _cancel_edit_gallery():
    global _adding_to_alert, _original_gallery_oids
    _adding_to_alert = None
    _original_gallery_oids = frozenset()
    _selection.clear()
    _flash("Cancelled gallery edit")


def _continue_edit_gallery():
    """Apply the diff between the original gallery snapshot and current
    selection. Adds events newly ringed, removes events un-ringed."""
    global _adding_to_alert, _original_gallery_oids
    aid = _adding_to_alert
    if aid is None:
        return

    new_set = frozenset(_selection)
    to_add = new_set - _original_gallery_oids
    to_remove = _original_gallery_oids - new_set

    if not to_add and not to_remove:
        _flash("No changes")
        _adding_to_alert = None
        _original_gallery_oids = frozenset()
        _selection.clear()
        return

    data = _load()
    a = _alert_by_id(data, aid)
    if a is None:
        _adding_to_alert = None
        _original_gallery_oids = frozenset()
        _selection.clear()
        return

    a.setdefault('gallery', {})
    a.setdefault('source_events', [])

    missing = []
    added = 0
    if to_add:
        gal_new, missing = _build_gallery(to_add)
        existing_oids = {int(s.get('object_id')) for s in a['source_events']}
        for oid, v in gal_new.items():
            a['gallery'][int(oid)] = v
            if int(oid) not in existing_oids:
                a['source_events'].append({'sensor_id': _sensor_id, 'object_id': int(oid)})
                added += 1

    removed = 0
    if to_remove:
        for oid in to_remove:
            if int(oid) in a['gallery']:
                del a['gallery'][int(oid)]
                removed += 1
        a['source_events'] = [s for s in a['source_events']
                              if int(s.get('object_id', -1)) not in to_remove]

    if not a['source_events']:
        _flash("Cannot remove all events - alert needs at least one. Reverted.")
        _adding_to_alert = None
        _original_gallery_oids = frozenset()
        _selection.clear()
        return

    a['modified'] = time.time()
    _save(data)
    msg_parts = []
    if added:
        msg_parts.append(f"+{added}")
    if removed:
        msg_parts.append(f"-{removed}")
    if missing:
        msg_parts.append(f"({len(missing)} skipped)")
    _flash(f"Gallery updated: {' '.join(msg_parts)}")
    _selection.clear()
    _adding_to_alert = None
    _original_gallery_oids = frozenset()
    global _editing_alert_oids
    _editing_alert_oids = _alert_source_oids(aid)


# ── key + click dispatch ─────────────────────────────────────────────────────


def handle_key(raw_key):
    """Returns True if the key is consumed."""
    if raw_key == -1:
        return False

    # Active text-input always wins
    if _text_input is not None:
        _text_input.handle_key(raw_key)
        return True

    k = raw_key & 0xFF

    # Esc cancels the most-foreground action
    if k == 27:
        if _selecting_for_new:
            _cancel_new()
            return True
        if _adding_to_alert is not None:
            _cancel_edit_gallery()
            return True
        if _view == 'confirm_delete':
            _cancel_delete()
            return True
        if _view == 'edit':
            _close_edit()
            return True
        if _panel_open:
            _reset_all()
            return True
        return False
    return False


def handle_click(x, y):
    """Hit-test all registered button rects; fire callback if matched."""
    if not _panel_open and not _selecting_for_new and _adding_to_alert is None and _text_input is None:
        return False
    for rect, cb in _button_rects:
        if rect[0] <= x <= rect[2] and rect[1] <= y <= rect[3]:
            try:
                cb()
            except Exception as e:
                print(f"[reid_alert_ui] click cb error: {e!r}")
            return True
    return False


# ── rendering ────────────────────────────────────────────────────────────────

_FONT = cv.FONT_HERSHEY_SIMPLEX


def _draw_text(canvas, text, pos, scale=0.55, color=(255, 255, 255), thick=1, shadow=True):
    if shadow:
        cv.putText(canvas, text, pos, _FONT, scale, (0, 0, 0), thick + 2, cv.LINE_AA)
    cv.putText(canvas, text, pos, _FONT, scale, color, thick, cv.LINE_AA)


def _btn(canvas, x0, y0, w, h, label, callback,
         fill=(45, 45, 45), border=(180, 180, 180), text_color=(255, 255, 255),
         scale=0.5):
    """Draw a clickable button rect; register it for hit-test."""
    cv.rectangle(canvas, (x0, y0), (x0 + w, y0 + h), fill, -1)
    cv.rectangle(canvas, (x0, y0), (x0 + w, y0 + h), border, 1)
    (tw, th), _ = cv.getTextSize(label, _FONT, scale, 1)
    tx = x0 + max(6, (w - tw) // 2)
    ty = y0 + (h + th) // 2 - 1
    _draw_text(canvas, label, (tx, ty), scale=scale, color=text_color, shadow=False)
    _button_rects.append(((x0, y0, x0 + w, y0 + h), callback))


def _measure_text(text, scale):
    (tw, th), _ = cv.getTextSize(text, _FONT, scale, 1)
    return tw, th


def render_overlay(canvas):
    """Draws everything UI-related onto `canvas` (the dot-view frame). Called
    from `_show_with_panel` before the sidebar is hstacked, so canvas pixel
    coords match what the mouse callback receives."""
    _button_rects.clear()

    h, w = canvas.shape[:2]

    # Selection halos — painted as an overlay so they refresh on every
    # _show_with_panel call (i.e. immediately after a click). Uses
    # pinned_oids() so the editing alert's saved OIDs already light up
    # on the Edit panel before the user opens 'Edit gallery'.
    sel = pinned_oids()
    if sel and _dot_oids is not None and _dot_cx is not None:
        try:
            sel_arr = np.fromiter(sel, dtype=np.int64)
            mask = np.isin(_dot_oids, sel_arr)
            if _dot_in_bounds is not None:
                mask &= _dot_in_bounds
            cxs = _dot_cx[mask].tolist()
            cys = _dot_cy[mask].tolist()
            for cx_i, cy_i in zip(cxs, cys):
                cv.circle(canvas, (cx_i, cy_i), 9, (0, 0, 0), 3)
                cv.circle(canvas, (cx_i, cy_i), 9, (0, 255, 255), 2)
        except Exception:
            pass


    # ----- top banner during picking mode -----
    if _selecting_for_new or _adding_to_alert is not None:
        _draw_pick_banner(canvas)

    # ----- text input box (modal-ish) -----
    if _text_input is not None:
        _draw_text_input(canvas)
        return

    # During picking mode the right panel is hidden so dots stay visible —
    # only the top banner remains so the user can Continue / Cancel.
    if _selecting_for_new or _adding_to_alert is not None:
        return

    # ----- right-side panel -----
    if _panel_open and _view == 'list':
        _draw_list_panel(canvas)
    elif _panel_open and _view == 'edit':
        _draw_edit_panel(canvas)
    elif _panel_open and _view == 'confirm_delete':
        _draw_list_panel(canvas)
        _draw_confirm_delete(canvas)


def _draw_pick_banner(canvas):
    h, w = canvas.shape[:2]
    if _adding_to_alert is not None:
        a = _alert_by_id(_load(), _adding_to_alert)
        nm = a.get('name', '?') if a else '?'
        diff_add = len(_selection - _original_gallery_oids)
        diff_rm = len(_original_gallery_oids - _selection)
        title = (f"Editing '{nm}' gallery: {len(_selection)} event(s)"
                 f"   (+{diff_add} / -{diff_rm})")
        on_continue = _continue_edit_gallery
        on_cancel = _cancel_edit_gallery
    else:
        title = f"New alert: {len(_selection)} event(s) picked"
        on_continue = _continue_new
        on_cancel = _cancel_new

    bw, bh = w - 24, 56
    bx, by = 12, 8
    overlay = canvas.copy()
    cv.rectangle(overlay, (bx, by), (bx + bw, by + bh), (35, 35, 60), -1)
    cv.addWeighted(overlay, 0.85, canvas, 0.15, 0, canvas)
    cv.rectangle(canvas, (bx, by), (bx + bw, by + bh), (180, 180, 220), 1)

    _draw_text(canvas, title, (bx + 14, by + 22), scale=0.6, color=(0, 220, 255))
    _draw_text(canvas, "Click events on the dot view to add/remove from selection",
               (bx + 14, by + 44), scale=0.45, color=(180, 180, 180))

    btn_w, btn_h = 130, 32
    cont_x = bx + bw - 2 * btn_w - 24
    cancel_x = bx + bw - btn_w - 12
    btn_y = by + (bh - btn_h) // 2
    _btn(canvas, cont_x, btn_y, btn_w, btn_h, "Continue", on_continue,
         fill=(40, 100, 40), border=(120, 220, 120))
    _btn(canvas, cancel_x, btn_y, btn_w, btn_h, "Cancel", on_cancel,
         fill=(40, 40, 80), border=(120, 120, 220))


def _draw_list_panel(canvas):
    alerts = _alerts()
    h, w = canvas.shape[:2]

    panel_w = 380
    row_h = 46
    header_h = 50
    footer_h = 8
    visible_rows = max(1, len(alerts))
    total_h = header_h + footer_h + row_h * visible_rows
    total_h = min(total_h, h - 24)

    px = w - panel_w - 16
    py = h - total_h - 16
    py = max(8, py)

    # solid backdrop with a thin accent border on the left edge
    cv.rectangle(canvas, (px, py), (px + panel_w, py + total_h), (24, 24, 28), -1)
    cv.rectangle(canvas, (px, py), (px + panel_w, py + total_h), (90, 90, 100), 1)
    cv.line(canvas, (px, py), (px, py + total_h), (0, 200, 255), 2)

    # header
    _draw_text(canvas, "ReID Watchlist", (px + 14, py + 28),
               scale=0.72, color=(0, 220, 255), thick=1)
    _btn(canvas, px + panel_w - 130, py + 11, 118, 28, "+ New alert",
         _start_new_alert, fill=(40, 70, 110), border=(120, 170, 230), scale=0.5)

    cv.line(canvas, (px + 12, py + header_h - 4), (px + panel_w - 12, py + header_h - 4),
            (70, 70, 80), 1)

    # rows
    y = py + header_h
    if not alerts:
        _draw_text(canvas, "(no alerts yet - click '+ New alert')",
                   (px + 14, y + 22), scale=0.45, color=(140, 140, 150))
        return

    # uniform button geometry: Edit | Mute | Del (Mute widest for label fit)
    BTN_H = 24
    EDIT_W, MUTE_W, DEL_W = 44, 56, 38
    GAP = 6

    for i, a in enumerate(alerts):
        if y + row_h > py + total_h - footer_h:
            break
        aid = a.get('alert_id')
        nm = a.get('name', '')
        thr = float(a.get('threshold', 0))
        nv = _gallery_view_count(a)
        muted = bool(a.get('silenced', False))

        # row separator (skip above first)
        if i > 0:
            cv.line(canvas, (px + 12, y - 1), (px + panel_w - 12, y - 1),
                    (50, 50, 60), 1)

        # text block (left)
        title_color = (170, 170, 170) if muted else (245, 245, 245)
        _draw_text(canvas, nm[:24], (px + 14, y + 18),
                   scale=0.56, color=title_color, thick=1)
        sub = f"thr {thr:.2f}   {nv} view(s)"
        _draw_text(canvas, sub, (px + 14, y + 36),
                   scale=0.4, color=(140, 140, 150))

        # button cluster (right)
        cluster_w = EDIT_W + MUTE_W + DEL_W + 2 * GAP
        bx0 = px + panel_w - cluster_w - 12
        by0 = y + (row_h - BTN_H) // 2

        _btn(canvas, bx0, by0, EDIT_W, BTN_H, "Edit",
             lambda _aid=aid: _open_edit(_aid),
             fill=(60, 60, 70), border=(160, 160, 180), scale=0.42)

        if muted:
            mute_fill, mute_border, mute_label = (40, 90, 60), (140, 220, 170), "Muted"
        else:
            mute_fill, mute_border, mute_label = (60, 60, 70), (160, 160, 180), "Mute"
        _btn(canvas, bx0 + EDIT_W + GAP, by0, MUTE_W, BTN_H, mute_label,
             lambda _aid=aid: _toggle_silence(_aid),
             fill=mute_fill, border=mute_border, scale=0.42)

        _btn(canvas, bx0 + EDIT_W + MUTE_W + 2 * GAP, by0, DEL_W, BTN_H, "Del",
             lambda _aid=aid: _request_delete(_aid),
             fill=(38, 32, 110), border=(110, 110, 230), scale=0.42)

        y += row_h


def _draw_edit_panel(canvas):
    cur = _alert_by_id(_load(), _editing_alert_id)
    if cur is None:
        _close_edit()
        return
    h, w = canvas.shape[:2]
    panel_w = 380
    panel_h = 200
    px = w - panel_w - 16
    py = h - panel_h - 16

    # backdrop matches the list panel (cyan accent stripe + thin border)
    cv.rectangle(canvas, (px, py), (px + panel_w, py + panel_h), (24, 24, 28), -1)
    cv.rectangle(canvas, (px, py), (px + panel_w, py + panel_h), (90, 90, 100), 1)
    cv.line(canvas, (px, py), (px, py + panel_h), (0, 200, 255), 2)

    # header
    nm = cur.get('name', '')
    _draw_text(canvas, "Edit", (px + 14, py + 26),
               scale=0.55, color=(140, 140, 160))
    _draw_text(canvas, nm[:24], (px + 60, py + 28),
               scale=0.7, color=(0, 220, 255), thick=1)

    # compact stats line
    thr = float(cur.get('threshold', 0))
    nv = _gallery_view_count(cur)
    nev = len(cur.get('source_events', []))
    muted = bool(cur.get('silenced', False))
    bits = [f"thr {thr:.2f}", f"{nv} view{'s' if nv != 1 else ''}",
            f"{nev} event{'s' if nev != 1 else ''}"]
    if muted:
        bits.append("muted")
    stats = "   ".join(bits)
    _draw_text(canvas, stats, (px + 14, py + 50),
               scale=0.42, color=(150, 150, 160))

    cv.line(canvas, (px + 12, py + 64), (px + panel_w - 12, py + 64),
            (60, 60, 70), 1)

    aid = _editing_alert_id
    bx = px + 14
    bw = panel_w - 28
    bh = 28
    gap = 8
    y = py + 76

    # Two small side-by-side actions: Rename | Threshold
    half_w = (bw - gap) // 2
    _btn(canvas, bx, y, half_w, bh, "Rename",
         lambda: _start_rename(aid),
         fill=(60, 60, 70), border=(160, 160, 180), scale=0.5)
    _btn(canvas, bx + half_w + gap, y, half_w, bh, "Threshold",
         lambda: _start_set_threshold(aid),
         fill=(60, 60, 70), border=(160, 160, 180), scale=0.5)
    y += bh + gap

    # Primary action — accented green
    _btn(canvas, bx, y, bw, bh, "Edit gallery",
         lambda: _start_edit_gallery(aid),
         fill=(40, 90, 60), border=(120, 220, 160), scale=0.55)
    y += bh + gap

    # Footer — Done (neutral blue, not destructive red)
    _btn(canvas, bx, y, bw, bh, "Done",
         _close_edit,
         fill=(110, 70, 50), border=(230, 170, 130), scale=0.55)


def _draw_text_input(canvas):
    h, w = canvas.shape[:2]
    # Smaller, centered higher (out of dot density at the bottom).
    bw, bh = 460, 130
    bx = (w - bw) // 2
    by = max(60, h // 3 - bh // 2)

    # Solid backdrop (no see-through dots leaking inside the box).
    cv.rectangle(canvas, (bx, by), (bx + bw, by + bh), (15, 15, 15), -1)
    cv.rectangle(canvas, (bx, by), (bx + bw, by + bh), (220, 220, 220), 2)

    _draw_text(canvas, _text_input.prompt + ":", (bx + 14, by + 28),
               scale=0.6, color=(0, 220, 255))

    # Inline editable field
    fx, fy, fw, fh = bx + 14, by + 44, bw - 28, 32
    cv.rectangle(canvas, (fx, fy), (fx + fw, fy + fh), (40, 40, 40), -1)
    cv.rectangle(canvas, (fx, fy), (fx + fw, fy + fh), (160, 160, 160), 1)
    cursor = "|" if int(time.time() * 2) % 2 == 0 else " "
    _draw_text(canvas, _text_input.value + cursor, (fx + 8, fy + 22),
               scale=0.6, color=(255, 255, 255), shadow=False)

    # OK / Cancel buttons
    btn_w, btn_h = 90, 28
    ok_x = bx + bw - 2 * btn_w - 22
    cancel_x = bx + bw - btn_w - 10
    bty = by + bh - btn_h - 10
    _btn(canvas, ok_x, bty, btn_w, btn_h, "OK",
         lambda: _text_input.on_confirm(_text_input.value) if _text_input else None,
         fill=(40, 100, 40), border=(120, 220, 120))
    _btn(canvas, cancel_x, bty, btn_w, btn_h, "Cancel",
         lambda: _text_input.on_cancel() if _text_input else None,
         fill=(40, 40, 80), border=(120, 120, 220))


def _draw_confirm_delete(canvas):
    cur = _alert_by_id(_load(), _pending_delete_alert_id)
    if cur is None:
        _cancel_delete()
        return
    h, w = canvas.shape[:2]
    bw, bh = 480, 110
    bx = (w - bw) // 2
    by = max(80, h // 2 - bh // 2)

    overlay = canvas.copy()
    cv.rectangle(overlay, (bx, by), (bx + bw, by + bh), (25, 25, 25), -1)
    cv.addWeighted(overlay, 0.92, canvas, 0.08, 0, canvas)
    cv.rectangle(canvas, (bx, by), (bx + bw, by + bh), (120, 120, 230), 2)

    _draw_text(canvas, f"Delete '{cur.get('name','')}'?",
               (bx + 14, by + 36), scale=0.7, color=(0, 0, 255))
    _draw_text(canvas, "This will remove the alert and its gallery from disk.",
               (bx + 14, by + 60), scale=0.45, color=(180, 180, 180))

    btn_w, btn_h = 100, 28
    yes_x = bx + bw - 2 * btn_w - 24
    no_x = bx + bw - btn_w - 12
    bty = by + bh - btn_h - 10
    _btn(canvas, yes_x, bty, btn_w, btn_h, "Yes, delete",
         _confirm_delete,
         fill=(30, 30, 110), border=(120, 120, 230))
    _btn(canvas, no_x, bty, btn_w, btn_h, "No",
         _cancel_delete,
         fill=(40, 60, 40), border=(120, 200, 120))
