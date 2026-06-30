# plotter_process.py
import matplotlib
matplotlib.use("TkAgg")

import warnings
warnings.filterwarnings("ignore", message=".*smallest subnormal.*")
import argparse
import csv
import subprocess
import sys
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
from matplotlib.widgets import Button
from matplotlib.offsetbox import OffsetImage, AnnotationBbox
import json
import os
import re

from plotter_helpers import load_chunks_all, build_sparse_rates, build_sparse_scores
from labelEventsHelper import init_images_thumbs, get_representative_thumb

DEFAULT_EVENTLOG_DIR = "/home/eliran/Desktop/anomalyResults/outResults/realTime/sensor_0/Data"

# ---- Style constants ----
_BG_COLOR = "#f7f7f7"
_GRID_COLOR = "#d5d5d5"
_SPINE_COLOR = "#aaaaaa"
_TITLE_SIZE = 9.5
_LABEL_SIZE = 8.5
_TICK_SIZE = 7.5
_BAR_COLOR = "#b0b0b0"
_BAR_ALPHA = 0.70
_SCORE_SIZE = 30
_SCORE_ALPHA = 0.85
_SCORE_EDGE = "white"
_ANNOT_BG = "#ffffee"
_ANNOT_BORDER = "#ccccaa"
_THRESHOLD_COLOR = "#cc4444"

# ---- Fixed class colors & ordering ----
def _load_class_colors():
    """Load colors from classes.json (BGR) and convert to matplotlib hex (RGB)."""
    colors = {}
    try:
        with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "classes.json"), "r") as f:
            data = json.load(f)
        for cls, info in data.items():
            bgr = info.get("color", [0, 255, 0])
            colors[cls] = "#{:02x}{:02x}{:02x}".format(int(bgr[2]), int(bgr[1]), int(bgr[0]))
    except Exception as e:
        print(f"[plotter] failed to load classes.json: {e}")
    colors.setdefault("Unknown", "#00ff00")   # green, same as eventsReview.py
    colors["__TOTAL__"] = "#d62728"           # red
    return colors

_CLASS_COLORS = _load_class_colors()
# Same auto-color list as GUI_utils._AUTO_COLORS, converted BGR→hex RGB
_AUTO_COLORS_HEX = [
    "#ffa500",  # (0,165,255) orange
    "#ffff00",  # (0,255,255) yellow
    "#ff00ff",  # (255,0,255) magenta
    "#008000",  # (0,128,0)   dark green
    "#00ffff",  # (255,255,0) cyan
    "#000080",  # (128,0,0)   navy
    "#800000",  # (0,0,128)   maroon
    "#008080",  # (128,128,0) teal
]
_PANEL_HEAD = ["Human", "Vehicle", "Background"]  # fixed top order
_PANEL_TAIL = ["Unknown"]                          # just before TOTAL


def _order_panels(classes):
    """Return panels list: known head classes, then others alphabetically, then tail, then TOTAL."""
    cls_set = set(classes)
    ordered = [c for c in _PANEL_HEAD if c in cls_set]
    others = sorted(c for c in cls_set if c not in _PANEL_HEAD and c not in _PANEL_TAIL)
    ordered += others
    ordered += [c for c in _PANEL_TAIL if c in cls_set]
    ordered.append("__TOTAL__")
    return ordered


def _build_class_color_map(classes):
    """Build color map for all classes. Uses classes.json colors, then auto-colors
    for unknown classes in alphabetical order (same order as GUI_utils)."""
    color_map = dict(_CLASS_COLORS)
    auto_i = 0
    for cls in sorted(classes):
        if cls not in color_map:
            color_map[cls] = _AUTO_COLORS_HEX[auto_i % len(_AUTO_COLORS_HEX)]
            auto_i += 1
    return color_map


def _detect_classes_for_poly(score_rows, poly):
    seen = set()
    for r in score_rows:
        if str(r.get("poly", "")).strip() != poly:
            continue
        c = str(r.get("cls", "")).strip()
        if not c:
            continue
        if c == "__TOTAL__":
            continue
        seen.add(c)
    return sorted(seen)


def _filter(rows, *, poly, cls):
    out = []
    for r in rows:
        if str(r.get("poly", "")).strip() != poly:
            continue
        if str(r.get("cls", "")).strip() != cls:
            continue
        out.append(r)
    return out


def _style_axis(ax, is_bottom=False):
    """Apply clean styling to a single axis."""
    ax.set_facecolor("white")
    ax.grid(True, color=_GRID_COLOR, linewidth=0.6, linestyle="-", alpha=0.7)
    ax.set_axisbelow(True)
    for spine in ax.spines.values():
        spine.set_color(_SPINE_COLOR)
        spine.set_linewidth(0.8)
    ax.tick_params(axis="both", labelsize=_TICK_SIZE, colors="#555555",
                   direction="out", length=3, width=0.6)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eventlog_dir", default=DEFAULT_EVENTLOG_DIR)
    ap.add_argument("--rate_glob", default="proto_rate_log_*.pkl")
    ap.add_argument("--score_glob", default="proto_score_log_*.pkl")
    ap.add_argument("--bucket_events", type=int, default=10)
    ap.add_argument("--alert_score", type=float, default=None)
    ap.add_argument("--refresh_ms", type=int, default=1000)
    ap.add_argument("--poly", required=True, help="Polygon label (one window per polygon)")
    args = ap.parse_args()

    m = re.search(r"sensor_(\d+)", args.eventlog_dir)
    sensor = f"sensor {m.group(1)}" if m else "sensor ?"

    poly = str(args.poly).strip()
    if not poly:
        print("[plotter] empty --poly")
        return

    _needs_rebuild = False

    # initial load to know classes
    score_rows0, _, _ = load_chunks_all(args.eventlog_dir, args.score_glob)
    classes = _detect_classes_for_poly(score_rows0, poly)
    panels = _order_panels(classes)
    class_colors = _build_class_color_map(classes)

    fig = plt.figure(
        f"{sensor} | {poly}",
        figsize=(9, 2.0 * len(panels) + 0.8),
    )
    fig.patch.set_facecolor(_BG_COLOR)

    fig.subplots_adjust(
        left=0.08, right=0.97, top=0.93, bottom=0.07,
        hspace=0.35,
    )

    fig.suptitle(
        f"{sensor}  \u2014  {poly}",
        fontsize=11, fontweight="bold", color="#333333",
        y=0.98,
    )

    axes = []
    for i, cls in enumerate(panels, start=1):
        ax = fig.add_subplot(len(panels), 1, i)
        axes.append(ax)

    # ---- UI: Pause ----
    paused = False
    btn_ax = fig.add_axes([0.86, 0.005, 0.11, 0.025])
    btn_ax.set_facecolor("#e8e8e8")
    btn = Button(btn_ax, "Pause", color="#e8e8e8", hovercolor="#d0d0d0")
    btn.label.set_fontsize(8)

    def _toggle_pause(_evt=None):
        nonlocal paused
        paused = not paused
        btn.label.set_text("Resume" if paused else "Pause")
        fig.canvas.draw_idle()

    btn.on_clicked(_toggle_pause)

    # ---- per-axis state ----
    state = {}
    for i_ax, (ax, cls) in enumerate(zip(axes, panels)):
        is_bottom = (cls == panels[-1])
        _style_axis(ax, is_bottom=is_bottom)

        label = "TOTAL" if cls == "__TOTAL__" else cls
        ax.set_title(label, fontsize=_TITLE_SIZE, fontweight="semibold",
                     color="#444444", loc="left", pad=4)
        ax.set_ylabel("Score / Alert rate", fontsize=_LABEL_SIZE, color="#666666")
        ax.set_ylim(-0.05, 1.05)

        if is_bottom:
            ax.set_xlabel("Event index", fontsize=_LABEL_SIZE, color="#666666")

        annot = ax.annotate(
            "", xy=(0, 0), xytext=(12, 12), textcoords="offset points",
            fontsize=7.5, multialignment="left",
            bbox=dict(boxstyle="round,pad=0.4", fc=_ANNOT_BG, ec=_ANNOT_BORDER,
                      alpha=0.95, linewidth=0.8),
            arrowprops=dict(arrowstyle="-|>", color="#888888", lw=0.8),
        )
        annot.set_visible(False)

        count_text = ax.text(
            0.99, 0.95, "",
            transform=ax.transAxes,
            ha="right", va="top",
            fontsize=7.5, color="#888888",
            fontstyle="italic",
        )

        # threshold line
        if args.alert_score is not None:
            ax.axhline(args.alert_score, color=_THRESHOLD_COLOR,
                       linestyle="--", linewidth=0.9, alpha=0.6)

        score_sc = ax.scatter([], [], s=_SCORE_SIZE, alpha=_SCORE_ALPHA,
                              edgecolors=_SCORE_EDGE, linewidths=0.4, zorder=3)

        trend_line, = ax.plot([], [], color="#555555", linewidth=1.5,
                              alpha=0.8, zorder=2)

        # Thumbnail image annotation (hidden by default, added to *figure* so
        # it renders above all subplots and is never clipped by neighbours)
        _dummy_thumb = np.zeros((2, 2, 3), dtype=np.uint8)
        _oi = OffsetImage(_dummy_thumb, zoom=0.55)
        _img_annot = AnnotationBbox(
            _oi, (0, 0), xycoords=ax.transData,
            xybox=(0, -50), boxcoords="offset points",
            frameon=True,
            bboxprops=dict(boxstyle="round,pad=0.15", fc="white",
                           ec=_ANNOT_BORDER, lw=0.8),
            annotation_clip=False,
        )
        _img_annot.set_visible(False)
        _img_annot.set_zorder(999)
        _img_annot.set_clip_on(False)
        fig.add_artist(_img_annot)

        state[cls] = {
            "ax": ax,
            "rate_patches": [],
            "trend_line": trend_line,
            "meta": {"idx": np.array([], dtype=np.float64), "oid": [], "score": np.array([], dtype=np.float64), "dt": [], "reason": [], "orig_cls": [], "is_reid": [], "chain_id": []},
            "annot": annot,
            "count_text": count_text,
            "score_sc": score_sc,
            "img_annot": _img_annot,
            "img_oi": _oi,
        }

    last_mtime = None

    def _extend_bars(ax, patches_ref, xs_new, ys_new, *, color, alpha, width, zorder):
        if xs_new.size == 0:
            return patches_ref

        cont = ax.bar(
            xs_new, ys_new,
            width=width,
            alpha=alpha,
            linewidth=0,
            color=color,
            align="center",
            zorder=zorder,
        )

        patches_ref.extend(list(cont.patches))
        return patches_ref

    def _bars_current_count(patches_ref):
        return len(patches_ref)

    def _hide_all_annots():
        for s in state.values():
            s["annot"].set_visible(False)
            s["img_annot"].set_visible(False)

    def _set_scatter(sc, x, y):
        if x.size == 0:
            sc.set_offsets(np.empty((0, 2)))
        else:
            sc.set_offsets(np.c_[x, y])

    # ---- Hover tooltip state ----
    HOVER_RADIUS_PX = 10
    _last_hover_cls = None
    _last_hover_idx = None

    # ---- Click-to-play state ----
    sensor_dir = os.path.dirname(args.eventlog_dir)  # .../sensor_X
    init_images_thumbs(sensor_dir)
    _clip_procs = {}  # event_id -> Popen

    # ---- ReID chain member lookup (lazy, cached) ----
    _reid_lookup = [{}]           # chain_id -> {cls -> member_oid}
    _reid_lookup_mtime = [None]
    _thumb_cache = [None, None]   # [cache_key, bgr_image]

    def _ensure_reid_lookup():
        """Build/refresh chain_id -> {cls -> member_oid} from CSV partitions."""
        data_dir = os.path.join(sensor_dir, "Data")
        part_dir = os.path.join(data_dir, "documentedEvents")
        csv_path = os.path.join(data_dir, "documentedEvents.csv")

        # Collect CSV files to scan (partitions or legacy single file)
        csv_files = []
        if os.path.isdir(part_dir):
            import glob as _g
            csv_files = sorted(_g.glob(os.path.join(part_dir, "part_*.csv")))
        if not csv_files and os.path.isfile(csv_path):
            csv_files = [csv_path]
        if not csv_files:
            return

        # Check if any file changed since last scan
        try:
            mt = max(os.path.getmtime(f) for f in csv_files)
        except OSError:
            return
        if mt == _reid_lookup_mtime[0]:
            return

        lookup = {}
        for fp in csv_files:
            try:
                with open(fp, "r", newline="", encoding="utf-8") as f:
                    reader = csv.DictReader(f)
                    for row in reader:
                        chain_val = row.get("ReID Chain", "")
                        if not chain_val or chain_val.strip() == "":
                            continue
                        if str(row.get("Is ReID Event", "0")).strip() == "1":
                            continue
                        try:
                            chain_id = int(float(chain_val))
                            oid = int(float(row.get("Object ID", "")))
                        except (ValueError, TypeError):
                            continue
                        cls = (row.get("Predicted Class") or "Unknown").strip() or "Unknown"
                        if chain_id not in lookup:
                            lookup[chain_id] = {}
                        if cls not in lookup[chain_id]:
                            lookup[chain_id][cls] = oid
            except Exception:
                pass
        _reid_lookup[0] = lookup
        _reid_lookup_mtime[0] = mt

    def _get_reid_member_thumb(reid_oid, cls_panel):
        """Find crop from a chain member whose class matches cls_panel."""
        ev_json = os.path.join(sensor_dir, "Events_History_Data", f"{reid_oid}.json")
        if not os.path.isfile(ev_json):
            ev_json = os.path.join(sensor_dir, "Events_History_Data", str(reid_oid))
            if not os.path.isfile(ev_json):
                return None
        try:
            with open(ev_json, "r") as f:
                jdata = json.load(f)
        except Exception:
            return None
        ph = jdata.get("path_history", {})
        chain_id = ph.get("reid_chain_id")
        if chain_id is None:
            return None
        chain_id = int(float(chain_id))

        _ensure_reid_lookup()
        members = _reid_lookup[0].get(chain_id, {})
        target_cls = cls_panel if cls_panel != "__TOTAL__" else (jdata.get("class") or "")
        member_oid = members.get(target_cls)
        if member_oid is None:
            # Fallback: originator, then any member
            member_oid = chain_id
        if member_oid is None and members:
            member_oid = next(iter(members.values()))
        if member_oid is not None:
            return get_representative_thumb(int(member_oid))
        return None

    def _get_hover_thumb(oid_int, cls_panel, is_reid):
        """Get crop thumbnail (BGR) for regular or ReID event."""
        cache_key = (oid_int, cls_panel, is_reid)
        if _thumb_cache[0] == cache_key:
            return _thumb_cache[1]
        if is_reid:
            thumb = _get_reid_member_thumb(oid_int, cls_panel)
        else:
            thumb = get_representative_thumb(oid_int)
        _thumb_cache[0] = cache_key
        _thumb_cache[1] = thumb
        return thumb

    def _find_nearest_dot(event):
        """Find the nearest scatter dot to the mouse cursor. Returns (cls, index) or (None, None)."""
        if event.inaxes is None:
            return None, None

        ax_hit = event.inaxes
        # Don't trigger on the button axis
        if ax_hit is btn_ax:
            return None, None

        # Find which panel
        cls_hit = None
        for cls, s in state.items():
            if s["ax"] is ax_hit:
                cls_hit = cls
                break
        if cls_hit is None:
            return None, None

        sc = state[cls_hit]["score_sc"]
        offsets = sc.get_offsets()
        if len(offsets) == 0:
            return None, None

        # Transform scatter offsets and mouse position to display (pixel) coords
        display_pts = ax_hit.transData.transform(offsets)
        mouse_disp = ax_hit.transData.transform([[event.xdata, event.ydata]])[0]

        dists = np.sqrt(np.sum((display_pts - mouse_disp) ** 2, axis=1))
        min_idx = int(np.argmin(dists))

        if dists[min_idx] <= HOVER_RADIUS_PX:
            return cls_hit, min_idx
        return None, None

    _TOOLTIP_WRAP = 45  # max chars per line in tooltip

    def _best_annot_offset(ax, data_x, data_y):
        """Pick tooltip offset so it stays inside the axes.
        Returns (dx, dy), ha where ha controls box anchor side."""
        # Convert data point to axes-fraction (0..1)
        inv = ax.transData + ax.transAxes.inverted()
        fx, fy = inv.transform((data_x, data_y))

        # Choose horizontal: left half -> tooltip right, right half -> tooltip left
        dx = 14 if fx < 0.65 else -14
        # Choose vertical: bottom half -> tooltip up, top half -> tooltip down
        dy = 14 if fy < 0.65 else -14

        # ha anchors the box: "left" = box extends right from anchor,
        # "right" = box extends left from anchor
        ha = "left" if dx > 0 else "right"
        return (dx, dy), ha

    def on_motion(event):
        nonlocal _last_hover_cls, _last_hover_idx

        cls_hit, idx_hit = _find_nearest_dot(event)

        # Same dot as before — skip
        if cls_hit == _last_hover_cls and idx_hit == _last_hover_idx:
            return

        _last_hover_cls = cls_hit
        _last_hover_idx = idx_hit

        # Hide all annotations first
        _hide_all_annots()

        if cls_hit is None or idx_hit is None:
            fig.canvas.draw_idle()
            return

        meta = state[cls_hit]["meta"]
        idx_arr = meta["idx"]
        if idx_arr.size == 0 or idx_hit < 0 or idx_hit >= idx_arr.size:
            fig.canvas.draw_idle()
            return

        oid = meta["oid"][idx_hit] if meta["oid"][idx_hit] is not None else "unknown"
        scv = float(meta["score"][idx_hit])
        dt = meta["dt"][idx_hit] or ""
        reason = meta["reason"][idx_hit] if idx_hit < len(meta["reason"]) else ""
        orig_cls = meta.get("orig_cls", [])
        orig_cls_txt = orig_cls[idx_hit] if idx_hit < len(orig_cls) else ""

        data_x = float(idx_arr[idx_hit])
        data_y = scv

        annot = state[cls_hit]["annot"]
        annot.xy = (data_x, data_y)

        offset, ha = _best_annot_offset(state[cls_hit]["ax"], data_x, data_y)
        annot.xyann = offset
        annot.set_ha(ha)

        is_reid_flags = meta.get("is_reid", [])
        is_reid_flag = is_reid_flags[idx_hit] if idx_hit < len(is_reid_flags) else False
        _chain_ids = meta.get("chain_id", [])
        _cid_val = _chain_ids[idx_hit] if idx_hit < len(_chain_ids) else None

        tip = ""
        if is_reid_flag:
            tip += f"[ReID {_cid_val}] " if _cid_val is not None else "[ReID] "
        if cls_hit == "__TOTAL__" and orig_cls_txt:
            tip += f"[{orig_cls_txt}] "
        if is_reid_flag and _cid_val is not None:
            tip += f"ID={_cid_val}  score={scv:.3f}\n{dt}"
        else:
            tip += f"ID={oid}  score={scv:.3f}\n{dt}"
        if reason:
            reason = reason[:1].upper() + reason[1:]
            # wrap long reason lines
            words = reason.split()
            lines, cur = [], ""
            for w in words:
                if cur and len(cur) + 1 + len(w) > _TOOLTIP_WRAP:
                    lines.append(cur)
                    cur = w
                else:
                    cur = f"{cur} {w}" if cur else w
            if cur:
                lines.append(cur)
            tip += "\n" + "\n".join(lines)
        annot.set_text(tip)
        annot.set_visible(True)
        annot.set_zorder(1000)
        annot.set_clip_on(False)

        # ---- Thumbnail crop from Images/ ----
        if oid != "unknown":
            _t = _get_hover_thumb(int(oid), cls_hit, is_reid_flag)
            if _t is not None:
                _ia = state[cls_hit]["img_annot"]
                state[cls_hit]["img_oi"].set_data(_t[:, :, ::-1])  # BGR→RGB
                _ia.xy = (data_x, data_y)
                # Below annotation by default; above if near bottom
                _ax = state[cls_hit]["ax"]
                _, _fy = (_ax.transData + _ax.transAxes.inverted()).transform(
                    (data_x, data_y))
                if _fy > 0.3:
                    _ia.xybox = (offset[0], min(offset[1], 0) - 50)
                else:
                    _ia.xybox = (offset[0], max(offset[1], 0) + 50)
                _ia.set_visible(True)

        fig.canvas.draw_idle()

    def _reap_clip_procs():
        """Remove finished subprocesses."""
        for eid in list(_clip_procs):
            if _clip_procs[eid].poll() is not None:
                del _clip_procs[eid]

    def on_click_play(event):
        """Left-click on a hovered dot launches the clip player."""
        if event.button != 1:  # left click only
            return
        if _last_hover_cls is None or _last_hover_idx is None:
            return

        meta = state[_last_hover_cls]["meta"]
        idx_arr = meta["idx"]
        if idx_arr.size == 0 or _last_hover_idx >= len(meta["oid"]):
            return

        oid = meta["oid"][_last_hover_idx]
        if oid is None:
            return
        event_id = int(oid)

        # Check event JSON exists
        ev_json = os.path.join(sensor_dir, "Events_History_Data", f"{event_id}.json")
        if not os.path.exists(ev_json):
            ev_json2 = os.path.join(sensor_dir, "Events_History_Data", str(event_id))
            if not os.path.exists(ev_json2):
                print(f"[plotter] event JSON not found for ID={event_id}")
                return

        _reap_clip_procs()

        # Don't launch duplicate
        if event_id in _clip_procs:
            return

        # Launch subprocess
        script = os.path.join(os.path.dirname(os.path.abspath(__file__)), "event_clip_player.py")
        cmd = [sys.executable, script,
               "--sensor_dir", sensor_dir,
               "--event_id", str(event_id)]
        print(f"[plotter] launching clip player for event {event_id}")
        try:
            proc = subprocess.Popen(cmd)
            _clip_procs[event_id] = proc
        except Exception as e:
            print(f"[plotter] failed to launch clip player: {e}")

    fig.canvas.mpl_connect("motion_notify_event", on_motion)
    fig.canvas.mpl_connect("button_press_event", on_click_play)

    def update(rebuild_ok=True):
        nonlocal last_mtime, classes, panels, fig, _needs_rebuild

        if paused or _last_hover_cls is not None:
            return

        rate_rows, rate_mtime, _ = load_chunks_all(args.eventlog_dir, args.rate_glob)
        score_rows, score_mtime, _ = load_chunks_all(args.eventlog_dir, args.score_glob)

        newest_mtime = None
        if rate_mtime is not None:
            newest_mtime = rate_mtime if newest_mtime is None else max(newest_mtime, rate_mtime)
        if score_mtime is not None:
            newest_mtime = score_mtime if newest_mtime is None else max(newest_mtime, score_mtime)

        if newest_mtime is not None and last_mtime is not None and newest_mtime == last_mtime:
            return
        last_mtime = newest_mtime

        # detect new classes -> rebuild
        if rebuild_ok:
            new_classes = _detect_classes_for_poly(score_rows, poly)
            if new_classes != classes:
                print(f"[plotter] classes changed for poly={poly}: {classes} -> {new_classes}, restarting...", flush=True)
                _needs_rebuild = True
                timer.stop()
                plt.close(fig)
                return

        # build event_id -> class lookup from per-class score rows (for TOTAL coloring)
        _eid_to_cls = {}
        for r in score_rows:
            if str(r.get("poly", "")).strip() != poly:
                continue
            c = str(r.get("cls", "")).strip()
            if c and c != "__TOTAL__":
                eid = r.get("event_id") or r.get("eventID") or r.get("id")
                if eid is not None:
                    _eid_to_cls[eid] = c

        # update each subplot
        for cls in panels:
            ax = state[cls]["ax"]

            rr = _filter(rate_rows, poly=poly, cls=cls)
            sr = _filter(score_rows, poly=poly, cls=cls)

            rx, ry = build_sparse_rates(rr)
            sx, sy, soid, sdt, sreasons, sorig_cls, s_is_reid, s_chain_ids = build_sparse_scores(sr)

            # For TOTAL: sort by datetime to ensure chronological order
            if cls == "__TOTAL__" and sx.size > 0:
                order = sorted(range(len(sdt)), key=lambda i: sdt[i])
                sx = sx[order]
                sy = sy[order]
                soid = [soid[i] for i in order]
                sdt = [sdt[i] for i in order]
                sreasons = [sreasons[i] for i in order]
                sorig_cls = [sorig_cls[i] for i in order]
                s_is_reid = [s_is_reid[i] for i in order]
                s_chain_ids = [s_chain_ids[i] for i in order]

            alerts = len(sr)

            total = 0
            if rx.size:
                total = max(total, int(rx.max() + 1))
            if sx.size:
                total = max(total, int(sx.max() + 1))

            state[cls]["count_text"].set_text(f"alerts: {alerts} / {total}")

            # ---- RATE bars (gray), capped at ~100 bars ----
            MAX_BARS = 100
            effective_bucket = args.bucket_events
            if rx.size > MAX_BARS:
                k = int(np.ceil(rx.size / MAX_BARS))
                effective_bucket = args.bucket_events * k
                n_bins = int(np.ceil(rx.size / k))
                new_rx = np.empty(n_bins, dtype=rx.dtype)
                new_ry = np.empty(n_bins, dtype=ry.dtype)
                for j in range(n_bins):
                    s, e = j * k, min((j + 1) * k, rx.size)
                    new_rx[j] = rx[e - 1]
                    new_ry[j] = np.mean(ry[s:e])
                rx, ry = new_rx, new_ry

            shift = (effective_bucket - 1) / 2.0
            rx_plot = rx - shift
            rate_w = float(effective_bucket)

            # clear old bars and redraw (at most 100 bars, cheap)
            for p in state[cls]["rate_patches"]:
                p.remove()
            state[cls]["rate_patches"] = []
            if rx_plot.size > 0:
                state[cls]["rate_patches"] = _extend_bars(
                    ax, [],
                    rx_plot, ry,
                    color=_BAR_COLOR, alpha=_BAR_ALPHA, width=rate_w, zorder=1
                )

            # ---- RATE trend line (moving average, edge-padded, start at 1.0) ----
            if rx_plot.size >= 3:
                win = max(3, rx_plot.size // 5)
                pad = win // 2
                padded = np.pad(ry, pad, mode="edge")
                trend_y = np.convolve(padded, np.ones(win) / win, mode="valid")
                trend_y = trend_y[:rx_plot.size]
                trend_y[0] = 1.0
                state[cls]["trend_line"].set_data(rx_plot, trend_y)
            else:
                state[cls]["trend_line"].set_data([], [])

            # update title with rate resolution
            label = "TOTAL" if cls == "__TOTAL__" else cls
            ax.set_title(f"{label}  (rate 1/{effective_bucket})",
                         fontsize=_TITLE_SIZE, fontweight="semibold",
                         color="#444444", loc="left", pad=4)

            # ---- SCORE scatter (colored) ----
            if cls == "__TOTAL__" and soid:
                # color each TOTAL dot by its originating class
                dot_colors = []
                resolved_cls = []
                for i, oid in enumerate(soid):
                    oc = sorig_cls[i] if i < len(sorig_cls) and sorig_cls[i] else ""
                    if not oc and oid is not None:
                        oc = _eid_to_cls.get(oid, "") or _eid_to_cls.get(int(oid), "") if oid is not None else ""
                    resolved_cls.append(oc)
                    dot_colors.append(class_colors.get(oc, _CLASS_COLORS["__TOTAL__"]) if oc else _CLASS_COLORS["__TOTAL__"])
                sorig_cls = resolved_cls
                state[cls]["score_sc"].set_facecolor(dot_colors)
            else:
                state[cls]["score_sc"].set_color(class_colors.get(cls, "#1f77b4"))
            _set_scatter(state[cls]["score_sc"], sx.astype(float), sy.astype(float))

            # Re-ID dots are slightly bigger for visual distinction
            if s_is_reid and any(s_is_reid):
                sizes = [_SCORE_SIZE * 1.8 if (i < len(s_is_reid) and s_is_reid[i]) else _SCORE_SIZE
                         for i in range(len(sx))]
                state[cls]["score_sc"].set_sizes(sizes)
            else:
                state[cls]["score_sc"].set_sizes([_SCORE_SIZE])
            state[cls]["score_sc"].set_edgecolor(_SCORE_EDGE)
            state[cls]["score_sc"].set_linewidths([0.4])

            # metadata for hover/click
            state[cls]["meta"] = {"idx": sx.astype(float), "oid": soid, "score": sy.astype(float), "dt": sdt, "reason": sreasons, "orig_cls": sorig_cls, "is_reid": s_is_reid, "chain_id": s_chain_ids}

            # xlim per subplot
            xmax = 0
            if rx_plot.size:
                xmax = max(xmax, int(rx_plot.max() + effective_bucket))
            if sx.size:
                xmax = max(xmax, int(sx.max() + effective_bucket))
            if xmax > 0:
                ax.set_xlim(0, xmax)

        fig.canvas.draw_idle()

    timer = fig.canvas.new_timer(interval=args.refresh_ms)

    def _tick():
        if _needs_rebuild:
            return
        try:
            update()
        except Exception as e:
            print(f"[plotter] _tick error: {e}")

    timer.add_callback(_tick)
    timer.start()

    # initial draw
    update(rebuild_ok=False)
    plt.show()

    # If classes changed, restart this process with fresh state.
    # os.execv replaces the process in-place (same PID), so PlotterClient
    # still tracks it and the user sees a seamless figure rebuild.
    if _needs_rebuild:
        os.execv(sys.executable, [sys.executable] + sys.argv)


if __name__ == "__main__":
    main()
