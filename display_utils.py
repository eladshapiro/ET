import numpy as np
import pandas as pd
import cv2 as cv
import os
import json
from collections import deque
import shutil
from numba import njit

# Per-part colors for Re-ID chain trail rendering (same palette as event_clip_player)
REID_PART_COLORS = [
    (255, 0, 255),    # magenta
    (0, 255, 255),    # cyan
    (0, 165, 255),    # orange
    (0, 255, 0),      # green
    (255, 255, 0),    # yellow-blue
    (180, 105, 255),  # pink
    (0, 128, 255),    # dark orange
    (255, 0, 128),    # violet
]


@njit(cache=True)
def _ema_smooth_core(dx, dy, a):
    """Numba-accelerated bidirectional EMA. Returns float32 (n,2) array."""
    n = dx.size
    ia = 1.0 - a

    fwd = np.empty((n, 2), dtype=np.float32)
    fwd[0, 0] = dx[0]; fwd[0, 1] = dy[0]
    for i in range(1, n):
        fwd[i, 0] = a * dx[i] + ia * fwd[i - 1, 0]
        fwd[i, 1] = a * dy[i] + ia * fwd[i - 1, 1]

    bwd = np.empty((n, 2), dtype=np.float32)
    bwd[n - 1, 0] = dx[n - 1]; bwd[n - 1, 1] = dy[n - 1]
    for i in range(n - 2, -1, -1):
        bwd[i, 0] = a * dx[i] + ia * bwd[i + 1, 0]
        bwd[i, 1] = a * dy[i] + ia * bwd[i + 1, 1]

    pts = np.empty((n, 2), dtype=np.float32)
    for i in range(n):
        pts[i, 0] = 0.5 * (fwd[i, 0] + bwd[i, 0])
        pts[i, 1] = 0.5 * (fwd[i, 1] + bwd[i, 1])
    pts[0, 0] = dx[0]; pts[0, 1] = dy[0]
    pts[n - 1, 0] = dx[n - 1]; pts[n - 1, 1] = dy[n - 1]
    return pts


def _ema_smooth(dx, dy):
    """Bidirectional EMA smoothing on display-coord arrays. Returns int32 polyline."""
    pts = _ema_smooth_core(dx, dy, np.float32(0.08))
    return np.round(pts).astype(np.int32).reshape(-1, 1, 2)


def _bboxes_to_display_pts(bboxes_arr, crop_x, crop_y, crop_w, crop_h, factor,
                           sx=1.0, sy=1.0):
    """Convert bbox array to EMA-smoothed display-coord polyline. Returns int32 array or None.
    sx/sy: raw-to-working scale factors (divide raw coords by sx/sy to get working coords).
    """
    if bboxes_arr.ndim != 2 or bboxes_arr.shape[1] < 4:
        return None
    cx = 0.5 * (bboxes_arr[:, 0] + bboxes_arr[:, 2])
    cy = 0.5 * (bboxes_arr[:, 1] + bboxes_arr[:, 3])
    if sx != 1.0:
        cx = cx / sx
    if sy != 1.0:
        cy = cy / sy

    inside = (
        (cx >= crop_x) & (cx <= crop_x + crop_w) &
        (cy >= crop_y) & (cy <= crop_y + crop_h)
    )
    cx = cx[inside]
    cy = cy[inside]

    TARGET_POINTS = 120
    if cx.size > TARGET_POINTS:
        step = cx.size // TARGET_POINTS
        cx = cx[::step]
        cy = cy[::step]

    dx = ((cx - crop_x) * factor).astype(np.float32)
    dy = ((cy - crop_y) * factor).astype(np.float32)

    if cx.size >= 2:
        return _ema_smooth(dx, dy)
    elif cx.size == 1:
        return np.array([[[int(dx[0]), int(dy[0])]]], dtype=np.int32)
    return None


def compute_trail_points(bboxList, crop, display_width, reid_chain_trails=None,
                         frame_buffer_size=1, sx=1.0, sy=1.0):
    """Pre-compute smoothed polyline points for main trail + chain trails.
    Accepts raw-resolution bboxes; sx/sy convert raw→working coords internally.
    Returns dict with 'main_pts' (int32 array or None) and 'chain_pts' (list of int32 arrays).
    """
    result = {'main_pts': None, 'chain_pts': []}

    if not bboxList or frame_buffer_size > 20:
        return result

    crop_x, crop_y, crop_w, crop_h = crop
    factor = display_width / crop_w

    arr = np.asarray(bboxList, dtype=np.float32)
    result['main_pts'] = _bboxes_to_display_pts(arr, crop_x, crop_y, crop_w, crop_h, factor, sx, sy)

    if reid_chain_trails:
        for part in reid_chain_trails:
            bboxes = part.get('bboxes', [])
            if bboxes and len(bboxes) >= 2:
                parr = np.asarray(bboxes, dtype=np.float32)
                part_pts = _bboxes_to_display_pts(parr, crop_x, crop_y, crop_w, crop_h, factor, sx, sy)
                if part_pts is not None and len(part_pts) >= 2:
                    result['chain_pts'].append(part_pts)

    return result


def drawBBonFrame(frame, bbox, color, text, margin, crop, display_width,
                  bboxList=None, path_color=(255, 0, 255),
                  text_color=(144, 238, 144), bg_color=(0, 0, 0), alpha=0.5,
                  novelty_outline=False,
                  novelty_color=(0, 0, 255),
                  novelty_pad_px=6,
                  novelty_thickness=2,
                  frame_buffer_size=1,
                  reid_chain_trails=None,
                  precomputed_trails=None,
                  reid_trail_colors=None):
    """
    Draws:
      1) optional magenta path for bboxList centers (opaque)
      2) opaque bounding box in `color`
      3) for each line in `text`:
           - a half-transparent bg rectangle behind each line (ROI blend)
           - then fully opaque light-green text

    If precomputed_trails is provided (from compute_trail_points), skips EMA recomputation.
    """
    crop_x, crop_y, crop_w, crop_h = crop
    factor = display_width / crop_w

    # --- PATH DRAWING ---
    if precomputed_trails is not None:
        trails = precomputed_trails
    elif bboxList and frame_buffer_size <= 20:
        trails = compute_trail_points(bboxList, crop, display_width, reid_chain_trails, frame_buffer_size)
    else:
        trails = None
    if trails is not None:
        for i, cpts in enumerate(trails['chain_pts']):
            _c = reid_trail_colors[i] if (reid_trail_colors and i < len(reid_trail_colors)) else path_color
            cv.polylines(frame, [cpts], isClosed=False, color=_c, thickness=2)
        pts_i32 = trails['main_pts']
        if pts_i32 is not None and len(pts_i32) >= 2:
            _mc = reid_trail_colors[-1] if reid_trail_colors else path_color
            cv.polylines(frame, [pts_i32], isClosed=False, color=_mc, thickness=2)

    # --- BBOX DRAWING ---
    x1, y1, x2, y2, _ = bbox
    intersects = not (x2 < crop_x or x1 > crop_x + crop_w or y2 < crop_y or y1 > crop_y + crop_h)
    if intersects:
        ix1, iy1 = max(x1, crop_x), max(y1, crop_y)
        ix2, iy2 = min(x2, crop_x + crop_w), min(y2, crop_y + crop_h)
        dx1 = int((ix1 - crop_x) * factor)
        dy1 = int((iy1 - crop_y) * factor)
        dx2 = int((ix2 - crop_x) * factor)
        dy2 = int((iy2 - crop_y) * factor)
        m = int(margin * factor)
        dx1, dy1, dx2, dy2 = dx1 - m, dy1 - m, dx2 + m, dy2 + m

        # --- OPTIONAL NOVELTY OUTLINE (draw first, behind the main box) ---
        if novelty_outline:
            pad = int(novelty_pad_px)  # already in display pixels
            ox1 = max(0, dx1 - pad)
            oy1 = max(0, dy1 - pad)
            ox2 = min(frame.shape[1] - 1, dx2 + pad)
            oy2 = min(frame.shape[0] - 1, dy2 + pad)
            cv.rectangle(frame, (ox1, oy1), (ox2, oy2), novelty_color, novelty_thickness)

            # ---- USE OUTER BOX FOR TEXT ANCHOR ----
            tx1, ty1, tx2, ty2 = ox1, oy1, ox2, oy2
        else:
            # ---- USE NORMAL BOX FOR TEXT ANCHOR ----
            tx1, ty1, tx2, ty2 = dx1, dy1, dx2, dy2

        # main bbox (your normal color)
        cv.rectangle(frame, (dx1, dy1), (dx2, dy2), color, 2)

    # --- PER-LINE ROI BLENDS & TEXT ---
    # Each line in `text` can be:
    #   - a plain string: rendered in text_color
    #   - a list of (string, color_bgr[, font_scale]) segments
    if intersects:
        font, fs, ft = cv.FONT_HERSHEY_SIMPLEX, 0.35, 1
        lh = 20
        fw = frame.shape[1]

        def _seg_fs(seg):
            return seg[2] if len(seg) > 2 else fs

        def _line_width(line_item):
            if isinstance(line_item, (list, tuple)) and line_item and isinstance(line_item[0], (list, tuple)):
                return sum(cv.getTextSize(seg[0], font, _seg_fs(seg), ft)[0][0] for seg in line_item)
            return cv.getTextSize(str(line_item), font, fs, ft)[0][0]

        max_w = max(_line_width(line) for line in text)
        tx = tx1 - 2
        if tx + max_w > fw:
            tx = fw - max_w
        if tx < 0:
            tx = 0

        total_h = len(text) * lh
        if ty1 - total_h < 0:
            sy = ty2 + m + lh
            ys = lambda i: sy + i * lh + 4
        else:
            ys = lambda i: (ty1 - m) - i * lh - 4

        for i, line in enumerate(text):
            y = ys(i)

            # determine segments: list of (text, color[, font_scale])
            if isinstance(line, (list, tuple)) and line and isinstance(line[0], (list, tuple)):
                segments = line
            else:
                segments = [(str(line), text_color)]

            total_tw = sum(cv.getTextSize(s[0], font, _seg_fs(s), ft)[0][0] for s in segments)
            max_sfs = max(_seg_fs(s) for s in segments)
            (_, th0), baseline = cv.getTextSize("A", font, max_sfs, ft)

            x0, y0 = tx, y - th0 - baseline
            x1b, y1b = tx + total_tw, y + baseline

            # clamp ROI
            x0n, y0n = max(0, x0), max(0, y0)
            x1n, y1n = min(frame.shape[1], x1b), min(frame.shape[0], y1b)
            if x1n <= x0n or y1n <= y0n:
                continue

            # --- ROI BLEND BACKGROUND ---
            roi = frame[y0n:y1n, x0n:x1n]
            overlay = roi.copy()
            cv.rectangle(overlay, (0, 0), (x1n - x0n, y1n - y0n), bg_color, cv.FILLED)
            cv.addWeighted(overlay, alpha, roi, 1 - alpha, 0, roi)

            # --- DRAW TEXT (segment by segment) ---
            cx = tx
            for seg in segments:
                seg_text = seg[0]
                seg_color = seg[1] if len(seg) > 1 else text_color
                sfs = _seg_fs(seg)
                if seg_color != text_color:
                    cv.putText(frame, seg_text, (cx, y), font, sfs, (0, 0, 0), ft + 2, cv.LINE_8)
                cv.putText(frame, seg_text, (cx, y), font, sfs, seg_color, ft, cv.LINE_AA)
                cx += cv.getTextSize(seg_text, font, sfs, ft)[0][0]


def putMetaDataOnFrame(frame, sensorID, fps, fps_max, fps_max_mean, frameID, newEventsCount, boundingBoxs,
                       sesionFrameId, historyLength, now, noveltyNumEventsInModel_end, noveltyNumEventsInModel_live,
                       documentedEventsCount, ocsort_tracker_len,
                       ocsort_track_time, calibrate_mog2_thresholds, isolated_count,
                       record_all_non_background, save_classification_data,
                       frame_buffer_size, calibrate_mog2, crop_text, panzoom_obj, clip_q):
    if not panzoom_obj.display_meta_data:
        return

    # draw committed ignore-areas in RED; selected one thicker
    for idx, (x1, y1, x2, y2) in enumerate(panzoom_obj.ignore_rectangles):
        d1 = panzoom_obj._original_to_disp(x1, y1)
        d2 = panzoom_obj._original_to_disp(x2, y2)
        th = 4 if idx == panzoom_obj.selected_ignore_idx else 2
        cv.rectangle(frame, d1, d2, (0, 0, 255), th)

    # draw the pending rectangle in GREEN
    pr = panzoom_obj.pending_ignore_rect
    if pr:
        d1 = panzoom_obj._original_to_disp(pr[0], pr[1])
        d2 = panzoom_obj._original_to_disp(pr[2], pr[3])
        cv.rectangle(frame, d1, d2, (0, 255, 0), 2)

    nowStr = now.strftime("%m/%d/%Y, %H:%M:%S")

    # Define commonly used colors
    red_color = (0, 0, 255)  # Red
    green_color = (100, 255, 0)  # Green
    bg_color = (0, 0, 0)  # semi-black bg
    alpha = 0.5  # transparency

    font_size = 0.5
    thickness = 1
    font = cv.FONT_HERSHEY_SIMPLEX
    line_spacing = 20

    # Define the text and color for each line in a more readable format
    text_lines = {
        1: {"text": f"{nowStr}", "color": green_color},
        2: {"text": f"FPS: {fps:.0f} ({fps_max_mean:03.0f}/{fps_max:03.0f})", "color": green_color},
        3: {"text": f"Frame: {frameID}", "color": green_color},
        4: {"text": f"Total New Detections: {newEventsCount}", "color": green_color},
        5: {"text": f"Total Tracked: {len(boundingBoxs)} ({ocsort_tracker_len}/{ocsort_track_time:.1f}msec)",
            "color": green_color},
        6: {"text": f"Documented: {documentedEventsCount}", "color": green_color},
        7: {"text": f'Input frames q: {frame_buffer_size}', "color": green_color},
        8: {"text": f'Clips frames q: {clip_q}', "color": green_color},
    }

    if crop_text is not None:
        text_lines[len(text_lines) + 1] = {"text": crop_text,
                                           "color": red_color}

    if record_all_non_background:
        text_lines[len(text_lines) + 1] = {"text": 'Record all non-background!', "color": red_color}

    if save_classification_data:
        text_lines[len(text_lines) + 1] = {"text": 'Saving data', "color": red_color}

    if calibrate_mog2_thresholds:
        text_lines[len(text_lines) + 1] = {"text": 'Calibrating thresholds (CPU)!', "color": red_color}

    # Draw the text lines with their associated colors
    for line_num, line_info in text_lines.items():
        x, y = 7, line_num * line_spacing
        (tw, th), baseline = cv.getTextSize(line_info["text"], font, font_size, thickness)
        x0, y0 = x - 2, y - th - baseline + 2  # top-left of bg
        x1, y1 = x + tw + 2, y + baseline  # bottom-right of bg

        # clamp ROI to frame bounds
        x0n, y0n = max(0, x0), max(0, y0)
        x1n, y1n = min(frame.shape[1], x1), min(frame.shape[0], y1)
        if x1n > x0n and y1n > y0n:
            roi = frame[y0n:y1n, x0n:x1n]
            overlay = roi.copy()
            cv.rectangle(overlay, (0, 0), (x1n - x0n, y1n - y0n), bg_color, cv.FILLED)
            cv.addWeighted(overlay, alpha, roi, 1 - alpha, 0, roi)

        cv.putText(frame, line_info["text"], (x, y), font, font_size, line_info["color"], thickness, cv.LINE_AA)


class VideoBuffer:
    def __init__(self, bufSize):
        self.frames = deque(maxlen=bufSize)

    def update(self, frame):
        self.frames.append(frame)


def saveCrashWatchdog(watchdogStatus, watchdogFileName):
    watchdogData = {'watchdogStatus': watchdogStatus}
    while True:
        try:
            with open(watchdogFileName, 'w') as convert_file:
                convert_file.write(json.dumps(watchdogData))
            break
        except:
            print("Cannot save watchdog status. Try to close open File.")


def saveContinueDetails(maxObjectID, frameID, noveltyFeaturesLabels, continuePointFileName,
                        frame_time=None, playlist_idx=None, playlist_time_offset=None):
    continueDetails = {'maxObjectID': maxObjectID, 'frameID': frameID, 'noveltyFeatures': noveltyFeaturesLabels}
    if frame_time is not None:
        continueDetails['frame_time'] = frame_time
    if playlist_idx is not None:
        continueDetails['playlist_idx'] = playlist_idx
        continueDetails['playlist_time_offset'] = playlist_time_offset
    while True:
        try:
            with open(continuePointFileName, 'w') as convert_file:
                convert_file.write(json.dumps(continueDetails))
            break
        except:
            print("Cannot save continue details. Try to close open File.")


def create_or_clear_directory(folder_path):
    # Check if the directory exists
    if os.path.exists(folder_path):
        # If it exists, clear its content
        for filename in os.listdir(folder_path):
            file_path = os.path.join(folder_path, filename)
            try:
                if os.path.isfile(file_path) or os.path.islink(file_path):
                    os.unlink(file_path)
                elif os.path.isdir(file_path):
                    shutil.rmtree(file_path)
            except Exception as e:
                print(f"Failed to delete {file_path}. Reason: {e}")
    else:
        # If it doesn't exist, create it
        os.makedirs(folder_path)


## ---------------------------------------------------------------------------
#  Partitioned CSV helpers
## ---------------------------------------------------------------------------

def load_events_csv_partitioned(data_dir, **pd_kwargs):
    """Load documentedEvents preserving partition boundaries.

    Returns (combined_df, partition_paths, partition_sizes) so callers can
    write back only the partitions they changed.  The returned DataFrame
    includes a ``_partition_idx`` column tagging each row's source partition.
    """
    import glob
    part_dir = os.path.join(data_dir, "documentedEvents")
    if os.path.isdir(part_dir):
        parts = sorted(glob.glob(os.path.join(part_dir, "part_*.csv")))
        if parts:
            dfs = [pd.read_csv(p, **pd_kwargs) for p in parts]
            dfs = [df for df in dfs if not df.empty]
            sizes = [len(df) for df in dfs]
            if not dfs:
                return None, parts, sizes
            combined = pd.concat(dfs, ignore_index=True)
            # Tag each row with its source partition index
            pidx = []
            for i, sz in enumerate(sizes):
                pidx.extend([i] * sz)
            combined['_partition_idx'] = pidx
            return combined, parts, sizes
    single = os.path.join(data_dir, "documentedEvents.csv")
    if os.path.exists(single):
        df = pd.read_csv(single, **pd_kwargs)
        df['_partition_idx'] = 0
        return df, [single], [len(df)]
    return pd.DataFrame(), [], []


def load_events_csv(data_dir, **pd_kwargs):
    """Load documentedEvents from partitions or legacy single file."""
    df = load_events_csv_partitioned(data_dir, **pd_kwargs)[0]
    return df.drop(columns=['_partition_idx'], errors='ignore') if not df.empty else df


def write_single_partition(rows, colNames, filepath, sort_by_datetime=True):
    """Atomic write of one partition CSV (list-of-lists → CSV file).

    Restores the pre-9d2d451 dateTime descending sort within each partition.
    """
    if not rows:
        # Write header-only file so partition exists but is empty
        _tmp = filepath + '.tmp'
        try:
            pd.DataFrame(columns=colNames).to_csv(_tmp, index=False)
            os.replace(_tmp, filepath)
        except Exception:
            pass
        return
    df = pd.DataFrame(rows, columns=colNames)
    if 'Class Confidence' in df.columns:
        df['Class Confidence'] = pd.to_numeric(df['Class Confidence'], errors='coerce').round(2)
    if sort_by_datetime and 'dateTime' in df.columns:
        df['dateTime'] = pd.to_datetime(df['dateTime'], errors='coerce')
        df.sort_values(by='dateTime', ascending=False, inplace=True)
    _tmp = filepath + '.tmp'
    try:
        df.to_csv(_tmp, index=False)
        os.replace(_tmp, filepath)
    except Exception:
        print(f"Cannot save partition {filepath}. Try to close open File.")


def partition_path(partition_dir, idx):
    """Return path for partition file with zero-padded index."""
    return os.path.join(partition_dir, f"part_{idx:04d}.csv")


def switchVideosFiles(rawVideoPath_A, detectorVideoPath_A, userVideoPath_A, rawVideoPath_B, detectorVideoPath_B,
                      userVideoPath_B):
    if os.path.isfile(rawVideoPath_B):
        if os.path.isfile(rawVideoPath_A):
            os.remove(rawVideoPath_A)
        shutil.copy2(rawVideoPath_B, rawVideoPath_A)

    if os.path.isfile(detectorVideoPath_B):
        if os.path.isfile(detectorVideoPath_A):
            os.remove(detectorVideoPath_A)
        shutil.copy2(detectorVideoPath_B, detectorVideoPath_A)

    if os.path.isfile(userVideoPath_B):
        if os.path.isfile(userVideoPath_A):
            os.remove(userVideoPath_A)
        shutil.copy2(userVideoPath_B, userVideoPath_A)

    if os.path.isfile(rawVideoPath_B):
        os.remove(rawVideoPath_B)
    if os.path.isfile(detectorVideoPath_B):
        os.remove(detectorVideoPath_B)
    if os.path.isfile(userVideoPath_B):
        os.remove(userVideoPath_B)
