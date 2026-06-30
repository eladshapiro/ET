# videoPipeline.py
# Cap OpenCV / BLAS thread pools. main.py also sets this, but restating here
# means VideoPipeline stays well-behaved even when invoked directly (tests,
# ad-hoc scripts). The env-var branch only applies if nothing upstream already
# set it. ET_CV_THREADS=<n> overrides.
import os as _os_early
_ET_THREADS_VP = _os_early.environ.get('ET_CV_THREADS', '8')
for _var in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
             'NUMEXPR_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    _os_early.environ.setdefault(_var, _ET_THREADS_VP)
_os_early.environ.setdefault('KMP_BLOCKTIME', '0')
_os_early.environ.setdefault('OMP_WAIT_POLICY', 'PASSIVE')
import cv2 as _cv2_early
_cv2_early.setNumThreads(int(_ET_THREADS_VP))

import csv as _csv_mod
import contextlib
import pickle
import pandas as pd
import display_utils
from collections import deque

import rtsp_streamer
import send_to_eyestar
from centroidtracker import CentroidTracker
from reid_alerts import ReIDAlertManager, format_hits as _format_alert_hits
from stationarity_filter import StationarityFilter, _iou_xyxy
from tuner_overlay import color_for_sid as _slot_color_for_sid, place_labels as _place_slot_labels
from videostream import VideoStream
from datetime import datetime, timedelta
import copy
import random
import utils

from utils import PanZoomProcessor, process_frame

import socket

from videoClipsHelper import *

import numpy as np

import proto_model

from plotter_client import PlotterClient
from plotter_helpers import EventLogChunkWriter, resume_plot_idx_by_pc, log_sparse_plot_points

from collections import defaultdict
from polygon_overlay import PolygonOverlay
from polygon_click_handler import on_polygon_left_click
from polygon_editor import PolygonEditor
from ruamel.yaml import YAML
from control_panel import ControlPanel
import qt_gui_utils as qtg
import tempfile



def _raise_pid_windows(pid):
    """Raise/activate all top-level X11 windows belonging to *pid*."""
    try:
        from Xlib import display as _xdisplay, X as _X
        from Xlib.protocol.event import ClientMessage
        d = _xdisplay.Display()
        root = d.screen().root

        wids = root.get_full_property(d.intern_atom('_NET_CLIENT_LIST'), _X.AnyPropertyType)
        if wids is None:
            return
        for wid_int in wids.value:
            w = d.create_resource_object('window', wid_int)
            try:
                prop = w.get_full_property(d.intern_atom('_NET_WM_PID'), _X.AnyPropertyType)
                if prop and prop.value[0] == pid:
                    evt = ClientMessage(
                        window=w,
                        client_type=d.intern_atom('_NET_ACTIVE_WINDOW'),
                        data=(32, [1, _X.CurrentTime, 0, 0, 0]))
                    root.send_event(evt, event_mask=_X.SubstructureRedirectMask | _X.SubstructureNotifyMask)
            except Exception:
                continue
        d.flush()
    except Exception:
        pass


_MP4_FOURCC_CACHE = None


@contextlib.contextmanager
def _suppress_c_stderr():
    """Silence C-level stderr (fd 2) inside the block. OpenCV/FFMPEG print
    encoder-probe failures (e.g. 'Could not find encoder for codec_id=27')
    straight to fd 2, below Python's reach — so try/except can't hide them.
    We dup /dev/null over fd 2 for the duration, then restore."""
    try:
        saved_fd = os.dup(2)
    except OSError:
        # No real fd 2 (rare) — nothing to suppress.
        yield
        return
    devnull = os.open(os.devnull, os.O_WRONLY)
    try:
        os.dup2(devnull, 2)
        yield
    finally:
        os.dup2(saved_fd, 2)
        os.close(devnull)
        os.close(saved_fd)


def best_mp4_fourcc():
    """Return a 4-char codec that this OpenCV/FFMPEG build can actually encode
    into an .mp4 container. Prefers H.264 ('avc1'); falls back to MPEG-4
    Part 2 ('mp4v') on builds without an H.264 encoder. Probed once, cached."""
    global _MP4_FOURCC_CACHE
    if _MP4_FOURCC_CACHE is not None:
        return _MP4_FOURCC_CACHE
    probe_path = os.path.join(tempfile.gettempdir(), "._et_codec_probe.mp4")
    chosen = 'mp4v'
    # The avc1 attempt below fails on builds without an H.264 encoder, and
    # FFMPEG dumps a scary 2-line error to stderr before we can catch it.
    # Suppress fd 2 during the probe so the graceful fallback stays quiet.
    with _suppress_c_stderr():
        for cc in ('avc1', 'mp4v'):
            try:
                w = cv.VideoWriter(probe_path, cv.VideoWriter_fourcc(*cc), 25, (64, 64), True)
                opened = w.isOpened()
                w.release()
            except cv.error:
                opened = False
            if opened:
                chosen = cc
                break
    try:
        if os.path.exists(probe_path):
            os.remove(probe_path)
    except OSError:
        pass
    if chosen != 'avc1':
        print(f"[INFO] VideoWriter: H.264 ('avc1') unavailable in this OpenCV "
              f"build — using '{chosen}' for .mp4 output.")
    _MP4_FOURCC_CACHE = chosen
    return chosen


class AsyncVideoWriter:
    """Non-blocking cv.VideoWriter with a bounded queue (drops frames under pressure)."""

    def __init__(self, path, fourcc, fps, frame_size, is_color=True, queue_size=120):
        self._w = cv.VideoWriter(path, fourcc, fps, frame_size, is_color)
        if not self._w.isOpened():
            raise RuntimeError(f"Failed to open VideoWriter at {path}")
        self._q = queue.Queue(maxsize=queue_size)
        self._stop = threading.Event()
        self._t = threading.Thread(target=self._loop, daemon=True)
        self._t.start()

    def write(self, frame):
        try:
            # don't block the pipeline; drop if congested
            self._q.put_nowait(frame)
        except queue.Full:
            pass  # drop frame

    def _loop(self):
        while not self._stop.is_set() or not self._q.empty():
            try:
                frame = self._q.get(timeout=0.05)
            except queue.Empty:
                continue
            self._w.write(frame)
            self._q.task_done()

    def release(self):
        self._stop.set()
        self._t.join()
        self._w.release()


def open_rtsp_stream(width, height, ip_address, sensorID):
    import cv2 as cv, sys
    url = f"rtsp://127.0.0.1:8554/camera_{sensorID}"

    x264 = (
        "x264enc tune=zerolatency speed-preset=superfast "
        "bitrate=2500 key-int-max=30 bframes=0 ! "
        "video/x-h264,profile=baseline ! "
    )
    # If you must use OpenH264, swap x264 for:
    # x264 = "openh264enc bitrate=3000000 complexity=4 gop-size=30 usage-type=realtime ! "

    pipeline = (
            "appsrc is-live=true format=time do-timestamp=true block=true ! "
            f"video/x-raw,format=BGR,width={width},height={height},framerate=30/1 ! "
            "videoconvert ! "
            + x264 +
            "h264parse config-interval=1 ! "
            f"rtspclientsink location={url} protocols=tcp"
    )

    out = cv.VideoWriter(pipeline, cv.CAP_GSTREAMER, 0, 30, (width, height), True)
    if not out.isOpened():
        print("Failed to open RTSP stream", file=sys.stderr)
        return None
    print(f"Stream is available at : rtsp://{ip_address}:8554/camera_{sensorID}")
    return out


def generate_class_colors(labels):
    random.seed(42)
    return {label: (random.randint(0, 255), random.randint(0, 255), random.randint(0, 255)) for label in labels}


def is_completely_inside(box_1, box_2):
    """
    Check if box_1 is completely inside box_2.

    Args:
        box_1 (list): Coordinates of the first box [x1, y1, x2, y2].
        box_2 (list): Coordinates of the second box [x1, y1, x2, y2].

    Returns:
        bool: True if box_1 is completely inside box_2, False otherwise.
    """
    return (box_1[0] >= box_2[0] and box_1[1] >= box_2[1] and
            box_1[2] <= box_2[2] and box_1[3] <= box_2[3])


def enlarged_boxes(boxes, margin, max_width, max_height):
    enlarged_boxes = []
    for y in boxes:
        x_min = max(0, y[0] - margin)  # Ensure x_min is not less than 0
        y_min = max(0, y[1] - margin)  # Ensure y_min is not less than 0
        x_max = min(max_width, y[2] + margin)  # Ensure x_max does not exceed max_width
        y_max = min(max_height, y[3] + margin)  # Ensure y_max does not exceed max_height

        # Add other attributes unchanged
        enlarged_box = [x_min, y_min, x_max, y_max, *y[4:]]
        enlarged_boxes.append(enlarged_box)

    return enlarged_boxes



def calculate_iou(box1, box2):
    """Calculate Intersection over Union (IoU) between two boxes."""
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])

    # Calculate intersection area
    intersection_area = max(0, x2 - x1) * max(0, y2 - y1)

    # Calculate areas of each box
    box1_area = (box1[2] - box1[0]) * (box1[3] - box1[1])
    box2_area = (box2[2] - box2[0]) * (box2[3] - box2[1])

    # Calculate union area
    union_area = box1_area + box2_area - intersection_area

    # Return IoU
    return intersection_area / union_area if union_area != 0 else 0


def split_boxes_by_iou(vmd_boxes, old_vmd_boxes, iou_threshold):
    """Split vmd_boxes into high IoU and low IoU based on old_vmd_boxes."""
    vmd_with_high_iou = []
    vmd_with_low_iou = []

    for vmd_box in vmd_boxes:
        has_high_iou = False
        for old_box in old_vmd_boxes:
            if calculate_iou(vmd_box, old_box) > iou_threshold:
                has_high_iou = True
                break
        if has_high_iou:
            vmd_with_high_iou.append(vmd_box)
        else:
            vmd_with_low_iou.append(vmd_box)

    return vmd_with_high_iou, vmd_with_low_iou


def shrink_box(box, margin, min_w, min_h):
    """
    Returns a *valid* shrunken copy of `box`.
    If shrinking by `margin` would make the box smaller than
    (min_w, min_h), it is returned unchanged.
    """
    x1, y1, x2, y2 = box[:4]
    w, h = x2 - x1, y2 - y1

    if (w - 2 * margin) >= min_w and (h - 2 * margin) >= min_h:
        x1 += margin
        y1 += margin
        x2 -= margin
        y2 -= margin

    return [x1, y1, x2, y2, *box[4:]]  # keep the extra fields


def filter_static_yolo_objects_by_iou(static_yolo_objects, rects, iou_threshold):
    """
    Filters out static YOLO objects that have a high Intersection over Union (IoU)
    with any of the provided rectangles (rects).

    Parameters:
        static_yolo_objects (list of lists): List of static YOLO bounding boxes in the format [x1, y1, x2, y2].
        rects (list of lists): List of rectangles to compare against, each in the format [x1, y1, x2, y2].
        iou_threshold (float): The IoU threshold above which an object is considered to be removed.

    Returns:
        list: Filtered list of static YOLO objects that have low IoU with any of the rects.
    """
    filtered_static_yolo_objects = []

    for static_box in static_yolo_objects:
        should_remove = False
        for rect in rects:  # Iterate over the list of rectangles you want to compare with
            iou = calculate_iou(static_box[:4], rect)
            if iou > iou_threshold:
                should_remove = True
                break  # No need to check further once a high IoU is found
        if not should_remove:
            filtered_static_yolo_objects.append(static_box)

    return filtered_static_yolo_objects


def print_with_lock(message, lock):
    with lock:
        print(message)


def trackbar_dummy_callback(value):
    pass


def save_trackbars_to_config(config_path, sensor_id, vals):
    """Write trackbar values to config.yml under overrides:videoSources:<sensor_id>:default_config_vals."""
    yaml = YAML()
    yaml.preserve_quotes = True
    yaml.indent(mapping=2, sequence=4, offset=2)
    yaml.representer.add_representer(
        type(None),
        lambda dumper, _: dumper.represent_scalar('tag:yaml.org,2002:null', 'null')
    )
    with open(config_path, 'r') as f:
        doc = yaml.load(f)

    overrides = doc.setdefault('overrides', {})
    video_sources = overrides.setdefault('videoSources', {})
    sensor = video_sources.setdefault(sensor_id, {})
    dcv = sensor.setdefault('default_config_vals', {})
    for k, v in vals.items():
        dcv[k] = v

    with open(config_path, 'w') as f:
        yaml.dump(doc, f)


def label_to_color(label, color_data):
    if label in color_data:
        color = tuple(color_data[label]["color"])
        return color
    else:
        # Default color if label not found
        return 255, 0, 255  # Default to black or any other default color


def _decimate_chain_trails(trails, max_points_per_part=120):
    """Decimate bbox lists and strip pipeline-internal data for JSON storage."""
    if not trails:
        return trails
    # Keys to keep in JSON (strip features_list, class_history etc. — pipeline-internal)
    _JSON_KEYS = {'bboxes', 'gap_bbox', 'similarity', 'distance', 'gap_seconds',
                  'start_time', 'end_time', 'start_cx', 'start_cy', 'end_cx', 'end_cy',
                  'start_polygon', 'end_polygon', 'path_length', 'n_inference_frames',
                  'start_frame', 'end_frame'}
    decimated = []
    for part in trails:
        dp = {k: v for k, v in part.items() if k in _JSON_KEYS}
        bbs = dp.get('bboxes', [])
        if len(bbs) > max_points_per_part:
            step = len(bbs) // max_points_per_part
            dp['bboxes'] = bbs[::step]
        decimated.append(dp)
    return decimated


def get_ip():
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        # Doesn't actually need to connect
        s.connect(('10.199.240.1', 1))
        IP = s.getsockname()[0]
    except Exception:
        IP = '127.0.0.1'
    finally:
        s.close()
    return IP


def _strip_live_reid_chains(events, colNames, reid_live_events):
    """Deep-copy event rows, clearing ReID Chain for members of still-live chains."""
    if not events:
        return []
    if not reid_live_events:
        return [list(r) for r in events]
    live_cids = {float(k) for k in reid_live_events}
    rc = colNames.index('ReID Chain')
    re = colNames.index('Is ReID Event')
    result = []
    for row in events:
        row2 = list(row)
        val = row2[rc]
        if val is not None and val != '':
            try:
                val_f = float(val)
            except (ValueError, TypeError):
                val_f = None
            if val_f is not None and not np.isnan(val_f) \
                    and val_f in live_cids and row2[re] != 1:
                row2[rc] = ''
        result.append(row2)
    return result


def _prune_reid_debug_chains(path, chain_ids):
    """Atomically drop rows from reid_debug.csv whose old_chain_id is in chain_ids.
    Returns the number of rows removed, or -1 on failure (incl. missing file)."""
    if not chain_ids:
        return 0
    try:
        df = pd.read_csv(path, low_memory=False)
        before = len(df)
        chain_col = pd.to_numeric(df.get('old_chain_id'), errors='coerce')
        drop_mask = chain_col.isin(chain_ids)
        if not drop_mask.any():
            return 0
        df = df.loc[~drop_mask]
        tmp = path + '.tmp'
        df.to_csv(tmp, index=False)
        os.replace(tmp, path)
        return before - len(df)
    except Exception:
        return -1


# Mode names for the 'u'-key tuner-style overlay cycle (index = yolo_overlay_mode).
_YOLO_OVERLAY_MODE_NAMES = ('off', 'det+anchor', 'det only')


class VideoPipeline(object):
    def __init__(self, sensorID, videoSource, bgHistoryLengthSec,
                 resetHistory, cropMargins,
                 maxDisappearedTime, maxDistance, maxNewDetections,
                 minLifeTimeToReportSec, noveltyFeatures, scoreCol,
                 weekDayCol, colNames, showNoveltyBBonUserFrame,
                 noveltyMinEventsToHold,
                 noveltyTrainSaveTimeWatchDog,
                 noveltyDocumentThreshold,
                 noveltyFeaturesLabels,
                 resultsDir, saveVideoClips,
                 videoSaveLength,
                 showUserFrameOutput, showTrackerOutput, display_fgmask,
                 writeDetectorVideos, writeUserVideos, writeRawVideos,
                 useGPU, max_event_length,
                 rescale_width, displayFrameWidth,
                 stop_event, print_lock, process_ID,
                 imageClassificationModelsFolder, fusion_classification,
                 minTimeToStartInference, inferenceFrequency,
                 sendTrackingDataToEyestar, initialEventsDocumentation, majorityVoting,
                 eyestar_multiprocessing_queue,
                 IoU_dist_alpha_blend, ocsort_tracker,
                 partial_clip_time, max_end_event_with_yolo,
                 show_predicted_BB,
                 load_default_cnn_model, display_width, calibrate_mog2, calc_vmd_confidence,
                 per_class_model, pan_zoom_mouse_listener, send_RTSP_stream, capture_gst_pipeline,
                 trackbars, record_all_non_background, default_config_vals, stop_at_end_of_video_file,
                 video_file_realtime_playback, display_for_user, per_polygon_proto_model,
                 snapshot_sec, video_clip_width=None, rtsp_stream_width=None,
                 clip_classification=False, clip_model_name='ViT-B-32',
                 clip_pretrained='openai', clip_prompts=None,
                 clip_force_modality='visible',
                 appearance_reid=False, reid_max_reappear_time=30,
                 reid_cosine_threshold=0.85, reid_min_inference_frames=3,
                 reid_cosine_threshold_per_class=None,
                 reid_debug_log=False,
                 tracking_debug_log=False,
                 novelty_add_radius=1, reid_dilate_kernel=5,
                 video_start_time=None, csv_partition_size=None,
                 detector_mode="mog2_only", yolo_inference_frequency=5,
                 stationarity_filter_cfg=None, yolo_classes=None,
                 start_sec_skip=0.0, vehicle_aspr_cfg=None,
                 min_dim_width=32, min_dim_height=32, max_dim=999999):

        print(f'Send tracking data on sensor ID {sensorID}: {sendTrackingDataToEyestar}')

        # Vehicle geometric prior (top-down: cars wide, people tall). Reclassify
        # wide+large detections that CLIP labelled Human/Unknown as Vehicle.
        _vaspr = vehicle_aspr_cfg or {}
        self._vaspr_on = bool(_vaspr.get('enabled', False))
        self._vaspr_min_ratio = float(_vaspr.get('min_wh_ratio', 1.25))
        self._vaspr_min_area = float(_vaspr.get('min_area_px', 800))
        self._vaspr_apply_to = set(_vaspr.get('apply_to', ['Human', 'Unknown']))
        if self._vaspr_on:
            print(f'[sensor {sensorID}] Vehicle aspect-ratio override ON '
                  f'(w/h>={self._vaspr_min_ratio}, area>={self._vaspr_min_area:.0f}px, '
                  f'apply_to={sorted(self._vaspr_apply_to)})')

        self.detector_mode = detector_mode if detector_mode in ("mog2_only", "yolo_only") else "mog2_only"
        self.is_yolo_only = self.detector_mode == "yolo_only"
        self.yolo_classes = sorted({int(c) for c in yolo_classes}) if yolo_classes else None
        if self.yolo_classes:
            print(f'[sensor {sensorID}] yolo_classes restricted to {self.yolo_classes}')
        self.stat_filter = None
        self._stationarity_cfg = stationarity_filter_cfg or {}
        self._effective_yolo_freq = max(1, int(yolo_inference_frequency or 5))
        self._no_mask = None
        self._start_sec_skip = float(start_sec_skip or 0.0)
        if self.is_yolo_only:
            print(f'[sensor {sensorID}] detector_mode=yolo_only, YOLO every '
                  f'{self._effective_yolo_freq} frame(s); stationarity filter active')

        process_user_frame = False
        if showUserFrameOutput or send_RTSP_stream:
            process_user_frame = True

        with open(os.path.join('classes.json'), 'r') as file:
            color_data = json.load(file)

        # Auto-generate colors for CLIP classes not in classes.json
        if clip_classification and clip_prompts:
            auto_colors = [
                [0, 165, 255],   # orange
                [0, 255, 255],   # yellow
                [255, 0, 255],   # magenta
                [255, 255, 0],   # cyan
                [0, 128, 0],     # dark green
                [203, 192, 255], # pink
            ]
            color_idx = 0
            for cls_name in clip_prompts:
                if cls_name not in color_data:
                    color_data[cls_name] = {
                        "color": auto_colors[color_idx % len(auto_colors)],
                        "comment": "auto-generated",
                        "key": "",
                    }
                    print(f'[INFO] Auto-generated color for CLIP class "{cls_name}": '
                          f'{auto_colors[color_idx % len(auto_colors)]}')
                    color_idx += 1

        std_multiplier = 4
        varThreshold = std_multiplier ** 2

        # Base sensor folder
        sensor_dir = os.path.join(resultsDir, f"sensor_{sensorID}")
        data_dir = os.path.join(sensor_dir, "Data")
        events_history_dir = os.path.join(sensor_dir, "Events_History_Data")
        clips_dir = os.path.join(sensor_dir, "video_clips")

        os.makedirs(data_dir, exist_ok=True)
        os.makedirs(events_history_dir, exist_ok=True)

        continuePointFileName = os.path.join(data_dir, "continuePoint.txt")
        documentEventsListFileName = os.path.join(data_dir, "documentedEvents.csv")  # legacy single-file path
        eventsVisualFeaturesFileName = os.path.join(data_dir, "visualFeatures.csv")  # legacy single-file path
        _events_partition_dir = os.path.join(data_dir, "documentedEvents")
        _vf_partition_dir = os.path.join(data_dir, "visualFeatures")
        os.makedirs(_events_partition_dir, exist_ok=True)
        os.makedirs(_vf_partition_dir, exist_ok=True)
        _req_flag_path = os.path.join(data_dir, "_request_save.flag")
        _done_flag_path = os.path.join(data_dir, "_save_done.flag")
        _viewer_saved_flag_path = os.path.join(data_dir, "_viewer_saved.flag")

        # ReID debug log — append-mode CSV
        _reid_debug_path = os.path.join(data_dir, "reid_debug.csv") if reid_debug_log else None
        # OCSORT tracking debug log — append-mode plain text (one line per event)
        _tracking_debug_path = os.path.join(data_dir, "tracking_debug.log") if tracking_debug_log else None

        frame_shape_filename = os.path.join(data_dir, "frame_shape.pkl")
        ignores_areas_file_path = os.path.join(data_dir, "ignore_areas.pkl")
        # Timing profiler CSV — set to True to enable per-frame timing output
        _timing_enabled = False
        _timing_csv_file = None
        _timing_csv_writer = None
        if _timing_enabled:
            _timing_csv_path = os.path.join(data_dir, "timing_profile.csv")
            _timing_csv_cols = [
                'frameID', 'frame_buffer_size', 'n_detections', 'n_tracked_objects',
                'n_ocsort_trackers', 'max_bboxlist_len', 'total_bboxlist_len',
                't_clip_write', 't_panzoom', 't_mog2', 't_morphology_cc',
                't_ignore_filter', 't_nms', 't_tracker_update', 't_live_if_loop',
                't_bb_draw_loop', 't_trail_compute', 't_events', 't_display',
                't_video_write', 't_waitkey', 't_total',
            ]
            _timing_csv_file = open(_timing_csv_path, 'w', newline='')
            _timing_csv_writer = _csv_mod.writer(_timing_csv_file)
            _timing_csv_writer.writerow(_timing_csv_cols)
        proto_end_path = os.path.join(data_dir, "proto_novelties_ended.pkl")
        proto_live_path = os.path.join(data_dir, "proto_novelties_live.pkl")

        # --- SPARSE plot logs ---
        rate_writer = EventLogChunkWriter(
            out_dir=data_dir,
            prefix="proto_rate_log_",
            max_per_file=1000,
            flush_every=10,
        )

        score_writer = EventLogChunkWriter(
            out_dir=data_dir,
            prefix="proto_score_log_",
            max_per_file=1000,
            flush_every=10,
        )

        # (poly, cls) -> event index (per pair), resume from disk to avoid overlaps
        if resetHistory:
            plot_event_idx_by_pc = defaultdict(int)
        else:
            try:
                seed = resume_plot_idx_by_pc(data_dir)

                plot_event_idx_by_pc = defaultdict(int)

                if isinstance(seed, dict):
                    for k, v in seed.items():
                        try:
                            if not (isinstance(k, tuple) and len(k) == 2):
                                continue  # don't import old cls-only keys
                            poly, cls = k
                            if poly is None or cls is None:
                                continue
                            poly = str(poly).strip()
                            cls = str(cls).strip()
                            if not poly or not cls:
                                continue
                            plot_event_idx_by_pc[(poly, cls)] = int(v)
                        except Exception:
                            pass

                print(f"[PLOT] resume per-(poly,cls) idx: {dict(plot_event_idx_by_pc)}")
            except Exception as e:
                print(f"[PLOT][WARN] resume_plot_idx_by_pc failed: {e}")
                plot_event_idx_by_pc = defaultdict(int)

        # accumulate last N ended events per (polygon, class) to compute a rate bin
        rate_bucket_live_by_pc = defaultdict(list)  # (poly, cls) -> [0/1,...]
        plot_event_idx_total_by_poly = defaultdict(int)  # poly -> idx
        # resume TOTAL per-poly indices from per-(poly,cls) data
        if not resetHistory:
            for (poly, cls), max_idx in plot_event_idx_by_pc.items():
                if cls == "__TOTAL__" and max_idx > plot_event_idx_total_by_poly[poly]:
                    plot_event_idx_total_by_poly[poly] = max_idx
            if plot_event_idx_total_by_poly:
                print(f"[PLOT] resume per-poly TOTAL idx: {dict(plot_event_idx_total_by_poly)}")
        rate_bucket_total_by_poly = defaultdict(list)  # poly -> [0/1,...]
        BUCKET_EVENTS = 10  # MUST MATCH bucket_events in plotter (10)

        proto_saver = proto_model.ProtoStateSaver()

        min_pixel_std = default_config_vals['min_pixel_std']
        dilate_kernel = default_config_vals['dilate_kernel']
        nov_win_time = default_config_vals['nov_win_time']
        yolo_conf = default_config_vals['yolo_conf']
        vmd_conf = default_config_vals['vmd_conf']
        frame_avg = default_config_vals['frame_avg']

        vmd_th = vmd_conf / 100
        noveltyRollingHistoryLength = nov_win_time

        _config_path = os.path.abspath('config.yml')

        with open('num_CNN_features.json', 'r') as file:
            config = json.load(file)
            num_CNN_features = config["num_CNN_features"]

        num_visual_features = num_CNN_features  # may be overridden by CLIP below

        model_ch = videoSource['model']
        if model_ch is None:
            model_ch = sensorID

        os.environ["CUDA_MODULE_LOADING"] = "LAZY"  # necessary for the tensorrt model

        if not load_default_cnn_model:
            tensorrt_model_path = os.path.join(imageClassificationModelsFolder,
                                               'model_sensor_' + format(model_ch) + '_trt')
        else:
            tensorrt_model_path = os.path.join(imageClassificationModelsFolder, 'base_thermal_model_trt')

        # Load CNN + Fusion models when fusion_classification is enabled
        trt = None
        fusion_data = None
        model_dir = os.path.join(imageClassificationModelsFolder, 'model_sensor_' + format(model_ch))

        if fusion_classification:
            # Load CNN (TensorRT) model
            if os.path.exists(tensorrt_model_path):
                from tensorRT_utils import TensorRTInference
                trt = TensorRTInference(tensorrt_model_path, skip_gpu_config=False)
                if not majorityVoting:
                    for label in trt.labels.values():
                        colNames.append(label + ' Prob.')
            else:
                print(f'[Warning] Can\'t find {tensorrt_model_path}. Fusion classification disabled.')
                fusion_classification = False
                if 'Predicted Class' in noveltyFeaturesLabels:
                    noveltyFeaturesLabels = [label for label in noveltyFeaturesLabels if label != 'Predicted Class']
                noveltyFeatures = [colNames.index(x) for x in noveltyFeaturesLabels]

            # Load fusion model (LogReg + XGBoost multiclass)
            if fusion_classification:
                fusion_model_path = os.path.join(model_dir, 'fusion_model.pkl')
                fusion_meta_path = os.path.join(model_dir, 'fusion_meta.json')
                xgb_multi_path = os.path.join(model_dir, 'xgboost_multi_class_model.pkl')

                if all(os.path.exists(p) for p in [fusion_model_path, fusion_meta_path, xgb_multi_path]):
                    with open(fusion_model_path, 'rb') as f:
                        fusion_model = pickle.load(f)
                    with open(fusion_meta_path, 'r') as f:
                        fusion_meta = json.load(f)
                    with open(xgb_multi_path, 'rb') as f:
                        fusion_xgb_clf = pickle.load(f)
                    fusion_xgb_clf.get_booster().set_param({'device': 'cpu'})

                    cnn_classes = {int(k): v for k, v in fusion_meta['cnn_classes'].items()}
                    xgb_classes = {int(k): v for k, v in fusion_meta['xgb_classes'].items()}
                    cnn_name_to_idx = {v: k for k, v in cnn_classes.items()}
                    xgb_to_cnn = {xi: cnn_name_to_idx[name] for xi, name in xgb_classes.items() if name in cnn_name_to_idx}

                    fusion_data = {
                        'model': fusion_model,
                        'xgb_clf': fusion_xgb_clf,
                        'xgb_to_cnn': xgb_to_cnn,
                        'cnn_classes': cnn_classes,
                        'n_classes': len(cnn_classes),
                    }
                    print(f'[INFO] Fusion model loaded from {model_dir}')
                else:
                    print(f'[Warning] Fusion model files not found in {model_dir}. Run trainModels.py first.')

        # Load CLIP model when clip_classification is enabled
        clip_classifier = None
        if clip_classification:
            if fusion_classification:
                raise ValueError(f"Sensor {sensorID}: fusion_classification and clip_classification "
                                 f"cannot both be true")
            from clip_utils import CLIPClassifier
            import torch
            clip_device = "cuda" if torch.cuda.is_available() else "cpu"
            clip_classifier = CLIPClassifier(
                model_name=clip_model_name, pretrained=clip_pretrained,
                device=clip_device, prompts=clip_prompts,
                force_modality=clip_force_modality,
            )
            num_visual_features = clip_classifier.feature_dim
            print(f'[INFO] CLIP model loaded: {clip_model_name} '
                  f'(device={clip_device}, features={clip_classifier.feature_dim})')
            # In yolo_only mode YOLO supplies the class directly, so CLIP
            # never runs inference — the prompt list would just be noise.
            if not self.is_yolo_only:
                clip_classifier.print_prompts(sensorID)
            clip_classifier.load_subclass_stats(data_dir)

        # Load DINOv2 for ReID appearance features when reid is enabled (CLIP path only)
        dino_extractor = None
        if appearance_reid and clip_classification:
            from dino_utils import DinoFeatureExtractor
            import torch as _torch
            dino_device = "cuda" if _torch.cuda.is_available() else "cpu"
            dino_extractor = DinoFeatureExtractor(device=dino_device)
            from centroidtracker import REID_COLOR_BINS
            num_visual_features = dino_extractor.feature_dim + REID_COLOR_BINS
            print(f'[INFO] DINOv2 loaded for ReID (device={dino_device}, features={num_visual_features})')

        visualFeatureColNames = ['Object ID', 'View ID'] + [str(i) for i in range(1, num_visual_features + 1)]

        # ── ReID real-time alerts: shared cross-sensor gallery file (eventsReview owns writes) ──
        _reid_alerts_path = os.path.join(resultsDir, "reid_alerts.pkl")
        alert_manager = ReIDAlertManager(_reid_alerts_path, reid_min_inference_frames)
        # Per-track match state (live track lifetime)
        _alert_last_match_ver = {}   # obj_id -> int (last slot_version we matched against)
        _alert_matched = {}          # obj_id -> {alert_id: {'name': str, 'score': float}}
        _alert_announced = {}        # obj_id -> set(alert_id) — debounce console + first-seen

        def _consume_alert_hits(track_id):
            """Drain all 3 per-track alert buffers; return matched hits or None.
            Use at event-document or doc-discard time to prevent dict bloat."""
            _alert_announced.pop(track_id, None)
            _alert_last_match_ver.pop(track_id, None)
            return _alert_matched.pop(track_id, None)
        _ALERT_BBOX_COLOR = (0, 165, 255)  # BGR orange
        _ALERT_ANSI_ORANGE = "\033[38;5;208m"
        _ALERT_ANSI_RESET = "\033[0m"

        def _print_attended_reid_alerts(header):
            n = len(alert_manager.alerts)
            if n == 0:
                print(f"{_ALERT_ANSI_ORANGE}[REID ALERTS] {header}: "
                      f"0 alerts{_ALERT_ANSI_RESET}")
                return
            print(f"{_ALERT_ANSI_ORANGE}[REID ALERTS] {header}: "
                  f"{n} alert(s){_ALERT_ANSI_RESET}")
            for _i, _m in enumerate(alert_manager.alerts):
                _n_views = (int((alert_manager.alert_owner == _i).sum())
                            if alert_manager.alert_owner is not None else 0)
                _sil = " [silenced]" if _m['silenced'] else ""
                print(f"{_ALERT_ANSI_ORANGE}    - '{_m['name']}' "
                      f"threshold={_m['threshold']:.3f} views={_n_views}"
                      f"{_sil}{_ALERT_ANSI_RESET}")

        # Prime the cache from disk and announce the alerts this pipeline starts with.
        alert_manager.maybe_reload()
        _print_attended_reid_alerts("startup")

        yolo_class_to_label = None
        yolo_label_to_class = None
        if self.is_yolo_only:
            from ultralytics import YOLO

            # Load pytorch model
            model = YOLO("yolo26/yolo26m.engine")
            yolo_class_to_label = model.names

            # Load tensorrt model
            # model = YOLO("yolo8m_640/weights/best.engine", task="detect")  # tensor rt model
            # yolo_class_to_label = model.names

            yolo_class_to_label[
                0] = 'Human'  # Temporary assignment. need to make sure names in CNN and yolo are identical
            # yolo_class_to_label[1] = 'Vehicle'
            # yolo_class_to_label[2] = 'Drone'
            yolo_class_to_label.update({i: 'Vehicle' for i in range(1, 8)})
            yolo_label_to_class = {name: cls_id for cls_id, name in yolo_class_to_label.items()}

        labelsPath = os.path.join(imageClassificationModelsFolder, 'model_sensor_' + format(model_ch), 'labels.json')
        if os.path.exists(labelsPath):
            with open(labelsPath, 'r') as json_file:
                # Filter out the 'Background' label and re-index the keys
                filtered_labels = {int(key): value for key, value in json.load(json_file).items() if
                                   value != 'Background'}
                labels_ = {new_key: value for new_key, (old_key, value) in enumerate(filtered_labels.items())}

            num_classes = len(labels_)
            labels_one_hot_map = {value: np.eye(num_classes)[key] for key, value in labels_.items()}
            labels_one_hot_map[''] = np.zeros(num_classes)
            labels_one_hot_length = num_classes
            labels_one_hot_map_exist = True
        else:
            labels_one_hot_map_exist = False
            labels_one_hot_length = 0

        # Handels loading previous data or starting new history
        resume_frame_time = None  # used to seek playlist on continue
        resume_playlist_idx = None
        resume_playlist_time_offset = None
        _partition_size = csv_partition_size or 500
        while True:
            if resetHistory:
                maxObjectID = 0
                documentEventsList = []
                visualFeaturesEventsList = []
                _partition_idx = 0
                _total_evicted_events = 0
                _total_evicted_vf = 0
                nextObjectID = 0
                frameID = 0
                _pending_close_partitions = []
                break

            else:
                try:
                    # Load events from partitions (or legacy single file)
                    import glob as _glob_mod
                    _ev_parts = sorted(_glob_mod.glob(os.path.join(_events_partition_dir, "part_*.csv")))
                    _vf_parts = sorted(_glob_mod.glob(os.path.join(_vf_partition_dir, "part_*.csv")))

                    if _ev_parts:
                        # Partitioned format: load only the open (last) partition into memory
                        _closed_ev_parts = _ev_parts[:-1]
                        _open_ev_part = _ev_parts[-1]
                        _total_evicted_events = 0
                        for _cp in _closed_ev_parts:
                            _total_evicted_events += sum(1 for _ in open(_cp)) - 1  # rows minus header
                        documentEventsList = pd.read_csv(_open_ev_part, on_bad_lines='skip').values.tolist()
                        _partition_idx = len(_ev_parts) - 1
                    elif os.path.exists(documentEventsListFileName):
                        # Legacy single file: load all into open partition 0
                        documentEventsList = pd.read_csv(documentEventsListFileName, on_bad_lines='skip').values.tolist()
                        _partition_idx = 0
                        _total_evicted_events = 0
                    else:
                        documentEventsList = []
                        _partition_idx = 0
                        _total_evicted_events = 0

                    if _vf_parts:
                        _closed_vf_parts = _vf_parts[:-1]
                        _open_vf_part = _vf_parts[-1]
                        _total_evicted_vf = 0
                        for _cp in _closed_vf_parts:
                            _total_evicted_vf += sum(1 for _ in open(_cp)) - 1
                        visualFeaturesEventsList = pd.read_csv(_open_vf_part, on_bad_lines='skip').values.tolist()
                    elif os.path.exists(eventsVisualFeaturesFileName):
                        visualFeaturesEventsList = pd.read_csv(eventsVisualFeaturesFileName, on_bad_lines='skip').values.tolist()
                        _total_evicted_vf = 0
                    else:
                        visualFeaturesEventsList = []
                        _total_evicted_vf = 0

                    # Migrate existing event rows when colNames has grown (e.g. the
                    # new "ReID Alert" column added in this version). Older rows
                    # are padded with empty strings so the open partition can be
                    # rewritten with the new full header on the next save.
                    _expected_cols = len(colNames)
                    if documentEventsList:
                        _row_cols = len(documentEventsList[0])
                        if _row_cols < _expected_cols:
                            _pad = _expected_cols - _row_cols
                            print(f'[INFO] Migrating documentedEvents: padding '
                                  f'{len(documentEventsList)} row(s) by +{_pad} '
                                  f'col(s) ({_row_cols} -> {_expected_cols}).')
                            for _r in documentEventsList:
                                _r.extend([''] * _pad)
                        elif _row_cols > _expected_cols:
                            print(f'[WARNING] documentedEvents has {_row_cols} cols '
                                  f'but pipeline expects {_expected_cols}. '
                                  f'Truncating extra columns from in-memory rows.')
                            for i, _r in enumerate(documentEventsList):
                                documentEventsList[i] = _r[:_expected_cols]

                    # Check for feature dimension mismatch (e.g. switching between CLIP and CNN)
                    if visualFeaturesEventsList and len(visualFeaturesEventsList[0]) != len(visualFeatureColNames):
                        print(f'[WARNING] Visual features dimension mismatch: '
                              f'existing={len(visualFeaturesEventsList[0])}, '
                              f'expected={len(visualFeatureColNames)}. Resetting visual features.')
                        visualFeaturesEventsList = []

                    with open(continuePointFileName) as f:
                        data = f.read()
                    continueDetails = json.loads(data)

                    maxObjectID = continueDetails['maxObjectID']

                    nextObjectID = maxObjectID + 1

                    frameID = continueDetails['frameID']

                    resume_frame_time = continueDetails.get('frame_time')
                    resume_playlist_idx = continueDetails.get('playlist_idx')
                    resume_playlist_time_offset = continueDetails.get('playlist_time_offset')
                    _pending_close_partitions = []

                    break

                except:

                    print('[INFO] *** Cannot find previous history files. Starting new model ***')
                    resetHistory = True

        # Initiate save video files path
        # region
        videos_dir = os.path.join(sensor_dir, "Videos")
        os.makedirs(videos_dir, exist_ok=True)

        rawVideoPath_A = os.path.join(videos_dir, "rawVideo_part_2.mp4")
        rawVideoPath_B = os.path.join(videos_dir, "rawVideo_part_1.mp4")

        detectorVideoPath_A = os.path.join(videos_dir, "trackerVideo_part_2.mp4")
        detectorVideoPath_B = os.path.join(videos_dir, "trackerVideo_part_1.mp4")

        userVideoPath_A = os.path.join(videos_dir, "userVideo_part_2.mp4")
        userVideoPath_B = os.path.join(videos_dir, "userVideo_part_1.mp4")

        display_utils.switchVideosFiles(rawVideoPath_A, detectorVideoPath_A, userVideoPath_A,
                                  rawVideoPath_B, detectorVideoPath_B, userVideoPath_B)

        # endregion

        rawVideoOut = None
        detectorVideoOut = None
        userVideoOut = None

        tracker_window_name = 'Tracker Display - Sensor ' + format(sensorID)
        qtg.named_window(tracker_window_name)

        vs = VideoStream(videoSource['source'], rescale_width, resultsDir, cropMargins, capture_gst_pipeline, frame_avg,
                         sensorID, stop_at_end_of_video_file, video_file_realtime_playback,
                         resume_time=resume_frame_time, video_start_time=video_start_time,
                         resume_playlist_idx=resume_playlist_idx,
                         resume_playlist_time_offset=resume_playlist_time_offset,
                         start_sec_skip=self._start_sec_skip)
        outFPS = vs.outFPS
        mog2_detect_shadows = vs.mog2_detect_shadows
        sz = vs.frame_shape
        sz2 = (sz[0], sz[1], 1)

        # --------------------------------------------------
        # Polygon initialization — per-sensor paths
        # (final values are set from poly_editor after its init below)
        # --------------------------------------------------

        DUMMY_POLY_LABEL = "All"

        # Placeholder values; overridden from poly_editor after panzoom init
        polygons_mask           = np.zeros(sz[:2], dtype=np.int32)
        polygons_label_registry = {"0": DUMMY_POLY_LABEL}
        poly_label_to_weight    = {DUMMY_POLY_LABEL: 1.0}
        poly_id_to_name         = {}

        if display_width is not None:
            self.display_width = display_width
            self.display_height = int(sz[0] * display_width / sz[1])
        else:
            self.display_width = vs.raw_width
            self.display_height = vs.raw_height

        # RTSP stream resolution
        if rtsp_stream_width is not None:
            self.rtsp_w = rtsp_stream_width
            self.rtsp_h = int(self.display_height * rtsp_stream_width / self.display_width) & ~1  # H.264 needs even
        else:
            self.rtsp_w = self.display_width
            self.rtsp_h = self.display_height

        # Clip save resolution (sourced from raw frame for best quality)
        if video_clip_width is not None:
            self.clip_w = video_clip_width
            self.clip_h = round(vs.raw_height * video_clip_width / vs.raw_width)
        else:
            self.clip_w = self.display_width
            self.clip_h = self.display_height

        print(f'[sensor {sensorID}] Video clip width/height = ({self.clip_w},{self.clip_h})')

        # Load ALL partitions once for startup clip operations (prune + seed)
        _all_events_for_clips = None
        if saveVideoClips and not resetHistory and _total_evicted_events > 0:
            _all_events_for_clips = display_utils.load_events_csv(
                data_dir, on_bad_lines='skip').values.tolist()

        if saveVideoClips and not resetHistory:
            prune_unreferenced_clips_once(
                clips_dir, _all_events_for_clips or documentEventsList, colNames)

        clip_len_frames = int(partial_clip_time * outFPS)

        run_start_frame = 1 if resetHistory else int(frameID) + 1

        clip_writer = None
        if saveVideoClips:
            clip_writer = PartialClipWriter(
                clips_dir=clips_dir,
                fps=outFPS,
                frame_size=(self.clip_w, self.clip_h),
                clip_len_frames=clip_len_frames,
                fourcc=best_mp4_fourcc(),
                queue_size=max(240, clip_len_frames * 2),
                run_start_frame=run_start_frame,
            )

        clip_gc = None
        if saveVideoClips and clip_writer is not None:
            clip_gc = ClipRetentionManager(
                clip_writer=clip_writer,
                stop_event=stop_event,
                scan_interval_sec=5.0,
                keep_last_n_clips=2,
                print_lock=print_lock,
            )
            clip_gc.seed_from_referenced_clips(
                _all_events_for_clips or documentEventsList, colNames)
        del _all_events_for_clips

        image_saver = AsyncCroppedImageSaver(queue_size=64)

        if send_RTSP_stream:
            vs.rtsp_stream = open_rtsp_stream(self.rtsp_w, self.rtsp_h, get_ip(), sensorID)
            streamer = rtsp_streamer.NonBlockingStreamer(vs.rtsp_stream, maxlen=3)

        print(f'[sensor {sensorID}] Raw width/height        = ({vs.raw_width},{vs.raw_height})')
        print(f'[sensor {sensorID}] Working width/height    = ({sz[1]},{sz[0]})')
        print(f'[sensor {sensorID}] Display width/height    = ({self.display_width},{self.display_height})')
        if send_RTSP_stream:
            print(f'[sensor {sensorID}] RTSP width/height    = ({self.rtsp_w},{self.rtsp_h})')

        # 1) full image size (rescaled working resolution)
        self.full_h, self.full_w = vs.frame_shape[:2]
        # Original resolution — polygon coords in polygons.json are saved in this space
        self.raw_w = vs.raw_width
        self.raw_h = vs.raw_height
        # Scale factors: working → raw (1.0 when no rescaling)
        self.sx = self.raw_w / self.full_w
        self.sy = self.raw_h / self.full_h
        self.area_scale = self.sx * self.sy

        # Pre-compute ReID dilation kernel (constant — no trackbar)
        if appearance_reid and reid_dilate_kernel:
            rdk = max(1, round(reid_dilate_kernel * self.full_w / self.raw_w))
            self._reid_dil_k = np.ones((rdk, rdk), np.uint8)
        else:
            self._reid_dil_k = None

        # Load persisted UI state (polygon visibility, etc.) — per-sensor
        self._ui_state_path = os.path.join(data_dir, "ui_state.json")
        _ui = {}
        if os.path.exists(self._ui_state_path):
            try:
                with open(self._ui_state_path, 'r') as f:
                    _ui = json.load(f)
            except Exception:
                pass
        self.show_polygons = _ui.get("show_polygons", True)
        self._ui_reid = _ui.get("appearance_reid", None)       # None = use config default
        self._ui_metadata = _ui.get("bb_details", None)         # None = use default (True)
        self._ui_explain_anomaly = _ui.get("explain_anomaly", False)

        def _save_ui_state():
            try:
                with open(self._ui_state_path, 'w') as f:
                    json.dump({
                        "show_polygons": self.show_polygons,
                        "appearance_reid": self._ui_reid,
                        "bb_details": self._ui_metadata,
                        "explain_anomaly": self._ui_explain_anomaly,
                    }, f)
            except Exception:
                pass
        self._save_ui_state = _save_ui_state

        # 2) create a single pan/zoom "controller"
        self.panzoom = PanZoomProcessor(self.full_w, self.full_h, ignores_areas_file_path, display_for_user)
        if self._ui_metadata is not None:
            self.panzoom.display_meta_data = self._ui_metadata
        self._trail_color_assigned = {}  # objectID -> (polygon, color)
        self._trail_color_reserved = {}  # chain_id -> (polygon, color) — held for ReID gallery events
        self._trail_color_next = 0       # rotating index into _TRAIL_PALETTE for new objects
        # 12 colours chosen for maximum perceptual separation.
        # Assignment uses CIE-LAB distance to avoid similar colours
        # appearing simultaneously in the same polygon.
        self._trail_palette = [
            (255, 0, 255),    #  0 magenta
            (0, 255, 0),      #  1 green
            (0, 165, 255),    #  2 orange
            (255, 0, 0),      #  3 blue
            (0, 255, 255),    #  4 yellow
            (128, 0, 128),    #  5 purple
            (255, 255, 0),    #  6 cyan
            (147, 20, 255),   #  7 pink
            (255, 191, 0),    #  8 deep sky blue
            (255, 255, 255),  #  9 white
            (200, 50, 50),    # 10 dark blue
            (0, 215, 255),    # 11 gold
        ]
        _bgr = np.array(self._trail_palette, dtype=np.uint8).reshape(1, -1, 3)
        _lab = cv.cvtColor(_bgr, cv.COLOR_BGR2LAB).reshape(-1, 3).astype(np.float32)
        self._trail_palette_lab = _lab
        self._palette_bgr_to_lab = {c: _lab[i] for i, c in enumerate(self._trail_palette)}

        if pan_zoom_mouse_listener:
            pan_zoom_listener_thread = threading.Thread(target=utils.pan_zoom_remote_listener,
                                                        args=(self.panzoom, stop_event), daemon=True)
            pan_zoom_listener_thread.start()

        # 3) Polygon editor (zone + ignore polygons, per-sensor data_dir)
        self.poly_editor = PolygonEditor(
            raw_w=self.raw_w, raw_h=self.raw_h,
            full_w=self.full_w, full_h=self.full_h,
            panzoom=self.panzoom,
        )
        self.poly_editor.load(data_dir)
        self.poly_editor.polygons_visible = self.show_polygons

        # Override placeholder polygon data from editor
        if per_polygon_proto_model:
            raw_mask = self.poly_editor.get_zone_mask()
            polygons_mask = raw_mask.astype(np.int32)
            polygons_label_registry = self.poly_editor.get_zone_label_registry()
            poly_label_to_weight = {
                p["label"]: p["weight"]
                for p in self.poly_editor.zone_polygons
            }
            if not polygons_label_registry:
                per_polygon_proto_model = False
                polygons_label_registry = {"0": DUMMY_POLY_LABEL}
                poly_label_to_weight    = {DUMMY_POLY_LABEL: 1.0}

        poly_id_to_name = {int(info["id"]): name
                           for name, info in polygons_label_registry.items()
                           if isinstance(info, dict) and "id" in info}

        # 4) hook mouse callback — panzoom + editor both receive events
        qtg.named_window(tracker_window_name)

        # Control panel sidebar (right of video frame)
        self.control_panel = ControlPanel(250, self.display_height, yolo_enabled=self.is_yolo_only) if showTrackerOutput else None
        self._composite = None  # lazy-init on first use
        _events_viewer_lock_path = os.path.join(resultsDir, "_events_viewer.lock")
        _events_viewer_ready_path = os.path.join(resultsDir, "_viewer_ready.flag")

        def _handle_panel_action(action):
            nonlocal save_all_events_flag, save_video_frame_count, max_frames_video_save
            nonlocal yolo_overlay_mode, record_all_non_background, display_fgmask
            nonlocal show_static_yolo_detections, show_more_controls
            nonlocal appearance_reid, show_explain_anomaly
            if action == 'toggle_reid':
                appearance_reid = not appearance_reid
                ct.appearance_reid = appearance_reid
                self._ui_reid = appearance_reid
                self._save_ui_state()
                print(f"Appearance Re-ID: {'ON' if appearance_reid else 'OFF'}")
            elif action == 'toggle_explain_anomaly':
                show_explain_anomaly = not show_explain_anomaly
                self._ui_explain_anomaly = show_explain_anomaly
                self._save_ui_state()
            elif action == 'toggle_metadata':
                self.panzoom.display_meta_data = not self.panzoom.display_meta_data
                self._ui_metadata = self.panzoom.display_meta_data
                self._save_ui_state()
            elif action == 'toggle_polygons':
                self.show_polygons = not self.show_polygons
                self.poly_editor.polygons_visible = self.show_polygons
                self._save_ui_state()
            elif action == 'toggle_fgmask':
                display_fgmask = not display_fgmask
                if not display_fgmask:
                    cv.destroyWindow("fg mask")
            elif action == 'toggle_all_yolo':
                yolo_overlay_mode = (yolo_overlay_mode + 1) % 3
                print(f"YOLO overlay: {_YOLO_OVERLAY_MODE_NAMES[yolo_overlay_mode]}")
            elif action == 'toggle_save_all':
                record_all_non_background = not record_all_non_background
            elif action == 'save_clip':
                save_video_frame_count = max_frames_video_save
            elif action == 'open_events_viewer':
                import subprocess, sys
                if (_total_evicted_events + len(documentEventsList)) == 0:
                    if self.control_panel:
                        self.control_panel.show_message("No events yet", 3.0)
                else:
                    # Single-instance: try to acquire the same lock file eventsReview uses
                    import fcntl
                    _viewer_running = False
                    try:
                        _test_fd = os.open(_events_viewer_lock_path, os.O_CREAT | os.O_RDWR, 0o600)
                        fcntl.flock(_test_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                        # Lock acquired → no viewer running; release and launch
                        fcntl.flock(_test_fd, fcntl.LOCK_UN)
                        os.close(_test_fd)
                    except (OSError, IOError):
                        _viewer_running = True
                        try:
                            os.close(_test_fd)
                        except Exception:
                            pass
                    if _viewer_running:
                        # Read PID from lock file and raise its windows
                        try:
                            with open(_events_viewer_lock_path, 'r') as _f:
                                _viewer_pid = int(_f.read().strip())
                            _raise_pid_windows(_viewer_pid)
                        except Exception:
                            pass
                    else:
                        # Remove stale ready flag before launch
                        try:
                            os.remove(_events_viewer_ready_path)
                        except FileNotFoundError:
                            pass
                        if self.control_panel:
                            self.control_panel.show_message("Loading events viewer...", 120.0)
                        save_all_events_flag = True  # flush data to disk
                        subprocess.Popen(
                            [sys.executable, 'eventsReview.py', '--sensor', str(sensorID)],
                            cwd=os.path.dirname(os.path.abspath(__file__)))
            elif action == 'toggle_more_controls':
                show_more_controls = not show_more_controls
                _create_trackbars()
            elif action == 'toggle_help':
                self.poly_editor.help_visible = not self.poly_editor.help_visible

        def _mouse_cb(event, x, y, flags, _param=None):
            nonlocal _exit_confirm
            if _exit_confirm and event in (cv.EVENT_LBUTTONDOWN, cv.EVENT_RBUTTONDOWN, cv.EVENT_MBUTTONDOWN):
                _exit_confirm = False
                return
            # Route to control panel if click is in the sidebar region
            if self.control_panel is not None and x >= self.display_width:
                self.poly_editor.set_cursor_outside()
                action = self.control_panel.handle_mouse(event, x - self.display_width, y, flags)
                if action:
                    _handle_panel_action(action)
                return
            PanZoomProcessor.on_mouse(event, x, y, flags, self.panzoom)
            self.poly_editor.handle_mouse(event, x, y, flags)

        print(f'[sensor {sensorID}] Polygon editor ready  '
              f'— N=new zone  I=new ignore  H=show/hide help')

        saveClipMarginStartSec = 0
        saveClipMarginEndSec = 0

        saveClipMarginStart = int(saveClipMarginStartSec * outFPS)
        saveClipMarginEnd = int(saveClipMarginEndSec * outFPS)

        with open(frame_shape_filename, "wb") as f:
            # Store raw (capture) resolution so labelEvents.py can correctly
            # map raw-resolution CSV coords (cX, cY) to display pixel space.
            pickle.dump((self.raw_h, self.raw_w), f)

        time.sleep(1)

        # Guard: the installed OpenCV may be built without CUDA support even
        # though mog2_useGPU is enabled. Probe for an actual CUDA device and
        # fall back to the CPU MOG2 path instead of crashing in cuda_GpuMat.
        if useGPU:
            try:
                _cuda_devices = cv.cuda.getCudaEnabledDeviceCount()
            except (cv.error, AttributeError):
                _cuda_devices = 0
            if _cuda_devices < 1:
                print(f'[sensor {sensorID}] [WARNING] mog2_useGPU is enabled but this '
                      f'OpenCV build has no CUDA support — falling back to CPU MOG2.')
                useGPU = False

        if useGPU:
            # print('Use GPU for mog2')
            npMat1 = np.random.randint(0, 255, size=sz).astype(np.uint8)
            cuMat = cv.cuda_GpuMat(npMat1)

            npMat2 = np.random.randint(0, 255, size=sz2).astype(np.uint8)
            cuMatFg = cv.cuda_GpuMat(npMat2)

            # Applying erode and dilate filter with cuda does not improve perfomance time. and it seems to degrade
            # the morphlogical operations. So we use the CPU for that.

        historyLength = int(bgHistoryLengthSec * outFPS)  # Frames
        max_frames_video_save = videoSaveLength * 60 * outFPS  # frames

        frame, _, _ = vs.frame_queue.get()
        self.background_image = frame

        # Auto-detect thermal camera and adapt CLIP prompts
        if clip_classification and clip_classifier is not None:
            clip_classifier.adapt_to_frame(frame)

        save_all_events_flag = False
        _save_display_until = 0.0
        boundingBoxs = {}

        ADD_RADIUS = novelty_add_radius
        ALERT_SCORE = 0.3  # must be in (0, 1)

        TAU = ADD_RADIUS / (-np.log(1.0 - 0.2))  # tau=4.5, decoupled from ALERT_SCORE so gap noise stays below threshold

        plotter = PlotterClient(
            data_dir=data_dir,
            eventlog_dir=data_dir,
            bucket_events=10,
            alert_score=ALERT_SCORE,
            refresh_ms=1000,
        )

        self.panzoom.on_left_click = on_polygon_left_click(
            plotter=plotter,
            polygons_mask=polygons_mask,
            poly_id_to_name=poly_id_to_name,
            sx=self.sx, sy=self.sy,
        )

        noveltyObj_ended = proto_model.ProtoObject(
            Features=noveltyFeatures,
            FeatureLabels=noveltyFeaturesLabels,
            ColNames=colNames,
            RollingHistoryLengthHours=nov_win_time,
            Type='novelties_ended',
            per_class_model=per_class_model,
            per_polygon_model=per_polygon_proto_model,
            poly_label_to_weight=poly_label_to_weight,
            max_protos=50000,
            add_radius=ADD_RADIUS,
            tau=TAU,
            rebuild_every=50,
            alert_threshold=ALERT_SCORE,
        )

        noveltyObj_live = proto_model.ProtoObject(
            Features=noveltyFeatures,
            FeatureLabels=noveltyFeaturesLabels,
            ColNames=colNames,
            RollingHistoryLengthHours=nov_win_time,
            Type='novelties_live',
            per_class_model=per_class_model,
            per_polygon_model=per_polygon_proto_model,
            poly_label_to_weight=poly_label_to_weight,
            max_protos=50000,
            add_radius=ADD_RADIUS,
            tau=TAU,
            rebuild_every=50,
            alert_threshold=ALERT_SCORE,
        )

        if not resetHistory:
            try:
                if os.path.exists(proto_live_path):
                    noveltyObj_live.load_state(proto_live_path)
                    noveltyObj_live.warm_start()

                if os.path.exists(proto_end_path):
                    noveltyObj_ended.load_state(proto_end_path)
                    noveltyObj_ended.warm_start()

                print(f"[PROTO] loaded saved state (sensor {sensorID})")
            except Exception as e:
                print(f"[PROTO][WARN] load failed: {e}")

        # MOG2 history - https://answers.opencv.org/question/105374/python-cv2backgroundsubtractormog2-history-parameter-doesnt-work/

        # Remove shadows from fgmask. When the "detect shadows" parameter is set to false, shadows are merged
        # with the foreground objects. This results in inaccurate bounding boxes, especially noticeable in the
        # day channels compared to the thermal channel. To address this issue, we set the "detect shadows"
        # parameter to true and eliminate the shadow values (127-->0) later in the code.

        if useGPU and not calibrate_mog2:
            fgbg = cv.cuda.createBackgroundSubtractorMOG2(history=historyLength,
                                                          detectShadows=mog2_detect_shadows,
                                                          varThreshold=varThreshold)
            # without the following, close to noise level area can create false alarms in the cpu

        else:

            fgbg = cv.createBackgroundSubtractorMOG2(history=historyLength,
                                                     detectShadows=mog2_detect_shadows,
                                                     varThreshold=varThreshold)

        minVar = min_pixel_std ** 2
        fgbg.setVarMax(np.inf)
        fgbg.setVarMin(minVar)

        fps = deque(maxlen=outFPS * 3)

        fps_max = deque(maxlen=outFPS * 3)

        # yolo_inference_freq controls YOLO inference cadence (yolo_only only)
        # and the MOG2 background-image refresh cadence (both modes).
        yolo_inference_freq = self._effective_yolo_freq
        # In yolo-only mode, accept all dets that pass the StationarityFilter
        # (the filter is the upstream motion gate, so double-filtering via
        # track_static_yolo_detections=False would drop everything).
        track_static_yolo_detections = self.is_yolo_only
        show_static_yolo_detections = False

        # StationarityFilter operates in raw pixels (config values, bboxes,
        # frame_w/h, edge_px, reported speeds). YOLO's working-coord output is
        # scaled up to raw at the call site below; edge_px is compared against
        # raw frame dims and raw bboxes inside the filter.
        #
        # The filter is stepped only on YOLO-active frames, so any *_sec config
        # value that maps to a frame count (max_miss, max_flip, base_flip,
        # median_window, speed_smooth) is converted via the effective filter
        # rate eff_fps = outFPS / yolo_freq. That way the real-time meaning of
        # each *_sec value is independent of yolo_inference_frequency.
        if self.is_yolo_only:
            sf_cfg = self._stationarity_cfg
            yolo_freq = self._effective_yolo_freq
            eff_fps = max(1.0, float(outFPS) / yolo_freq)
            edge_px_raw = float(sf_cfg.get("edge_px", 8.0))
            speed_thr_raw = float(sf_cfg.get("max_stationary_speed_px_per_sec", 2.0))
            median_window_sec = float(sf_cfg.get("median_window_sec", 1.0))
            tol_px_raw = speed_thr_raw * median_window_sec
            base_flip_frames = max(1, int(round(float(sf_cfg.get("base_flip_sec", 1.0)) * eff_fps)))
            max_flip_frames = max(base_flip_frames,
                                  int(round(float(sf_cfg.get("max_flip_sec", 3.0)) * eff_fps)))
            speed_smooth_frames = max(1, int(round(float(sf_cfg.get("speed_smooth_sec", 5.0)) * eff_fps)))
            self.stat_filter = StationarityFilter(
                median_window_frames=max(1, int(round(median_window_sec * eff_fps))),
                max_misses=max(1, int(round(float(sf_cfg.get("max_miss_sec", 60.0)) * eff_fps))),
                tol_px=tol_px_raw,
                base_flip_frames=base_flip_frames,
                max_flip_frames=max_flip_frames,
                frame_w=self.raw_w,
                frame_h=self.raw_h,
                edge_px=edge_px_raw,
                window_sec=median_window_sec,
                speed_smooth_frames=speed_smooth_frames,
                match_iou=float(sf_cfg.get("match_iou", 0.5)),
                always_moving_classes=tuple(int(c) for c in sf_cfg.get("always_moving_classes", ())),
            )
            print(f'[sensor {sensorID}] stationarity_filter (raw-coord): '
                  f'raw={self.raw_w}x{self.raw_h}px edge_px={edge_px_raw:.2f} '
                  f'speed_thr={speed_thr_raw:.2f}px/s tol_px={tol_px_raw:.2f} '
                  f'yolo_freq={yolo_freq} eff_fps={eff_fps:.2f}')

        yolo_overlay_mode = 0
        show_more_controls = False
        show_explain_anomaly = self._ui_explain_anomaly

        max_end_event_with_yolo = max_end_event_with_yolo * outFPS

        # Apply persisted UI overrides
        if self._ui_reid is not None:
            appearance_reid = self._ui_reid

        ct = CentroidTracker(nextObjectID=nextObjectID, maxDisappearedTime=maxDisappearedTime, maxDistance=maxDistance,
                             minLifeTime=minLifeTimeToReportSec,
                             maxNewDetections=maxNewDetections,
                             tensorrt_model=trt, image_classification=fusion_classification or clip_classification,
                             minTimeToStartInference=minTimeToStartInference,
                             featuresLabels=[noveltyFeaturesLabels],
                             inferenceFrequency=inferenceFrequency,
                             maxClipLengthMin=max_event_length, majorityVoting=majorityVoting,
                             width=vs.raw_width,
                             height=vs.raw_height,
                             IoU_dist_alpha_blend=IoU_dist_alpha_blend, fps=outFPS, ocsort_tracker=ocsort_tracker,
                             yolo_inference_freq=yolo_inference_freq,
                             track_static_yolo_detections=track_static_yolo_detections,
                             yolo_class_to_label=yolo_class_to_label, yolo_label_to_class=yolo_label_to_class,
                             max_end_event_with_yolo=max_end_event_with_yolo, use_gpu=useGPU,
                             dilateKernelSize=dilate_kernel,
                             polygons_mask=polygons_mask, polygons_label_registry=polygons_label_registry,
                             use_polygons=per_polygon_proto_model,
                             fusion=fusion_data,
                             clip=clip_classifier,
                             dinov2=dino_extractor,
                             appearance_reid=appearance_reid,
                             reid_max_reappear_time=reid_max_reappear_time,
                             reid_cosine_threshold=reid_cosine_threshold,
                             reid_min_inference_frames=reid_min_inference_frames,
                             reid_cosine_threshold_per_class=reid_cosine_threshold_per_class,
                             reid_debug_log=reid_debug_log,
                             tracking_debug_log=tracking_debug_log,
                             ghost_time=(self._effective_yolo_freq if self.is_yolo_only else 1),
                             min_dim_width=min_dim_width, min_dim_height=min_dim_height,
                             max_dim=max_dim,
                             )

        documentEventsChunkCounter = 0
        documentEventsChunkSize = 10
        # _partition_idx, _total_evicted_events/vf set in resume/reset block
        _reid_pending_docs = {}  # {event_id: saved doc data} for deferred originator documentation
        _reid_live_events = {}   # {chain_id: live re-ID event state} for live scoring
        _reid_live_display = {}  # {active_track_id: display data} for render loop takeover
        _reid_debug_chains_to_clean = set()  # discarded chain ids whose reid_debug rows need pruning

        save_video_frame_count = 0

        start_train_counter = outFPS + 1

        FPS = 0
        FPS_max = 0
        FPS_max_mean = 0

        if not self.is_yolo_only:
            trackbars['yolo_conf'] = False

        _trackbars_ready = [False]  # list so the closure can mutate it

        def _on_trackbar_change(_val):
            if not _trackbars_ready[0]:
                return
            try:
                vals = {}
                if trackbars.get('mog2_min_gauss') and not self.is_yolo_only:
                    vals['min_pixel_std'] = cv.getTrackbarPos('MOG2 min gaussian width', tracker_window_name)
                if trackbars.get('dilate_kernel') and not self.is_yolo_only:
                    vals['dilate_kernel'] = cv.getTrackbarPos('Dilate Kernel', tracker_window_name)
                if show_more_controls:
                    if trackbars.get('novelty_history'):
                        vals['nov_win_time'] = cv.getTrackbarPos('Nov. history [H]', tracker_window_name)
                    if trackbars.get('vmd_conf'):
                        vals['vmd_conf'] = cv.getTrackbarPos('VMD conf', tracker_window_name)
                    if trackbars.get('frame_avg'):
                        vals['frame_avg'] = cv.getTrackbarPos('Frame Avg', tracker_window_name)
                if trackbars.get('yolo_conf'):
                    vals['yolo_conf'] = cv.getTrackbarPos('YOLO conf', tracker_window_name)
                save_trackbars_to_config(_config_path, sensorID, vals)
            except cv.error:
                pass

        def _create_trackbars():
            """Create trackbars on the tracker window based on current visibility."""
            _trackbars_ready[0] = False
            cv.destroyWindow(tracker_window_name)
            qtg.named_window(tracker_window_name)
            cv.setMouseCallback(tracker_window_name, _mouse_cb)

            # Always-visible trackbars (MOG2 min-gauss + dilate kernel are MOG2-only;
            # skip them in yolo_only mode where those parameters are unused).
            if trackbars.get('mog2_min_gauss') and not self.is_yolo_only:
                cv.createTrackbar('MOG2 min gaussian width', tracker_window_name,
                                  min_pixel_std, 100, _on_trackbar_change)
            if trackbars.get('dilate_kernel') and not self.is_yolo_only:
                cv.createTrackbar('Dilate Kernel', tracker_window_name,
                                  dilate_kernel, 101, _on_trackbar_change)
            if trackbars.get('yolo_conf'):
                cv.createTrackbar('YOLO conf', tracker_window_name,
                                  int(yolo_conf) if yolo_conf >= 1 else int(yolo_conf * 100), 100, _on_trackbar_change)
            # "More Controls" trackbars — only when expanded
            if show_more_controls:
                if trackbars.get('frame_avg'):
                    cv.createTrackbar('Frame Avg', tracker_window_name,
                                      frame_avg, outFPS, _on_trackbar_change)
                if trackbars.get('novelty_history'):
                    cv.createTrackbar('Nov. history [H]', tracker_window_name,
                                      nov_win_time, 24 * 14, _on_trackbar_change)
                if trackbars.get('vmd_conf'):
                    cv.createTrackbar('VMD conf', tracker_window_name,
                                      int(vmd_th * 100), 100, _on_trackbar_change)

            _trackbars_ready[0] = True

        _create_trackbars()

        yolo_boxes = []
        static_yolo_objects = []
        all_yolo_detections = []
        infered_static_yolo_objects = []

        trackbar_last_update_time = time.time()

        calibrate_mog2_thresholds = False
        if calibrate_mog2:
            stable_mog_2_thresholds = False
            init_mog_2_calib = True
        else:
            stable_mog_2_thresholds = True
            init_mog_2_calib = False

        mog2_calibration_response_time = 0.5  # sec
        mog2_calibration_response_time_frames = int(mog2_calibration_response_time * outFPS)
        mog2_num_isolated_pixels = []
        isolated_pixels_history_list = []
        initial_min_pixel_std = 3

        startFrameTime = time.time()

        last_sent_keep_alive = time.time()

        # ------------------------------------------------------------
        # Live inference cache (per object) - inference every snapshot_sec
        # ------------------------------------------------------------
        live_if_cache = {}  # objectID -> dict

        # ------------------------------------------------------------
        # Live novelty "hold" requirement:
        # must be novel for N seconds worth of consecutive buckets
        # before we mark Is Novelty (live)=1, print once, and draw red bbox (novelty detection).
        # ------------------------------------------------------------
        live_novelty_hold_sec = minLifeTimeToReportSec  # <<< SET THIS (seconds). Example: 3.0
        live_novelty_buckets_required = max(1, int(np.ceil(live_novelty_hold_sec / float(snapshot_sec))))

        def _cache_get(obj_id: int):
            c = live_if_cache.get(obj_id)
            if c is None:
                c = {
                    # last inference bucket (per model)
                    "last_bucket_anom": None,

                    # last scores for display
                    "last_anom_score": np.nan,

                    # --- LIVE novelty gating (consecutive novel buckets) ---
                    "consec_live_anom_buckets": 0,
                    "last_live_anom_bucket": None,  # last bucket that was novel
                    "live_anom_active": False,  # used for bbox color (NOT sticky)
                    "had_live_novelty": False,  # did we EVER become live-anom-active during this event?
                    "printed_live_start": False,  # ensure console print happens once per event

                    # (old) prevent print spam
                    "last_print_bucket_anom": None,

                    # --- per-frame live novelty flag history (0/1) ---
                    "live_anom_frame_flags": [],
                    "live_score_frame_vals": [],  # one value per frame (float or NaN)
                    "live_explanation_texts": [],  # one string per frame

                    "last_live_bucket_alert": False,

                    # --- for per-event plotting (1 point per eventID) ---
                    "live_max_score": None,
                    "live_max_time": None,

                    "pending_live_alert_rows": [],

                    "plot_live_poly": None,
                    "plot_live_dt": None,
                    "plot_live_score": None,

                }

                live_if_cache[obj_id] = c
            return c

        def _normalize_row_for_model(row):
            """
            Keep your existing behavior:
            if Predicted Class == '' -> 'Unknown' and prob -> NaN
            """
            r = copy.copy(row)
            try:
                i_cls = colNames.index('Predicted Class')
                i_prob = colNames.index('Class Confidence')
                if r[i_cls] == '':
                    r[i_cls] = 'Unknown'
                    r[i_prob] = np.nan
            except Exception:
                pass
            return r

        _exit_confirm = False   # True after first ESC — waiting for confirmation

        # Main loop
        while True:

            # stop_event can be set here of in displayStitchedVideos.display_frames
            if stop_event.is_set() or vs.endOfFile:
                break

            if sendTrackingDataToEyestar:
                if time.time() - last_sent_keep_alive >= 0.1:
                    send_to_eyestar.send_tracking_data(
                        eyestar_multiprocessing_queue,
                        send_to_eyestar.DisplayMetaData(
                            display_meta_data=self.panzoom.display_meta_data,
                            crop_text=crop_text,
                            is_enable_sensor_actions=self.panzoom.is_enable_sensor_actions,
                            time_stamp=now.strftime("%d/%m/%Y, %H:%M:%S.%f")
                        )
                    )
                    last_sent_keep_alive = time.time()

            frameID += 1
            save_video_frame_count += 1

            # Handles global videos release objects
            if save_video_frame_count >= max_frames_video_save:
                # print(now.strftime("%m/%d/%Y, %H:%M:%S"), " Save out videos")
                save_video_frame_count = 0

                if writeRawVideos and rawVideoOut:            rawVideoOut.release()
                if writeDetectorVideos and detectorVideoOut:  detectorVideoOut.release()
                if writeUserVideos and userVideoOut:          userVideoOut.release()

                display_utils.switchVideosFiles(rawVideoPath_A, detectorVideoPath_A, userVideoPath_A,
                                          rawVideoPath_B, detectorVideoPath_B,
                                          userVideoPath_B)

                # mark for re-open on this iteration
                rawVideoOut = detectorVideoOut = userVideoOut = None

            # lazy-open only if missing
            if writeRawVideos and rawVideoOut is None:
                rawVideoOut = AsyncVideoWriter(
                    rawVideoPath_B, cv.VideoWriter_fourcc(*best_mp4_fourcc()), outFPS, (vs.raw_width, vs.raw_height), True, 180
                )
            if writeDetectorVideos and detectorVideoOut is None:
                _det_w = self.display_width + (self.control_panel.width if self.control_panel is not None else 0)
                detectorVideoOut = AsyncVideoWriter(
                    detectorVideoPath_B, cv.VideoWriter_fourcc(*best_mp4_fourcc()), outFPS,
                    (_det_w, self.display_height), True, 180
                )
            if writeUserVideos and userVideoOut is None:
                userVideoOut = AsyncVideoWriter(
                    userVideoPath_B, cv.VideoWriter_fourcc(*best_mp4_fourcc()), outFPS, (self.display_width, self.display_height),
                    True, 180
                )

            now = datetime.now()

            frame_buffer_size = vs.frame_queue.qsize()

            frame, ct.full_frame, frame_time = vs.frame_queue.get()

            # Signal end of file when working with video file
            if frame is None:
                break

            now = datetime.fromtimestamp(frame_time) if vs.is_file_source and frame_time > 0 else datetime.now()

            t0 = time.perf_counter()

            if saveVideoClips and clip_writer is not None:
                # Always source clips from the raw frame for maximum quality.
                raw_frame = ct.full_frame
                if raw_frame.shape[1] == self.clip_w and raw_frame.shape[0] == self.clip_h:
                    clip_frame = raw_frame
                else:
                    clip_frame = cv.resize(raw_frame, (self.clip_w, self.clip_h),
                                           interpolation=cv.INTER_LINEAR)
                # On clip-boundary frames, optionally hand the writer a full-resolution
                # copy so it can persist clip_NNNNNNNN.jpg next to the .mp4.
                # Cadence: every clip for the first RAW_JPG_DENSE_FIRST_N (bootstrap),
                # then approximately every hour to bound disk usage.
                is_clip_boundary = (
                    clip_len_frames > 0
                    and ((int(frameID) - run_start_frame) % clip_len_frames) == 0
                )
                raw_for_clip = None
                if is_clip_boundary:
                    upcoming_clip_idx = clip_writer.run_start_clip_index + (
                        (int(frameID) - run_start_frame) // clip_len_frames
                    )
                    RAW_JPG_DENSE_FIRST_N = 30
                    secs_per_clip = max(1.0, float(partial_clip_time))
                    hourly_step = max(1, int(round(3600.0 / secs_per_clip)))
                    if clip_writer.raw_jpg_count < RAW_JPG_DENSE_FIRST_N:
                        raw_for_clip = raw_frame
                    elif ((upcoming_clip_idx - RAW_JPG_DENSE_FIRST_N - 1) % hourly_step) == 0:
                        raw_for_clip = raw_frame
                clip_writer.push(frameID, clip_frame, raw_for_clip)

            # 1. Prepare tracker frame
            t1 = time.perf_counter()

            # pull out the crop from panzoom
            active_crop = self.panzoom.current_crop

            # call your existing process_frame using the panzoom crop.
            # INTER_LINEAR (not the default NEAREST) so zoomed-in views are smooth
            # instead of blocky — the upscale is sub-ms at this resolution.
            self.current_frame_display, crop_text = process_frame(
                ct.full_frame,
                active_crop,
                self.display_width,
                self.display_height,
                (self.full_w, self.full_h),
                interpolation=cv.INTER_LINEAR
            )

            # let panzoom know what it just drew
            self.panzoom.current_frame_display = self.current_frame_display

            # Live polygon mask refresh — apply any zone edits made this frame.
            # polygons_mask is at raw resolution; get_zone_mask() also returns raw resolution.
            if self.poly_editor.mask_dirty:
                raw_mask = self.poly_editor.get_zone_mask()
                np.copyto(polygons_mask, raw_mask.astype(np.int32))
                new_reg = self.poly_editor.get_zone_label_registry()
                polygons_label_registry.clear()
                polygons_label_registry.update(new_reg)
                new_id_to_name = {
                    int(info["id"]): name
                    for name, info in polygons_label_registry.items()
                    if isinstance(info, dict) and "id" in info
                }
                poly_id_to_name.clear()
                poly_id_to_name.update(new_id_to_name)
                # Enable polygon detection + proto splitting if zones now exist
                if new_reg and not ct.use_polygons:
                    ct.use_polygons = True
                    per_polygon_proto_model = True
                    noveltyObj_ended.per_polygon_model = True
                    noveltyObj_live.per_polygon_model = True
                    new_weights = {
                        p["label"]: p["weight"]
                        for p in self.poly_editor.zone_polygons
                    }
                    poly_label_to_weight.clear()
                    poly_label_to_weight.update(new_weights)
                self.poly_editor.mask_dirty = False

            t2 = time.perf_counter()

            # 2. Update video buffer
            # videoBuffer.update(frame.copy())

            # t2 = time.perf_counter()

            # 3. Copy user frame
            if process_user_frame:
                userFrame = self.current_frame_display.copy()
            t3 = time.perf_counter()

            # 4. Write raw video if enabled
            if writeRawVideos:
                rawVideoOut.write(ct.full_frame)
            t4 = time.perf_counter()

            # Print timings
            # print(f"[TIMING] Write frame to video clip: {(t1 - t0) * 1000:.2f} ms")
            # print(f"[TIMING] Pan/Zoom: {(t2 - t1) * 1000:.2f} ms")
            # print(f"[TIMING] Copy userFrame: {(t3 - t2) * 1000:.2f} ms")
            # print(f"[TIMING] Write raw video: {(t4 - t3) * 1000:.2f} ms")
            # print(f"[TIMING] Total time: {(t4 - t0) * 1000:.2f} ms")

            startProcessTime = time.time()

            # The highPass_image compensates for slow, low spatial frequency changes in contrast, mainly caused by
            # partial clouds. This effect is more significant in the day channel. A smaller kernel would increase the
            # compensation, but there is a risk of erasing targets.
            # blur_kernel = cv.getTrackbarPos('lowPass', tracker_window_name)
            # if blur_kernel > 0:
            #     frame_1C = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
            #     blurred_image = cv.blur(frame_1C, (blur_kernel, blur_kernel), 0)
            #     highPass_image = frame_1C.astype(np.int16) - blurred_image.astype(np.int16) + 128
            #     highPass_image = np.clip(highPass_image, 0, 255).astype(np.uint8)
            #     fgbg_input = highPass_image
            # else:
            #     fgbg_input = frame
            fgbg_input = frame

            try:
                _tb_novelty = cv.getTrackbarPos('Nov. history [H]', tracker_window_name) if (show_more_controls and trackbars.get('novelty_history')) else None
                _tb_frame_avg = cv.getTrackbarPos('Frame Avg', tracker_window_name) if (show_more_controls and trackbars.get('frame_avg')) else None
                _tb_min_pix = cv.getTrackbarPos('MOG2 min gaussian width', tracker_window_name) if (trackbars.get('mog2_min_gauss') and not self.is_yolo_only) else None
            except cv.error:
                # Window was closed externally
                stop_event.set()
                break

            if _tb_novelty is not None and _tb_novelty != noveltyRollingHistoryLength and (
                    time.time() - trackbar_last_update_time) > 5:
                noveltyRollingHistoryLength = _tb_novelty
                noveltyObj_ended.rolling_delta = timedelta(hours=noveltyRollingHistoryLength)
                noveltyObj_live.rolling_delta = timedelta(hours=noveltyRollingHistoryLength)
                trackbar_last_update_time = time.time()

            if _tb_frame_avg is not None and _tb_frame_avg != frame_avg:
                frame_avg = _tb_frame_avg
                vs.configure_ema(frame_avg)

            if _tb_min_pix is not None:
                new_min_pixel_std = _tb_min_pix
                if new_min_pixel_std != min_pixel_std:
                    min_pixel_std = new_min_pixel_std
                    minVar = min_pixel_std ** 2
                    if useGPU and stable_mog_2_thresholds:
                        fgbg = cv.cuda.createBackgroundSubtractorMOG2(
                            history=historyLength,
                            detectShadows=mog2_detect_shadows,
                            varThreshold=varThreshold,
                        )
                    else:
                        fgbg = cv.createBackgroundSubtractorMOG2(
                            history=historyLength,
                            detectShadows=mog2_detect_shadows,
                            varThreshold=varThreshold,
                        )

                # Set thresholds (must be set in both cases)
                fgbg.setVarMax(np.inf)
                fgbg.setVarMin(minVar)

            if self.is_yolo_only:
                fgmask = None
                if self.background_image is None:
                    self.background_image = frame.copy()
            elif useGPU and stable_mog_2_thresholds:
                cuMat.upload(fgbg_input)

                # fgbg.apply(cuMat, -1, cv.cuda.Stream_Null(), cuMatFg)
                stream = cv.cuda_Stream()
                fgbg.apply(cuMat, -1, stream, cuMatFg)
                if frameID % yolo_inference_freq == 0:
                    background_gpu = fgbg.getBackgroundImage(
                        stream)  # we get background image every few frames to reduce the load
                stream.waitForCompletion()

                if frameID % yolo_inference_freq == 0:
                    self.background_image = background_gpu.download()  # we get background image every few frames to reduce the load
                fgmask = cuMatFg.download()

            else:

                fgmask = fgbg.apply(fgbg_input, None, -1)
                if frameID % yolo_inference_freq == 0:
                    self.background_image = fgbg.getBackgroundImage()  # we get background image every few frames to reduce the load

            # for vmd conf calculation
            if calc_vmd_confidence and fgmask is not None:
                gray_frame = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
                background_gray = cv.cvtColor(self.background_image, cv.COLOR_BGR2GRAY)
                difference = gray_frame.astype(float) - background_gray.astype(float)
                foreground_difference = abs(np.where(fgmask > 0, difference, 0))

            # Remove shadows from fgmask for VIS videos. When the "detect shadows" parameter is set to false,
            # shadows are merged with the foreground objects. This results in inaccurate bounding boxes, especially
            # noticeable in the day channels compared to the thermal channel. To address this issue, we set the
            # "detect shadows" parameter to true and eliminate the shadow values (127-->0) for the VIS videos.
            if mog2_detect_shadows and fgmask is not None:
                fgmask[fgmask == 127] = 0

            _tp_mog2 = time.perf_counter()

            # ── Tracker skip under pressure ──────────────────────────────
            # When the buffer is building up, skip CC/detection/tracking/IF
            # for this frame.  MOG2 already ran so the background model
            # stays current.  Existing tracks survive via max_age tolerance.
            _skip_tracker = frame_buffer_size > 30 and frameID > 30

            _trail_time_acc = 0.0
            if _skip_tracker:
                # MOG2 ran (background model stays current).  Skip everything
                # else — CC, detection, tracking, IF, BB draw.  Set timing
                # markers to zeros so the CSV row is well-formed.
                _tp_morphcc = _tp_ignore = _tp_nms = _tp_tracker = _tp_mog2
                _tp_live_if = _tp_bb_draw = _tp_mog2
                ocsort_track_time = 0
                newEventsCount = 0
                rects = []
                _under_pressure = True
                endProcessTime = time.time()
                _tp_events = time.perf_counter()
                documentEventsListCount = _total_evicted_events + len(documentEventsList)

            if not _skip_tracker:

                if self.is_yolo_only:
                    fgmask_raw = None
                    fgmask_reid = None
                    vmd_boxes = []
                    isolated_pixel_count = 0
                    _tp_morphcc = _tp_ignore = time.perf_counter()
                else:
                    fgmask_raw = fgmask

                    # Instead of the erode before the dilate, we remove single-pixel noise after dilation to allow better connection of fragmented objects.
                    # This comes at the cost of slightly more noise—for example, when two isolated noise pixels are connected and mistakenly form an object.
                    # fgmask = cv.erode(fgmask, np.ones((3, 3), np.uint8), iterations=1)  # remove single pixels noise

                    # ------------------------------------------------------------
                    # 0) Get dilate-kernel size once
                    # ------------------------------------------------------------
                    if trackbars['dilate_kernel']:
                        # Trackbar value is in raw pixels; scale to working resolution
                        try:
                            dkernel_raw = cv.getTrackbarPos('Dilate Kernel', tracker_window_name)
                        except cv.error:
                            stop_event.set(); break
                        dkernel = max(1, round(dkernel_raw * self.full_w / self.raw_w))
                    else:
                        # Config value is in raw pixels; scale to working resolution
                        dkernel = max(1, round(dilate_kernel * self.full_w / self.raw_w))

                    if dkernel != getattr(self, "_dk_last", None):
                        self._dk_last = dkernel
                        self._dil_k = np.ones((dkernel, dkernel), np.uint8)  # cached kernel
                        self._dk2 = dkernel * dkernel  # cached area-thr

                    dk2 = self._dk2  # scalar int

                    # ------------------------------------------------------------
                    # 1a) Partial dilation for ReID (tight silhouette, from raw)
                    # ------------------------------------------------------------
                    if self._reid_dil_k is not None:
                        fgmask_reid = cv.dilate(fgmask_raw, self._reid_dil_k, iterations=1)
                    else:
                        fgmask_reid = None

                    # ------------------------------------------------------------
                    # 1b) Full dilation for detection (from raw, unchanged)
                    # ------------------------------------------------------------
                    fgmask = cv.dilate(fgmask, self._dil_k, iterations=1)

                    # Apply ignore mask BEFORE connected components so we never
                    # extract detections from ignored regions (saves CC + tracker work).
                    if self.poly_editor.ignore_polygons:
                        ign_mask = self.poly_editor.get_working_ignore_mask(fgmask.shape)
                        fgmask[ign_mask] = 0


                    # ------------------------------------------------------------
                    # 2) Connected components
                    # ------------------------------------------------------------
                    _, labels, stats, _ = cv.connectedComponentsWithStats(fgmask, 8, cv.CV_32S)
                    stats_obj = stats[1:]  # drop background

                    # ------------------------------------------------------------
                    # 3) Area filter & isolated-pixel counter
                    # ------------------------------------------------------------
                    areas = stats_obj[:, cv.CC_STAT_AREA]
                    big_msk = areas > dk2
                    isolated_pixel_count = int((~big_msk).sum())

                    stats_obj = stats_obj[big_msk]
                    areas = areas[big_msk]

                    if display_fgmask:
                        lut = np.zeros(labels.max() + 1, dtype=np.uint8)
                        lut[np.where(big_msk)[0] + 1] = 255
                        filtered_mask = lut[labels]
                        # Crop/resize on single-channel first, then convert to BGR (much cheaper)
                        mask_gray, _ = process_frame(
                            filtered_mask,
                            self.panzoom.current_crop,
                            self.display_width,
                            self.display_height,
                            (self.full_w, self.full_h),
                        )
                        mask_disp = cv.cvtColor(mask_gray, cv.COLOR_GRAY2BGR)
                        if self.show_polygons:
                            self.poly_editor.render_overlay(mask_disp)
                        cv.imshow("fg mask", mask_disp)

                    _tp_morphcc = time.perf_counter()

                    # ------------------------------------------------------------
                    # 4) Box corners / centroids
                    # ------------------------------------------------------------
                    x0 = stats_obj[:, cv.CC_STAT_LEFT]
                    y0 = stats_obj[:, cv.CC_STAT_TOP]
                    x1 = x0 + stats_obj[:, cv.CC_STAT_WIDTH]
                    y1 = y0 + stats_obj[:, cv.CC_STAT_HEIGHT]
                    xc = (x0 + x1) >> 1
                    yc = (y0 + y1) >> 1

                    # ------------------------------------------------------------
                    # 5) Ignore-polygon filter
                    # is_ignored_batch expects raw coords; convert centroids temporarily
                    # ------------------------------------------------------------
                    if self.poly_editor.ignore_polygons:
                        xc_raw = np.round(xc * self.sx).astype(np.int32) if self.sx != 1.0 else xc
                        yc_raw = np.round(yc * self.sy).astype(np.int32) if self.sy != 1.0 else yc
                        inside = self.poly_editor.is_ignored_batch(xc_raw, yc_raw)
                        keep = ~inside
                        x0, y0, x1, y1, areas = [a[keep] for a in (x0, y0, x1, y1, areas)]
                        xc = xc[keep]
                        yc = yc[keep]

                    # ------------------------------------------------------------
                    # 6) VMD confidence (optional)
                    # Uses working-resolution integral image — keep coords in working space
                    # ------------------------------------------------------------
                    if show_more_controls and trackbars.get('vmd_conf'):
                        try:
                            vmd_th = cv.getTrackbarPos('VMD conf', tracker_window_name) / 100
                        except cv.error:
                            stop_event.set(); break
                    if calc_vmd_confidence and x0.size:
                        ii = cv.integral(foreground_difference, sdepth=cv.CV_32F)
                        x0p, y0p, x1p, y1p = x0 + 1, y0 + 1, x1 + 1, y1 + 1  # +1 border
                        sums = ii[y1p, x1p] - ii[y0p, x1p] - ii[y1p, x0p] + ii[y0p, x0p]
                        vmd_conf = sums / areas
                        keep = vmd_conf >= vmd_th
                        x0, y0, x1, y1, areas, vmd_conf = [a[keep] for a in (x0, y0, x1, y1,
                                                                             areas, vmd_conf)]
                    else:
                        vmd_conf = np.ones_like(x0, dtype=np.float32)

                    # Scale working-resolution coords → raw (capture) resolution.
                    # Done after VMD confidence (which needs the working-res integral image).
                    if self.sx != 1.0 or self.sy != 1.0:
                        x0 = np.round(x0 * self.sx).astype(np.int32)
                        y0 = np.round(y0 * self.sy).astype(np.int32)
                        x1 = np.round(x1 * self.sx).astype(np.int32)
                        y1 = np.round(y1 * self.sy).astype(np.int32)
                        xc = np.round(xc * self.sx).astype(np.int32)
                        yc = np.round(yc * self.sy).astype(np.int32)
                        areas = np.round(areas * self.area_scale).astype(np.int32)

                    _tp_ignore = time.perf_counter()

                    # ------------------------------------------------------------
                    # 7) Build output array
                    # ------------------------------------------------------------
                    vmd_boxes = np.stack([
                        x0, y0, x1, y1,
                        np.full_like(x0, sensorID, dtype=np.int32),
                        areas.astype(np.int32, copy=False),
                        np.full_like(x0, -1, dtype=np.int32),
                        vmd_conf.astype(np.float32, copy=False),
                        np.zeros_like(x0, dtype=np.int32)
                    ], axis=1).tolist()
    
                if self.is_yolo_only and frameID % yolo_inference_freq == 0:
                    # Pin imgsz=640 + iou=0.45 to match yolo_scene_tuner.py exactly.
                    # Default Ultralytics iou=0.7 lets the TRT engine ship near-duplicate
                    # boxes that downstream NMS (and StationarityFilter) then has to handle.
                    if self.yolo_classes:
                        results = model(frame, verbose=False, conf=0.01, iou=0.45,
                                        imgsz=640, classes=self.yolo_classes)
                    else:
                        results = model(frame, verbose=False, conf=0.01, iou=0.45,
                                        imgsz=640)
                    boxes = results[0].boxes.xyxy.cpu().numpy()  # Bounding box coordinates in xyxy format
                    confidences = results[0].boxes.conf.cpu().numpy()  # Confidence scores
                    classes = results[0].boxes.cls.cpu().numpy().astype(int)  # Class IDs

                    try:
                        yolo_conf = cv.getTrackbarPos('YOLO conf', tracker_window_name) / 100
                    except cv.error:
                        stop_event.set(); break
                    yolo_boxes = []
                    all_yolo_detections = []  # for debug
                    # Filter yolo detections
                    for i, box in enumerate(boxes):
                        cls_id = classes[i]
                        # Filter yolo detections by confidence
                        conf = confidences[i]
                        # The cls_id > 7 guard is the legacy COCO 0-7 default; when an
                        # explicit yolo_classes whitelist is configured (yolo_only mode
                        # for boats etc.), the YOLO call already restricts via classes=.
                        if conf < yolo_conf or (self.yolo_classes is None and cls_id > 7):
                            continue
                        wx1, wy1, wx2, wy2 = map(int, box)
                        # Scale working → raw for the rest of the pipeline.
                        if self.sx != 1.0 or self.sy != 1.0:
                            x1, y1 = round(wx1 * self.sx), round(wy1 * self.sy)
                            x2, y2 = round(wx2 * self.sx), round(wy2 * self.sy)
                        else:
                            x1, y1, x2, y2 = wx1, wy1, wx2, wy2

                        all_yolo_detections.append([x1, y1, x2, y2, cls_id])

                        # Filter yolo detections by ignore polygons (raw coords)
                        x, y = int((x1 + x2) / 2), int((y1 + y2) / 2)
                        if self.poly_editor.is_ignored(x, y):
                            continue

                        # Add valid detection
                        tempArea = (x2 - x1) * (y2 - y1)
                        yolo_boxes.append([x1, y1, x2, y2, sensorID, tempArea, cls_id, conf, 1])

                    if self.is_yolo_only and self.stat_filter is not None:
                        if yolo_boxes:
                            yb_arr = np.array(yolo_boxes, dtype=float)
                            xyxy_raw = yb_arr[:, :4]
                            cls_arr = yb_arr[:, 6].astype(int)
                            confs_arr = yb_arr[:, 7].astype(np.float32)
                            # Mirror yolo_scene_tuner: drop near-duplicate dets the TRT
                            # engine ships above its built-in NMS threshold (greedy per-class
                            # IoU=0.5).
                            n_pre = len(yolo_boxes)
                            order = np.argsort(-confs_arr)
                            kept_idx: list[int] = []
                            for i in order:
                                bb_i = xyxy_raw[i].astype(float)
                                cls_i = int(cls_arr[i])
                                drop = False
                                for j in kept_idx:
                                    if int(cls_arr[j]) != cls_i:
                                        continue
                                    if _iou_xyxy(bb_i, xyxy_raw[j].astype(float)) >= 0.5:
                                        drop = True
                                        break
                                if not drop:
                                    kept_idx.append(int(i))
                            if len(kept_idx) != n_pre:
                                yolo_boxes = [yolo_boxes[i] for i in kept_idx]
                                xyxy_raw = xyxy_raw[kept_idx]
                                cls_arr = cls_arr[kept_idx]
                            slots = self.stat_filter.step(xyxy_raw, cls_arr)
                            kept_mask = [s is not None and s.bootstrapped and s.is_moving
                                         for s in slots]
                            yolo_boxes = [b for b, k in zip(yolo_boxes, kept_mask) if k]
                        else:
                            self.stat_filter.step(np.zeros((0, 4), dtype=float),
                                                  np.zeros((0,), dtype=int))

                    static_yolo_objects = infered_static_yolo_objects
                elif self.is_yolo_only:
                    # YOLO-skip frame: filter is only stepped on YOLO-active frames.
                    yolo_boxes = []
    
                if yolo_overlay_mode > 0 and self.stat_filter is not None:
                    for s in self.stat_filter.slots:
                        bx1, by1, bx2, by2 = (int(v) for v in s.bbox)
                        if s.bootstrapped:
                            mode_tag = "M" if s.is_moving else "S"
                            thr = self.stat_filter.flip_threshold(s)
                        else:
                            mode_tag = "?"
                            thr = 0
                        print(f"[slots frame={frameID}] sid={s.sid} "
                              f"mode={mode_tag} dwell={s.mode_dwell} "
                              f"flip={s.flip_evidence}/{thr} "
                              f"miss={s.misses} "
                              f"bbox=({bx1},{by1},{bx2},{by2}) "
                              f"size={bx2-bx1}x{by2-by1}")
                    self._render_tuner_overlay(self.current_frame_display, active_crop,
                                               draw_anchors=(yolo_overlay_mode == 1))
    
                if show_static_yolo_detections:
                    for bbox in static_yolo_objects:
                        cls_id = bbox[4]
                        predicted_label = yolo_class_to_label[cls_id]
                        color = label_to_color(predicted_label, color_data)
                        text = ['']
                        display_utils.drawBBonFrame(self.current_frame_display, self._raw_bbox_to_full(bbox), color, text,
                                              margin=0, crop=active_crop, display_width=self.display_width)
    
                max_width = self.raw_w
                max_height = self.raw_h
    
                # for bb in vmd_boxes:
                #     display_utils.drawBBonFrame(self.current_frame_display, bb[:5], (255, 255, 0), 'A', margin=0,
                #                           crop=active_crop, display_width=self.display_width)
    
                # detector_mode is single-source: mog2_only fills vmd_boxes only,
                # yolo_only fills yolo_boxes only — no merge/priority needed.
                yolo_iou_margin = 7
                rects = vmd_boxes + enlarged_boxes(yolo_boxes, yolo_iou_margin, max_width, max_height)
    
                _tp_nms = time.perf_counter()
    
                # Pass partially-dilated foreground mask for DINOv2 background masking
                # (tighter silhouette than detection mask, but connected enough to avoid holes)
                if fgmask_reid is not None:
                    ct.fgmask = fgmask_reid
                elif fgmask is not None:
                    ct.fgmask = fgmask
                else:
                    # yolo-only: full-frame white mask so ReID uses the entire YOLO crop.
                    if self._no_mask is None or self._no_mask.shape != frame.shape[:2]:
                        self._no_mask = np.full(frame.shape[:2], 255, dtype=np.uint8)
                    ct.fgmask = self._no_mask
                # Source for saved per-crop binary masks: ReID-tight silhouette when
                # available (tracker dilates the cropped patch by a small kernel to get
                # a "middle" mask). Falls back to raw MOG2 when ReID is disabled.
                # In yolo-only both are None; consumer in centroidtracker null-guards.
                ct.fgmask_crop = fgmask_reid if fgmask_reid is not None else fgmask_raw

                # update centroid tracker
                objects, lifeTime, area, boundingBoxs, centroidsMean, velocity, absVelocity, velocity_m1, instantaneous_velocitySTD, \
                    aspectRatio, deletedEventsIDs, events, newEventsCount, sensors, absStd, Std, pathLength, \
                    xAngle, yAngle, pathAngle, R, G, B, predictedLabels, predictedLabelsProbability, \
                    startFrame, \
                    objectID_path_history_final, \
                    bboxPath, \
                    absVelocity_path_history_final, \
                    vX_path_history_final, \
                    vY_path_history_final, \
                    instantaneous_velocitySTD_path_history_final, \
                    aspectRatio_path_history_final, \
                    stdX_path_history_final, \
                    stdY_path_history_final, \
                    absStd_path_history_final, \
                    lifeTime_path_history_final, \
                    sqrt_area_path_history_final, \
                    pathLength_path_history_final, \
                    timestamp_path_history_final, \
                    detectorMethod, detectorMethod_final, \
                    disappeared_vmd_boxes, infered_static_yolo_objects, \
                    predicted_boxes, \
                    ocsort_track_time, disappeared_ids, vmd_confs, \
                    vx_instantaneous, vy_instantaneous, class_history_final, clip_prompt_history_final, majority_class_history_final, majority_confidence_history_final, inference_frames_final, \
                    instantaneous_velocity_history_final, \
                    current_polygon, polygons_final, unique_polygons, clip_current_prompt, \
                    reid_chain_id_final, reid_chain_trails_final = ct.update(rects,
                                                                                 frame,
                                                                                 frameID,
                                                                                 frame_time, sensorID)
    
                _tp_tracker = time.perf_counter()

                # ──────────── ReID real-time alerts ────────────
                # Cheap mtime poll once per frame; rebuild caches on change.
                if alert_manager.maybe_reload():
                    _print_attended_reid_alerts("updated")
                if alert_manager.alerts and appearance_reid:
                    # Walk active tracks; only re-match when their view slots changed.
                    for _aid in list(boundingBoxs.keys()):
                        # Skip Background tracks — never run the matmul or even
                        # poll their state. Saves compute and prevents spurious
                        # matches against noise.
                        _cls_now = ct.label.get(_aid, ['', []])[0]
                        if _cls_now == 'Background':
                            continue
                        _storage = ct.object_features.get(_aid)
                        if _storage is None:
                            continue
                        _slots, _, _, _n_inf = _storage
                        if _n_inf < reid_min_inference_frames or not _slots:
                            continue
                        _cur_ver = ct.slot_version.get(_aid, 0)
                        if _cur_ver == _alert_last_match_ver.get(_aid, -1):
                            continue
                        _alert_last_match_ver[_aid] = _cur_ver
                        _hits = alert_manager.match(_slots, _n_inf)
                        if not _hits:
                            continue
                        _matched = _alert_matched.setdefault(_aid, {})
                        _ann = _alert_announced.setdefault(_aid, set())
                        for _ai, _score in _hits:
                            _meta = alert_manager.alerts[_ai]
                            _aid_str = _meta['alert_id']
                            _name = _meta['name']
                            _prev = _matched.get(_aid_str)
                            if _prev is None or _score > _prev['score']:
                                _matched[_aid_str] = {'name': _name, 'score': float(_score)}
                            if not _meta['silenced'] and _aid_str not in _ann:
                                _ann.add(_aid_str)
                                print(f"{_ALERT_ANSI_ORANGE}[REID ALERT] sensor={sensorID} obj={_aid} "
                                      f"alert='{_name}' score={_score:.3f}{_ALERT_ANSI_RESET}")

                if (frameID > 30 and not calibrate_mog2_thresholds and not stable_mog_2_thresholds
                        and init_mog_2_calib and not self.is_yolo_only):
                    calibrate_mog2_thresholds = True
                    # cv.setTrackbarPos('MOG2 min gaussian width', tracker_window_name, 5)

                if calibrate_mog2_thresholds and not self.is_yolo_only:
                    # Perform calibration every few frames
                    if frameID % mog2_calibration_response_time_frames == 0 and calibrate_mog2_thresholds:
                        calibrate_mog2_thresholds, stable_mog_2_thresholds, initial_min_pixel_std = utils.update_mog2_calibration(
                            tracker_window_name, frameID, mog2_num_isolated_pixels, mog2_calibration_response_time_frames,
                            isolated_pixels_history_list, calibrate_mog2_thresholds,
                            initial_min_pixel_std
                        )
                        mog2_num_isolated_pixels = []
    
                    # Calculate isolated pixels
                    mog2_num_isolated_pixels.append(isolated_pixel_count)
    
                # ------------------------------------------------------------
                # Live events: infer every snapshot_sec per object + cache score + cache rows for later training
                # ------------------------------------------------------------
                oldest_live_startFrame = None
    
                # Live events: skip expensive buildEventRow when bucket hasn't changed.
                # lifeTime and startFrame are already computed by the tracker update.
                for objectID in boundingBoxs.keys():
    
                    eventTimeLength = float(lifeTime[objectID])
                    obj_startFrame = ct.startFrame[objectID]
    
                    if oldest_live_startFrame is None:
                        oldest_live_startFrame = obj_startFrame
                    else:
                        oldest_live_startFrame = min(oldest_live_startFrame, obj_startFrame)
    
                    c = _cache_get(int(objectID))
    
                    # Decide current bucket by lifetime (seconds)
                    bucket = int(eventTimeLength // snapshot_sec)
    
                    # Check if model needs a new bucket — only then
                    # pay the cost of buildEventRow.
                    need_anom = (eventTimeLength >= minLifeTimeToReportSec
                                 and c["last_bucket_anom"] != bucket)

                    if need_anom:
                        event_row_live = ct.buildEventRow(objectID, now=now)
    
                    # -------------------------
                    # NOVELTIES: infer every bucket once
                    # -------------------------
                    if eventTimeLength >= minLifeTimeToReportSec:
                        if need_anom:
                            c["last_bucket_anom"] = bucket
    
                            row_for_anom = _normalize_row_for_model(event_row_live)
    
                            noveltyScore_live, liveEvent_alert = noveltyObj_live.predict(row_for_anom, update_model=False)
                            row_for_anom[scoreCol] = noveltyScore_live
    
                            # track max live score across the whole event
                            try:
                                s = float(noveltyScore_live)
                                if np.isfinite(s):
                                    if (c["live_max_score"] is None) or (s > c["live_max_score"]):
                                        c["live_max_score"] = s
                                        c["live_max_time"] = now
                            except Exception:
                                pass
    
                            # store ONLY alerted buckets for training at event end
                            if liveEvent_alert:
                                c["pending_live_alert_rows"].append(row_for_anom)
    
                            c["last_live_bucket_alert"] = bool(liveEvent_alert)
    
                            # cache explanation for overlay display
                            if liveEvent_alert:
                                _expl = noveltyObj_live.explain(row_for_anom, noveltyScore_live, liveEvent_alert)
                                c["last_explanation"] = _expl.text
                            else:
                                c["last_explanation"] = ""
    
                            c["last_anom_score"] = noveltyScore_live
    
                            # ------------------------------------------------------------
                            # LIVE novelty gating:
                            # require consecutive novel buckets totaling > live_novelty_hold_sec
                            # ------------------------------------------------------------
                            is_bucket_anom = liveEvent_alert
    
                            if is_bucket_anom:
                                # must be consecutive bucket indices
                                if (c["last_live_anom_bucket"] is None) or (bucket == c["last_live_anom_bucket"] + 1):
                                    c["consec_live_anom_buckets"] += 1
                                else:
                                    c["consec_live_anom_buckets"] = 1
    
                                c["last_live_anom_bucket"] = bucket
                            else:
                                # reset if not novel
                                c["consec_live_anom_buckets"] = 0
                                c["last_live_anom_bucket"] = None
                                c["live_anom_active"] = False  # stop red bbox immediately
    
                            # becomes "active" only if meets hold AND current bucket is novel
                            live_active_now = is_bucket_anom and (
                                    c["consec_live_anom_buckets"] >= live_novelty_buckets_required)
    
                            # transition: inactive -> active (print once)
                            if live_active_now and (not c["live_anom_active"]):
                                c["live_anom_active"] = True
                                c["had_live_novelty"] = True
    
                                if not c["printed_live_start"]:
                                    c["printed_live_start"] = True
    
                                    nowStr = now.strftime("%d/%m/%Y, %H:%M:%S")
                                    sp = event_row_live[
                                        colNames.index('start_polygon')] if 'start_polygon' in colNames else None
                                    ep = event_row_live[
                                        colNames.index('end_polygon')] if 'end_polygon' in colNames else None
    
                                    sp_cmp = "None" if sp is None else str(sp).strip()
                                    ep_cmp = "None" if ep is None else str(ep).strip()
                                    poly_txt = f"{sp_cmp}" if sp_cmp == ep_cmp else f"{sp_cmp} --> {ep_cmp}"
    
                                    pred_cls = row_for_anom[
                                        colNames.index('Predicted Class')] if 'Predicted Class' in colNames else ''
    
                                    # --- store EXACT keys used for console (so plots can match console) ---
                                    c["plot_live_poly"] = ep_cmp  # end polygon name only
                                    c["plot_live_dt"] = nowStr  # time of the LIVE print
                                    c["plot_live_score"] = float(noveltyScore_live) if np.isfinite(noveltyScore_live) else None
    
    
                            elif (not live_active_now) and c["live_anom_active"]:
                                # active -> inactive: stop red bbox (no print)
                                c["live_anom_active"] = False
    
                    # ------------------------------------------------------------
                    # Per-frame live novelty flag (even BEFORE hold/alert):
                    # Mark 1 on this frame if alert was set
                    # ------------------------------------------------------------
                    if eventTimeLength >= minLifeTimeToReportSec:
                        _flag = 1 if c.get("last_live_bucket_alert", False) else 0
                        c["live_anom_frame_flags"].append(_flag)
    
                        # --- per-frame live score (use last computed live score) ---
                        s = c.get("last_anom_score", np.nan)
                        try:
                            s = float(s)
                        except Exception:
                            s = np.nan
                        c["live_score_frame_vals"].append(s)

                        # --- per-frame explanation text ---
                        c["live_explanation_texts"].append(c.get("last_explanation", ""))

                _tp_live_if = time.perf_counter()

                # Track chains that flushed/discarded this frame so the events
                # loop below can retroactively flush deferred parts created in
                # the same frame the chain expired (orphan-path last-part case).
                _chains_flushed_this_frame = set()
                _chains_discarded_this_frame = set()

                # ------------------------------------------------------------
                # Live re-ID events: create on new chain, score each snapshot
                # ------------------------------------------------------------
                if appearance_reid:
                    # Handle new chain formations
                    for _nc in ct._new_reid_chains:
                        _chain_id = _nc['chain_id']
                        _gentry = _nc['gallery_entry']
                        if _nc['is_new_chain']:
                            # New chain formed — create live re-ID event
                            _reid_eid = _nc['reid_event_id']
                            # Use chain_id as key in the live re-ID event cache
                            # Collect clip IDs covering the chain's full frame range
                            _start_f = _gentry.get('start_frame', frameID)
                            _held_clips = []
                            if clip_writer is not None:
                                _held_clips = clip_writer.get_clip_ids_for_range(
                                    int(_start_f) - saveClipMarginStart, frameID + saveClipMarginEnd)
                            if clip_gc is not None and _held_clips:
                                clip_gc.add_references(_held_clips)

                            _reid_live_events[_chain_id] = {
                                'reid_event_id': _reid_eid,
                                'chain_id': _chain_id,
                                'class_counter': dict(_gentry.get('class_counter', {})),
                                'features_avg': _gentry.get('features_avg'),
                                'features_count': _gentry.get('features_count', 0),
                                'start_time': _gentry.get('start_time', frame_time),
                                'start_frame': _gentry.get('start_frame', frameID),
                                'start_cx': _gentry.get('start_cx', 0),
                                'start_cy': _gentry.get('start_cy', 0),
                                'start_polygon': _gentry.get('start_polygon'),
                                'total_path_length': _gentry.get('total_path_length', 0),
                                'n_inference_frames': _gentry.get('n_inference_frames', 0),
                                'held_clip_ids': _held_clips,
                                'active_track_id': _nc['new_track_id'],
                                'last_bucket': -1,
                                'live_anom_active': False,
                                'had_live_novelty': False,
                                'consec_anom_buckets': 0,
                                'last_anom_bucket': None,
                                'last_score': np.nan,
                                'last_explanation': '',
                                'printed_start': False,
                                # Per-frame tracking (keyed by frameID)
                                'frame_scores': {},   # {frameID: score}
                                'frame_alerts': {},   # {frameID: 0/1}
                                'frame_explanations': {},  # {frameID: text}
                            }
                            # Originator stays deferred — will be documented
                            # when the aggregator ends (if it passes threshold)
                        else:
                            # Chain grows — replace accumulated data with gallery's
                            # cumulative values (gallery already includes all prior parts)
                            if _chain_id in _reid_live_events:
                                _rle = _reid_live_events[_chain_id]
                                _gc = _gentry.get('class_counter', {})
                                if _gc:
                                    _rle['class_counter'] = dict(_gc)
                                _gf = _gentry.get('features_avg')
                                _gn = _gentry.get('features_count', 0)
                                if _gf is not None and _gn > 0:
                                    _rle['features_avg'] = np.array(_gf)
                                    _rle['features_count'] = _gn
                                _rle['total_path_length'] = _gentry.get('total_path_length', 0)
                                _rle['n_inference_frames'] = _gentry.get('n_inference_frames', 0)
                                _rle['active_track_id'] = _nc['new_track_id']
                                # Consumed part stays deferred — will be documented
                                # when the aggregator ends (if it passes threshold)
                                # Extend held clips to cover new part's frame range
                                if clip_writer is not None:
                                    _new_clips = clip_writer.get_clip_ids_for_range(
                                        int(_rle['start_frame']) - saveClipMarginStart,
                                        frameID + saveClipMarginEnd)
                                    _added = set(_new_clips) - set(_rle['held_clip_ids'])
                                    if _added and clip_gc is not None:
                                        clip_gc.add_references(list(_added))
                                    _rle['held_clip_ids'] = list(set(_rle['held_clip_ids']) | set(_new_clips))

                    # Score each live re-ID event
                    _reid_live_display.clear()
                    for _chain_id, _rle in list(_reid_live_events.items()):
                        _active_id = _rle['active_track_id']
                        # Check if active track still exists
                        if _active_id not in boundingBoxs:
                            continue

                        # Combine chain's accumulated counter with current track's classes
                        from collections import Counter as _Ctr
                        _cur_cls = list(ct.class_history.get(_active_id, []))
                        _combined_counter = _Ctr(_rle['class_counter'])
                        _combined_counter.update(_cur_cls)
                        _total_votes = sum(_combined_counter.values())

                        if _total_votes > 0:
                            _maj_cls = _combined_counter.most_common(1)[0][0]
                            _maj_conf = _combined_counter[_maj_cls] / _total_votes
                        else:
                            _maj_cls = ''
                            _maj_conf = 0.0

                        # Combined lifetime (use video time, not wall-clock)
                        _reid_lifetime = frame_time - _rle['start_time']

                        # Bucket-based live scoring
                        _bucket = int(_reid_lifetime // snapshot_sec)
                        if _reid_lifetime >= minLifeTimeToReportSec and _bucket != _rle['last_bucket']:
                            _rle['last_bucket'] = _bucket

                            # Build event row for proto model
                            _end_cx = ct.centroidsMedian.get(_active_id, [0, 0, [0], [0]])[2][-1]
                            _end_cy = ct.centroidsMedian.get(_active_id, [0, 0, [0], [0]])[3][-1]
                            _reid_row = [0] * len(colNames)
                            _reid_row[colNames.index('User feedback')] = ''
                            _reid_row[colNames.index('User Class')] = ''
                            if 'ReID Alert' in colNames:
                                _reid_row[colNames.index('ReID Alert')] = ''
                            _reid_row[colNames.index('unique polygons')] = []
                            _reid_row[colNames.index('Object ID')] = _rle['reid_event_id']
                            _reid_row[colNames.index('Sensor ID')] = sensorID
                            _reid_row[colNames.index('Predicted Class')] = _maj_cls or 'Unknown'
                            _reid_row[colNames.index('Class Confidence')] = _maj_conf
                            _reid_row[colNames.index('lifeTime')] = round(_reid_lifetime, 1)
                            _reid_row[colNames.index('cX')] = (_rle['start_cx'] + _end_cx) / 2
                            _reid_row[colNames.index('cY')] = (_rle['start_cy'] + _end_cy) / 2
                            _reid_row[colNames.index('startLocationX')] = _rle['start_cx']
                            _reid_row[colNames.index('startLocationY')] = _rle['start_cy']
                            _reid_row[colNames.index('endLocationX')] = _end_cx
                            _reid_row[colNames.index('endLocationY')] = _end_cy
                            _reid_path = _rle['total_path_length'] + int(ct.pathLength.get(_active_id, 0))
                            _reid_row[colNames.index('pathLength')] = _reid_path
                            # Compute derived features from start/end positions
                            _dx = _end_cx - _rle['start_cx']
                            _dy = _end_cy - _rle['start_cy']
                            _disp = np.sqrt(_dx**2 + _dy**2)
                            _reid_vel = round(_disp / _reid_lifetime, 1) if _reid_lifetime > 0 else 0
                            _reid_row[colNames.index('absVelocity')] = _reid_vel
                            _reid_row[colNames.index('vX')] = round(_dx / _reid_lifetime) if _reid_lifetime > 0 else 0
                            _reid_row[colNames.index('vY')] = round(_dy / _reid_lifetime) if _reid_lifetime > 0 else 0
                            _reid_row[colNames.index('1/Velocity')] = int(1 / (_reid_vel + 10) * 10000)
                            _reid_row[colNames.index('pathAngle')] = round(float(np.arctan2(_dy, _dx)), 3)
                            if _disp > 1e-6:
                                _reid_row[colNames.index('xAngle')] = round(float(np.arccos(np.clip(_dx / _disp, -1, 1))), 3)
                                _reid_row[colNames.index('yAngle')] = round(float(np.arcsin(np.clip(_dy / _disp, -1, 1))), 3)
                            if np.isfinite(_disp) and np.isfinite(_reid_path) and _reid_path > 1e-6:
                                _reid_row[colNames.index('Motion Polarity')] = round(min(max(_disp / _reid_path, 0.0), 1.0), 2)
                            _reid_row[colNames.index('start_polygon')] = _rle['start_polygon']
                            _reid_row[colNames.index('end_polygon')] = ct.end_polygon.get(_active_id) or ct.current_polygon.get(_active_id)
                            _reid_row[colNames.index('minInDay')] = now.hour * 60 + now.minute
                            _reid_row[colNames.index('hour')] = now.hour
                            _reid_row[colNames.index('weekDay')] = now.weekday()
                            _reid_row[colNames.index('Is ReID Event')] = 1
                            _reid_row[colNames.index('ReID Chain')] = _chain_id

                            _reid_norm = _normalize_row_for_model(_reid_row)
                            _reid_score, _reid_alert = noveltyObj_live.predict(_reid_norm, update_model=False)

                            _rle['last_score'] = _reid_score

                            # Live gating (consecutive buckets)
                            if _reid_alert:
                                if _rle['last_anom_bucket'] is None or _bucket == _rle['last_anom_bucket'] + 1:
                                    _rle['consec_anom_buckets'] += 1
                                else:
                                    _rle['consec_anom_buckets'] = 1
                                _rle['last_anom_bucket'] = _bucket
                            else:
                                _rle['consec_anom_buckets'] = 0
                                _rle['last_anom_bucket'] = None
                                _rle['live_anom_active'] = False

                            _active_now = _reid_alert and _rle['consec_anom_buckets'] >= live_novelty_buckets_required
                            if _active_now and not _rle['live_anom_active']:
                                _rle['live_anom_active'] = True
                                _rle['had_live_novelty'] = True
                                if not _rle['printed_start']:
                                    _rle['printed_start'] = True
                                    _expl = noveltyObj_live.explain(_reid_norm, _reid_score, _reid_alert)
                                    _rle['last_explanation'] = _expl.text if _expl else ''
                                    # Store live plot state for deferred plotter logging at chain expiry
                                    _rle['_plot_c_live'] = {
                                        "printed_live_start": True,
                                        "plot_live_poly": str(_reid_row[colNames.index('end_polygon')]).strip() if _reid_row[colNames.index('end_polygon')] else '',
                                        "plot_live_dt": now.strftime("%d/%m/%Y, %H:%M:%S"),
                                        "plot_live_score": float(_reid_score) if np.isfinite(_reid_score) else None,
                                        "last_explanation": _rle['last_explanation'],
                                    }
                            elif not _active_now and _rle['live_anom_active']:
                                _rle['live_anom_active'] = False

                            # Update explanation on bucket change
                            if _reid_alert:
                                if not hasattr(_rle, '_expl_cached') or _rle.get('_last_expl_bucket') != _bucket:
                                    _expl = noveltyObj_live.explain(_reid_norm, _reid_score, _reid_alert)
                                    _rle['last_explanation'] = _expl.text if _expl else ''
                                    _rle['_last_expl_bucket'] = _bucket
                            else:
                                _rle['last_explanation'] = ''

                        # Populate display dict for render loop takeover
                        _reid_live_display[_active_id] = {
                            'class': _maj_cls,
                            'confidence': _maj_conf,
                            'alert': _rle['live_anom_active'],
                            'score': _rle['last_score'],
                            'reid_event_id': _rle['reid_event_id'],
                            'chain_id': _chain_id,
                            'explanation': _rle['last_explanation'],
                        }

                        # Track per-frame score/alert for JSON persistence
                        # Key by (active_part_id, local_frame_index) for easy matching in eventsReview
                        _rle['frame_scores'][frameID] = float(_rle['last_score']) if np.isfinite(_rle['last_score']) else np.nan
                        _rle['frame_alerts'][frameID] = 1 if _rle['live_anom_active'] else 0
                        _rle['frame_explanations'][frameID] = _rle['last_explanation'] if _rle['live_anom_active'] else ''
                        _rle.setdefault('frame_part_ids', {})[frameID] = _active_id

                    # Clean up re-ID events whose chains have ended (gallery expired)
                    for _exp_entry in ct._expired_chain_entries:
                        _exp_chain_id = _exp_entry.get('chain_id')
                        if _exp_chain_id in _reid_live_events:
                            _rle = _reid_live_events.pop(_exp_chain_id)
                            # Build ended re-ID event — score with ended proto model
                            _exp_counter = _exp_entry.get('class_counter', {})
                            _exp_features_avg = _exp_entry.get('features_avg')
                            _total_votes = sum(_exp_counter.values()) if _exp_counter else 0
                            if _total_votes > 0:
                                from collections import Counter as _Ctr
                                _cls_counts = _Ctr(_exp_counter)
                                _maj_cls = _cls_counts.most_common(1)[0][0]
                                _maj_conf = _cls_counts[_maj_cls] / _total_votes
                            else:
                                _maj_cls = ''
                                _maj_conf = 0.0

                            _reid_lifetime = (_exp_entry.get('end_time') or frame_time) - _exp_entry.get('start_time', frame_time)

                            _reid_row = [0] * len(colNames)
                            _reid_row[colNames.index('User feedback')] = ''
                            _reid_row[colNames.index('User Class')] = ''
                            if 'ReID Alert' in colNames:
                                _reid_row[colNames.index('ReID Alert')] = ''
                            _reid_row[colNames.index('unique polygons')] = []
                            _reid_row[colNames.index('Object ID')] = _rle['reid_event_id']
                            _reid_row[colNames.index('Sensor ID')] = sensorID
                            _reid_row[colNames.index('dateTime')] = now.strftime("%Y-%m-%d %H:%M:%S")
                            _reid_row[colNames.index('Predicted Class')] = _maj_cls or 'Unknown'
                            _reid_row[colNames.index('Class Confidence')] = _maj_conf
                            _reid_row[colNames.index('lifeTime')] = round(_reid_lifetime, 1)
                            _reid_row[colNames.index('Start Frame')] = _exp_entry.get('start_frame', 0)
                            _reid_row[colNames.index('End Frame')] = _exp_entry.get('end_frame', frameID)
                            _reid_row[colNames.index('cX')] = (_exp_entry.get('start_cx', 0) + _exp_entry.get('end_cx', 0)) / 2
                            _reid_row[colNames.index('cY')] = (_exp_entry.get('start_cy', 0) + _exp_entry.get('end_cy', 0)) / 2
                            _reid_row[colNames.index('startLocationX')] = _exp_entry.get('start_cx', 0)
                            _reid_row[colNames.index('startLocationY')] = _exp_entry.get('start_cy', 0)
                            _reid_row[colNames.index('endLocationX')] = _exp_entry.get('end_cx', 0)
                            _reid_row[colNames.index('endLocationY')] = _exp_entry.get('end_cy', 0)
                            _reid_path = _exp_entry.get('total_path_length', 0)
                            _reid_row[colNames.index('pathLength')] = _reid_path
                            # Compute derived features from start/end positions
                            _scx = _exp_entry.get('start_cx', 0)
                            _scy = _exp_entry.get('start_cy', 0)
                            _ecx = _exp_entry.get('end_cx', 0)
                            _ecy = _exp_entry.get('end_cy', 0)
                            _dx = _ecx - _scx
                            _dy = _ecy - _scy
                            _disp = np.sqrt(_dx**2 + _dy**2)
                            _reid_vel = round(_disp / _reid_lifetime, 1) if _reid_lifetime > 0 else 0
                            _reid_row[colNames.index('absVelocity')] = _reid_vel
                            _reid_row[colNames.index('vX')] = round(_dx / _reid_lifetime) if _reid_lifetime > 0 else 0
                            _reid_row[colNames.index('vY')] = round(_dy / _reid_lifetime) if _reid_lifetime > 0 else 0
                            _reid_row[colNames.index('1/Velocity')] = int(1 / (_reid_vel + 10) * 10000)
                            _reid_row[colNames.index('pathAngle')] = round(float(np.arctan2(_dy, _dx)), 3)
                            if _disp > 1e-6:
                                _reid_row[colNames.index('xAngle')] = round(float(np.arccos(np.clip(_dx / _disp, -1, 1))), 3)
                                _reid_row[colNames.index('yAngle')] = round(float(np.arcsin(np.clip(_dy / _disp, -1, 1))), 3)
                            if np.isfinite(_disp) and np.isfinite(_reid_path) and _reid_path > 1e-6:
                                _reid_row[colNames.index('Motion Polarity')] = round(min(max(_disp / _reid_path, 0.0), 1.0), 2)
                            _reid_row[colNames.index('start_polygon')] = _exp_entry.get('start_polygon')
                            _reid_row[colNames.index('end_polygon')] = _exp_entry.get('end_polygon')
                            _reid_row[colNames.index('minInDay')] = now.hour * 60 + now.minute
                            _reid_row[colNames.index('hour')] = now.hour
                            _reid_row[colNames.index('weekDay')] = now.weekday()
                            _reid_row[colNames.index('Is ReID Event')] = 1
                            _reid_row[colNames.index('ReID Chain')] = _exp_chain_id
                            _reid_row[colNames.index('Is ended event')] = 1

                            _reid_norm = _normalize_row_for_model(_reid_row)
                            _ended_score, _ended_alert = noveltyObj_ended.predict(_reid_norm)
                            _reid_row[scoreCol] = _ended_score
                            _reid_row[colNames.index('Is Novelty (ended)')] = 1 if _ended_alert else 0
                            _reid_row[colNames.index('Is Novelty (live)')] = 1 if _rle.get('had_live_novelty', False) else 0

                            # Document re-ID aggregator only if it passes novelty threshold
                            _do_doc = (
                                _ended_alert
                                or (_ended_score is not None and _ended_score >= noveltyDocumentThreshold)
                                or _rle.get('had_live_novelty', False)
                                or (record_all_non_background and _maj_cls != 'Background')
                            )
                            if _do_doc:
                                _chains_flushed_this_frame.add(int(_exp_chain_id))
                                # Compute averaged features for visual features CSV
                                _avg_feat = np.array(_exp_features_avg) if _exp_features_avg is not None else np.array([np.nan])
                                # Final clip IDs covering full chain frame range
                                _final_clips = list(_rle.get('held_clip_ids', []))
                                if clip_writer is not None:
                                    _sf = _exp_entry.get('start_frame', 0)
                                    _ef = _exp_entry.get('end_frame', frameID)
                                    _final_clips = clip_writer.get_clip_ids_for_range(
                                        int(_sf) - saveClipMarginStart, int(_ef) + saveClipMarginEnd)
                                    # Reference any new clips not already held
                                    _extra = set(_final_clips) - set(_rle.get('held_clip_ids', []))
                                    if _extra and clip_gc is not None:
                                        clip_gc.add_references(list(_extra))
                                _reid_row[colNames.index('Video Clips')] = json.dumps(_final_clips)

                                # Merge alerts from every part track onto the
                                # aggregator (the only row shown in default view).
                                # Originator's track id == chain_id and is NOT in
                                # frame_part_ids (chain forms after it disappears).
                                _part_track_ids = set(_rle.get('frame_part_ids', {}).values())
                                _part_track_ids.add(_exp_chain_id)
                                if 'ReID Alert' in colNames:
                                    _chain_hits = {}
                                    for _part_oid in _part_track_ids:
                                        _ph = _alert_matched.get(_part_oid)
                                        if not _ph:
                                            continue
                                        for _aid_str, _info in _ph.items():
                                            _existing = _chain_hits.get(_aid_str)
                                            if _existing is None or _info['score'] > _existing['score']:
                                                _chain_hits[_aid_str] = _info
                                    if _chain_hits:
                                        _reid_row[colNames.index('ReID Alert')] = _format_alert_hits(_chain_hits)

                                documentEventsList.append(_reid_row)
                                documentEventsChunkCounter += 1

                                # Build JSON path_history with chain trails
                                _all_trails = list(_exp_entry.get('prev_chain_trails', []))
                                _all_trails.append({
                                    'bboxes': _exp_entry.get('trail_bboxes', []),
                                    'gap_bbox': _exp_entry.get('last_bbox'),
                                })
                                # Convert per-frame dicts to sorted lists for JSON
                                _sorted_fids = sorted(_rle.get('frame_scores', {}).keys())
                                _ph = {
                                    'objectID': _rle['reid_event_id'],
                                    'bbox': [],  # no own bbox — use chain trails for display
                                    'is_reid_event': True,
                                    'reid_chain_id': _exp_chain_id,
                                    'reid_chain_trails': _decimate_chain_trails(_all_trails),
                                    'reid_frame_ids': _sorted_fids,
                                    'reid_live_scores': [_rle['frame_scores'].get(f, np.nan) for f in _sorted_fids],
                                    'reid_live_alerts': [_rle['frame_alerts'].get(f, 0) for f in _sorted_fids],
                                    'reid_live_explanations': [_rle['frame_explanations'].get(f, '') for f in _sorted_fids],
                                    'reid_frame_part_ids': [_rle.get('frame_part_ids', {}).get(f, 0) for f in _sorted_fids],
                                }
                                _jd = {
                                    'sensorId': sensorID,
                                    'nowStr': now.strftime("%d/%m/%Y, %H:%M:%S"),
                                    'startFrame': _exp_entry.get('start_frame', 0),
                                    'endFrame': _exp_entry.get('end_frame', frameID),
                                    'playbackStartFrame': _exp_entry.get('start_frame', 0),
                                    'playbackEndFrame': _exp_entry.get('end_frame', frameID),
                                    'class': _maj_cls,
                                    'class_confidence': _maj_conf,
                                    'path_history': _ph,
                                }
                                save_event_outputs(
                                    path_history=_ph,
                                    Events_History_Data_Folder=events_history_dir,
                                    eventID=_rle['reid_event_id'],
                                    jsonData=_jd,
                                    cropped_images=[],
                                    resultsDir=resultsDir,
                                    sensorID=sensorID,
                                    image_saver=image_saver,
                                    save_cropped_images=False,
                                )

                                _ended_expl_text = ''
                                if _ended_alert:
                                    _ended_expl = noveltyObj_ended.explain(_reid_norm, _ended_score, _ended_alert)
                                    _ended_expl_text = _ended_expl.text if _ended_expl else ''

                                # Log Re-ID event to plotter (score only, skip rate to avoid double-counting)
                                _reid_c_live = _rle.get('_plot_c_live', {})
                                if _ended_expl_text and not _reid_c_live.get("last_explanation"):
                                    _reid_c_live["last_explanation"] = _ended_expl_text
                                log_sparse_plot_points(
                                    event_id=int(_rle['reid_event_id']),
                                    now_str=now.strftime("%d/%m/%Y, %H:%M:%S"),
                                    is_novelty=bool(_ended_alert),
                                    start_polygon=_exp_entry.get('start_polygon'),
                                    end_polygon=_exp_entry.get('end_polygon'),
                                    true_predicted_class=_maj_cls or 'Unknown',
                                    novelty_event_row=_reid_row,
                                    col_names=colNames,
                                    novelty_score_end=_ended_score,
                                    c_live=_reid_c_live,
                                    plot_event_idx_by_pc=plot_event_idx_by_pc,
                                    plot_event_idx_total_by_poly=plot_event_idx_total_by_poly,
                                    rate_bucket_by_pc=rate_bucket_live_by_pc,
                                    rate_bucket_total_by_poly=rate_bucket_total_by_poly,
                                    bucket_events=BUCKET_EVENTS,
                                    score_writer=score_writer,
                                    rate_writer=rate_writer,
                                    is_reid=True,
                                    chain_id=int(_exp_chain_id),
                                )

                                # Retroactively document deferred chain parts for this chain
                                for _pd_id in list(_reid_pending_docs.keys()):
                                    _pd = _reid_pending_docs[_pd_id]
                                    _pd_chain = _pd.get('allEventRow', [0]*len(colNames))[colNames.index('ReID Chain')] if len(_pd.get('allEventRow', [])) > colNames.index('ReID Chain') else None
                                    _pd_is_origin = (float(_pd_id) == float(_exp_chain_id))
                                    _pd_is_member = (pd.notna(_pd_chain) and _pd_chain != '' and float(_pd_chain) == float(_exp_chain_id))
                                    if _pd_is_origin or _pd_is_member:
                                        _pd_doc = _reid_pending_docs.pop(_pd_id)
                                        # Match buffer is keyed by track id == _pd_id.
                                        _ev_hits = _consume_alert_hits(_pd_id)
                                        if _ev_hits and 'ReID Alert' in colNames:
                                            _pd_doc['allEventRow'][colNames.index('ReID Alert')] = _format_alert_hits(_ev_hits)
                                        documentEventsList.append(_pd_doc['allEventRow'])
                                        documentEventsChunkCounter += 1
                                        if _pd_doc['path_history']:
                                            save_event_outputs(
                                                path_history=_pd_doc['path_history'],
                                                Events_History_Data_Folder=events_history_dir,
                                                eventID=_pd_id,
                                                jsonData=_pd_doc['jsonData'],
                                                cropped_images=_pd_doc.get('cropped_images', []),
                                                resultsDir=resultsDir,
                                                sensorID=sensorID,
                                                image_saver=image_saver,
                                                save_cropped_images=True,
                                            )

                                # Cleanup: alert state for parts documented via the
                                # immediate path (their own row already wrote the
                                # string via .get(); they were never in pending_docs
                                # so the retroactive loop above didn't clean them).
                                for _part_oid in _part_track_ids:
                                    _consume_alert_hits(_part_oid)

                            else:
                                _chains_discarded_this_frame.add(int(_exp_chain_id))
                                # Mirror cleanup in the discard path: chain parts
                                # that were immediate-doc'd still hold alert state.
                                _part_track_ids = set(_rle.get('frame_part_ids', {}).values())
                                _part_track_ids.add(_exp_chain_id)
                                for _part_oid in _part_track_ids:
                                    _consume_alert_hits(_part_oid)
                                # Drop debug rows for this chain in-memory before they hit disk;
                                # also queue for at-rest pruning at the next chunk save.
                                _reid_debug_chains_to_clean.add(int(_exp_chain_id))
                                if ct._reid_debug_buffer:
                                    ct._reid_debug_buffer = [
                                        _r for _r in ct._reid_debug_buffer
                                        if _r.get('old_chain_id') != int(_exp_chain_id)
                                    ]
                                # Re-ID event not documented — release held clips
                                if clip_gc is not None and _rle.get('held_clip_ids'):
                                    clip_gc.remove_references(_rle['held_clip_ids'])
                                # Clear orphaned ReID Chain tags from already-documented members.
                                # All affected rows are in the open partition.
                                _rc_col = colNames.index('ReID Chain')
                                for _row in documentEventsList:
                                    _rc_val = _row[_rc_col]
                                    if _rc_val is not None and _rc_val != '' and not (isinstance(_rc_val, float) and pd.isna(_rc_val)):
                                        try:
                                            if float(_rc_val) == float(_exp_chain_id):
                                                _row[_rc_col] = ''
                                        except (ValueError, TypeError):
                                            pass
                                # Discard deferred chain parts and release their clips
                                for _pd_id in list(_reid_pending_docs.keys()):
                                    _pd = _reid_pending_docs[_pd_id]
                                    _pd_chain = _pd.get('allEventRow', [0]*len(colNames))[colNames.index('ReID Chain')] if len(_pd.get('allEventRow', [])) > colNames.index('ReID Chain') else None
                                    _pd_is_origin = (float(_pd_id) == float(_exp_chain_id))
                                    _pd_is_member = (pd.notna(_pd_chain) and _pd_chain != '' and float(_pd_chain) == float(_exp_chain_id))
                                    if _pd_is_origin or _pd_is_member:
                                        _pd_doc = _reid_pending_docs.pop(_pd_id)
                                        _consume_alert_hits(_pd_id)
                                        _held = _pd_doc.get('held_clip_ids', [])
                                        if clip_gc is not None and _held:
                                            clip_gc.remove_references(_held)

                # tell GC the earliest live start frame (same as your existing behavior)
                if clip_gc is not None and oldest_live_startFrame is not None:
                    clip_gc.update_oldest_live_start(
                        oldest_start_frame=int(oldest_live_startFrame),
                        save_clip_margin_frames=int(saveClipMarginStart),
                    )
                elif clip_gc is not None:
                    clip_gc.update_oldest_live_start(
                        oldest_start_frame=int(frameID),
                        save_clip_margin_frames=int(saveClipMarginStart),
                    )
    
                # Pressure flag: reduce rendering cost (skip path drawing,
                # minimal text, show frame without panel sidebar).
                _under_pressure = frame_buffer_size > 20

                # --- Per-polygon trail colours (perceptual-distance assignment) ---
                _TRAIL_PALETTE = self._trail_palette
                _DEFAULT_TRAIL_COLOR = _TRAIL_PALETTE[0]

                # Build polygon -> [objectID] for visible objects this frame
                _poly_objects = {}  # polygon -> [objectID, ...]
                _live_oids = set()
                for _oid, _bbl in sorted(boundingBoxs.items()):
                    if _oid in disappeared_ids or len(_bbl) < 2:
                        continue
                    _lt = lifeTime[_oid]
                    _pm = detectorMethod[_oid][0]
                    _pl = predictedLabels[_oid][0]
                    if not (_lt >= minLifeTimeToReportSec or _pm == 'YOLO'):
                        continue
                    if _pl == 'Background' and not self.panzoom.display_meta_data:
                        continue
                    _live_oids.add(_oid)
                    _pg = current_polygon[_oid]
                    _poly_objects.setdefault(_pg, []).append(_oid)

                # Purge disappeared objects from persistent color map.
                # Keep colors for events still tracked (disappeared but not
                # deregistered) so the slot stays occupied.  When an event is
                # fully deregistered AND entered the ReID gallery, move its
                # color to _trail_color_reserved keyed by chain_id so that
                # future ReID continuations inherit it.
                for _oid in list(self._trail_color_assigned):
                    if _oid not in _live_oids:
                        if _oid in boundingBoxs:
                            continue  # still tracked — keep color reserved implicitly
                        # Fully gone — reserve if it has ReID potential
                        if appearance_reid and _oid in ct._ever_in_gallery:
                            _pg_col = self._trail_color_assigned[_oid]
                            _chain = reid_chain_id_final.get(_oid) or _oid
                            self._trail_color_reserved[_chain] = _pg_col
                        del self._trail_color_assigned[_oid]

                # Release reserved colors for expired gallery chains
                if appearance_reid:
                    for _exp_entry in ct._expired_chain_entries:
                        _exp_cid = _exp_entry.get('chain_id')
                        self._trail_color_reserved.pop(_exp_cid, None)
                # Inherit reserved color when ReID matches a new track to a chain
                # (must run BEFORE stale cleanup — consumed gallery entries are
                #  already deleted from reid_gallery by ct.update())
                if appearance_reid:
                    for _nc in ct._new_reid_chains:
                        _nc_chain = _nc['chain_id']
                        _nc_tid = _nc['new_track_id']
                        if _nc_chain in self._trail_color_reserved:
                            _res_pg, _res_col = self._trail_color_reserved.pop(_nc_chain)
                            self._trail_color_assigned[_nc_tid] = (_res_pg, _res_col)

                    # Clean stale reservations whose gallery entry expired
                    # without signalling (first-link entries have empty
                    # prev_chain_trails and are excluded from _expired_chain_entries).
                    if self._trail_color_reserved:
                        _gallery_chains = {g.get('chain_id') for g in ct.reid_gallery.values()}
                        for _stale in [k for k in self._trail_color_reserved
                                       if k not in _gallery_chains]:
                            del self._trail_color_reserved[_stale]

                _trail_color_map = {}
                _reserved_per_poly = {}
                for _rc_chain, (_rc_pg, _rc_col) in self._trail_color_reserved.items():
                    _reserved_per_poly.setdefault(_rc_pg, set()).add(_rc_col)
                for _oid, (_apg, _acol) in self._trail_color_assigned.items():
                    if _oid not in _live_oids:
                        _reserved_per_poly.setdefault(_apg, set()).add(_acol)

                for _pg, _oids in _poly_objects.items():
                    _pg_reserved = _reserved_per_poly.get(_pg, set())
                    if len(_oids) <= 1:
                        _oid = _oids[0]
                        prev = self._trail_color_assigned.get(_oid)
                        if prev is not None:
                            _trail_color_map[_oid] = prev[1]
                        else:
                            _solo_col = self._pick_most_distant_color(_pg_reserved)
                            _trail_color_map[_oid] = _solo_col
                            self._trail_color_assigned[_oid] = (_pg, _solo_col)
                    else:
                        _used = set(_pg_reserved)
                        _needs_color = []
                        for _oid in _oids:
                            prev = self._trail_color_assigned.get(_oid)
                            if prev is not None and prev[1] not in _used:
                                _used.add(prev[1])
                                _trail_color_map[_oid] = prev[1]
                            else:
                                _needs_color.append(_oid)
                        for _oid in _needs_color:
                            if _oid in _trail_color_map:
                                continue
                            _c = self._pick_most_distant_color(_used)
                            _trail_color_map[_oid] = _c
                            _used.add(_c)
                            self._trail_color_assigned[_oid] = (_pg, _c)

                # Loop over bounding boxes in current frame
                for objectID, bboxList in sorted(boundingBoxs.items()):
                    if len(bboxList) < 2:
                        continue

                    # Disappeared but not yet deregistered — draw trail only
                    if objectID in disappeared_ids:
                        if _under_pressure or yolo_overlay_mode != 0:
                            continue
                        _d_lt = lifeTime[objectID]
                        _d_pm = detectorMethod[objectID][0]
                        _d_pl = predictedLabels[objectID][0]
                        if not (_d_lt >= minLifeTimeToReportSec or _d_pm == 'YOLO'):
                            continue
                        if _d_pl == 'Background':
                            continue
                        _d_chain_trails = ct.reid_chain_trails.get(objectID) if appearance_reid else None
                        _d_trails = display_utils.compute_trail_points(
                            bboxList, active_crop, self.display_width,
                            reid_chain_trails=_d_chain_trails,
                            frame_buffer_size=frame_buffer_size,
                            sx=self.sx, sy=self.sy,
                        )
                        _d_prev = self._trail_color_assigned.get(objectID)
                        _d_color = _d_prev[1] if _d_prev is not None else _DEFAULT_TRAIL_COLOR
                        for cpts in _d_trails['chain_pts']:
                            cv.polylines(self.current_frame_display, [cpts], isClosed=False, color=_d_color, thickness=2)
                        if _d_trails['main_pts'] is not None and len(_d_trails['main_pts']) >= 2:
                            cv.polylines(self.current_frame_display, [_d_trails['main_pts']], isClosed=False, color=_d_color, thickness=2)
                        continue

                    bbox = bboxList[-1]
    
                    objectID_val = objectID
                    lifeTime_val = lifeTime[objectID]
                    predictedLabel = predictedLabels[objectID][0]
                    predictedLabelProbability = predictedLabelsProbability[objectID]
                    frameLifeTime = frameID - startFrame[objectID]
                    prediction_method = detectorMethod[objectID][0]
                    vmd_conf = vmd_confs[objectID]
                    polygon = current_polygon[objectID]
    
                    maxObjectID = max(maxObjectID, objectID_val)
    
                    c = live_if_cache.get(int(objectID))
                    tempNoveltyScore = c["last_anom_score"] if c is not None else np.nan

                    # Re-ID display takeover: if track is part of a live re-ID chain,
                    # override class/confidence/alert with re-ID event data
                    _reid_disp = _reid_live_display.get(objectID)
                    if _reid_disp:
                        predictedLabel = _reid_disp['class'] or predictedLabel
                        predictedLabelProbability = _reid_disp['confidence']
                        tempNoveltyScore = float(_reid_disp['score']) if np.isfinite(float(_reid_disp['score'])) else tempNoveltyScore

                    # Vehicle geometric prior: in this top-down view cars are wide+large
                    # while people are tall — but CLIP confuses a car blob with a person's
                    # upper body. Reclassify the LABEL only when the box is clearly
                    # wide and not tiny. The bounding box sent to Eyestar is NOT changed.
                    if self._vaspr_on and predictedLabel in self._vaspr_apply_to:
                        _bw = bbox[2] - bbox[0]
                        _bh = bbox[3] - bbox[1]
                        if _bh > 0 and (_bw * _bh) >= self._vaspr_min_area \
                                and (_bw / _bh) >= self._vaspr_min_ratio:
                            predictedLabel = 'Vehicle'

                    # VMD display
                    if lifeTime_val >= minLifeTimeToReportSec or prediction_method == 'YOLO':

                        if self.panzoom.display_meta_data:
                            if prediction_method[0:3] == 'VMD':
                                # vmd_th is now a HARD threshold on vmd confidence (0..1)
                                pol = float(vmd_conf) if vmd_conf is not None else np.nan

                                # If confidence is low => treat as background/noise (visual only)
                                if np.isfinite(pol) and (pol < vmd_th):
                                    predictedLabel = 'Background'
                                    prediction_method = 'VMD/POL'  # just a display tag

                        _id_label = f'ReID {_reid_disp["chain_id"]} (ID {objectID_val})' if _reid_disp else f'ID {objectID_val}'

                        if _under_pressure:
                            # Minimal rendering under pressure: just ID + label
                            tracker_text = [f'{_id_label} {predictedLabel}']
                        elif self.panzoom.display_meta_data:
                            # bottom->top: class(conf), method/conf, polygon(novelty)
                            method_line = f'{prediction_method} vmd_conf={vmd_conf:.2f}' if show_more_controls else prediction_method
                            tracker_text = [method_line,
                                            f'{polygon} ({tempNoveltyScore:.2f})',
                                            _id_label]
                            if predictedLabel:
                                _prompt = clip_current_prompt.get(objectID, '')
                                cls_line = f'{predictedLabel} ({predictedLabelProbability:.2f})'
                                if _prompt:
                                    cls_line += f' [{_prompt}]'
                                tracker_text.insert(0, cls_line)
                        else:
                            tracker_text = [f'{objectID_val} {predictedLabel}']
    
                        # append explanation in red for live novelties (skip under pressure)
                        if not _under_pressure and show_explain_anomaly:
                            # Use re-ID explanation when re-ID display is active, otherwise standalone
                            if _reid_disp and _reid_disp.get('alert'):
                                expl_text = _reid_disp.get('explanation', '')
                            else:
                                expl_text = c.get("last_explanation", "") if c is not None else ""
                            _show_expl = (
                                (_reid_disp and _reid_disp.get('alert'))
                                or (c is not None and c.get("live_anom_active", False) and not _reid_disp)
                            )
                            if expl_text and _show_expl:
                                reason = expl_text.split(" -- ", 1)[1] if " -- " in expl_text else expl_text
    
                                # wrap long reason into multiple lines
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
    
                                # text renders bottom-to-top (index 0 = nearest bbox),
                                # so reverse reading order for correct top-to-bottom display
                                if predictedLabel and predictedLabel != 'Unknown':
                                    # build lines in reading order, then reverse
                                    _prompt_tag = f' [{_prompt}]' if _prompt else ''
                                    reading = [f"{predictedLabel} ({predictedLabelProbability:.2f}){_prompt_tag} {reason_lines[0]}"]
                                    reading.extend(reason_lines[1:])
                                    reading.reverse()
                                    tracker_text[0:1] = [[(ln, (0, 0, 255), 0.40)] for ln in reading]
                                else:
                                    # capitalize first reading line
                                    if reason_lines:
                                        reason_lines[0] = reason_lines[0][:1].upper() + reason_lines[0][1:]
                                    reason_lines.reverse()
                                    tracker_text[0:0] = [[(ln, (0, 0, 255), 0.40)] for ln in reason_lines]
    
                        # ------------------------------------------------------------
                        # Bounding box color (RED if novelty)
                        # ------------------------------------------------------------
                        if predictedLabel != '':
                            color = label_to_color(predictedLabel, color_data)
                        else:
                            color = (0, 255, 0)  # GREEN

                        # ReID real-time alert: bright orange override (silenced alerts skipped).
                        _alert_hits = _alert_matched.get(objectID)
                        if _alert_hits:
                            _live_alert_names = []
                            for _aid_str, _info in _alert_hits.items():
                                _meta_idx = next((i for i, m in enumerate(alert_manager.alerts)
                                                  if m['alert_id'] == _aid_str), None)
                                if _meta_idx is not None and not alert_manager.alerts[_meta_idx]['silenced']:
                                    _live_alert_names.append(_info['name'])
                            if _live_alert_names:
                                color = _ALERT_BBOX_COLOR
                                tracker_text.insert(0, f"!! ALERT: {', '.join(_live_alert_names)}")

                        # Convert single bbox to working resolution for rendering.
                        bbox_full = self._raw_bbox_to_full(bbox)

                        # Raw chain trails (no per-bbox Python scaling needed —
                        # compute_trail_points handles sx/sy internally)
                        raw_chain_trails = None
                        if appearance_reid and not _under_pressure:
                            raw_chain_trails = ct.reid_chain_trails.get(objectID)

                        # Red outline: re-ID alert takes priority, suppress standalone when re-ID active
                        _reid_alert_active = _reid_disp.get('alert', False) if _reid_disp else False
                        _standalone_alert = (c is not None) and c.get("live_anom_active", False) and not _reid_disp
                        _show_novelty = (_standalone_alert or _reid_alert_active) and predictedLabel != 'Background'

                        # Pre-compute smoothed trail points once from raw-resolution
                        # bboxes (avoids _raw_bboxlist_to_full conversion per frame)
                        _t_trail = time.perf_counter()
                        _trails = display_utils.compute_trail_points(
                            None if _under_pressure else bboxList,
                            active_crop, self.display_width,
                            reid_chain_trails=raw_chain_trails,
                            frame_buffer_size=frame_buffer_size,
                            sx=self.sx, sy=self.sy,
                        )
                        _trail_time_acc += time.perf_counter() - _t_trail

                        _path_color = _trail_color_map.get(objectID, _DEFAULT_TRAIL_COLOR)

                        if (self.panzoom.display_meta_data or predictedLabel != 'Background') and yolo_overlay_mode == 0:
                            display_utils.drawBBonFrame(
                                self.current_frame_display, bbox_full, color, tracker_text,
                                margin=0, crop=active_crop, display_width=self.display_width,
                                novelty_outline=_show_novelty,
                                frame_buffer_size=frame_buffer_size,
                                precomputed_trails=_trails,
                                path_color=_path_color,
                            )
                        if predictedLabel != 'Background' and process_user_frame:
                            display_utils.drawBBonFrame(
                                userFrame, bbox_full, color, tracker_text,
                                margin=0, crop=active_crop, display_width=self.display_width,
                                novelty_outline=_show_novelty,
                                frame_buffer_size=frame_buffer_size,
                                precomputed_trails=_trails,
                                path_color=_path_color,
                            )
    
                        if sendTrackingDataToEyestar and predictedLabel != 'Background':
                            BB_reduction = -72  # 3 [pixels]
                            ORG_BB_MARGIN = 5  # For the bounding box you send out
    
                            # org_bbox in raw resolution (clamped to raw frame bounds)
                            org_bbox = [
                                max(0, bbox[0] + ORG_BB_MARGIN),
                                max(0, bbox[1] + ORG_BB_MARGIN),
                                min(self.raw_w - 1, bbox[2] - ORG_BB_MARGIN),
                                min(self.raw_h - 1, bbox[3] - ORG_BB_MARGIN)
                            ]
    
                            # Crop from working-resolution frame using working coords
                            frame_height, frame_width = frame.shape[:2]
                            bboxStartX = max(0, bbox_full[0] + BB_reduction)
                            bboxStartY = max(0, bbox_full[1] + BB_reduction)
                            bboxEndX = min(frame_width - 1, bbox_full[2] - BB_reduction)
                            bboxEndY = min(frame_height - 1, bbox_full[3] - BB_reduction)
    
                            cropped_image = frame[bboxStartY:bboxEndY, bboxStartX:bboxEndX]
    
                            # cv.imshow('Cropped Event', cropped_image)
                            cropped_image = cv.resize(cropped_image, (100, 100))
                            _eyestar_label = _reid_disp['chain_id'] if _reid_disp else objectID
                            send_to_eyestar.send_tracking_data(eyestar_multiprocessing_queue,
                                                               send_to_eyestar.TrackingData(
                                                                   Label=_eyestar_label,
                                                                   BOX=org_bbox[0:4],
                                                                   Type='Conatin',
                                                                   Cam=sensorID,
                                                                   idx=frameLifeTime,
                                                                   pred=send_to_eyestar.map_class_to_eyestar(
                                                                       predictedLabel, predictedLabelProbability),
                                                                   Thermal=1,
                                                                   time_stamp=now.strftime("%d/%m/%Y, %H:%M:%S.%f"),
                                                                   image_shape=cropped_image.shape,
                                                                   image=cropped_image,
                                                                   novelty_score=round(float(tempNoveltyScore), 2) if np.isfinite(tempNoveltyScore) else 0.0,
                                                                   polygon=polygon,
                                                                   explanation=c.get("last_explanation", "") if c is not None else "",
                                                               ))

                            # Send separate re-ID event data to eyestar
                            if _reid_disp and _reid_disp.get('alert'):
                                _reid_score = float(_reid_disp['score']) if np.isfinite(float(_reid_disp['score'])) else 0.0
                                send_to_eyestar.send_tracking_data(eyestar_multiprocessing_queue,
                                                                   send_to_eyestar.TrackingData(
                                                                       Label=_reid_disp['chain_id'],
                                                                       BOX=org_bbox[0:4],
                                                                       Type='Conatin',
                                                                       Cam=sensorID,
                                                                       idx=frameLifeTime,
                                                                       pred=send_to_eyestar.map_class_to_eyestar(
                                                                           _reid_disp['class'], _reid_disp['confidence']),
                                                                       Thermal=1,
                                                                       time_stamp=now.strftime("%d/%m/%Y, %H:%M:%S.%f"),
                                                                       image_shape=cropped_image.shape,
                                                                       image=cropped_image,
                                                                       novelty_score=round(_reid_score, 2),
                                                                       polygon=polygon,
                                                                       explanation=_reid_disp.get('explanation', ''),
                                                                   ))

                _tp_bb_draw = time.perf_counter()
    
                # New events were ended so perform prediction and learning
                _need_chunk_save = False
                if events:

                    for event in events:
                        cropped_images = event.pop()
                        _ = event.pop()  # legacy fifo slot, no longer used
                        event_view_slots = event.pop()  # ndarray (n_slots, D) or None

                        nowStr = now.strftime("%d/%m/%Y, %H:%M:%S")
                        event_len_sec = float(event[colNames.index('lifeTime')])
                        eventID = int(event[0])

                        # Re-ID events must bypass warmup and lifeTime gates
                        _is_chain_member = appearance_reid and reid_chain_id_final.get(eventID) is not None
                        _entered_gallery = appearance_reid and eventID in ct._ever_in_gallery
                        _reid_eligible = _entered_gallery or _is_chain_member

                        # During warmup, only process re-ID gallery/chain events
                        if frameID <= historyLength and not _reid_eligible:
                            continue

                        # base eligibility
                        novelty_candidate = (event_len_sec >= minLifeTimeToReportSec)

                        if not novelty_candidate and not _reid_eligible:
                            c = live_if_cache.pop(eventID, None)
                            continue
    
                        true_predicted_probability = event[colNames.index('Class Confidence')]
                        true_predicted_class = event[colNames.index('Predicted Class')]
                        start_polygon = event[colNames.index('start_polygon')]
                        end_polygon = event[colNames.index('end_polygon')]
    
                        # ------------------------------------------------------------
                        # Novelty logic
                        # ------------------------------------------------------------
                        noveltyScore_end = None
                        noveltyEventRow = None
                        endEvent_alert = False
                        if novelty_candidate:
                            noveltyEventRow = copy.copy(event)
    
                            # keep your Unknown handling
                            if noveltyEventRow[colNames.index('Predicted Class')] == '':
                                noveltyEventRow[colNames.index('Predicted Class')] = 'Unknown'
                                noveltyEventRow[colNames.index('Class Confidence')] = np.nan
    
                            noveltyScore_end, endEvent_alert = noveltyObj_ended.predict(noveltyEventRow)
    
                            noveltyEventRow[scoreCol] = noveltyScore_end
                            noveltyEventRow[colNames.index('Is ended event')] = 1
                            noveltyEventRow[colNames.index('Is Novelty (ended)')] = 0
    
                        is_novelty = novelty_candidate and endEvent_alert
                        ended_expl_text = ""
    
                        if is_novelty:
                            # Set Is Novelty (ended) ONLY for novelties
                            noveltyEventRow[colNames.index('Is Novelty (ended)')] = 1
    
                            # --- polygons text for print ---
                            sp = start_polygon
                            ep = end_polygon
    
                            # optional: normalize for comparison (handles None / whitespace)
                            sp_cmp = "None" if sp is None else str(sp).strip()
                            ep_cmp = "None" if ep is None else str(ep).strip()
    
                            if sp_cmp == ep_cmp:
                                poly_txt = f"polygon: {sp_cmp}"
                            else:
                                poly_txt = f"polygon: {sp_cmp} --> {ep_cmp}"
    
                            expl = noveltyObj_ended.explain(noveltyEventRow, noveltyScore_end, endEvent_alert)
                            ended_expl_text = expl.text or ""
    
                        document_novelty = (
                                is_novelty
                                or (novelty_candidate and (noveltyScore_end is not None) and (
                                noveltyScore_end >= noveltyDocumentThreshold))
                        )
    
                        force_event_document = (record_all_non_background and true_predicted_class != 'Background') or ((_total_evicted_events + len(documentEventsList)) < initialEventsDocumentation)
    
                        # ------------------------------------------------------------
                        # Document event in all events table
                        # ------------------------------------------------------------
                        c_live = live_if_cache.get(eventID)
    
                        document_live_alert = (c_live is not None and c_live.get("had_live_novelty", False))
    
                        document_event = (
                                document_novelty
                                or document_live_alert
                                or force_event_document
                        )

                        # Build deferred doc snapshot for re-ID system (clip refs, path_history, crops)
                        if not document_event and appearance_reid and _reid_eligible:
                            _pd_row = copy.copy(event)
                            _pd_row[colNames.index('Is ended event')] = 1
                            _pd_row[colNames.index('Is Novelty (ended)')] = 1 if is_novelty else 0
                            _pd_row[colNames.index('Is Novelty (live)')] = 0
                            _c_live = live_if_cache.get(eventID)
                            if _c_live is not None and _c_live.get("had_live_novelty", False):
                                _pd_row[colNames.index('Is Novelty (live)')] = 1
                            _pd_row[scoreCol] = noveltyScore_end
                            if true_predicted_class is not None:
                                _pd_row[colNames.index('Predicted Class')] = true_predicted_class
                            if true_predicted_probability is not None:
                                _pd_row[colNames.index('Class Confidence')] = true_predicted_probability

                            _startF = int(_pd_row[colNames.index('Start Frame')])
                            _endF = int(_pd_row[colNames.index('End Frame')])
                            _pd_clip_ids = []
                            if clip_writer is not None:
                                _pd_clip_ids = clip_writer.get_clip_ids_for_range(
                                    _startF - saveClipMarginStart, _endF + saveClipMarginEnd)
                            _pd_row[colNames.index('Video Clips')] = json.dumps(_pd_clip_ids)
                            if clip_gc is not None and _pd_clip_ids:
                                clip_gc.add_references(_pd_clip_ids)

                            # Build path_history snapshot (all _final dicts still valid this frame)
                            _pd_ph = {}
                            if eventID in objectID_path_history_final:
                                _pd_n = len(timestamp_path_history_final[eventID])
                                _pd_lf = _c_live.get("live_anom_frame_flags", []) if _c_live else []
                                _pd_ls = _c_live.get("live_score_frame_vals", []) if _c_live else []
                                _pd_le = _c_live.get("live_explanation_texts", []) if _c_live else []
                                if _pd_n > 0:
                                    _pd_lf = [0]*(_pd_n - len(_pd_lf)) + _pd_lf if len(_pd_lf) < _pd_n else _pd_lf[-_pd_n:]
                                    _pd_ls = [np.nan]*(_pd_n - len(_pd_ls)) + _pd_ls if len(_pd_ls) < _pd_n else _pd_ls[-_pd_n:]
                                    _pd_le = [""]*(_pd_n - len(_pd_le)) + _pd_le if len(_pd_le) < _pd_n else _pd_le[-_pd_n:]
                                _pd_ph = {
                                    'objectID': eventID,
                                    'bbox': bboxPath[eventID],
                                    'absVelocity': absVelocity_path_history_final[eventID],
                                    'vX': vX_path_history_final[eventID],
                                    'vY': vY_path_history_final[eventID],
                                    'vSTD': instantaneous_velocitySTD_path_history_final[eventID],
                                    'aspectRatio': aspectRatio_path_history_final[eventID],
                                    'stdX': stdX_path_history_final[eventID],
                                    'stdY': stdY_path_history_final[eventID],
                                    'absStd': absStd_path_history_final[eventID],
                                    'lifeTime': lifeTime_path_history_final[eventID],
                                    'sqrt_area': sqrt_area_path_history_final[eventID],
                                    'path_length': pathLength_path_history_final[eventID],
                                    'detector': detectorMethod_final[eventID],
                                    'class': class_history_final[eventID],
                                    'clip_subclass': clip_prompt_history_final.get(eventID, []),
                                    'majority_class': majority_class_history_final.get(eventID, []),
                                    'majority_confidence': majority_confidence_history_final.get(eventID, []),
                                    'inference_frames': inference_frames_final[eventID],
                                    'time_stamp': timestamp_path_history_final[eventID],
                                    'instantaneous_velocity': instantaneous_velocity_history_final[eventID],
                                    'polygon': polygons_final[eventID],
                                    'live_novelty': _pd_lf,
                                    'live_score': _pd_ls,
                                    'live_explanation': _pd_le,
                                    'reid_chain_id': reid_chain_id_final.get(eventID),
                                    'reid_chain_trails': _decimate_chain_trails(reid_chain_trails_final.get(eventID, [])),
                                }

                            _reid_pending_docs[eventID] = {
                                'allEventRow': _pd_row,
                                'path_history': _pd_ph,
                                'cropped_images': cropped_images,
                                'held_clip_ids': _pd_clip_ids,
                                'chain_id': reid_chain_id_final.get(eventID),
                                'jsonData': {
                                    'sensorId': sensorID,
                                    'nowStr': nowStr,
                                    'startFrame': _startF,
                                    'endFrame': _endF,
                                    'playbackStartFrame': _startF - saveClipMarginStart,
                                    'playbackEndFrame': _endF + saveClipMarginEnd,
                                    'class': true_predicted_class,
                                    'class_confidence': true_predicted_probability,
                                    'path_history': _pd_ph,
                                },
                                'time': time.time(),
                                'frame_time': frame_time,
                            }

                        if document_event:
                            allEventRow = copy.copy(event)
    
                            allEventRow[colNames.index('Is ended event')] = 1
                            allEventRow[colNames.index('Is Novelty (ended)')] = 0
                            allEventRow[colNames.index('Is Novelty (live)')] = 0
    
                            if is_novelty:
                                allEventRow[colNames.index('Is Novelty (ended)')] = 1
    
                            # Mark LIVE novelty on the documented (ENDED) row if live phase ever became active
                            c_live = live_if_cache.get(eventID)
                            if c_live is not None and c_live.get("had_live_novelty", False):
                                allEventRow[colNames.index('Is Novelty (live)')] = 1
    
                            allEventRow[scoreCol] = noveltyScore_end

                            # If this event is already part of a re-ID chain, tag it
                            if _is_chain_member:
                                allEventRow[colNames.index('ReID Chain')] = reid_chain_id_final[eventID]

                            # Restore "true" predicted class/prob for training table
                            if true_predicted_class is not None:
                                allEventRow[colNames.index('Predicted Class')] = true_predicted_class
                            if true_predicted_probability is not None:
                                allEventRow[
                                    colNames.index('Class Confidence')] = true_predicted_probability

                            # ReID real-time alerts: persist matched-alert names + scores for review.
                            # Read without popping — chain expiry needs to merge these
                            # onto the aggregator later (the row's track may become a
                            # chain originator). Cleanup happens at chain finalize or
                            # per-frame orphan sweep below.
                            _ev_hits = _alert_matched.get(eventID)
                            if _ev_hits and 'ReID Alert' in colNames:
                                allEventRow[colNames.index('ReID Alert')] = _format_alert_hits(_ev_hits)

                            documentEventsList.append(allEventRow)
                            documentEventsChunkCounter += 1

                            if (_total_evicted_events + len(documentEventsList)) == initialEventsDocumentation:
                                print(
                                    f'{nowStr} --------> Ch {sensorID}: Done initial documentation for all events.')
    
                            # visual features save: one row per view slot (long format)
                            if event_view_slots is not None and len(event_view_slots) > 0:
                                for view_id, slot_vec in enumerate(event_view_slots):
                                    if np.any(np.isnan(slot_vec)):
                                        continue
                                    row = np.concatenate(([eventID, view_id], slot_vec))
                                    visualFeaturesEventsList.append(row)
    
                            eventStartFrame = int(allEventRow[colNames.index('Start Frame')])
                            eventEndFrame = int(allEventRow[colNames.index('End Frame')])
                            playbackStartFrame = eventStartFrame - saveClipMarginStart
                            playbackEndFrame = eventEndFrame + saveClipMarginEnd
    
                            clip_ids = []
                            if clip_writer is not None:
                                clip_ids = clip_writer.get_clip_ids_for_range(playbackStartFrame, playbackEndFrame)
    
                            allEventRow[colNames.index('Video Clips')] = json.dumps(clip_ids)
                            if clip_gc is not None:
                                clip_gc.add_references(clip_ids)
    
                            if eventID in objectID_path_history_final:
                                # Pull per-frame live novelty flags from cache (if exists),
                                # otherwise default to zeros of the right length.
                                c_live = live_if_cache.get(eventID)
    
                                # Base reference length = your per-frame timestamp history length
                                _n = len(timestamp_path_history_final[eventID])
    
                                if c_live is not None and isinstance(c_live.get("live_anom_frame_flags", None), list):
                                    live_anom_flags = c_live["live_anom_frame_flags"]
                                else:
                                    live_anom_flags = []
    
                                # Align lengths (RIGHT-aligned: keep last frames in place)
                                if _n > 0:
                                    lf = live_anom_flags
                                    if len(lf) < _n:
                                        # pad at BEGINNING
                                        lf = [0] * (_n - len(lf)) + lf
                                    elif len(lf) > _n:
                                        # keep most recent frames
                                        lf = lf[-_n:]
    
                                    live_anom_flags = lf
    
                                # scores (per-frame)
                                if c_live is not None and isinstance(c_live.get("live_score_frame_vals", None), list):
                                    live_score_vals = c_live["live_score_frame_vals"]
                                else:
                                    live_score_vals = []
    
                                # Align to timestamp length (RIGHT-aligned, pad at BEGINNING)
                                if _n > 0:
                                    ls = live_score_vals
                                    if len(ls) < _n:
                                        ls = [np.nan] * (_n - len(ls)) + ls
                                    elif len(ls) > _n:
                                        ls = ls[-_n:]
                                    live_score_vals = ls

                                # explanations (per-frame, same alignment)
                                if c_live is not None and isinstance(c_live.get("live_explanation_texts", None), list):
                                    live_explanation_vals = c_live["live_explanation_texts"]
                                else:
                                    live_explanation_vals = []
                                if _n > 0:
                                    le = live_explanation_vals
                                    if len(le) < _n:
                                        le = [""] * (_n - len(le)) + le
                                    elif len(le) > _n:
                                        le = le[-_n:]
                                    live_explanation_vals = le

                                path_history = {
                                    'objectID': eventID,
                                    'bbox': bboxPath[eventID],
                                    'absVelocity': absVelocity_path_history_final[eventID],
                                    'vX': vX_path_history_final[eventID],
                                    'vY': vY_path_history_final[eventID],
                                    'vSTD': instantaneous_velocitySTD_path_history_final[eventID],
                                    'aspectRatio': aspectRatio_path_history_final[eventID],
                                    'stdX': stdX_path_history_final[eventID],
                                    'stdY': stdY_path_history_final[eventID],
                                    'absStd': absStd_path_history_final[eventID],
                                    'lifeTime': lifeTime_path_history_final[eventID],
                                    'sqrt_area': sqrt_area_path_history_final[eventID],
                                    'path_length': pathLength_path_history_final[eventID],
                                    'detector': detectorMethod_final[eventID],
                                    'class': class_history_final[eventID],
                                    'clip_subclass': clip_prompt_history_final.get(eventID, []),
                                    'majority_class': majority_class_history_final.get(eventID, []),
                                    'majority_confidence': majority_confidence_history_final.get(eventID, []),
                                    'inference_frames': inference_frames_final[eventID],
                                    'time_stamp': timestamp_path_history_final[eventID],
                                    'instantaneous_velocity': instantaneous_velocity_history_final[eventID],
                                    'polygon': polygons_final[eventID],
                                    'live_novelty': live_anom_flags,
                                    'live_score': live_score_vals,
                                    'live_explanation': live_explanation_vals,
                                    'reid_chain_id': reid_chain_id_final.get(eventID),
                                    'reid_chain_trails': _decimate_chain_trails(reid_chain_trails_final.get(eventID, [])),
                                }
                            else:
                                path_history = {}
    
                            jsonData = {
                                'sensorId': sensorID,
                                'nowStr': nowStr,
                                'startFrame': eventStartFrame,
                                'endFrame': eventEndFrame,
                                'playbackStartFrame': playbackStartFrame,
                                'playbackEndFrame': playbackEndFrame,
                                'class': true_predicted_class,
                                'class_confidence': true_predicted_probability,
                                'path_history': path_history,
                            }
    
                            save_event_outputs(
                                path_history=path_history,
                                Events_History_Data_Folder=events_history_dir,
                                eventID=eventID,
                                jsonData=jsonData,
                                cropped_images=cropped_images,
                                resultsDir=resultsDir,
                                sensorID=sensorID,
                                image_saver=image_saver,
                                save_cropped_images=True,
                            )
    
                        # SPARSE logging for plotter (MATCH CONSOLE)
                        # ------------------------------------------------------------
                        # We plot AT MOST ONE point per eventID.
                        #
                        # An event is plotted if it would have produced a console print:
                        #   - LIVE: when the live-novelty hold is first satisfied
                        #           (printed_live_start == True)
                        #   - ENDED: when the ended-event alert fires (is_novelty == True)
                        #
                        # If BOTH LIVE and ENDED occurred for the same event:
                        #   - A SINGLE point is plotted (not two)
                        #   - The event is treated as LIVE for poly / class / timestamp
                        #   - The plotted score is the max of (live_score, ended_score)
                        #
                        # This guarantees:
                        #   - No duplicate points per event
                        #   - Plot semantics match console semantics
                        # ------------------------------------------------------------
    
                        c_live = live_if_cache.get(eventID) or {}
    
                        # If ended alert produced an explanation but live didn't,
                        # store it so the plotter tooltip can display the reason.
                        if ended_expl_text and not c_live.get("last_explanation"):
                            c_live["last_explanation"] = ended_expl_text
    
                        log_sparse_plot_points(
                            event_id=int(eventID),
                            now_str=nowStr,
                            is_novelty=bool(is_novelty),

                            start_polygon=start_polygon,
                            end_polygon=end_polygon,
                            true_predicted_class=true_predicted_class,
                            novelty_event_row=noveltyEventRow,
                            col_names=colNames,

                            novelty_score_end=noveltyScore_end,
                            c_live=c_live,

                            plot_event_idx_by_pc=plot_event_idx_by_pc,
                            plot_event_idx_total_by_poly=plot_event_idx_total_by_poly,
                            rate_bucket_by_pc=rate_bucket_live_by_pc,
                            rate_bucket_total_by_poly=rate_bucket_total_by_poly,

                            bucket_events=BUCKET_EVENTS,

                            score_writer=score_writer,
                            rate_writer=rate_writer,
                        )
    
                        c_live = live_if_cache.get(eventID)
                        if c_live is not None:
                            rows = c_live.get("pending_live_alert_rows", [])
                            for r in rows:
                                noveltyObj_live.predict(r, update_model=True)
    
                        live_if_cache.pop(eventID, None)
    
                    if documentEventsChunkCounter >= documentEventsChunkSize:
                        documentEventsChunkCounter = 0
                        _need_chunk_save = True

                # Catch parts deferred AFTER their chain already expired this frame
                # (orphan path: chain expiry runs before events loop, so the part's
                # deferred-doc snapshot doesn't exist yet at the original flush).
                if _chains_flushed_this_frame or _chains_discarded_this_frame:
                    for _pd_id in list(_reid_pending_docs.keys()):
                        _pd = _reid_pending_docs[_pd_id]
                        _pd_chain = _pd.get('chain_id')
                        _belongs = _pd_id if _pd_id in _chains_flushed_this_frame or _pd_id in _chains_discarded_this_frame else _pd_chain
                        if _belongs is None:
                            continue

                        if _belongs in _chains_flushed_this_frame:
                            _pd_doc = _reid_pending_docs.pop(_pd_id)
                            _ev_hits = _consume_alert_hits(_pd_id)
                            if _ev_hits and 'ReID Alert' in colNames:
                                _pd_doc['allEventRow'][colNames.index('ReID Alert')] = _format_alert_hits(_ev_hits)
                            documentEventsList.append(_pd_doc['allEventRow'])
                            documentEventsChunkCounter += 1
                            if _pd_doc.get('path_history'):
                                save_event_outputs(
                                    path_history=_pd_doc['path_history'],
                                    Events_History_Data_Folder=events_history_dir,
                                    eventID=_pd_id,
                                    jsonData=_pd_doc['jsonData'],
                                    cropped_images=_pd_doc.get('cropped_images', []),
                                    resultsDir=resultsDir,
                                    sensorID=sensorID,
                                    image_saver=image_saver,
                                    save_cropped_images=True,
                                )
                        elif _belongs in _chains_discarded_this_frame:
                            _pd_doc = _reid_pending_docs.pop(_pd_id)
                            _consume_alert_hits(_pd_id)
                            _held = _pd_doc.get('held_clip_ids', [])
                            if clip_gc is not None and _held:
                                clip_gc.remove_references(_held)

                    # Strip orphan ReID Chain tags from rows that the events loop
                    # documented for chains discarded earlier this frame (the
                    # original strip at chain-expiry time couldn't see them yet).
                    if _chains_discarded_this_frame:
                        _rc_col = colNames.index('ReID Chain')
                        for _row in documentEventsList:
                            _rc_val = _row[_rc_col]
                            if _rc_val is not None and _rc_val != '' and not (isinstance(_rc_val, float) and pd.isna(_rc_val)):
                                try:
                                    if int(float(_rc_val)) in _chains_discarded_this_frame:
                                        _row[_rc_col] = ''
                                except (ValueError, TypeError):
                                    pass

                # Clean expired pending docs (match gallery expiry) + release held clips
                # BUT keep docs whose chain is still active in _reid_live_events
                # Use video time (frame_time) for expiry to match gallery expiry in tracker
                if _reid_pending_docs:
                    _active_chains = set(_reid_live_events.keys())
                    _expired = []
                    for k, v in _reid_pending_docs.items():
                        if frame_time - v.get('frame_time', 0) > ct.reid_max_reappear_time:
                            # Check if this doc belongs to an active chain
                            _row = v.get('allEventRow', [0]*len(colNames))
                            _pd_chain_val = _row[colNames.index('ReID Chain')] if len(_row) > colNames.index('ReID Chain') else None
                            _pd_chain_f = None
                            if _pd_chain_val is not None and _pd_chain_val != '' and _pd_chain_val != 0:
                                try:
                                    _pd_chain_f = float(_pd_chain_val)
                                except (ValueError, TypeError):
                                    pass
                            _is_originator_of_active = float(k) in _active_chains
                            if _pd_chain_f in _active_chains or _is_originator_of_active:
                                v['frame_time'] = frame_time  # refresh — chain is still live
                                continue
                            _expired.append(k)
                    for k in _expired:
                        held = _reid_pending_docs[k].get('held_clip_ids', [])
                        if clip_gc is not None and held:
                            clip_gc.remove_references(held)
                        del _reid_pending_docs[k]
                        _consume_alert_hits(k)

                # Orphan alert-state sweep: track fired an alert, was immediate-
                # doc'd, never joined a chain, and is now dead. The other cleanup
                # paths only fire on chain finalize / pending-doc expiry, so these
                # would leak forever otherwise. Exemptions: alive tracks, pending
                # docs, gallery entries (originator may yet be re-IDed), AND any
                # track that's already a part of a live chain (the chain merge
                # at expiry needs the entry to survive).
                if _alert_matched:
                    _live_chain_keys = set(_reid_live_events.keys())
                    _gallery_keys = set(getattr(ct, 'reid_gallery', {}).keys()) if appearance_reid else set()
                    _live_chain_part_ids = set()
                    for _rle_v in _reid_live_events.values():
                        _live_chain_part_ids.update(_rle_v.get('frame_part_ids', {}).values())
                    for _oid in [_o for _o in _alert_matched
                                 if _o not in boundingBoxs
                                 and _o not in _reid_pending_docs
                                 and _o not in _live_chain_keys
                                 and _o not in _gallery_keys
                                 and _o not in _live_chain_part_ids]:
                        _consume_alert_hits(_oid)

                # Check if eventsReview requested a save
                _viewer_requested_save = False
                if os.path.exists(_req_flag_path):
                    try:
                        os.remove(_req_flag_path)
                        save_all_events_flag = True
                        _viewer_requested_save = True
                    except FileNotFoundError:
                        pass

                # Check if eventsReview wrote the file (User Class edits)
                if os.path.exists(_viewer_saved_flag_path):
                    try:
                        os.remove(_viewer_saved_flag_path)
                    except FileNotFoundError:
                        pass
                    # Read User Class only from the OPEN partition (closed partitions
                    # retain eventsReview's edits on disk — pipeline won't touch them)
                    _open_part_path = display_utils.partition_path(_events_partition_dir, _partition_idx)
                    if os.path.exists(_open_part_path):
                        try:
                            _uc_df = pd.read_csv(_open_part_path,
                                                 usecols=['Object ID', 'User Class'],
                                                 on_bad_lines='skip')
                            _uc_map = dict(zip(_uc_df['Object ID'], _uc_df['User Class']))
                            _uc_idx = colNames.index('User Class')
                            _oid_idx = colNames.index('Object ID')
                            for _row in documentEventsList:
                                _oid = _row[_oid_idx]
                                if _oid in _uc_map and pd.notna(_uc_map[_oid]):
                                    _row[_uc_idx] = _uc_map[_oid]
                        except Exception:
                            pass
                    _need_chunk_save = True  # trigger save this cycle

                if save_all_events_flag or _need_chunk_save:
                    if save_all_events_flag:
                        print('Save all events data')
                    save_all_events_flag = False
                    _save_display_until = time.time() + 0.5

                    # Snapshot open partition, stripping ReID Chain from still-live chains
                    _save_events_list = _strip_live_reid_chains(
                        documentEventsList, colNames,
                        _reid_live_events if appearance_reid else {})
                    _save_vf_list = list(visualFeaturesEventsList)

                    _signal_done = _viewer_requested_save
                    _ev_part_path = display_utils.partition_path(_events_partition_dir, _partition_idx)
                    _vf_part_path = display_utils.partition_path(_vf_partition_dir, _partition_idx)

                    def _bg_chunk_save(_el=_save_events_list, _cn=colNames,
                                       _fn=_ev_part_path,
                                       _vf=_save_vf_list, _vc=visualFeatureColNames,
                                       _vfn=_vf_part_path,
                                       _sig=_signal_done, _df=_done_flag_path):
                        # Always full-write the open partition (it's small)
                        display_utils.write_single_partition(_el, _cn, _fn)
                        display_utils.write_single_partition(_vf, _vc, _vfn,
                                                            sort_by_datetime=False)
                        if _sig:
                            try:
                                open(_df, 'w').close()
                            except OSError:
                                pass

                    from videoClipsHelper import _json_writer_pool
                    _json_writer_pool.submit(_bg_chunk_save)

                    # Flush ReID debug buffer (append to CSV)
                    if _reid_debug_path is not None:
                        _dbg_rows = ct.drain_reid_debug()
                        if _dbg_rows:
                            _dbg_cols = ct.REID_DEBUG_COLUMNS
                            def _bg_reid_debug_save(_rows=_dbg_rows, _cols=_dbg_cols, _path=_reid_debug_path):
                                import csv as _csv
                                _write_header = not os.path.exists(_path)
                                try:
                                    with open(_path, 'a', newline='') as f:
                                        w = _csv.DictWriter(f, fieldnames=_cols, extrasaction='ignore')
                                        if _write_header:
                                            w.writeheader()
                                        w.writerows(_rows)
                                except OSError:
                                    pass
                            _json_writer_pool.submit(_bg_reid_debug_save)

                        # Prune already-on-disk rows for chains discarded inline.
                        if _reid_debug_chains_to_clean and _reid_debug_path is not None:
                            _drop_chains = set(_reid_debug_chains_to_clean)
                            _reid_debug_chains_to_clean.clear()
                            _json_writer_pool.submit(
                                _prune_reid_debug_chains, _reid_debug_path, _drop_chains
                            )

                    # Flush OCSORT tracking debug buffer (append plain text lines)
                    if _tracking_debug_path is not None and getattr(ct, 'ocsort', None) is not None:
                        _trk_lines = ct.ocsort.drain_debug_log()
                        if _trk_lines:
                            def _bg_tracking_debug_save(_lines=_trk_lines, _path=_tracking_debug_path):
                                try:
                                    with open(_path, 'a') as f:
                                        f.write("\n".join(_lines) + "\n")
                                except OSError:
                                    pass
                            _json_writer_pool.submit(_bg_tracking_debug_save)

                    # Check if open partition can be moved to pending close
                    _can_close = len(documentEventsList) >= _partition_size
                    if _can_close:
                        _pc_live_chains = set()
                        if appearance_reid and _reid_live_events:
                            _live_cids = {float(k) for k in _reid_live_events}
                            _rc_idx = colNames.index('ReID Chain')
                            for _r in documentEventsList:
                                _v = _r[_rc_idx]
                                if _v is not None and _v != '':
                                    try:
                                        _vf2 = float(_v)
                                        if not np.isnan(_vf2) and _vf2 in _live_cids:
                                            _pc_live_chains.add(_vf2)
                                    except (ValueError, TypeError):
                                        pass

                        if _pc_live_chains:
                            _pending_close_partitions.append({
                                'idx': _partition_idx,
                                'events': documentEventsList,
                                'vf': visualFeaturesEventsList,
                                'live_chains': _pc_live_chains,
                            })
                            print(f'[sensor {sensorID}] Partition {_partition_idx} pending close '
                                  f'({len(_pc_live_chains)} live chains), '
                                  f'starting partition {_partition_idx + 1}')
                            if len(_pending_close_partitions) > 5:
                                print(f'[sensor {sensorID}] WARNING: {len(_pending_close_partitions)} '
                                      f'partitions pending close — long-lived ReID chains?')
                        else:
                            # No live chains — _bg_chunk_save already wrote the final version
                            print(f'[sensor {sensorID}] Closed partition {_partition_idx}, '
                                  f'starting partition {_partition_idx + 1}')

                        _total_evicted_events += len(documentEventsList)
                        _total_evicted_vf += len(visualFeaturesEventsList)
                        documentEventsList = []
                        visualFeaturesEventsList = []
                        documentEventsChunkCounter = 0
                        _partition_idx += 1

                    # Finalize pending partitions whose live chains have all resolved
                    if _pending_close_partitions:
                        _live_cids_now = {float(k) for k in _reid_live_events} if _reid_live_events else set()
                        _still_pending = []
                        for _pc in _pending_close_partitions:
                            _pc['live_chains'] &= _live_cids_now
                            if _pc['live_chains']:
                                _still_pending.append(_pc)
                                continue
                            _pc_idx = _pc['idx']
                            _pc_ev_path = display_utils.partition_path(_events_partition_dir, _pc_idx)
                            _pc_vf_path = display_utils.partition_path(_vf_partition_dir, _pc_idx)
                            _pc_events = _pc['events']
                            _pc_vf = _pc['vf']
                            def _bg_finalize(_el=_pc_events, _cn=colNames, _fn=_pc_ev_path,
                                             _vf=_pc_vf, _vc=visualFeatureColNames, _vfn=_pc_vf_path):
                                # Merge User Class from on-disk version (eventsReview may have updated)
                                try:
                                    _disk = pd.read_csv(_fn, usecols=['Object ID', 'User Class'],
                                                        on_bad_lines='skip')
                                    _uc = dict(zip(_disk['Object ID'], _disk['User Class']))
                                    _uc_i = _cn.index('User Class')
                                    _oid_i = _cn.index('Object ID')
                                    for _r in _el:
                                        _o = _r[_oid_i]
                                        if _o in _uc and pd.notna(_uc[_o]):
                                            _r[_uc_i] = _uc[_o]
                                except Exception:
                                    pass
                                display_utils.write_single_partition(_el, _cn, _fn)
                                display_utils.write_single_partition(_vf, _vc, _vfn, sort_by_datetime=False)
                            _json_writer_pool.submit(_bg_finalize)
                            print(f'[sensor {sensorID}] Finalized pending partition {_pc_idx}')
                        _pending_close_partitions = _still_pending

                    # snapshot in MAIN thread (fast), write in BG thread (can be slower)
                    try:
                        states = [
                            (proto_end_path, noveltyObj_ended.get_state()),
                            (proto_live_path, noveltyObj_live.get_state()),
                        ]
                        proto_saver.submit(states)
                    except Exception as e:
                        print(f"[PROTO][WARN] snapshot/save submit failed: {e}")

                    if clip_classification and clip_classifier is not None:
                        clip_classifier.save_subclass_stats(data_dir)

                # Checkpoint save every 30 frames (~1 sec) instead of every frame
                if frameID % 30 == 0:
                    display_utils.saveContinueDetails(maxObjectID, frameID, noveltyFeaturesLabels,
                                                continuePointFileName, frame_time,
                                                vs._file_playlist_idx, vs._playlist_time_offset)
    
                endProcessTime = time.time()
                _tp_events = time.perf_counter()
    
                documentEventsListCount = _total_evicted_events + len(documentEventsList)

            if showTrackerOutput:
                clip_q = getattr(clip_writer, 'qsize', lambda: -1)()

                # Always render polygon overlay (cheap) so it doesn't
                # flicker when tracker is skipped.
                if ((self.show_polygons or self.poly_editor.help_visible or self.poly_editor.editor_mode is not None)
                        and yolo_overlay_mode == 0):
                    self.poly_editor.render_overlay(self.current_frame_display)


                if _exit_confirm:
                    h, w = self.current_frame_display.shape[:2]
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
                    overlay = self.current_frame_display.copy()
                    cv.rectangle(overlay, (bx, by), (bx + box_w, by + box_h), (0, 0, 0), -1)
                    cv.addWeighted(overlay, 0.55, self.current_frame_display, 0.45, 0, self.current_frame_display)
                    cv.rectangle(self.current_frame_display, (bx, by), (bx + box_w, by + box_h), (0, 0, 220), 2)
                    cv.putText(self.current_frame_display, msg1,
                               (bx + pad, by + pad + th1), font, scale, (0, 0, 220), thick, cv.LINE_AA)
                    cv.putText(self.current_frame_display, msg2,
                               (bx + pad, by + pad + th1 + gap + th2), font, scale, (180, 180, 180), thick, cv.LINE_AA)

                # Always update panel status (cheap; needed for video write).
                # Under pressure: show frame without panel (skip hstack).
                # Normal: show frame + panel composite.
                if self.control_panel is not None:
                    self.control_panel.update_toggles({
                        'reid':        appearance_reid,
                        'explain_anomaly': show_explain_anomaly,
                        'metadata':    self.panzoom.display_meta_data,
                        'polygons':    self.show_polygons,
                        'fgmask':      display_fgmask,
                        'all_yolo':    yolo_overlay_mode != 0,
                        'save_all':    record_all_non_background,
                        'more_controls': show_more_controls,
                    })
                    self.control_panel.update_status({
                        'now':                  now,
                        'fps':                  FPS,
                        'fps_max_mean':         FPS_max_mean,
                        'frame_id':             frameID,
                        'new_detections':       newEventsCount,
                        'tracked_bbs':          len(boundingBoxs),
                        'tracked_ocsort':       ct.ocsort_tracker_len,
                        'track_time':           ocsort_track_time,
                        'documented':           documentEventsListCount,
                        'input_queue':          frame_buffer_size,
                        'clip_queue':           clip_q,
                        'crop_text':            crop_text,
                        'save_all_events':      record_all_non_background,
                        'save_all_events_flag': time.time() < _save_display_until,
                        'calibrating':          calibrate_mog2_thresholds,
                        'skip_tracking':        _skip_tracker,
                    })
                    # Clear toast when events viewer signals ready
                    if self.control_panel._toast_text and os.path.exists(_events_viewer_ready_path):
                        self.control_panel._toast_text = None
                        self.control_panel._layout_dirty = True
                        try:
                            os.remove(_events_viewer_ready_path)
                        except FileNotFoundError:
                            pass
                    panel_canvas = self.control_panel.render()
                    cv.imshow(tracker_window_name, np.hstack([self.current_frame_display, panel_canvas]))
                else:
                    cv.imshow(tracker_window_name, self.current_frame_display)

                # Mirror live telemetry into the Qt status bar (no-op on non-Qt
                # builds). Throttled to ~5 Hz; the toolbar / status-bar chrome
                # itself is always present on the Qt-expanded window.
                if frameID % 5 == 0 and qtg.qt_available():
                    _mode = " · ".join(filter(None, [
                        "REC-ALL" if record_all_non_background      else "",
                        "YOLO"    if yolo_overlay_mode             else "",
                        "META"    if self.panzoom.display_meta_data else "",
                        "RE-ID"   if appearance_reid               else "",
                    ]))
                    qtg.status_bar(
                        tracker_window_name,
                        f"Sensor {sensorID}    {FPS:.1f} FPS    tracks {len(boundingBoxs)}    "
                        f"new {newEventsCount}    documented {documentEventsListCount}    "
                        f"in-Q {frame_buffer_size}" + (f"    [ {_mode} ]" if _mode else ""))

            _tp_display = time.perf_counter()

            if writeDetectorVideos:
                if self.control_panel is not None:
                    # Re-use panel_canvas if already rendered this frame, otherwise render now
                    if not showTrackerOutput:
                        self.control_panel.update_toggles({
                            'reid':        appearance_reid,
                            'explain_anomaly': show_explain_anomaly,
                            'metadata':    self.panzoom.display_meta_data,
                            'polygons':    self.show_polygons,
                            'fgmask':      display_fgmask,
                            'all_yolo':    yolo_overlay_mode != 0,
                            'save_all':    record_all_non_background,
                            })
                        self.control_panel.update_status({
                            'now':                  now,
                            'fps':                  FPS,
                            'fps_max':              FPS_max,
                            'fps_max_mean':         FPS_max_mean,
                            'frame_id':             frameID,
                            'new_detections':       newEventsCount,
                            'tracked_bbs':          len(boundingBoxs),
                            'tracked_ocsort':       ct.ocsort_tracker_len,
                            'track_time':           ocsort_track_time,
                            'documented':           documentEventsListCount,
                            'input_queue':          frame_buffer_size,
                            'clip_queue':           clip_q,
                            'crop_text':            crop_text,
                            'save_all_events':      record_all_non_background,
                            'save_all_events_flag': time.time() < _save_display_until,
                            'calibrating':          calibrate_mog2_thresholds,
                            'skip_tracking':        _skip_tracker,
                        })
                    det_frame = np.hstack([self.current_frame_display, self.control_panel.render()])
                    detectorVideoOut.write(det_frame)
                else:
                    detectorVideoOut.write(self.current_frame_display)

            if writeUserVideos:
                userVideoOut.write(userFrame)

            if showUserFrameOutput:
                cv.imshow(f"Camera {sensorID}", userFrame)

            if send_RTSP_stream:
                if vs.rtsp_stream is not None and vs.rtsp_stream.isOpened() and send_RTSP_stream:
                    # start_time = time.time()
                    rtsp_frame = cv.resize(userFrame, (self.rtsp_w, self.rtsp_h)) if (self.rtsp_w, self.rtsp_h) != (self.display_width, self.display_height) else userFrame
                    streamer.push(rtsp_frame)
                    # vs.rtsp_stream.write(userFrame)
                    # print(f'[sensor {sensorID}] Write rtsp time {(time.time()-start_time)*1000:.1f} mesc')

            _tp_vidwrite = time.perf_counter()

            if showUserFrameOutput or showTrackerOutput:
                raw_key  = cv.waitKey(1)
                # Keep a frame reference for SAM (stores BGR without conversion;
                # only converts to RGB when SAM model is actually loaded)
                self.poly_editor.set_frame_for_sam(ct.full_frame)
                # Route to polygon editor first (handles N, I, Enter, Bksp, Del, W, L, H, ESC)
                key_consumed = False
                if raw_key != -1:
                    key_consumed = self.poly_editor.handle_key(raw_key)
                keyboard = raw_key & 0xFF

                if not key_consumed:
                    if keyboard == 27:
                        if _exit_confirm:
                            stop_event.set()
                        else:
                            _exit_confirm = True
                    elif _exit_confirm and raw_key != -1:
                        _exit_confirm = False  # any other key cancels
                    elif keyboard == ord('r'):
                        appearance_reid = not appearance_reid
                        ct.appearance_reid = appearance_reid
                        self._ui_reid = appearance_reid
                        self._save_ui_state()
                        print(f"Appearance Re-ID: {'ON' if appearance_reid else 'OFF'}")
                        qtg.overlay(tracker_window_name, f"Appearance Re-ID: {'ON' if appearance_reid else 'OFF'}")
                    elif keyboard == 32:
                        save_all_events_flag = True
                        qtg.overlay(tracker_window_name, "Flushing data to disk…")
                    elif keyboard == ord('s') or keyboard == ord('S'):
                        save_video_frame_count = max_frames_video_save
                        qtg.overlay(tracker_window_name, "Saving video clip…")
                    elif keyboard == ord('o'):  # o → open / refresh
                        try:
                            rate_writer.flush(force=True)
                            score_writer.flush(force=True)
                        except Exception:
                            pass
                        plotter.plot()
                    elif keyboard == ord('O'):  # Shift+O → close all plots
                        plotter.close_all()
                    elif keyboard == ord('u'):
                        yolo_overlay_mode = (yolo_overlay_mode + 1) % 3
                        print(f"YOLO overlay: {_YOLO_OVERLAY_MODE_NAMES[yolo_overlay_mode]}")
                        qtg.overlay(tracker_window_name, f"YOLO overlay: {_YOLO_OVERLAY_MODE_NAMES[yolo_overlay_mode]}")
                    elif keyboard == ord('a'):
                        record_all_non_background = not record_all_non_background
                        print(f'Record all non-background was set to {record_all_non_background}')
                        qtg.overlay(tracker_window_name, f"Save-all events: {'ON' if record_all_non_background else 'OFF'}")
                    elif keyboard == ord('m'):
                        self.panzoom.display_meta_data = not self.panzoom.display_meta_data
                        self._ui_metadata = self.panzoom.display_meta_data
                        self._save_ui_state()
                        qtg.overlay(tracker_window_name, f"Metadata overlay: {'ON' if self.panzoom.display_meta_data else 'OFF'}")
                    elif keyboard == ord('k'):
                        print()
                        noveltyObj_live.dump_protos()
                        noveltyObj_ended.dump_protos()
                        print()
                    elif keyboard == ord('p'):
                        self.show_polygons = not self.show_polygons
                        self.poly_editor.polygons_visible = self.show_polygons
                        self._save_ui_state()
                        print(f"Polygons: {'ON' if self.show_polygons else 'OFF'}")
                        qtg.overlay(tracker_window_name, f"Polygons: {'ON' if self.show_polygons else 'OFF'}")
                    elif keyboard == ord('f'):
                        display_fgmask = not display_fgmask
                        if not display_fgmask:
                            cv.destroyWindow("fg mask")
                        print(f"Foreground mask: {'ON' if display_fgmask else 'OFF'}")
                        qtg.overlay(tracker_window_name, f"Foreground mask: {'ON' if display_fgmask else 'OFF'}")

            _tp_waitkey = time.perf_counter()

            if _timing_csv_writer is not None:
                _max_bblen = max((len(v) for v in boundingBoxs.values()), default=0)
                _total_bblen = sum(len(v) for v in boundingBoxs.values())
                _timing_csv_writer.writerow([
                    frameID, frame_buffer_size, len(rects), len(boundingBoxs),
                    ct.ocsort_tracker_len or 0, _max_bblen, _total_bblen,
                    (t1 - t0) * 1000,               # t_clip_write
                    (t2 - t1) * 1000,               # t_panzoom
                    (_tp_mog2 - t4) * 1000,         # t_mog2
                    (_tp_morphcc - _tp_mog2) * 1000, # t_morphology_cc
                    (_tp_ignore - _tp_morphcc) * 1000, # t_ignore_filter
                    (_tp_nms - _tp_ignore) * 1000,   # t_nms
                    (_tp_tracker - _tp_nms) * 1000,  # t_tracker_update
                    (_tp_live_if - _tp_tracker) * 1000, # t_live_if_loop
                    (_tp_bb_draw - _tp_live_if) * 1000, # t_bb_draw_loop
                    _trail_time_acc * 1000,          # t_trail_compute
                    (_tp_events - _tp_bb_draw) * 1000,  # t_events
                    (_tp_display - _tp_events) * 1000,  # t_display
                    (_tp_vidwrite - _tp_display) * 1000, # t_video_write
                    (_tp_waitkey - _tp_vidwrite) * 1000, # t_waitkey
                    (_tp_waitkey - t0) * 1000,       # t_total
                ])
                if frameID % 100 == 0:
                    _timing_csv_file.flush()

            # Periodic timing summary to console
            if _timing_enabled and frameID % 50 == 0 and frameID > 30:
                _t_total_ms = (_tp_waitkey - t0) * 1000
                _t_mog2_ms = (_tp_mog2 - t4) * 1000
                _t_tracker_ms = (_tp_tracker - _tp_nms) * 1000
                _t_bb_ms = (_tp_bb_draw - _tp_live_if) * 1000
                _t_trail_ms = _trail_time_acc * 1000
                _t_display_ms = (_tp_display - _tp_events) * 1000
                _max_bblen = max((len(v) for v in boundingBoxs.values()), default=0)
                _clip_ms = getattr(ct, '_t_batch_inference', 0)
                _dereg_ms = getattr(ct, '_t_deregister', 0)
                print(f"[TIMING] f{frameID} buf={frame_buffer_size} objs={len(boundingBoxs)} "
                      f"maxBB={_max_bblen} | total={_t_total_ms:.1f} mog2={_t_mog2_ms:.1f} "
                      f"tracker={_t_tracker_ms:.1f}(clip={_clip_ms:.1f} dereg={_dereg_ms:.1f}) "
                      f"bb_draw={_t_bb_ms:.1f} trail={_t_trail_ms:.1f} display={_t_display_ms:.1f}")
            # Spike detector — catch any frame >30ms
            elif _timing_enabled and (_tp_waitkey - t0) * 1000 > 30 and frameID > 30:
                _t_total_ms = (_tp_waitkey - t0) * 1000
                _max_bblen = max((len(v) for v in boundingBoxs.values()), default=0)
                _clip_ms = getattr(ct, '_t_batch_inference', 0)
                _dereg_ms = getattr(ct, '_t_deregister', 0)
                print(f"[SPIKE] f{frameID} buf={frame_buffer_size} objs={len(boundingBoxs)} "
                      f"maxBB={_max_bblen} | total={_t_total_ms:.1f} "
                      f"mog2={(_tp_mog2-t4)*1000:.1f} "
                      f"tracker={(_tp_tracker-_tp_nms)*1000:.1f}(clip={_clip_ms:.1f} dereg={_dereg_ms:.1f}) "
                      f"bb_draw={(_tp_bb_draw-_tp_live_if)*1000:.1f} trail={_trail_time_acc*1000:.1f} "
                      f"display={(_tp_display-_tp_events)*1000:.1f}")

            process_time = endProcessTime - startProcessTime

            endFrameTime = time.time()
            fps.append(1 / (endFrameTime - startFrameTime))
            startFrameTime = time.time()

            FPS = np.median(fps)

            fps_max.append(1 / process_time)
            FPS_max_mean = np.mean(fps_max)
            FPS_max = fps_max[-1]

        if vs.endOfFile:
            print('[INFO] Reached end of file')
            stop_event.set()

        vs.stopThread = True
        if not vs.frame_queue.empty():
            _, _, _ = vs.frame_queue.get_nowait()
        vs.thread.join()
        time.sleep(0.1)
        vs.capture.release()

        if _timing_csv_file is not None:
            _timing_csv_file.close()
            print(f"[TIMING] Saved per-frame timing to {_timing_csv_path}")

        # --- make sure plotter process closes ---
        try:
            plotter.stop()
        except Exception:
            pass

        cv.destroyAllWindows()

        # ── ReID shutdown: drop live chains (incomplete tracker state) ──
        # Live ReID aggregator events are NOT documented at shutdown because
        # tracker state is partially cleaned up, leading to inaccurate trails,
        # positions, and path lengths.  Strip the ReID Chain tag from any
        # already-documented member rows so they become regular events and
        # the validation doesn't expect a missing aggregator.
        _reid_chain_col = colNames.index('ReID Chain')
        _reid_evt_col = colNames.index('Is ReID Event')
        _live_chain_ids = set()
        for _shut_chain_id, _rle in list(_reid_live_events.items()):
            _live_chain_ids.add(float(_shut_chain_id))
            # Discard deferred pending docs for this chain (aggregator never scored)
            for _pd_id in list(_reid_pending_docs.keys()):
                _pd = _reid_pending_docs[_pd_id]
                _pd_row = _pd.get('allEventRow', [0]*len(colNames))
                _pd_chain = _pd_row[_reid_chain_col] if len(_pd_row) > _reid_chain_col else None
                _pd_is_origin = (float(_pd_id) == float(_shut_chain_id))
                _pd_is_member = (pd.notna(_pd_chain) and _pd_chain != '' and float(_pd_chain) == float(_shut_chain_id))
                if _pd_is_origin or _pd_is_member:
                    _pd_doc = _reid_pending_docs.pop(_pd_id)
                    _held = _pd_doc.get('held_clip_ids', [])
                    if clip_gc is not None and _held:
                        clip_gc.remove_references(_held)

        # Strip ReID Chain from already-documented rows that belong to live chains
        # — includes the open partition AND any pending-close partitions
        _all_shutdown_event_lists = [documentEventsList]
        for _pc in _pending_close_partitions:
            _all_shutdown_event_lists.append(_pc['events'])
        for _evt_list in _all_shutdown_event_lists:
            for _row in _evt_list:
                if _row and _row[_reid_chain_col] != '' and not pd.isna(_row[_reid_chain_col]):
                    if float(_row[_reid_chain_col]) in _live_chain_ids and _row[_reid_evt_col] != 1:
                        _row[_reid_chain_col] = ''

        # Update JSON files on disk to remove chain references for these members
        for _evt_list in _all_shutdown_event_lists:
            for _row in _evt_list:
                _oid = _row[colNames.index('Object ID')] if _row else None
                if _oid is not None and _row[_reid_chain_col] == '':
                    _jp = os.path.join(events_history_dir, f'{int(_oid)}.json')
                    if os.path.isfile(_jp):
                        try:
                            with open(_jp, 'r') as _jf:
                                _jdata = json.load(_jf)
                            _ph = _jdata.get('path_history', {})
                            if _ph.get('reid_chain_id') is not None and float(_ph['reid_chain_id']) in _live_chain_ids:
                                _ph.pop('reid_chain_id', None)
                                _ph.pop('reid_chain_trails', None)
                                with open(_jp, 'w') as _jf:
                                    json.dump(_jdata, _jf)
                        except Exception:
                            pass

        # Discard any remaining pending docs (aggregator never ended/scored)
        for _pd_id in list(_reid_pending_docs.keys()):
            _pd_doc = _reid_pending_docs.pop(_pd_id)
            _held = _pd_doc.get('held_clip_ids', [])
            if clip_gc is not None and _held:
                clip_gc.remove_references(_held)

        # Remove rows for live chains from reid_debug.csv so the verifier
        # doesn't report false positives for incomplete chains.
        if _reid_debug_path is not None and _live_chain_ids:
            _removed = _prune_reid_debug_chains(_reid_debug_path, _live_chain_ids)
            if _removed > 0:
                print(f"[ReID shutdown] Removed {_removed} reid_debug rows "
                      f"for {len(_live_chain_ids)} live chains")
            elif _removed < 0:
                print(f"[ReID shutdown] Warning: could not clean reid_debug.csv")

        # Final drain of OCSORT tracking debug buffer at shutdown
        if _tracking_debug_path is not None and getattr(ct, 'ocsort', None) is not None:
            _tail_lines = ct.ocsort.drain_debug_log()
            if _tail_lines:
                try:
                    with open(_tracking_debug_path, 'a') as f:
                        f.write("\n".join(_tail_lines) + "\n")
                except OSError:
                    pass

        display_utils.saveContinueDetails(maxObjectID, frameID, noveltyFeaturesLabels,
                                    continuePointFileName, frame_time,
                                    vs._file_playlist_idx, vs._playlist_time_offset)

        # Write the open partition and any pending-close partitions at shutdown
        _shutdown_ev_path = display_utils.partition_path(_events_partition_dir, _partition_idx)
        _shutdown_vf_path = display_utils.partition_path(_vf_partition_dir, _partition_idx)
        display_utils.write_single_partition(documentEventsList, colNames, _shutdown_ev_path)
        display_utils.write_single_partition(visualFeaturesEventsList, visualFeatureColNames,
                                             _shutdown_vf_path, sort_by_datetime=False)
        for _pc in _pending_close_partitions:
            _pc_ev_path = display_utils.partition_path(_events_partition_dir, _pc['idx'])
            _pc_vf_path = display_utils.partition_path(_vf_partition_dir, _pc['idx'])
            # Merge User Class from on-disk version before overwriting
            try:
                _disk = pd.read_csv(_pc_ev_path, usecols=['Object ID', 'User Class'],
                                    on_bad_lines='skip')
                _uc = dict(zip(_disk['Object ID'], _disk['User Class']))
                _uc_i = colNames.index('User Class')
                _oid_i = colNames.index('Object ID')
                for _r in _pc['events']:
                    _o = _r[_oid_i]
                    if _o in _uc and pd.notna(_uc[_o]):
                        _r[_uc_i] = _uc[_o]
            except Exception:
                pass
            display_utils.write_single_partition(_pc['events'], colNames, _pc_ev_path)
            display_utils.write_single_partition(_pc['vf'], visualFeatureColNames,
                                                 _pc_vf_path, sort_by_datetime=False)
        _pending_close_partitions.clear()

        if writeRawVideos and rawVideoOut:            rawVideoOut.release()
        if writeDetectorVideos and detectorVideoOut:  detectorVideoOut.release()
        if writeUserVideos and userVideoOut:          userVideoOut.release()

        if pan_zoom_mouse_listener:
            pan_zoom_listener_thread.join(timeout=2.0)

        if fusion_classification and trt is not None:
            trt.stop_inference_thread()

        if send_RTSP_stream:
            streamer.stop()

        if saveVideoClips and clip_writer is not None:
            clip_writer.stop()

        if clip_gc is not None:
            clip_gc.stop()

        try:
            states = [
                (proto_end_path, noveltyObj_ended.get_state()),
                (proto_live_path, noveltyObj_live.get_state()),
            ]
            proto_saver.submit(states)
            proto_saver.shutdown()
        except Exception:
            pass

        try:
            rate_writer.close()
        except Exception:
            pass
        try:
            score_writer.close()
        except Exception:
            pass

    # ------------------------------------------------------------------
    # Trail colour helpers
    # ------------------------------------------------------------------

    def _pick_most_distant_color(self, used_colors):
        """Pick the palette colour with maximum minimum LAB distance from *used_colors*.

        Falls back to rotating index when *used_colors* is empty.
        All colours must come from self._trail_palette.
        """
        pal = self._trail_palette
        n = len(pal)
        if not used_colors:
            c = pal[self._trail_color_next % n]
            self._trail_color_next += 1
            return c
        used_lab = np.array([self._palette_bgr_to_lab[c] for c in used_colors], dtype=np.float32)
        best_col = None
        best_dist = -1.0
        for idx in range(n):
            c = pal[idx]
            if c in used_colors:
                continue
            dists = np.linalg.norm(used_lab - self._trail_palette_lab[idx], axis=1)
            min_d = float(dists.min())
            if min_d > best_dist:
                best_dist = min_d
                best_col = c
        if best_col is None:
            best_col = pal[self._trail_color_next % n]
            self._trail_color_next += 1
        return best_col

    # ------------------------------------------------------------------
    # Coordinate helpers
    # ------------------------------------------------------------------

    def _raw_bbox_to_full(self, bbox):
        """Convert a raw-resolution bbox to working resolution for rendering.

        bbox format: [x1, y1, x2, y2, ...extra fields preserved...]
        Returns a new list; extra fields are copied as-is.
        """
        return [
            int(bbox[0] / self.sx),
            int(bbox[1] / self.sy),
            int(bbox[2] / self.sx),
            int(bbox[3] / self.sy),
        ] + list(bbox[4:])

    def _render_tuner_overlay(self, frame, active_crop, draw_anchors):
        """Mirror yolo_scene_tuner.py's overlay on the live display.

        Draws StationarityFilter slots: anchors (thickness 1, when
        draw_anchors=True) and matched moving dets (thickness 2). Color is
        sid-derived; labels are non-overlapping. Slot bboxes are in raw
        coords, projected raw→working→display via sx/sy + active_crop +
        display_width.
        """
        if self.stat_filter is None:
            return
        crop_x, crop_y, crop_w, _ = active_crop
        if crop_w <= 0:
            return
        factor = self.display_width / float(crop_w)

        def _to_disp(b):
            return (
                int((float(b[0]) / self.sx - crop_x) * factor),
                int((float(b[1]) / self.sy - crop_y) * factor),
                int((float(b[2]) / self.sx - crop_x) * factor),
                int((float(b[3]) / self.sy - crop_y) * factor),
            )

        # Anchors first so dets render on top of overlapping anchors.
        labels = []
        if draw_anchors:
            for s in self.stat_filter.slots:
                if not s.bootstrapped or s.is_moving:
                    continue
                dx1, dy1, dx2, dy2 = _to_disp(s.bbox)
                color = _slot_color_for_sid(s.sid)
                cv.rectangle(frame, (dx1, dy1), (dx2, dy2), color, 1)
                speed_txt = "NA" if s.misses > 0 else f"{s.last_speed_px_s:.0f}px/s"
                labels.append((dx1, dy1, f"anchor #{s.sid} {speed_txt}", color))

        for s in self.stat_filter.slots:
            if not (s.bootstrapped and s.is_moving and s.misses == 0):
                continue
            dx1, dy1, dx2, dy2 = _to_disp(s.bbox)
            color = _slot_color_for_sid(s.sid)
            cv.rectangle(frame, (dx1, dy1), (dx2, dy2), color, 2)
            labels.append((dx1, dy1,
                           f"det #{s.sid} {s.last_speed_px_s:.0f}px/s", color))

        _place_slot_labels(frame, labels)

    def _raw_bboxlist_to_full(self, bboxList):
        """Convert a list of raw-resolution bboxes to working resolution.

        Returns the original list unchanged when no rescaling is configured.
        Uses numpy vectorisation to avoid per-element Python overhead.
        """
        if self.sx == 1.0 and self.sy == 1.0:
            return bboxList
        if not bboxList:
            return bboxList
        arr = np.array(bboxList, dtype=np.float64)
        # Scale only the first 4 columns (x1, y1, x2, y2)
        arr[:, 0] /= self.sx
        arr[:, 1] /= self.sy
        arr[:, 2] /= self.sx
        arr[:, 3] /= self.sy
        return arr.astype(int).tolist()

