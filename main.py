import warnings
warnings.filterwarnings("ignore", message="The value of the smallest subnormal")

# Cap per-process numpy/BLAS/OpenMP thread pools BEFORE importing numpy or cv2.
# Without this, on a 28-core machine each cv.* / np.* call spawns up to 28
# parallel workers, and every call in the video pipeline dispatches a burst
#across all of them — easily burning 700–1200% CPU for a single sensor.
# Can be overridden with env var ET_CV_THREADS=<n>.

import os as _os_early
_ET_THREADS = _os_early.environ.get('ET_CV_THREADS', '8')
for _var in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
             'NUMEXPR_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    _os_early.environ.setdefault(_var, _ET_THREADS)
_os_early.environ.setdefault('KMP_BLOCKTIME', '0')
_os_early.environ.setdefault('OMP_WAIT_POLICY', 'PASSIVE')

# On a Wayland session, Qt ignores the wayland hint on GNOME and falls back to
# XWayland (xcb) anyway — printing a noisy "Ignoring XDG_SESSION_TYPE=wayland"
# line. Pin xcb explicitly to silence it; XWayland is the stable path for the
# Qt + QtWebEngine panes. Override with QT_QPA_PLATFORM=wayland to force native.
_os_early.environ.setdefault('QT_QPA_PLATFORM', 'xcb')

import time
import os
import sys
from collections import deque, Counter
import json
import subprocess
from datetime import datetime

import cv2
cv2.setNumThreads(int(_ET_THREADS))
import numpy as np
import tkinter as tk
import multiprocessing
from multiprocessing.shared_memory import SharedMemory

from ping3 import ping

import display_utils
import videoPipeline
import send_to_eyestar

from config_loader import load_config, per_sensor

import mediamtx_server

def expand_labels_by_weights(labels, weights):
    """
    Repeat each label according to its weight.
    Example:
        labels  = ['a', 'b', 'c']
        weights = [2, 0, 1]
        -> ['a', 'a', 'c']
    """
    if len(labels) != len(weights):
        raise ValueError("labels and weights must be the same length")
    for w in weights:
        if not isinstance(w, int) or w < 0:
            raise ValueError("weights must be non-negative integers")

    return [label for label, w in zip(labels, weights) for _ in range(w)]


if __name__ == '__main__':
    cfg = load_config()  # unified loader; per-sensor overrides supported for ANY key

    # ───────────── Paths & output dirs (global/shared) ─────────────
    with open('basePath.txt', 'r') as file:
        mainFolder = file.readline().strip()

    folderName = 'realTime'
    resultsDir = os.path.join(mainFolder, 'outResults', folderName)
    imageClassificationModelsFolder = os.path.join(mainFolder, 'outResults', 'Models')
    crashWatchdogFileName = os.path.join(resultsDir, 'crashWatchdog.txt')
    loadCNNdefaultModelFileName = os.path.join(resultsDir, 'loadDefaultCNNmodel.json')

    # ───────────── Basic info ─────────────
    print('ESC - Exit')
    print('Space - Train novelty models and save classification data')
    print('s/S - Save video (limited by max frame count)')
    print('y - Cycle YOLO modes')
    print('u - Toggle display of all YOLO detections (debug view)')
    print('a - Toggle "save all events" mode')
    print('m - Toggle metadata/user display overlay')
    print('k - Display how many prototypes in each submodel')
    print('p - Toggle polygon overlay')
    print('f - Toggle foreground mask display')
    print('h - Show/Hide polygons help')
    print('ctrl + click - Display plots for that polygon')
    print()

    # ───────────── Create results dir / crash watchdog state ─────────────
    newHistory = False

    if not os.path.exists(resultsDir):
        os.makedirs(resultsDir)
        newHistory = True
        crashWatchdog = False
    else:
        try:
            with open(crashWatchdogFileName) as f:
                data = f.read()
            watchdogData = json.loads(data)
            crashWatchdog = watchdogData['watchdogStatus']
        except Exception:
            crashWatchdog = False

    # ───────────── Hardware / UI sizing (global) ─────────────
    stitchedFrameColNum = cfg.stitchedFrameColNum
    root = tk.Tk()
    root.withdraw()
    screen_width = root.winfo_screenwidth()
    displayFrameWidth = 4 * screen_width // 5 // stitchedFrameColNum
    root.update_idletasks()
    root.update()
    root.destroy()

    # ───────────── Sensors / sources ─────────────
    videoSources = cfg.videoSources
    sensorsID = cfg.sensorsID

    # ───────────── Optional Eyestar publisher decision (any sensor wants it) ─────────────
    any_sendTracking = any(per_sensor(cfg, "sendTrackingDataToEyestar", sid) for sid in sensorsID)
    start_eyestar_thread = False
    if any_sendTracking:
        EyestarIP = cfg.EyestarIP  # global IP
        try:
            response = ping(EyestarIP)
            if response is None:
                print(f'\nCannot send ping to Eyestar {EyestarIP}. Check network adapter or set sendTrackingDataToEyestar:false.')
                sys.exit()
        except Exception:
            print(f'\nCannot send ping to Eyestar {EyestarIP}. Check network adapter or set sendTrackingDataToEyestar:false.')
            sys.exit()
        start_eyestar_thread = True

      # ───────────── Banner: show per-sensor activated models ─────────────
    for sensorID in sensorsID:
        videoSource = videoSources[sensorID]
        model_ch = videoSource.get('model', None)
        if model_ch is None:
            model_ch = sensorID

        print()
        model_activated = False

        fusion_classification_s         = per_sensor(cfg, "fusion_classification", sensorID)
        clip_classification_s           = per_sensor(cfg, "clip_classification", sensorID)
        detector_mode_s                = per_sensor(cfg, "detector_mode", sensorID)
        load_default_cnn_model         = per_sensor(cfg, "CNN_load_base_model", sensorID)

        if fusion_classification_s and clip_classification_s:
            print(f"[ERROR] sensor {sensorID}: fusion_classification and clip_classification "
                  f"are mutually exclusive. Disable one of them in config.yml.")
            sys.exit(1)

        if fusion_classification_s:
            model_path = os.path.join(imageClassificationModelsFolder, f'model_sensor_{model_ch}')
            if not load_default_cnn_model:
                trt_pb = os.path.join(model_path + '_trt', 'saved_model.pb')
                mod_time = datetime.fromtimestamp(os.path.getmtime(trt_pb))
                model_str = f"(Ch_{model_ch} {mod_time.strftime('%d-%m-%Y %H:%M:%S')})"
            else:
                model_str = '(Base Thermal model)'
            print(f"[sensor {sensorID}] Model: Fusion Classification (CNN+XGBoost) is activated. {model_str}")
            model_activated = True

        if clip_classification_s:
            clip_model_s = per_sensor(cfg, "clip_model", sensorID)
            print(f"[sensor {sensorID}] Model: CLIP Classification is activated ({clip_model_s}).")
            model_activated = True

        if detector_mode_s == "yolo_only":
            print(f"[sensor {sensorID}] Detector: yolo_only (Ultralytics YOLO).")
            model_activated = True


        if not model_activated:
            print(f"[sensor {sensorID}] No model is activated.")

        # Show features/weights per sensor (informational)
        noveltyFeaturesLabels_s        = per_sensor(cfg, "noveltyFeaturesLabels", sensorID)
        noveltyFeaturesWeights_s       = per_sensor(cfg, "noveltyWeights", sensorID)
        record_all_non_bg_s            = per_sensor(cfg, "record_all_non_background", sensorID)

        noveltyFeaturesLabels_s = expand_labels_by_weights(noveltyFeaturesLabels_s, noveltyFeaturesWeights_s)

        print(f"[sensor {sensorID}] Novelty features: {dict(Counter(noveltyFeaturesLabels_s))}")

        if record_all_non_bg_s:
            print(f'[sensor {sensorID}] Record all non-background events is enabled.')

    print()

    # ───────────── Continue/Reset/Exit flow (global) ─────────────
    if not crashWatchdog:
        if not newHistory:
            x = input('History already exist! Continue/Restart/Exit (c/r/e)? ')
        else:
            x = 'r'
    else:
        x = 'c'

    if x == 'e':
        sys.exit()
    elif x == 'r':
        # resetHistory (keep sensor_*/Data/ignore_areas.pkl)
        from send2trash import send2trash
        import shutil
        from pathlib import Path

        results_path = Path(resultsDir)

        # Backup all sensor-specific ignore files and remember where each came from
        backups = []  # list of (backup_abs_path, original_rel_path_from_resultsDir)

        # Files to preserve across reset (ignore areas + polygon definitions + ReID watchlist)
        _preserve_globs = [
            'sensor_*/Data/ignore_areas.pkl',
            'sensor_*/Data/polygons.json',
            'sensor_*/Data/polygon_mask.npy',
            'sensor_*/Data/ignore_polygons.json',
            'reid_alerts.pkl',
        ]

        if results_path.exists():
            for pattern in _preserve_globs:
                for preserve_file in results_path.glob(pattern):
                    rel_path = preserve_file.relative_to(results_path)
                    backup_file = Path(str(results_path) + "__ignore_areas_tmp") / rel_path
                    backup_file.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(preserve_file, backup_file)
                    backups.append((backup_file, rel_path))

        # Move everything to trash
        send2trash(resultsDir)

        # Recreate results directory
        os.makedirs(resultsDir, exist_ok=True)

        # Restore ignore files back to their original sensor_*/Data/ location
        for backup_file, rel_path in backups:
            restore_path = Path(resultsDir) / rel_path
            restore_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(backup_file), str(restore_path))

        # Cleanup temp backup root (if empty)
        tmp_root = Path(str(results_path) + "__ignore_areas_tmp")
        if tmp_root.exists():
            shutil.rmtree(tmp_root, ignore_errors=True)

        resetHistory = True

    elif x == 'c':
        resetHistory = False
    else:
        print("Invalid input. Exiting.")
        sys.exit()

    # Create ONE queue up front, pass it to all workers
    eyestar_multiprocessing_queue = multiprocessing.Queue(maxsize=1000) if start_eyestar_thread else None

    drive = None

    print(f'[INFO] Num of avaiable CPUs is {multiprocessing.cpu_count()}')
    if any(per_sensor(cfg, k, sid) for sid in sensorsID for k in ("writeRawVideos","writeUserVideos","writeTrackerVideos")):
        print(f'[INFO] Save video files length is {cfg.videoSaveLength}min')

    display_utils.saveCrashWatchdog(True, crashWatchdogFileName)

    # ───────────── Shared memory setup ─────────────
    print_lock = multiprocessing.Lock()
    num_processes = len(sensorsID)

    vpl = {}
    pids = {}

    main_script_pid = os.getpid()
    pids['Main Process'] = main_script_pid

    # ───────────── Launch per-sensor pipelines ─────────────
    colNames = ['Object ID', 'Sensor ID', 'dateTime', 'Score', 'Is Novelty (ended)', 'Is Novelty (live)',
                'User feedback',
                'Predicted Class', 'Class Confidence', 'User Class', 'Is ended event', 'Model Ignore', 'lifeTime',
                'Start Frame', 'End Frame', 'cX', 'cY', 'vX', 'vY', 'absVelocity', '1/Velocity',
                'instantaneous_velocitySTD',
                'pathAngle', 'xAngle', 'yAngle', 'R', 'G', 'B',
                'sqrt_area', 'aspectRatio',
                'startLocationX', 'endLocationX', 'startLocationY', 'endLocationY', 'pathLength', 'Motion Polarity',
                'stdX', 'stdY', 'absSTD', 'maxVelocity',
                'minInDay', 'hour', 'weekDay', 'start_polygon', 'end_polygon', 'unique polygons', 'Video Clips',
                'ReID Chain', 'Is ReID Event', 'ReID Alert']

    weekDayCol = colNames.index('weekDay')
    scoreCol = colNames.index('Score')

    # Shared stop event
    stop_event = multiprocessing.Event()

    # Spawn processes
    for process_ID, sensorID in enumerate(sensorsID):
        videoSource = videoSources[sensorID]

        # Per-sensor toggles & derivations
        fusion_classification_s         = per_sensor(cfg, "fusion_classification", sensorID)
        clip_classification_s           = per_sensor(cfg, "clip_classification", sensorID)
        detector_mode_s                = per_sensor(cfg, "detector_mode", sensorID)
        per_class_model_s      = bool(fusion_classification_s or clip_classification_s or detector_mode_s == "yolo_only")

        noveltyFeaturesLabels_s        = per_sensor(cfg, "noveltyFeaturesLabels", sensorID)
        noveltyFeaturesWeights_s       = per_sensor(cfg, "noveltyWeights", sensorID)

        noveltyFeaturesLabels_s = expand_labels_by_weights(noveltyFeaturesLabels_s, noveltyFeaturesWeights_s)

        # Sanity: verify all feature names exist
        for name in list(noveltyFeaturesLabels_s):
            if name not in colNames:
                raise ValueError(f"[sensor {sensorID}] Unknown feature name '{name}' (not in colNames)")

        noveltyFeatures = [colNames.index(x) for x in noveltyFeaturesLabels_s]

        send_RTSP_stream_s     = per_sensor(cfg, "send_RTSP_stream", sensorID)
        showUserFrameOutput_s  = per_sensor(cfg, "showUserFrameOutput", sensorID)

        if send_RTSP_stream_s:
            info = mediamtx_server.start_once()  # start server once or no-op if already running

        vpl[sensorID] = multiprocessing.Process(
            target=videoPipeline.VideoPipeline,
            args=(
                sensorID, videoSource,
                per_sensor(cfg, "bgHistoryLengthSec", sensorID),
                resetHistory,
                per_sensor(cfg, "cropMargins", sensorID),
                per_sensor(cfg, "maxDisappearedTime", sensorID),
                per_sensor(cfg, "maxDistance", sensorID),
                per_sensor(cfg, "maxNewDetections", sensorID),
                per_sensor(cfg, "minLifeTimeToReportSec", sensorID),
                noveltyFeatures, scoreCol, weekDayCol, colNames,
                per_sensor(cfg, "showNoveltyBBonUserFrame", sensorID),
                per_sensor(cfg, "noveltyMinEventsToHold", sensorID),
                per_sensor(cfg, "noveltyTrainSaveTimeWatchDog", sensorID),
                per_sensor(cfg, "noveltyDocumentThreshold", sensorID),
                noveltyFeaturesLabels_s,
                resultsDir,
                per_sensor(cfg, "saveVideoClips", sensorID),
                per_sensor(cfg, "videoSaveLength", sensorID),
                showUserFrameOutput_s,
                per_sensor(cfg, "showTrackerOutput", sensorID),
                per_sensor(cfg, "display_fgmask", sensorID),
                per_sensor(cfg, "writeTrackerVideos", sensorID),
                per_sensor(cfg, "writeUserVideos", sensorID),
                per_sensor(cfg, "writeRawVideos", sensorID),
                per_sensor(cfg, "mog2_useGPU", sensorID),
                per_sensor(cfg, "max_event_length", sensorID),
                per_sensor(cfg, "rescale_width", sensorID),
                displayFrameWidth,
                stop_event, print_lock, process_ID,
                imageClassificationModelsFolder,
                fusion_classification_s,
                per_sensor(cfg, "minTimeToStartInference", sensorID),
                per_sensor(cfg, "CNN_inference_frequency", sensorID),
                per_sensor(cfg, "sendTrackingDataToEyestar", sensorID),
                per_sensor(cfg, "initialEventsDocumentation", sensorID),
                per_sensor(cfg, "majorityVoting", sensorID),
                eyestar_multiprocessing_queue,
                per_sensor(cfg, "IoU_dist_alpha_blend", sensorID),
                per_sensor(cfg, "ocsort_tracker", sensorID),
                per_sensor(cfg, "partial_clip_time", sensorID),
                per_sensor(cfg, "max_end_event_with_yolo", sensorID),
                per_sensor(cfg, "show_predicted_BB", sensorID),
                per_sensor(cfg, "CNN_load_base_model", sensorID),
                per_sensor(cfg, "display_width", sensorID),
                per_sensor(cfg, "calibrate_mog2", sensorID),
                per_sensor(cfg, "vmd_confidence", sensorID),
                per_class_model_s,
                per_sensor(cfg, "pan_zoom_mouse_listener", sensorID),
                send_RTSP_stream_s,
                per_sensor(cfg, "capture_gst_pipline", sensorID),
                per_sensor(cfg, "trackbars", sensorID),
                per_sensor(cfg, "record_all_non_background", sensorID),
                per_sensor(cfg, "default_config_vals", sensorID),
                per_sensor(cfg, "stop_at_end_of_video_file", sensorID),
                per_sensor(cfg, "video_file_realtime_playback", sensorID),
                per_sensor(cfg, "display_for_user", sensorID),
                per_sensor(cfg, "per_polygon_proto_model", sensorID),
                per_sensor(cfg, "event_snapshot_sec", sensorID),
                per_sensor(cfg, "video_clip_width", sensorID),
                per_sensor(cfg, "rtsp_stream_width", sensorID),
                clip_classification_s,
                per_sensor(cfg, "clip_model", sensorID),
                per_sensor(cfg, "clip_pretrained", sensorID),
                per_sensor(cfg, "clip_prompts", sensorID),
                per_sensor(cfg, "clip_force_modality", sensorID),
                per_sensor(cfg, "appearance_reid", sensorID),
                per_sensor(cfg, "reid_max_reappear_time", sensorID),
                per_sensor(cfg, "reid_cosine_threshold", sensorID),
                per_sensor(cfg, "reid_min_inference_frames", sensorID),
                # per-class ReID thresholds: {class_name: threshold}
                {cls: per_sensor(cfg, f"reid_cosine_threshold_{cls.lower()}", sensorID)
                 for cls in ["Human", "Vehicle", "Animal"]
                 if hasattr(cfg, f"reid_cosine_threshold_{cls.lower()}")},
                per_sensor(cfg, "reid_debug_log", sensorID),
                per_sensor(cfg, "tracking_debug_log", sensorID),
                per_sensor(cfg, "novelty_add_radius", sensorID),
                per_sensor(cfg, "reid_dilate_kernel", sensorID),
                per_sensor(cfg, "video_start_time", sensorID),
                per_sensor(cfg, "csv_partition_size", sensorID),
                detector_mode_s,
                per_sensor(cfg, "yolo_inference_frequency", sensorID),
                per_sensor(cfg, "stationarity_filter", sensorID),
                per_sensor(cfg, "yolo_classes", sensorID),
                per_sensor(cfg, "start_sec_skip", sensorID),
                per_sensor(cfg, "vehicle_aspect_ratio_override", sensorID),
                per_sensor(cfg, "min_dim_width", sensorID),
                per_sensor(cfg, "min_dim_height", sensorID),
                per_sensor(cfg, "max_dim", sensorID),
            )
        )
        vpl[sensorID].start()
        pids[f'Sensor {sensorID} Process'] = vpl[sensorID].pid

    # ── only now start the publisher thread in the parent ──
    if start_eyestar_thread:
        url = 'tcp://*:3000'
        eyestar_publisher_thread = send_to_eyestar.start_publisher_thread(url, eyestar_multiprocessing_queue)

    # ───────────── Persist PIDs ─────────────
    pidsFileName = os.path.join(resultsDir, r'processes_IDs.txt')
    with open(pidsFileName, 'w') as json_file:
        json.dump(pids, json_file)

    # ───────────── Resource monitor ─────────────
    memory_monitor_process = subprocess.Popen(['python', 'resources_monitor.py'])

    # ───────────── Join/cleanup ─────────────
    for sensorID in sensorsID:
        vpl[sensorID].join()

    memory_monitor_process.terminate()

    if start_eyestar_thread:
        send_to_eyestar.signal_publisher_thread_exit(eyestar_multiprocessing_queue)
        send_to_eyestar.join_publisher_thread(eyestar_publisher_thread)
        send_to_eyestar.close_queue(eyestar_multiprocessing_queue)  # <- important for mp.Queue

    display_utils.saveCrashWatchdog(False, crashWatchdogFileName)
    current_datetime = datetime.now()
    print('Main process was closed at', current_datetime.strftime("%Y-%m-%d %H:%M:%S"))
    # 'FATAL: exception not rethrown' is related to the shared memory unlink on some platforms.
