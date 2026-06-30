"""
Standalone YOLO26 detection runner with a stationarity filter, used to tune
StationarityFilter parameters for a specific scene type (sea, land, etc.).

This is the per-scene tuning entry point: run against a representative video,
adjust the constants below until the live overlay classifies movers/anchors
correctly, then copy the values into `stationarity_filter:` in `config.yml`.
The pipeline scales spatial parameters (EDGE_PX, MAX_STATIONARY_SPEED_PX_PER_SEC)
from raw to working resolution; this script runs at native resolution so the
values you tune here are the same values you put in config.

The filter logic itself lives in `stationarity_filter.py` (shared with
`videoPipeline.py`). See that module's docstring for the rule.

Render: color = slot identity; thickness 2 = moving, 1 = stationary anchor.

Run:  source venv/bin/activate && python yolo_scene_tuner.py
Keys: q / ESC to quit; b to toggle anchor visibility; u to toggle all-YOLO overlay.
"""

import time
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np
from ultralytics import YOLO

from stationarity_filter import StationarityFilter, _post_nms
from tuner_overlay import color_for_sid as _color_for_sid, place_labels
from utils import resize_image


# ============================================================================
# Tunable parameters — adjust here to control behavior
# ============================================================================
# Input
VIDEO_PATH = "/home/pp/Downloads/OneDrive_1_4-23-2026/Morning Session.mkv"
# VIDEO_PATH = "/home/pp/Documents/stream_recordings_axis/chunk_298_20260330_090600.mp4"
ENGINE_PATH = "yolo26/yolo26m.engine"
START_SEC = 200.0                          # skip the first N seconds of the video
RESIZE_WIDTH: Optional[int] = None        # if set, resize frames to this width keeping aspect; None = native

# YOLO inference
IMG_SIZE = 640
CONF_THR = 0.25
IOU_THR = 0.45
TARGET_CLASSES = [8]                       # COCO class 8 = boat, 0 = Human, 2 = Vehicle

# Stationarity filter — single-layer dwell-adaptive hysteresis.
# These values, in *raw* input pixels, are the ones to copy into config.yml's
# stationarity_filter: block once you're happy with them.
ALWAYS_MOVING_CLASSES = (0,)               # COCO classes that bypass the stationarity gate (0 = person)
MATCH_IOU = 0.5                            # IoU threshold to match a det to a slot
MEDIAN_WINDOW_SEC = 1.0                    # running median window; also bootstrap delay before any rendering
MAX_STATIONARY_SPEED_PX_PER_SEC = 2.0      # tol_px = this * MEDIAN_WINDOW_SEC
BASE_FLIP_SEC = 1.0                        # opposing-evidence frames needed to flip when dwell=0
MAX_FLIP_SEC = 3.0                         # cap on opposing-evidence frames after long dwell
MAX_MISS_SEC = 60.0                        # frames-without-match before slot dropout
EDGE_PX = 8.0                              # bbox edge within this many px of frame border counts as clamped
SPEED_SMOOTH_SEC = 5.0                     # EMA time constant on the per-window distance; same value drives mode flips and the displayed speed

# Post-NMS (extra suppression after YOLO returns dets — needed because the
# TRT engine often ships near-duplicate boxes with IoU well above its built-in
# NMS threshold). Set <=0 to disable.
POST_NMS_IOU = 0.5                         # drop lower-conf det if IoU with a kept det is above this

# Debug
PRINT_SLOTS = True                         # per-frame: one line per live slot with sid+bbox
# ============================================================================


WINDOW_NAME = "YOLO Scene Tuner"


def main():
    src = Path(VIDEO_PATH)
    if not src.exists():
        raise FileNotFoundError(f"Input video not found: {src}")
    if not Path(ENGINE_PATH).exists():
        raise FileNotFoundError(f"YOLO engine not found: {ENGINE_PATH}")

    cap = cv2.VideoCapture(str(src))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {src}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    raw_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    raw_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if RESIZE_WIDTH is not None and RESIZE_WIDTH > 0 and RESIZE_WIDTH != raw_width:
        width = int(RESIZE_WIDTH)
        height = int(round(raw_height * width / raw_width))
    else:
        width, height = raw_width, raw_height
    do_resize = (width, height) != (raw_width, raw_height)
    raw_total = cap.get(cv2.CAP_PROP_FRAME_COUNT)
    total_frames = int(raw_total) if raw_total is not None and raw_total > 0 else -1
    total_str = str(total_frames) if total_frames > 0 else "?"
    size_str = (f"{raw_width}x{raw_height} -> {width}x{height}"
                if do_resize else f"{width}x{height}")
    print(f"[info] input: {src.name}  {size_str} @ {fps:.2f}fps  frames={total_str}")

    start_frame = int(round(START_SEC * fps))
    median_window = max(1, int(round(MEDIAN_WINDOW_SEC * fps)))
    max_misses = max(1, int(round(MAX_MISS_SEC * fps)))
    tol_px = MAX_STATIONARY_SPEED_PX_PER_SEC * MEDIAN_WINDOW_SEC
    base_flip = max(1, int(round(BASE_FLIP_SEC * fps)))
    max_flip = max(base_flip, int(round(MAX_FLIP_SEC * fps)))
    speed_smooth = max(1, int(round(SPEED_SMOOTH_SEC * fps)))
    print(f"[info] params (frames @{fps:.2f}fps):"
          f" start={start_frame}  median_window={median_window}"
          f"  max_misses={max_misses}  tol_px={tol_px:.1f}"
          f"  base_flip={base_flip}  max_flip={max_flip}"
          f"  speed_smooth={speed_smooth}")

    if start_frame > 0:
        print(f"[info] seeking to frame {start_frame} (grabbing) ...")
        seek_t0 = time.time()
        for _ in range(start_frame):
            if not cap.grab():
                break
        cur = int(cap.get(cv2.CAP_PROP_POS_FRAMES))
        print(f"[info] arrived at frame {cur} in {time.time() - seek_t0:.1f}s")

    out_path = src.with_name(src.stem + "_yolo.mp4")
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_path), fourcc, fps, (width, height))
    if not writer.isOpened():
        raise RuntimeError(f"Could not open writer: {out_path}")
    print(f"[info] writing -> {out_path}")

    model = YOLO(ENGINE_PATH)
    class_names = model.names
    print(f"[info] model classes: {len(class_names)}; targeting "
          f"{[(c, class_names.get(c, '?')) for c in TARGET_CLASSES]}")

    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW_NAME, min(width, 1600), min(height, 900))

    stat_filter = StationarityFilter(
        median_window_frames=median_window,
        max_misses=max_misses,
        tol_px=tol_px,
        base_flip_frames=base_flip,
        max_flip_frames=max_flip,
        frame_w=raw_width,
        frame_h=raw_height,
        edge_px=EDGE_PX,
        window_sec=MEDIAN_WINDOW_SEC,
        speed_smooth_frames=speed_smooth,
        match_iou=MATCH_IOU,
        always_moving_classes=ALWAYS_MOVING_CLASSES,
    )

    # working → raw scale (1.0 when not resizing).
    sx_raw = raw_width / float(width)
    sy_raw = raw_height / float(height)
    raw_scale_xyxy = np.array([sx_raw, sy_raw, sx_raw, sy_raw], dtype=np.float32)

    t0 = time.time()
    n = 0
    frame_idx = start_frame
    hide_anchors = False
    show_all_yolo = False

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if do_resize:
                # Use the live pipeline's resize so YOLO sees identical pixels.
                frame = resize_image(frame, width, height)
            n += 1
            frame_idx += 1

            res = model.predict(
                source=frame, imgsz=IMG_SIZE, conf=CONF_THR, iou=IOU_THR,
                classes=TARGET_CLASSES, verbose=False,
            )[0]

            boxes = res.boxes
            if boxes is not None and len(boxes) > 0:
                xyxy = boxes.xyxy.cpu().numpy().astype(int)
                confs = boxes.conf.cpu().numpy()
                clss = boxes.cls.cpu().numpy().astype(int)
            else:
                xyxy = np.zeros((0, 4), dtype=int)
                confs = np.zeros((0,), dtype=np.float32)
                clss = np.zeros((0,), dtype=int)

            xyxy, confs, clss = _post_nms(xyxy, confs, clss, POST_NMS_IOU)

            if do_resize and len(xyxy) > 0:
                xyxy_raw = (xyxy.astype(np.float32) * raw_scale_xyxy).astype(int)
            else:
                xyxy_raw = xyxy
            matched_slot = stat_filter.step(xyxy_raw, clss)

            if PRINT_SLOTS:
                for s in stat_filter.slots:
                    bx1, by1, bx2, by2 = (int(v) for v in s.bbox)
                    if s.bootstrapped:
                        mode = "M" if s.is_moving else "S"
                        thr = stat_filter.flip_threshold(s)
                    else:
                        mode = "?"
                        thr = 0
                    print(f"[slots frame={frame_idx}] sid={s.sid} "
                          f"mode={mode} dwell={s.mode_dwell} "
                          f"flip={s.flip_evidence}/{thr} "
                          f"miss={s.misses} "
                          f"bbox=({bx1},{by1},{bx2},{by2}) "
                          f"size={bx2-bx1}x{by2-by1}")

            n_moving = 0
            n_bg = 0
            n_pending = 0
            labels_to_draw: List[Tuple[int, int, str, Tuple[int, int, int]]] = []

            def _bbox_raw_to_work(b):
                return (int(b[0] / sx_raw), int(b[1] / sy_raw),
                        int(b[2] / sx_raw), int(b[3] / sy_raw))

            # Anchors first so dets render on top.
            if not hide_anchors:
                for slot in stat_filter.slots:
                    if not slot.bootstrapped or slot.is_moving:
                        continue
                    ax1, ay1, ax2, ay2 = _bbox_raw_to_work(slot.bbox)
                    color = _color_for_sid(slot.sid)
                    cv2.rectangle(frame, (ax1, ay1), (ax2, ay2), color, 1)
                    speed_txt = ("NA" if slot.misses > 0
                                 else f"{slot.last_speed_px_s:.0f}px/s")
                    labels_to_draw.append(
                        (int(ax1), int(ay1),
                         f"anchor #{slot.sid} {speed_txt}",
                         color))

            for (x1, y1, x2, y2), conf, cls, slot in zip(
                    xyxy, confs, clss, matched_slot):
                if not slot.bootstrapped:
                    n_pending += 1
                elif slot.is_moving:
                    n_moving += 1
                    color = _color_for_sid(slot.sid)
                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                    labels_to_draw.append(
                        (int(x1), int(y1),
                         f"det #{slot.sid} {slot.last_speed_px_s:.0f}px/s",
                         color))
                else:
                    n_bg += 1

            # Raw YOLO overlay: every post-NMS det drawn green, labeled by sid.
            if show_all_yolo:
                for (x1, y1, x2, y2), slot in zip(xyxy, matched_slot):
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    labels_to_draw.append(
                        (int(x1), int(y1), f"#{slot.sid}", (0, 255, 0)))

            place_labels(frame, labels_to_draw)

            elapsed = time.time() - t0
            proc_fps = n / elapsed if elapsed > 0 else 0.0
            hud = (f"frame {frame_idx}/{total_str}  proc {proc_fps:5.1f}fps  "
                   f"dets {len(xyxy)}  moving {n_moving}  pending {n_pending}  "
                   f"bg {n_bg}  slots {len(stat_filter.slots)}"
                   + ("  [anchors HIDDEN]" if hide_anchors else "")
                   + ("  [YOLO ALL]" if show_all_yolo else ""))
            cv2.putText(frame, hud, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                        (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(frame, hud, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                        (255, 255, 255), 1, cv2.LINE_AA)

            writer.write(frame)
            cv2.imshow(WINDOW_NAME, frame)
            k = cv2.waitKey(1) & 0xFF
            if k == ord('q') or k == 27:
                print("[info] user quit")
                break
            if k == ord('b'):
                hide_anchors = not hide_anchors
                print(f"[info] anchors {'HIDDEN' if hide_anchors else 'shown'}")
            if k == ord('u'):
                show_all_yolo = not show_all_yolo
                print(f"[info] all-YOLO overlay {'ON' if show_all_yolo else 'off'}")
    finally:
        cap.release()
        writer.release()
        cv2.destroyAllWindows()
        elapsed = time.time() - t0
        print(f"[done] processed {n} frames in {elapsed:.1f}s "
              f"({n / max(elapsed, 1e-6):.2f} fps)")
        print(f"[done] saved: {out_path}")


if __name__ == "__main__":
    main()
