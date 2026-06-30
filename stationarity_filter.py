"""
StationarityFilter: per-detection moving/stationary classifier for YOLO output.

Each det is matched to a slot by IoU. Per matched frame the slot produces a
single instant signal — current bbox position within tol_px of the running
median over MEDIAN_WINDOW_SEC counts as 'stationary evidence', otherwise
'moving evidence'. The slot's mode flips only after enough consecutive
opposing-evidence frames; the threshold grows linearly with how long the
slot has already been in its current mode:

  flip_thr_frames = min(BASE_FLIP_SEC*fps + dwell, MAX_FLIP_SEC*fps)

Symmetric in both directions: the longer a slot has been moving (or
stationary), the harder it becomes to flip it — capped at MAX_FLIP_SEC.
New slots stay unbootstrapped for MEDIAN_WINDOW_SEC while the median
bootstraps; during that window every frame from the second on records
a partial-window speed reading, and the mode is seeded from the median
of those readings so a single noisy frame can't lock in a wrong state.

Per axis, motion is the same-sign min of the two opposite sides'
displacements vs their running medians — only the component both
sides agree on counts as translation, so one-sided detection jitter
and pure box-size changes register as zero. When a side is within
EDGE_PX of the frame border (clamped against it) the consensus rule
would always read zero, so we fall back to the un-clamped edge's net
displacement over the window (current vs the oldest sample in the
deque). That oldest-vs-current fallback captures the full window's
displacement and keeps slow entries classified as moving even when
YOLO splits a partially-entered object into a small fragment whose
free edge drifts only a few pixels per second.

Coordinate system:
  Callers feed raw input-pixel bboxes; frame_w/frame_h, tol_px, edge_px,
  and the speeds reported on each Slot share that coord system. A single
  scene-tuned parameter set therefore works regardless of any working-
  resolution downscale on the caller's side.

Tuning:
  To find good parameter values for a new scene, run yolo_scene_tuner.py on
  a representative video clip, adjust the in-file constants until the visual
  classification looks right, then copy those values verbatim into the
  stationarity_filter: block in config.yml.
"""

from collections import deque
from dataclasses import dataclass, field
from typing import Deque, List, Optional, Tuple

import numpy as np


def _iou_xyxy(a: np.ndarray, b: np.ndarray) -> float:
    ix1 = max(a[0], b[0]); iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2]); iy2 = min(a[3], b[3])
    iw = max(0.0, ix2 - ix1); ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    aa = max(0.0, (a[2] - a[0])) * max(0.0, (a[3] - a[1]))
    bb = max(0.0, (b[2] - b[0])) * max(0.0, (b[3] - b[1]))
    union = aa + bb - inter
    return float(inter / union) if union > 0 else 0.0


def _post_nms(xyxy: np.ndarray, confs: np.ndarray, clss: np.ndarray,
              iou_thr: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-class greedy NMS. Sort by conf desc; drop later dets that overlap a
    kept det of the same class with IoU >= iou_thr."""
    if iou_thr <= 0 or len(xyxy) <= 1:
        return xyxy, confs, clss
    order = np.argsort(-confs)
    keep: List[int] = []
    for i in order:
        bb_i = xyxy[i].astype(float)
        cls_i = int(clss[i])
        drop = False
        for j in keep:
            if int(clss[j]) != cls_i:
                continue
            if _iou_xyxy(bb_i, xyxy[j].astype(float)) >= iou_thr:
                drop = True
                break
        if not drop:
            keep.append(int(i))
    if not keep:
        return xyxy[:0], confs[:0], clss[:0]
    idx = np.asarray(keep, dtype=np.int64)
    return xyxy[idx], confs[idx], clss[idx]


@dataclass
class Slot:
    bbox: np.ndarray
    cls: int
    color: Tuple[int, int, int]
    sid: int
    recent_bboxes: Deque[Tuple[float, float, float, float]]
    misses: int = 0
    bootstrapped: bool = False
    is_moving: bool = True        # provisional until bootstrapped; seeded from first instant signal
    mode_dwell: int = 0
    flip_evidence: int = 0        # consecutive opposing-evidence frames since the last reset
    last_speed_px_s: float = 0.0  # EMA-smoothed speed; drives both classification and displayed speed
    boot_speeds: List[float] = field(default_factory=list)  # per-frame speeds during bootstrap; median seeds the mode


class StationarityFilter:
    def __init__(self, median_window_frames: int, max_misses: int, tol_px: float,
                 base_flip_frames: int, max_flip_frames: int,
                 frame_w: int, frame_h: int, edge_px: float,
                 window_sec: float,
                 speed_smooth_frames: int,
                 match_iou: float = 0.5,
                 always_moving_classes: Tuple[int, ...] = ()):
        self.median_window = max(1, median_window_frames)
        self.max_misses = max_misses
        self.tol_px = tol_px
        self.match_iou = match_iou
        self.base_flip = max(1, base_flip_frames)
        self.max_flip = max(self.base_flip, max_flip_frames)
        self.frame_w = frame_w
        self.frame_h = frame_h
        self.edge_px = edge_px
        self.window_sec = max(window_sec, 1e-6)
        self.speed_alpha = 2.0 / (max(1, speed_smooth_frames) + 1)
        self.speed_thr_px_s = self.tol_px / self.window_sec
        self.always_moving = frozenset(int(c) for c in always_moving_classes)
        self.slots: List[Slot] = []
        self._slot_counter = 0

    def _next_id_and_color(self) -> Tuple[int, Tuple[int, int, int]]:
        # Color is unused by the live pipeline; the tuner overrides via its
        # own palette. Returning a placeholder keeps the Slot dataclass simple.
        self._slot_counter += 1
        return self._slot_counter, (0, 255, 0)

    def flip_threshold(self, slot: Slot) -> int:
        """Opposing-evidence frames required to flip this slot's mode now."""
        return min(self.base_flip + slot.mode_dwell, self.max_flip)

    def _axis_disp(self, lo: float, hi: float,
                   med_lo: float, med_hi: float,
                   old_lo: float, old_hi: float,
                   frame_size: int) -> float:
        """Per-axis displacement. See module docstring for the rule."""
        if lo <= self.edge_px:
            return abs(hi - old_hi)
        if hi >= frame_size - self.edge_px:
            return abs(lo - old_lo)
        d_lo = lo - med_lo
        d_hi = hi - med_hi
        if d_lo * d_hi <= 0.0:
            return 0.0
        return min(abs(d_lo), abs(d_hi))

    def step(self, dets_xyxy: np.ndarray, dets_cls: np.ndarray
             ) -> List[Optional[Slot]]:
        """Match dets to slots, update mode/dwell/evidence, spawn new slots.

        Returns matched_slot[i] = the Slot det i matched or spawned. See the
        module docstring for the dwell-adaptive flip rule.
        """
        n = len(dets_xyxy)
        matched_slot: List[Optional[Slot]] = [None] * n
        dets_f = dets_xyxy.astype(float) if n else dets_xyxy

        det_to_slot = [-1] * n
        slot_matched = [False] * len(self.slots)
        if n > 0 and self.slots:
            # Cost = center-distance among slots whose IoU clears match_iou; +inf
            # otherwise. Picks the slot whose center is closest to the det, which
            # avoids long-stationary anchors kidnapping a moving det that happens
            # to overlap their frozen bbox slightly more than the mover's.
            iou_mat = np.zeros((n, len(self.slots)), dtype=np.float32)
            dist_mat = np.full((n, len(self.slots)), np.inf, dtype=np.float32)
            det_cx = (dets_f[:, 0] + dets_f[:, 2]) * 0.5
            det_cy = (dets_f[:, 1] + dets_f[:, 3]) * 0.5
            for i in range(n):
                dc = int(dets_cls[i])
                for j, s in enumerate(self.slots):
                    if int(s.cls) != dc:
                        continue
                    iou_mat[i, j] = _iou_xyxy(dets_f[i], s.bbox)
                    sx = 0.5 * (float(s.bbox[0]) + float(s.bbox[2]))
                    sy = 0.5 * (float(s.bbox[1]) + float(s.bbox[3]))
                    dist_mat[i, j] = float(np.hypot(det_cx[i] - sx, det_cy[i] - sy))
            cost_mat = np.where(iou_mat >= self.match_iou, dist_mat, np.inf)
            while True:
                idx = int(np.argmin(cost_mat))
                i, j = divmod(idx, cost_mat.shape[1])
                if not np.isfinite(cost_mat[i, j]):
                    break
                det_to_slot[i] = j
                slot_matched[j] = True
                cost_mat[i, :] = np.inf
                cost_mat[:, j] = np.inf

        for i, j in enumerate(det_to_slot):
            if j < 0:
                continue
            s = self.slots[j]
            db = dets_f[i]
            x1, y1, x2, y2 = float(db[0]), float(db[1]), float(db[2]), float(db[3])

            s.bbox = db
            s.recent_bboxes.append((x1, y1, x2, y2))
            s.misses = 0
            matched_slot[i] = s

            # Bootstrap accumulation: compute a per-frame speed using the partial
            # window we have so far, scaled by how much of the window has elapsed.
            # The median across these readings seeds the mode at completion, so a
            # single noisy frame can't lock in a wrong state.
            if not s.bootstrapped and len(s.recent_bboxes) >= 2:
                arr_p = np.asarray(s.recent_bboxes, dtype=np.float64)
                med_p = np.median(arr_p, axis=0)
                old_p = arr_p[0]
                elapsed_sec = (len(arr_p) - 1) * (self.window_sec / self.median_window)
                dx_p = self._axis_disp(x1, x2, med_p[0], med_p[2],
                                       old_p[0], old_p[2], self.frame_w)
                dy_p = self._axis_disp(y1, y2, med_p[1], med_p[3],
                                       old_p[1], old_p[3], self.frame_h)
                s.boot_speeds.append(float(np.hypot(dx_p, dy_p)) / elapsed_sec)

            if len(s.recent_bboxes) < self.median_window:
                continue

            arr = np.asarray(s.recent_bboxes, dtype=np.float64)  # (N, 4): x1,y1,x2,y2
            med = np.median(arr, axis=0)
            old = arr[0]
            dx = self._axis_disp(x1, x2, med[0], med[2], old[0], old[2], self.frame_w)
            dy = self._axis_disp(y1, y2, med[1], med[3], old[1], old[3], self.frame_h)
            raw_speed = float(np.hypot(dx, dy)) / self.window_sec

            forced_moving = int(s.cls) in self.always_moving

            if not s.bootstrapped:
                seed_speed = float(np.median(s.boot_speeds)) if s.boot_speeds else raw_speed
                s.last_speed_px_s = seed_speed
                s.is_moving = True if forced_moving else seed_speed > self.speed_thr_px_s
                s.mode_dwell = 1
                s.flip_evidence = 0
                s.bootstrapped = True
                s.boot_speeds = []
                continue

            s.last_speed_px_s += self.speed_alpha * (raw_speed - s.last_speed_px_s)

            if forced_moving:
                s.is_moving = True
                s.mode_dwell += 1
                s.flip_evidence = 0
                continue

            instant_stationary = s.last_speed_px_s <= self.speed_thr_px_s

            confirming = instant_stationary != s.is_moving
            if confirming:
                s.mode_dwell += 1
                s.flip_evidence = 0
            else:
                s.flip_evidence += 1
                if s.flip_evidence >= self.flip_threshold(s):
                    s.is_moving = not s.is_moving
                    s.mode_dwell = 1
                    s.flip_evidence = 0

        for j, matched in enumerate(slot_matched):
            if not matched:
                self.slots[j].misses += 1

        for i, j in enumerate(det_to_slot):
            if j >= 0:
                continue
            db0 = dets_f[i]
            sid, color = self._next_id_and_color()
            s = Slot(
                bbox=db0,
                cls=int(dets_cls[i]),
                color=color,
                sid=sid,
                recent_bboxes=deque(
                    [(float(db0[0]), float(db0[1]), float(db0[2]), float(db0[3]))],
                    maxlen=self.median_window),
            )
            self.slots.append(s)
            matched_slot[i] = s

        self.slots = [s for s in self.slots if s.misses <= self.max_misses]

        return matched_slot
