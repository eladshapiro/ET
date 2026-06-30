"""
    This script is adopted from the SORT script by Alex Bewley alex@bewley.ai
"""
from __future__ import print_function

import numpy as np
from collections import Counter
from association import *
import time


def k_previous_obs(observations, cur_age, k):
    if len(observations) == 0:
        return [-1, -1, -1, -1, -1]
    for i in range(k):
        dt = k - i
        if cur_age - dt in observations:
            return observations[cur_age-dt]
    max_age = max(observations.keys())
    return observations[max_age]


def convert_bbox_to_z(bbox):
    """
    Takes a bounding box in the form [x1,y1,x2,y2] and returns z in the form
      [x,y,s,r] where x,y is the centre of the box and s is the scale/area and r is
      the aspect ratio
    """
    w = bbox[2] - bbox[0]
    h = bbox[3] - bbox[1]
    x = bbox[0] + w/2.
    y = bbox[1] + h/2.
    s = w * h  # scale is just area
    r = w / float(h+1e-6)
    return np.array([x, y, s, r]).reshape((4, 1))


def convert_x_to_bbox(x, score=None):
    """
    Takes a bounding box in the centre form [x,y,s,r] and returns it in the form
      [x1,y1,x2,y2] where x1,y1 is the top left and x2,y2 is the bottom right
    """
    w = np.sqrt(x[2] * x[3])
    h = x[2] / w
    if(score == None):
      return np.array([x[0]-w/2., x[1]-h/2., x[0]+w/2., x[1]+h/2.]).reshape((1, 4))
    else:
      return np.array([x[0]-w/2., x[1]-h/2., x[0]+w/2., x[1]+h/2., score]).reshape((1, 5))


def speed_direction(bbox1, bbox2):
    cx1, cy1 = (bbox1[0]+bbox1[2]) / 2.0, (bbox1[1]+bbox1[3])/2.0
    cx2, cy2 = (bbox2[0]+bbox2[2]) / 2.0, (bbox2[1]+bbox2[3])/2.0
    speed = np.array([cy2-cy1, cx2-cx1])
    norm = np.sqrt((cy2-cy1)**2 + (cx2-cx1)**2) + 1e-6
    return speed / norm


class KalmanBoxTracker(object):
    """
    This class represents the internal state of individual tracked objects observed as bbox.
    """
    count = 0

    def __init__(self, bbox, delta_t=3, orig=False, frame_time=None):
        """
        Initialises a tracker using initial bounding box.

        """
        self.last_update_time = frame_time if frame_time is not None else time.time()

        # define constant velocity model
        if not orig:
          from kalmanfilter import KalmanFilterNew as KalmanFilter
          self.kf = KalmanFilter(dim_x=7, dim_z=4)
        else:
          from filterpy.kalman import KalmanFilter
          self.kf = KalmanFilter(dim_x=7, dim_z=4)
        # self.kf.F = np.array([
        #     [1, 0, 0, 0, 1, 0, 0],
        #     [0, 1, 0, 0, 0, 1, 0],
        #     [0, 0, 1, 0, 0, 0, 1],
        #     [0, 0, 0, 1, 0, 0, 0],
        #     [0, 0, 0, 0, 1, 0, 0],
        #     [0, 0, 0, 0, 0, 1, 0],
        #     [0, 0, 0, 0, 0, 0, 1]
        # ])
        self.kf.F = np.array([
            [1, 0, 0, 0, 1, 0, 0],
            [0, 1, 0, 0, 0, 1, 0],
            [0, 0, 1, 0, 0, 0, 0],  # <--- scale is no longer predicted from sdot. Omri 30.12.2024
            [0, 0, 0, 1, 0, 0, 0],
            [0, 0, 0, 0, 1, 0, 0],
            [0, 0, 0, 0, 0, 1, 0],
            [0, 0, 0, 0, 0, 0, 1]
        ])
        self.kf.H = np.array([[1, 0, 0, 0, 0, 0, 0], [0, 1, 0, 0, 0, 0, 0],
                            [0, 0, 1, 0, 0, 0, 0], [0, 0, 0, 1, 0, 0, 0]])

        self.kf.R[2:, 2:] *= 10.
        self.kf.P[4:, 4:] *= 1000.  # give high uncertainty to the unobservable initial velocities
        self.kf.P *= 10.
        self.kf.Q[-1, -1] *= 0.01
        self.kf.Q[4:, 4:] *= 0.01

        self.kf.x[:4] = convert_bbox_to_z(bbox)
        self.time_since_update = 0
        self.id = KalmanBoxTracker.count
        KalmanBoxTracker.count += 1
        self.history = []
        self.hits = 0
        self.hit_streak = 0
        self.age = 0
        """
        NOTE: [-1,-1,-1,-1,-1] is a compromising placeholder for non-observation status, the same for the return of 
        function k_previous_obs. It is ugly and I do not like it. But to support generate observation array in a 
        fast and unified way, which you would see below k_observations = np.array([k_previous_obs(...]]), let's bear it for now.
        """
        self.last_observation = np.array([-1, -1, -1, -1, -1])  # placeholder
        self.observations = dict()
        self.history_observations = []
        self.velocity = None
        self.delta_t = delta_t
        self.class_counter = Counter()  # track class votes for class guard

        self._current_bbox = convert_x_to_bbox(self.kf.x)

    def update(self, bbox, frame_time=None):
        """
        Updates the state vector with observed bbox.
        """
        if bbox is not None:
            self.last_update_time = frame_time if frame_time is not None else time.time()
            if self.last_observation.sum() >= 0:  # has previous observation
                previous_box = None
                for i in range(self.delta_t):
                    dt = self.delta_t - i
                    if self.age - dt in self.observations:
                        previous_box = self.observations[self.age-dt]
                        break
                if previous_box is None:
                    previous_box = self.last_observation
                """
                  Estimate the track speed direction with observations \Delta t steps away
                """
                self.velocity = speed_direction(previous_box, bbox)

            """
              Insert new observations. This is a ugly way to maintain both self.observations
              and self.history_observations. Bear it for the moment.
            """
            self.last_observation = bbox
            self.observations[self.age] = bbox
            self.history_observations.append(bbox)

            self.time_since_update = 0
            self.history = []
            self.hits += 1
            self.hit_streak += 1
            self.kf.update(convert_bbox_to_z(bbox))
        else:
            self.kf.update(bbox)

        # Update cached bbox after updating state
        self._current_bbox = convert_x_to_bbox(self.kf.x)

    def predict(self):
        """
        Advances the state vector and returns the predicted bounding box estimate.
        """
        if((self.kf.x[6]+self.kf.x[2]) <= 0):
            self.kf.x[6] *= 0.0

        self.kf.predict()
        self.age += 1
        if(self.time_since_update > 0):
            self.hit_streak = 0
        self.time_since_update += 1
        # self.history.append(convert_x_to_bbox(self.kf.x))
        # return self.history[-1]

        # Update cache after predict
        predicted_bbox = convert_x_to_bbox(self.kf.x)
        self.history.append(predicted_bbox)
        self._current_bbox = predicted_bbox
        return predicted_bbox

    def get_state(self):
        """
        Returns the current bounding box estimate.
        """
        # return convert_x_to_bbox(self.kf.x)
        return self._current_bbox


"""
    We support multiple ways for association cost calculation, by default
    we use IoU. GIoU may have better performance in some situations. We note 
    that we hardly normalize the cost by all methods to (0,1) which may not be 
    the best practice.
"""
ASSO_FUNCS = {  "iou": iou_batch,
                "giou": giou_batch,
                "ciou": ciou_batch,
                "diou": diou_batch,
                "ct_dist": ct_dist}


class OCSort(object):
    def __init__(self, det_thresh, max_age, min_hits,
        iou_threshold=0.1, delta_t=3, asso_func="iou", inertia=0.2, use_byte=False, next_object_id=0, max_new_detections=5,
        ghost_time=1, debug_log=False):
        """
        Sets key parameters for SORT
        Omri Change (1.10.2024):
        1. max_age is in [sec] and not in [frames]
        2. min_hits is in [frames]
        3. These default values are changed when the class is initiated
        """
        self.max_age = max_age  # [sec]
        self.min_hits = min_hits  # [frames]
        self.iou_threshold = iou_threshold
        self.trackers = []
        self.frame_count = 0
        self.det_thresh = det_thresh
        self.delta_t = delta_t
        self.asso_func = ASSO_FUNCS[asso_func]
        self.inertia = inertia
        self.use_byte = use_byte
        self.max_new_detections = max_new_detections
        # Number of consecutive frames a track may emit a Kalman-predicted output
        # without a fresh detection. ghost_time=1 keeps the legacy "detection-only"
        # behavior. Setting ghost_time>1 (e.g. yolo_only with inference_freq=2) lets
        # the per-frame bbox path stay dense across non-inference frames.
        self.ghost_time = max(1, int(ghost_time))
        self.debug_log = bool(debug_log)
        self._debug_buffer = []
        self._debug_buffer_cap = 5000  # bound memory in long low-event runs
        KalmanBoxTracker.count = next_object_id

    def drain_debug_log(self):
        buf = self._debug_buffer
        self._debug_buffer = []
        return buf

    def _emit(self, line):
        """Print and buffer a debug line. Caller must guard on self.debug_log."""
        print(line)
        self._debug_buffer.append(line)
        if len(self._debug_buffer) > self._debug_buffer_cap:
            del self._debug_buffer[:len(self._debug_buffer) - self._debug_buffer_cap]


    def _class_conflicts(self, trk, det_cls_id):
        """Block YOLO detections until CLIP establishes track identity, then
        allow only if the YOLO class matches the majority class."""
        if det_cls_id == -1:
            return False  # VMD without class — no conflict
        cc = trk.class_counter
        total = sum(cc.values())
        # YOLO-originated tracks (detector==1) seed class_counter at creation, so
        # trust the majority immediately — otherwise yolo-only tracks die waiting
        # for CLIP to vote 5 times since there's no VMD to keep them alive.
        yolo_origin = getattr(trk, 'detector', 0) == 1 and total > 0
        if not yolo_origin and total < 5:
            return True
        return det_cls_id != cc.most_common(1)[0][0]

    def update(self, output_results, img_info, img_size, frameID, track_static_yolo_detections, meta_results, frame_time=None):
        if output_results is None:
            return np.empty((0, 8))  # Adjusted to (0, 8) to include class, confidence and predicted flag

        self.frame_count += 1

        # Pre-process detections
        if output_results.shape[1] == 5:
            scores = output_results[:, 4]
            bboxes = output_results[:, :4]
        else:
            output_results = output_results.cpu().numpy()
            scores = output_results[:, 4] * output_results[:, 5]
            bboxes = output_results[:, :4]  # x1y1x2y2

        img_h, img_w = img_info[0], img_info[1]
        scale = min(img_size[0] / float(img_h), img_size[1] / float(img_w))
        bboxes /= scale
        dets = np.concatenate((bboxes, np.expand_dims(scores, axis=-1)), axis=1)

        inds_low = scores > 0.1
        inds_high = scores < self.det_thresh
        inds_second = np.logical_and(inds_low, inds_high)
        dets_second = dets[inds_second]
        remain_inds = scores > self.det_thresh
        dets = dets[remain_inds]

        if meta_results is not None:
            meta_results = [meta_results[i] for i, keep in enumerate(remain_inds) if keep]

        # Predict locations from existing trackers
        trks = np.zeros((len(self.trackers), 5))
        to_del = []
        for t, trk in enumerate(trks):
            pos = self.trackers[t].predict()[0]
            trk[:] = [pos[0], pos[1], pos[2], pos[3], 0]
            if np.any(np.isnan(pos)):
                to_del.append(t)

        trks = np.ma.compress_rows(np.ma.masked_invalid(trks))
        for t in reversed(to_del):
            self.trackers.pop(t)

        velocities = np.array(
            [trk.velocity if trk.velocity is not None else np.array((0, 0)) for trk in self.trackers]
        )
        k_observations = np.array(
            [k_previous_obs(trk.observations, trk.age, self.delta_t) for trk in self.trackers]
        )

        # First round of association
        matched, unmatched_dets, unmatched_trks = associate(
            dets, trks, self.iou_threshold, velocities, k_observations, self.inertia
        )
        for m in matched:
            det_cls = int(meta_results[m[0]][0]) if meta_results is not None else -1
            if self._class_conflicts(self.trackers[m[1]], det_cls):
                continue
            self.trackers[m[1]].update(dets[m[0], :], frame_time=frame_time)
            if meta_results is not None:
                self.trackers[m[1]].class_id, self.trackers[m[1]].confidence, self.trackers[m[1]].detector = meta_results[
                    m[0]]
                if det_cls != -1:
                    self.trackers[m[1]].class_counter[det_cls] += 1

        # Second round of association by OCR
        if self.use_byte and len(dets_second) > 0 and unmatched_trks.shape[0] > 0:
            u_trks = trks[unmatched_trks]
            iou_left = self.asso_func(dets_second, u_trks)
            iou_left = np.array(iou_left)
            if iou_left.max() > self.iou_threshold:
                matched_indices = linear_assignment(-iou_left)
                to_remove_trk_indices = []
                for m in matched_indices:
                    det_ind, trk_ind = m[0], unmatched_trks[m[1]]
                    if iou_left[m[0], m[1]] < self.iou_threshold:
                        continue
                    self.trackers[trk_ind].update(dets_second[det_ind, :], frame_time=frame_time)
                    to_remove_trk_indices.append(trk_ind)
                unmatched_trks = np.setdiff1d(unmatched_trks, np.array(to_remove_trk_indices))

        # Create new trackers
        static_yolo_objects = []
        new_vmd_detections_countt = sum(1 for i in unmatched_dets if meta_results[i][2] == 0)  # Count only where meta_results[i][2] == 0
        if new_vmd_detections_countt < self.max_new_detections:
            for i in unmatched_dets:
                if meta_results[i][2] == 0 or track_static_yolo_detections:
                    trk = KalmanBoxTracker(dets[i, :], delta_t=self.delta_t, frame_time=frame_time)
                    trk.class_id, trk.confidence, trk.detector = meta_results[i] #if meta_results is not None else (-1, -1, 0)
                    det_cls = int(meta_results[i][0])
                    if det_cls != -1:
                        trk.class_counter[det_cls] += 1
                    # Debug: log birth + closest existing-track context to expose
                    # why an in-progress track was abandoned (e.g. IoU below
                    # threshold after a frame jump). The "closest" tracker is
                    # measured against this round's predictions (pre-update).
                    if self.debug_log:
                        det_bbox = dets[i, :4]
                        best_id, best_iou, best_dist = -1, 0.0, float('nan')
                        if trks.shape[0] > 0:
                            iou_to_existing = iou_batch(det_bbox[None, :], trks[:, :4])[0]
                            cx_d = (det_bbox[0] + det_bbox[2]) * 0.5
                            cy_d = (det_bbox[1] + det_bbox[3]) * 0.5
                            cx_t = (trks[:, 0] + trks[:, 2]) * 0.5
                            cy_t = (trks[:, 1] + trks[:, 3]) * 0.5
                            dists = np.sqrt((cx_t - cx_d) ** 2 + (cy_t - cy_d) ** 2)
                            j_iou = int(np.argmax(iou_to_existing))
                            j_dist = int(np.argmin(dists))
                            j = j_iou if iou_to_existing[j_iou] > 0 else j_dist
                            best_iou = float(iou_to_existing[j])
                            best_dist = float(dists[j])
                            best_id = int(self.trackers[j].id + 1)
                        bw = float(det_bbox[2] - det_bbox[0])
                        bh = float(det_bbox[3] - det_bbox[1])
                        if best_id >= 0:
                            self._emit(f"[track-debug f={frameID}] BIRTH new_id={trk.id + 1} "
                                       f"near existing_id={best_id} iou={best_iou:.3f} "
                                       f"center_dist={best_dist:.1f}px (det wh=({bw:.0f},{bh:.0f}), "
                                       f"thr={self.iou_threshold:.2f})")
                        else:
                            self._emit(f"[track-debug f={frameID}] BIRTH new_id={trk.id + 1} "
                                       f"(no existing tracks, det wh=({bw:.0f},{bh:.0f}))")
                    self.trackers.append(trk)
                else:
                    track_bbox = dets[i, :4].tolist()
                    yolo_cls = int(meta_results[i][0])
                    static_yolo_objects.append(track_bbox + [yolo_cls])
        else:
            new_vmd_detections_countt = -1

        # Update trackers and prepare return values
        ret = []
        disappeared_vmd_boxes = []
        disappeared_ids = []
        predicted_boxes = []
        remove_indices = []
        now = frame_time if frame_time is not None else time.time()
        ghost_time = self.ghost_time
        for i in range(len(self.trackers) - 1, -1, -1):
            trk = self.trackers[i]
            time_since_last_update = now - trk.last_update_time

            # On ghost frames (no fresh observation this frame) emit the
            # Kalman-predicted state so the bbox moves smoothly between
            # inferences instead of freezing on the last observation.
            if trk.last_observation.sum() < 0 or trk.time_since_update >= 1:
                d = trk.get_state()[0]
            else:
                d = trk.last_observation[:4]

            # No age gate: under the legacy ghost_time=1 this branch was
            # unreachable, so dropping the gate only affects ghost_time>1 — and
            # there we WANT young tracks flagged so process_update_existing_object
            # treats them as predicted (skipping crop / class re-count).
            predicted = 1 if (1 <= trk.time_since_update < ghost_time) else 0

            out = np.empty(d.size + 5, dtype=d.dtype)
            out[:d.size] = d
            out[-5:] = [trk.id + 1, trk.class_id, trk.confidence, trk.detector, predicted]
            bbox_to_append = out[None, :]

            if (trk.time_since_update < ghost_time) and (trk.age >= self.min_hits or trk.detector == 1):
                ret.append(bbox_to_append)

            if time_since_last_update > self.max_age:
                if self.debug_log:
                    last_obs = trk.last_observation
                    if last_obs.sum() >= 0:
                        bbox_str = f"{last_obs[0]:.1f},{last_obs[1]:.1f},{last_obs[2]:.1f},{last_obs[3]:.1f}"
                    else:
                        bbox_str = f"{d[0]:.1f},{d[1]:.1f},{d[2]:.1f},{d[3]:.1f}"
                    self._emit(f"[track-debug f={frameID}] DEATH id={trk.id + 1} "
                               f"age={trk.age} hits={trk.hits} "
                               f"since={time_since_last_update:.2f}s (max_age={self.max_age:.2f}s) "
                               f"last_bbox=[{bbox_str}]")
                remove_indices.append(i)
            elif trk.time_since_update >= ghost_time and trk.detector == 0:
                disappeared_vmd_boxes.extend(bbox_to_append)
                disappeared_ids.append(trk.id + 1)

        # Remove by index in reverse order (indices already descending) — O(1) per pop
        for idx in remove_indices:
            self.trackers.pop(idx)

        if len(ret) > 0:
            return np.concatenate(ret), disappeared_vmd_boxes, static_yolo_objects, predicted_boxes, disappeared_ids, new_vmd_detections_countt

        return np.empty((0, 8)), disappeared_vmd_boxes, static_yolo_objects, predicted_boxes, disappeared_ids, new_vmd_detections_countt
