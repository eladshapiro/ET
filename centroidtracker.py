from scipy.spatial import distance as dist
from collections import OrderedDict
import numpy as np
import datetime
import os
import time
from concurrent.futures import ThreadPoolExecutor, Future

import utils
from numba import jit  # , float32, int32
import cv2
from ocsort import OCSort

from collections import deque
from collections import Counter

from utils import read_config

cv2.ocl.setUseOpenCL(False)


# ── Multi-view ReID feature slots ──────────────────────────────────────────
# Each ReID event maintains a sliding window of recent per-frame DINOv2/CLIP
# feature vectors and snapshots up to K diverse "viewpoint" slots from it.
# See ~/.claude/plans/sequential-dancing-lark.md for the design rationale.
REID_NUM_VIEWS = 5              # K — max slots per event
REID_WINDOW_SIZE = 10           # W — frames in the moving-average window
REID_SNAPSHOT_THRESHOLD = 0.85  # τ — cosine sim above which the window is "already represented"

# ── Edge-bounce ReID rejection ───────────────────────────────────────────
# A track that exits and a new track that enters at the same edge within a
# short gap, with opposing velocities, is overwhelmingly two different
# objects. Strict 5-conjunction guard keeps legitimate same-object returns
# (longer gap, or U-turn mid-frame not at the edge) intact.
EDGE_MARGIN_FRAC = 0.05
EDGE_BOUNCE_MAX_GAP_SEC = 5.0
END_VEL_WINDOW = 10
EDGE_OUTWARD = {'L': (-1, 0), 'R': (1, 0), 'T': (0, -1), 'B': (0, 1)}


def _which_edge(cx, cy, w, h, mx, my):
    if cx < mx: return 'L'
    if cx > w - mx: return 'R'
    if cy < my: return 'T'
    if cy > h - my: return 'B'
    return None


# ── Color histogram for ReID ─────────────────────────────────────────────
REID_HUE_BINS = 16
REID_SAT_BINS = 8    # non-uniform: fine in low-sat, coarse in high-sat
REID_COLOR_BINS = REID_HUE_BINS + REID_SAT_BINS  # 24
# Non-uniform saturation edges: 4 fine bins in 0–64, 4 coarse bins in 64–256
_SAT_EDGES = np.array([0, 16, 32, 48, 64, 96, 128, 192, 256], dtype=np.float32)
assert len(_SAT_EDGES) - 1 == REID_SAT_BINS


def compute_color_histogram(crop_bgr, fg_mask_uint8):
    """24-dim HS histogram (16 hue + 8 sat) on foreground pixels only.

    fg_mask_uint8: binary mask (255=foreground, 0=background), same size as crop.
    Must be the actual foreground mask — NOT derived from pixel values, because
    background fill is ImageNet mean (104,116,124), not black.
    """
    if fg_mask_uint8 is None or cv2.countNonZero(fg_mask_uint8) < 10:
        return np.zeros(REID_COLOR_BINS, dtype=np.float32)
    # Downsample for speed — 24 bins don't need full-resolution pixels
    small = cv2.resize(crop_bgr, (64, 64), interpolation=cv2.INTER_AREA)
    small_mask = cv2.resize(fg_mask_uint8, (64, 64), interpolation=cv2.INTER_NEAREST)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)

    h_hist = cv2.calcHist([hsv], [0], small_mask, [REID_HUE_BINS], [0, 180]).ravel()

    # Non-uniform saturation binning via np.digitize on masked pixels
    s_vals = hsv[:, :, 1][small_mask > 0]
    s_bin_idx = np.digitize(s_vals, _SAT_EDGES[1:])  # 0..7
    s_hist = np.bincount(s_bin_idx, minlength=REID_SAT_BINS).astype(np.float32)

    hist = np.concatenate([h_hist, s_hist]).astype(np.float32)
    n = np.linalg.norm(hist)
    return hist / n if n > 1e-8 else np.zeros(REID_COLOR_BINS, dtype=np.float32)


def make_view_storage():
    """Create a fresh per-track view buffer.
    Layout: [slots, window, window_sum, n_inference]
      slots:        list of up to REID_NUM_VIEWS L2-normalized snapshot vectors
      window:       deque(maxlen=REID_WINDOW_SIZE) of recent normalized features
      window_sum:   running sum over the window (None until first feature)
      n_inference:  true count of inference frames seen (uncapped)"""
    return [[], deque(maxlen=REID_WINDOW_SIZE), None, 0]


def reduce_to_k_diverse(vectors, k):
    """Greedy iterative reduction: drop the most-redundant element until len ≤ k.
    Inputs L2-normalized. Returns a new list (subset of input)."""
    vectors = list(vectors)
    while len(vectors) > k:
        v = np.stack(vectors)
        m = v @ v.T
        np.fill_diagonal(m, -1.0)
        n = len(vectors)
        drop_max = np.empty(n)
        for i in range(n):
            mask = np.ones(n, dtype=bool)
            mask[i] = False
            drop_max[i] = m[mask][:, mask].max()
        vectors.pop(int(np.argmin(drop_max)))
    return vectors


def update_view_slots(storage, new_feat):
    """Submit a new normalized feature to the view buffer; possibly snapshot a slot.
    Mutates storage in place. Maintains an incremental window sum so the per-call
    cost is O(D) instead of O(W*D). Returns True if `slots` was modified
    (snapshot added or replaced) so callers can debounce downstream work."""
    slots, window, window_sum, n_inference = storage
    # Incremental window sum: subtract evicted element before appending
    if len(window) == REID_WINDOW_SIZE:
        window_sum = window_sum - window[0]
    if window_sum is None:
        window_sum = new_feat.copy()
    else:
        window_sum = window_sum + new_feat
    window.append(new_feat)
    storage[2] = window_sum
    storage[3] = n_inference + 1

    if len(window) < REID_WINDOW_SIZE:
        return False  # warmup: do not snapshot until window is full

    win_mean = window_sum / len(window)
    norm = float(np.linalg.norm(win_mean))
    if norm < 1e-8:
        return False
    win_mean = (win_mean / norm).astype(np.float32)

    if slots:
        sims = np.stack(slots) @ win_mean
        if sims.max() > REID_SNAPSHOT_THRESHOLD:
            return False  # window is already represented by an existing slot

    # Window represents a new viewpoint — try to add it, then prune to K
    storage[0][:] = reduce_to_k_diverse(slots + [win_mean], REID_NUM_VIEWS)
    return True


def finalize_view_slots(storage):
    """At event end: if no slot was ever snapshotted but the window has data,
    snapshot the partial window mean as the sole slot."""
    slots, window, window_sum, _ = storage
    if slots or not window or window_sum is None:
        return
    win_mean = window_sum / len(window)
    norm = float(np.linalg.norm(win_mean))
    if norm < 1e-8:
        return
    slots.append((win_mean / norm).astype(np.float32))


# TODO: replace numpy operation like mean, std, median, diff etc. with numba direct calculations

@jit(nopython=True)
def mean_without_zeros(data):
    total = 0
    count = 0
    for row in data:
        for value in row:
            if value != 0:
                total += value
                count += 1
    return int(total / count) if count > 0 else np.nan


def is_any_value_in_list(values_to_check, input_list):
    return bool(any(value in input_list for value in values_to_check))


def compute_iou(boxA, boxB):
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])
    interArea = max(0, xB - xA) * max(0, yB - yA)
    boxAArea = (boxA[2] - boxA[0]) * (boxA[3] - boxA[1])
    boxBArea = (boxB[2] - boxB[0]) * (boxB[3] - boxB[1])
    iou = interArea / float(boxAArea + boxBArea - interArea)
    return iou


# Function to compute pairwise IoU
def pairwise_iou(boxesA, boxesB):
    iou_matrix = np.zeros((len(boxesA), len(boxesB)))
    for i, boxA in enumerate(boxesA):
        for j, boxB in enumerate(boxesB):
            iou_matrix[i, j] = compute_iou(boxA, boxB)
    return iou_matrix


# Function to compute combined metric
def combined_metric(centroidsA, centroidsB, boxesA, boxesB, alpha):
    euclidean_distances = dist.cdist(centroidsA, centroidsB, metric='euclidean')
    max_dist = np.max(euclidean_distances)
    if max_dist == 0:
        normalized_distances = euclidean_distances
    else:
        normalized_distances = euclidean_distances / max_dist
    iou_matrix = pairwise_iou(boxesA, boxesB)
    combined_scores = alpha * normalized_distances + (1 - alpha) * (1 - iou_matrix)
    return euclidean_distances, combined_scores


class CentroidTracker:
    def __init__(self, nextObjectID, maxDisappearedTime, maxDistance, minLifeTime, maxNewDetections,
                 tensorrt_model, image_classification, minTimeToStartInference, featuresLabels,
                 inferenceFrequency, maxClipLengthMin, majorityVoting,
                 width, height,
                 IoU_dist_alpha_blend, fps, ocsort_tracker, yolo_inference_freq, track_static_yolo_detections,
                 yolo_class_to_label, yolo_label_to_class, max_end_event_with_yolo,
                 use_gpu, dilateKernelSize, polygons_mask, polygons_label_registry, use_polygons,
                 fusion=None, clip=None, dinov2=None,
                 appearance_reid=False, reid_max_reappear_time=30,
                 reid_cosine_threshold=0.85, reid_min_inference_frames=3,
                 reid_cosine_threshold_per_class=None,
                 reid_debug_log=False,
                 ghost_time=1, tracking_debug_log=False,
                 min_dim_width=32, min_dim_height=32, max_dim=999999):
        # initialize the next unique object ID along with two ordered
        # dictionaries used to keep track of mapping a given object
        # ID to its centroid and number of consecutive frames it has
        # been marked as "disappeared", respectively

        self.polygons_mask = polygons_mask
        self.polygons_label_registry = polygons_label_registry
        self.use_polygons = use_polygons

        self.sensor_id = None
        self.centroidsStats = {}  # Stores incremental stats for each objectID
        self.velocityStats = {}

        self.use_gpu = use_gpu
        # if self.use_gpu:
        #     self.gpu_image = cv2.cuda_GpuMat()

        self.max_end_event_with_yolo = max_end_event_with_yolo

        self.lifeTime_round_digit = 1

        self.yolo_class_to_label = yolo_class_to_label
        self.yolo_label_to_class = yolo_label_to_class

        self.track_static_yolo_detections = track_static_yolo_detections

        self.yolo_update_queue = deque()
        self.yolo_distribution_iter = iter([])

        self.ocsort_tracker_len = None
        self.ocsort_tracker = ocsort_tracker
        self.yolo_inference_freq = yolo_inference_freq

        if self.ocsort_tracker:

            # min_hits - [frames] - the actual event is started to be documented after this minimum. so we want to
            # keep this low. On the other hand, too low value grab more noise.
            min_hits = 4

            self.ocsort = OCSort(det_thresh=0.3, iou_threshold=0.3, max_age=maxDisappearedTime,
                                 min_hits=min_hits, delta_t=3, use_byte=False, next_object_id=nextObjectID,
                                 max_new_detections=maxNewDetections, ghost_time=ghost_time,
                                 debug_log=tracking_debug_log)
        else:

            self.nextObjectID = nextObjectID

        self.sensorID = OrderedDict()
        self.centroids = OrderedDict()
        self.centroidsMedian = OrderedDict()
        self.boundingBoxs = OrderedDict()
        self.area = OrderedDict()
        self.velocity = OrderedDict()
        self.absVelocity = OrderedDict()
        self.velocity_m1 = OrderedDict()
        self.instantaneous_velocitySTD = OrderedDict()
        self.frameTime = OrderedDict()
        self.aspectRatio = OrderedDict()
        self.deletedEventsIDs = []
        self.events = []
        self.newDetections = 0
        self.std = OrderedDict()
        self.absStd = OrderedDict()
        self.pathLength = OrderedDict()
        self.xAngle = OrderedDict()
        self.yAngle = OrderedDict()
        self.pathAngle = OrderedDict()

        self.vx_instantaneous = OrderedDict()
        self.vy_instantaneous = OrderedDict()

        self.R = OrderedDict()
        self.G = OrderedDict()
        self.B = OrderedDict()

        self.startFrame = OrderedDict()
        self.endFrame = OrderedDict()
        self.startDisappearedTime = OrderedDict()
        self.disappearedTime = OrderedDict()
        self.lifeTime = OrderedDict()
        self.startTime = OrderedDict()
        self.endTime = OrderedDict()
        self.vmd_conf = OrderedDict()

        self.absVelocity_path_history = OrderedDict()
        self.vX_path_history = OrderedDict()
        self.vY_path_history = OrderedDict()
        self.instantaneous_velocitySTD_path_history = OrderedDict()
        self.aspectRatio_path_history = OrderedDict()
        self.stdX_path_history = OrderedDict()
        self.stdY_path_history = OrderedDict()
        self.absStd_path_history = OrderedDict()
        self.lifeTime_path_history = OrderedDict()
        self.sqrt_area_path_history = OrderedDict()
        self.pathLength_path_history = OrderedDict()
        self.polygon_path_history = OrderedDict()

        self.objectID_path_history_final = []
        self.bboxPath = {}
        self.absVelocity_path_history_final = {}
        self.vX_path_history_final = {}
        self.vY_path_history_final = {}
        self.instantaneous_velocitySTD_path_history_final = {}
        self.aspectRatio_path_history_final = {}
        self.stdX_path_history_final = {}
        self.stdY_path_history_final = {}
        self.absStd_path_history_final = {}
        self.lifeTime_path_history_final = {}
        self.sqrt_area_path_history_final = {}
        self.pathLength_path_history_final = {}
        self.timestamp_path_history_final = {}
        self.detectorMethod_final = {}
        self.class_history_final = {}
        self.clip_prompt_history_final = {}
        self.majority_class_history_final = {}
        self.majority_confidence_history_final = {}
        self.inference_frames_final = {}
        self.instantaneous_velocity_history_final = {}
        self.polygons_path_history_final = {}

        # store the number of maximum consecutive frames a given
        # object is allowed to be marked as "disappeared" until we
        # need to deregister the object from tracking
        self.maxDisappearedTime = maxDisappearedTime
        self.maxDistance = maxDistance
        self.minVisibleTime = minLifeTime
        self.maxNewDetections = maxNewDetections

        self.maxClipLengthSec = maxClipLengthMin * 60 - 2  # Reduce 2 seconds due to clip margins

        self.label = OrderedDict()
        self.labelProbability = OrderedDict()
        self.labelCounterMean = OrderedDict()
        self.classesProbabilities = OrderedDict()
        self.classProbMeanCounter = OrderedDict()
        self.object_features = OrderedDict()
        self.slot_version = OrderedDict()  # obj_id -> int; bumped when view slots change
        self.object_color_hists = OrderedDict()
        self.detectorMethod = OrderedDict()
        self.class_history = OrderedDict()
        self.clip_prompt_history = OrderedDict()
        self.clip_current_prompt = OrderedDict()
        self.majority_class_history = OrderedDict()
        self.majority_confidence_history = OrderedDict()
        self.inference_frames = OrderedDict()
        self.validClasses = OrderedDict()

        self.cropped_images = OrderedDict()

        # ── Async CLIP inference ──
        self._clip_executor = ThreadPoolExecutor(max_workers=1) if clip is not None else None
        self._clip_future = None          # pending Future from previous frame
        self._clip_pending_ids = None     # obj_ids for pending future
        self._clip_pending_frameID = None # frameID of pending batch

        # ── Async DINOv2 inference (ReID features) ──
        self.dinov2 = dinov2
        self._dinov2_executor = ThreadPoolExecutor(max_workers=1) if dinov2 is not None else None
        self._dinov2_future = None
        self._dinov2_pending_ids = None
        self._dinov2_pending_frameID = None
        self._dinov2_pending_hists = {}  # obj_id -> color histogram (24-dim)

        # ── DINOv2-only queue for YOLO detections (class from YOLO, features from DINOv2) ──
        self._dinov2_only_crops = []
        self._dinov2_only_ids = []
        self._dinov2_only_bboxes = []  # raw-resolution bboxes for fg-mask cropping
        self._last_dinov2_submit_frame = {}   # {objectID: last frameID submitted}

        # ── Appearance Re-ID ──
        self.appearance_reid = appearance_reid
        self.reid_max_reappear_time = reid_max_reappear_time
        self.reid_cosine_threshold = reid_cosine_threshold
        self.reid_cosine_threshold_per_class = reid_cosine_threshold_per_class or {}  # e.g. {'Human': 0.80}
        self.reid_min_inference_frames = reid_min_inference_frames
        self.reid_gallery = {}
        self._reid_pending_ids = set()
        self._reid_consumed_as_prev = set()  # IDs that were matched as "previous" — one forward connection only
        self._expired_chain_entries = []  # expired gallery entries with chain data
        self._new_reid_chains = []        # newly formed chains this frame (for live re-ID event creation)
        self._reid_debug = reid_debug_log
        self._reid_debug_buffer = []       # buffered debug rows, flushed by pipeline
        self._reid_debug_seen_pairs = set()  # (new_id, old_id) logged once per pair
        self._ever_in_gallery = set()    # persistent: all IDs that ever entered the gallery
        self.reid_chain_id = OrderedDict()        # {obj_id: chain_id or None}
        self.reid_chain_trails = OrderedDict()    # {obj_id: [{'bboxes': [...], 'gap_bbox': [...]}, ...]}

        self.current_polygon = OrderedDict()
        self.start_polygon = OrderedDict()
        self.end_polygon = OrderedDict()
        self.unique_polygons = OrderedDict()

        self.minTimeToStartInference = minTimeToStartInference
        self.inferenceFrequency = inferenceFrequency

        flat_list = [item for sublist in featuresLabels for item in sublist]
        unique_labels_list = list(set(flat_list))

        self.updateVelocityFlag = is_any_value_in_list(
            ['absVelocity', '1/Velocity', 'vX', 'vY', 'instantaneous_velocitySTD'],
            unique_labels_list)
        self.updateAreaAspectRatioFlag = is_any_value_in_list(['aspectRatio', 'sqrt_area'], unique_labels_list)
        self.updateRGBFlag = is_any_value_in_list(['R', 'G', 'B'], unique_labels_list)
        self.updatePathAngleFlag = is_any_value_in_list(['pathAngle'], unique_labels_list)
        self.updatexyAngleFlag = is_any_value_in_list(['xAngle', 'yAngle'], unique_labels_list)
        self.updateSTDflag = is_any_value_in_list(['stdX', 'stdY', 'absSTD'], unique_labels_list)
        self.updatePathLengthFlag = is_any_value_in_list(['pathLength'], unique_labels_list)
        # self.imageClassificationFlag = is_any_value_in_list(['Predicted Class'], unique_labels_list)
        self.imageClassificationFlag = image_classification

        self.updateAreaAspectRatioFlag = True
        self.updateSTDflag = True
        self.updatePathLengthFlag = True
        self.updateVelocityFlag = True
        # self.updateRGBFlag = True

        self.clip = clip

        if self.imageClassificationFlag:
            if self.clip is not None:
                self.trt = None
                self.numOfClasses = len(self.clip.labels)
            elif tensorrt_model is not None:
                self.trt = tensorrt_model
                self.numOfClasses = len(self.trt.labels)
            else:
                self.numOfClasses = 0
                self.imageClassificationFlag = False
        else:
            self.numOfClasses = 0

        self.majorityVoting = majorityVoting

        self.width = width
        self.height = height
        self.full_frame = None
        self.fgmask = None  # foreground mask (working resolution) — set each frame by pipeline
        # Source mask for saved per-crop binary masks. Pipeline assigns the ReID-tight
        # silhouette here (or the raw MOG2 mask when ReID is disabled) and the saver
        # dilates the cropped patch with `_crop_mask_dilate_kernel` to get a "middle"
        # silhouette — fatter than ReID, tighter than the detection mask.
        self.fgmask_crop = None
        self._crop_mask_dilate_kernel = np.ones((5, 5), np.uint8)

        config = read_config('imageResizeValue.txt')

        resize = int(config.get('resize'))
        self.image_resize = (resize, resize)
        # Crop-size gate for classification (config.yml: min_dim_width /
        # min_dim_height / max_dim) — out-of-range crops skip the classifier
        # and stay 'Unknown'.
        self.min_dim_width = int(min_dim_width)  # + dilateKernelSize - 1
        self.min_dim_height = int(min_dim_height)  # + dilateKernelSize - 1
        self.max_dim = int(max_dim)
        # Crop-gate diagnostic: when tracking_debug_log is on, every crop rejected
        # by the size gate (-> green/unclassified box) is tallied by reason and a
        # one-line record is appended to crop_gate_debug.csv. Default off, no cost.
        self._crop_gate_debug = bool(tracking_debug_log)
        self._crop_gate_reject_counts = Counter()

        self.fusion = fusion

        self.IoU_dist_alpha_blend = IoU_dist_alpha_blend

        self.images_inference_list = []
        self.xgboost_inference_list = []
        self.inference_object_ID = []

        self.fusion_cnn_accum = OrderedDict()
        self.fusion_xgb_accum = OrderedDict()

        self.local_velocity_win_size = 25

    def register(self, centroid, bbox, frameID, frame_time, sensorID, area, track_id, detection_cls, detection_conf,
                 detector):
        # when registering an object we use the next available object
        # ID to store the centroid

        if self.ocsort_tracker:
            self.nextObjectID = track_id

        self.vmd_conf[self.nextObjectID] = detection_conf

        self.validClasses[self.nextObjectID] = []

        self.boundingBoxs[self.nextObjectID] = [np.append(bbox, frameID).tolist()]

        if detector == 0:
            self.detectorMethod[self.nextObjectID] = ['VMD', []]
        else:
            self.detectorMethod[self.nextObjectID] = ['YOLO', []]

        if detection_cls == -1:
            # VMD
            self.label[self.nextObjectID] = ['', []]  # [majority voting label, [accumulated labels]]
            self.labelProbability[self.nextObjectID] = np.nan  # mean majority voting probability
            self.class_history[self.nextObjectID] = []
            self.clip_prompt_history[self.nextObjectID] = []
            self.clip_current_prompt[self.nextObjectID] = ''
            self.majority_class_history[self.nextObjectID] = []
            self.majority_confidence_history[self.nextObjectID] = []
        else:
            # YOLO
            yolo_label = self.yolo_class_to_label[detection_cls]
            self.label[self.nextObjectID] = [yolo_label, [yolo_label]]  # [majority voting label, [accumulated labels]]
            self.labelProbability[self.nextObjectID] = detection_conf  # mean majority voting probability
            self.class_history[self.nextObjectID] = []
            self.clip_prompt_history[self.nextObjectID] = []
            self.clip_current_prompt[self.nextObjectID] = ''
            self.majority_class_history[self.nextObjectID] = []
            self.majority_confidence_history[self.nextObjectID] = []

        self.inference_frames[self.nextObjectID] = []

        self.labelCounterMean[self.nextObjectID] = {}

        self.sensorID[self.nextObjectID] = self.sensor_id
        self.centroids[self.nextObjectID] = centroid
        self.centroidsMedian[self.nextObjectID] = [centroid[0], centroid[1], [centroid[0]],
                                                   [centroid[1]]]  # [cX, cY, cXData, cYData]

        self.startTime[self.nextObjectID] = frame_time
        self.endTime[self.nextObjectID] = frame_time
        self.startDisappearedTime[self.nextObjectID] = frame_time
        self.lifeTime[self.nextObjectID] = 0
        self.disappearedTime[self.nextObjectID] = 0
        self.startFrame[self.nextObjectID] = frameID
        self.endFrame[self.nextObjectID] = frameID

        bbWidth = bbox[2] - bbox[0]
        bbHeight = bbox[3] - bbox[1]
        # area = bbWidth * bbHeight
        # area = area[0]
        self.area[self.nextObjectID] = [[], np.nan]

        aspectRatio = bbHeight / bbWidth
        self.aspectRatio[self.nextObjectID] = [[], np.nan]

        self.frameTime[self.nextObjectID] = [frame_time, [frame_time]]
        self.velocity[self.nextObjectID] = [np.nan, np.nan, [], []]  # [pixels/sec] [vX, Vy, VxData, VyData]
        self.absVelocity[self.nextObjectID] = np.nan  # [pixels/sec]
        self.velocity_m1[self.nextObjectID] = []

        self.instantaneous_velocitySTD[self.nextObjectID] = 0
        self.vx_instantaneous[self.nextObjectID] = [np.nan, []]
        self.vy_instantaneous[self.nextObjectID] = [np.nan, []]

        self.absVelocity_path_history[self.nextObjectID] = []
        self.vX_path_history[self.nextObjectID] = []
        self.vY_path_history[self.nextObjectID] = []
        self.instantaneous_velocitySTD_path_history[self.nextObjectID] = []
        self.aspectRatio_path_history[self.nextObjectID] = []
        self.stdX_path_history[self.nextObjectID] = []
        self.stdY_path_history[self.nextObjectID] = []
        self.absStd_path_history[self.nextObjectID] = []
        self.lifeTime_path_history[self.nextObjectID] = []
        self.sqrt_area_path_history[self.nextObjectID] = []
        self.pathLength_path_history[self.nextObjectID] = []
        self.polygon_path_history[self.nextObjectID] = []

        self.R[self.nextObjectID] = []
        self.G[self.nextObjectID] = []
        self.B[self.nextObjectID] = []

        self.xAngle[self.nextObjectID] = [np.nan, []]  # [cos direction] [current direction, accumulated data]
        self.yAngle[self.nextObjectID] = [np.nan, []]  # [sin direction] [current direction, accumulated data]
        self.pathAngle[self.nextObjectID] = [np.nan, []]  # path angle

        self.std[self.nextObjectID] = [np.nan, np.nan]  # [stdX, stdY]
        self.absStd[self.nextObjectID] = np.nan
        self.pathLength[self.nextObjectID] = 0

        self.object_features[self.nextObjectID] = make_view_storage()
        self.slot_version[self.nextObjectID] = 0
        self.object_color_hists[self.nextObjectID] = [np.zeros(REID_COLOR_BINS, dtype=np.float32), 0]
        self.fusion_cnn_accum[self.nextObjectID] = []
        self.fusion_xgb_accum[self.nextObjectID] = []

        self.classesProbabilities[self.nextObjectID] = [np.nan] * self.numOfClasses

        self.classProbMeanCounter[self.nextObjectID] = 0

        self.cropped_images[self.nextObjectID] = []

        self.reid_chain_id[self.nextObjectID] = None
        self.reid_chain_trails[self.nextObjectID] = []
        if self.appearance_reid:
            self._reid_pending_ids.add(self.nextObjectID)

        current_polygon = utils.get_polygon_label_name_at(centroid[0], centroid[1],
                                                          self.polygons_mask,
                                                          self.polygons_label_registry,
                                                          self.use_polygons)

        self.current_polygon[self.nextObjectID] = current_polygon
        self.start_polygon[self.nextObjectID] = current_polygon

        if current_polygon is not None:
            self.unique_polygons[self.nextObjectID] = [current_polygon]
        else:
            self.unique_polygons[self.nextObjectID] = []




        self.newDetections += 1

        if not self.ocsort_tracker:
            self.nextObjectID += 1

    def buildEventRow(self, objectID, now=None):

        if now is None:
            if self._current_frame_time and self._current_frame_time > 0:
                now = datetime.datetime.fromtimestamp(self._current_frame_time)
            else:
                now = datetime.datetime.now()

        minutes_since_midnight = now.hour * 60 + now.minute

        # TODO for start/end position calc the mean or median of about 0.5/15 frames from the start or from the end of event (to avoid jumps in poisition due to outlayers)
        startLocationX = self.centroidsMedian[objectID][2][0]
        endLocationX = self.centroidsMedian[objectID][2][-1]

        startLocationY = self.centroidsMedian[objectID][3][0]
        endLocationY = self.centroidsMedian[objectID][3][-1]

        # motion polarity = net displacement / pathLength
        dx = endLocationX - startLocationX
        dy = endLocationY - startLocationY
        net_disp = float(np.hypot(dx, dy))
        pl = float(self.pathLength[objectID])

        if np.isfinite(net_disp) and np.isfinite(pl) and pl > 1e-6:
            motion_polarity = round(net_disp / pl, 2)
            if motion_polarity < 0.0:
                motion_polarity = 0.0
            elif motion_polarity > 1.0:
                motion_polarity = 1.0
        else:
            motion_polarity = 0.0

        if self.velocity[objectID][2] and self.velocity[objectID][3]:
            maxVelocity = int(np.max(np.sqrt(np.array(self.velocity[objectID][2])**2 + np.array(self.velocity[objectID][3])**2)))
        else:
            maxVelocity = np.nan

        falseAlarmProbability = 0
        isNovelty_end = np.nan
        isNovelty_live = np.nan

        self.end_polygon[objectID] = utils.get_polygon_label_name_at(endLocationX, endLocationY,
                                                                     self.polygons_mask,
                                                                     self.polygons_label_registry,
                                                                     self.use_polygons)
        eventRow = [objectID,  # ID
                    self.sensorID[objectID],  # sensor ID
                    now.strftime("%Y-%m-%d %H:%M:%S"),
                    np.nan,  # Score - computed later
                    isNovelty_end,   # Novelty detection after event end
                    isNovelty_live,  # Novelty detected during live event
                    '',  # User Feedback
                    self.label[objectID][0],  # majority voting Label
                    self.labelProbability[objectID],  # majority voting mean probability
                    '',  # User Class
                    0, # Is live event
                    0,  # Model Ignore (0 - not ignore in model, 1 - ignore in model)
                    np.round(self.lifeTime[objectID], self.lifeTime_round_digit),  # life Time [sec]
                    self.startFrame[objectID],  # start frame
                    self.endFrame[objectID],  # end frame
                    np.round(self.centroidsMedian[objectID][0]),  # median cX
                    np.round(self.centroidsMedian[objectID][1]),  # median cY
                    np.round(self.velocity[objectID][0]),  # vX [pixels/sec]
                    np.round(self.velocity[objectID][1]),  # vY [pixels/sec]
                    np.round(self.absVelocity[objectID], 1),  # mean absolute velocity [pixels/sec]
                    self.velocity_m1[objectID],  # 1 / absVelocity
                    self.instantaneous_velocitySTD[objectID],  # standard deviation of instantaneous velocity
                    self.pathAngle[objectID][0],  # path angle
                    self.xAngle[objectID][0],  # x direction angle
                    self.yAngle[objectID][0],  # y direction angle
                    np.nan if not self.R[objectID] else int(np.mean(self.R[objectID])),
                    np.nan if not self.G[objectID] else int(np.mean(self.G[objectID])),
                    np.nan if not self.B[objectID] else int(np.mean(self.B[objectID])),
                    np.round(self.area[objectID][1], 1),  # area
                    np.round(self.aspectRatio[objectID][1], 1),  # aspect ratio
                    startLocationX,
                    endLocationX,
                    startLocationY,
                    endLocationY,
                    int(self.pathLength[objectID]),
                    motion_polarity,
                    self.std[objectID][0],  # stdX
                    self.std[objectID][1],  # stdY
                    self.absStd[objectID],
                    maxVelocity,
                    minutes_since_midnight,
                    now.hour,
                    now.weekday(),
                    self.start_polygon[objectID],
                    self.end_polygon[objectID],
                    self.unique_polygons[objectID],
                    [],  # video clips ID placeholder
                    self.reid_chain_id.get(objectID, ''),  # ReID Chain
                    0,  # Is ReID Event
                    '',  # ReID Alert (filled by pipeline at document-time, e.g. "Person X:0.85;Truck:0.71")
                    ]

        if self.numOfClasses > 1 and not self.majorityVoting:
            eventRow.extend(self.classesProbabilities[objectID])

        return eventRow

    def deregister(self, objectID, frameID):
        # to deregister an object ID we delete the object ID from
        # both of our respective dictionaries

        # print(f'deregister id {objectID} {self.lifeTime[objectID]} sec')

        self.endFrame[objectID] = frameID

        self.objectID_path_history_final.append(objectID)
        self.bboxPath[objectID] = self.boundingBoxs[objectID]
        self.absVelocity_path_history_final[objectID] = self.absVelocity_path_history[objectID]
        self.vX_path_history_final[objectID] = self.vX_path_history[objectID]
        self.vY_path_history_final[objectID] = self.vY_path_history[objectID]
        self.instantaneous_velocitySTD_path_history_final[objectID] = self.instantaneous_velocitySTD_path_history[
            objectID]
        self.aspectRatio_path_history_final[objectID] = self.aspectRatio_path_history[objectID]
        self.stdX_path_history_final[objectID] = self.stdX_path_history[objectID]
        self.stdY_path_history_final[objectID] = self.stdY_path_history[objectID]
        self.absStd_path_history_final[objectID] = self.absStd_path_history[objectID]
        self.lifeTime_path_history_final[objectID] = self.lifeTime_path_history[objectID]
        self.sqrt_area_path_history_final[objectID] = self.sqrt_area_path_history[objectID]
        self.pathLength_path_history_final[objectID] = self.pathLength_path_history[objectID]
        self.detectorMethod_final[objectID] = self.detectorMethod[objectID][1]
        self.class_history_final[objectID] = self.class_history[objectID]
        self.clip_prompt_history_final[objectID] = self.clip_prompt_history.get(objectID, [])
        self.majority_class_history_final[objectID] = self.majority_class_history.get(objectID, [])
        self.majority_confidence_history_final[objectID] = self.majority_confidence_history.get(objectID, [])
        self.polygons_path_history_final[objectID] = self.polygon_path_history[objectID]
        self.inference_frames_final[objectID] = self.inference_frames[objectID]
        self.timestamp_path_history_final[objectID] = self.frameTime[objectID][1][1:]
        self.instantaneous_velocity_history_final[objectID] = (
        self.vx_instantaneous[objectID][1], self.vy_instantaneous[objectID][1])
        self.reid_chain_id_final[objectID] = self.reid_chain_id.get(objectID)
        self.reid_chain_trails_final[objectID] = self.reid_chain_trails.get(objectID, [])

        # Save to re-ID gallery for potential future chain matching
        # Gate: track must have enough inference frames AND lived long enough to be
        # documentable (minVisibleTime), otherwise it would become a chain member
        # that never appears in the CSV — causing "starts from part 2" in review.
        # Make sure short events have at least one slot snapshotted
        if objectID in self.object_features:
            finalize_view_slots(self.object_features[objectID])

        _n_inference = self.object_features[objectID][3] if objectID in self.object_features else 0
        _track_lifetime = self.lifeTime[objectID]
        _majority_class = self.label[objectID][0] if objectID in self.label else ''
        if self.appearance_reid and _n_inference >= self.reid_min_inference_frames and _track_lifetime >= self.minVisibleTime and _majority_class != 'Background':
            cur_slots_arr = self._current_slots_array(objectID)
            if cur_slots_arr is not None and len(cur_slots_arr) > 0:
                chain_id = self.reid_chain_id.get(objectID) or objectID
                prev_chain_data = self.reid_chain_trails.get(objectID, [])

                # Accumulate chain-wide data from previous parts.
                # Each trail entry stores CUMULATIVE values (running totals up to
                # that point), so the last entry already contains the correct
                # accumulated data for all prior segments.
                from collections import Counter
                acc_class_counter = Counter()
                acc_path_length = 0
                acc_start_time = self.startTime[objectID]
                acc_start_frame = self.startFrame[objectID]
                acc_start_cx = self.centroidsMedian[objectID][2][0]
                acc_start_cy = self.centroidsMedian[objectID][3][0]
                acc_start_polygon = self.start_polygon[objectID]
                acc_n_inference = 0
                prev_features_multi = None
                if prev_chain_data:
                    _last = prev_chain_data[-1]
                    _pc = _last.get('class_counter')
                    if _pc:
                        acc_class_counter = Counter(_pc)
                    _pfm = _last.get('features_multi')
                    if _pfm is not None and len(_pfm) > 0:
                        prev_features_multi = np.array(_pfm)
                    acc_path_length = _last.get('path_length', 0)
                    acc_n_inference = _last.get('n_inference_frames', 0)
                    acc_start_time = _last.get('start_time', acc_start_time)
                    acc_start_frame = _last.get('start_frame', acc_start_frame)
                    acc_start_cx = _last.get('start_cx', acc_start_cx)
                    acc_start_cy = _last.get('start_cy', acc_start_cy)
                    acc_start_polygon = _last.get('start_polygon', acc_start_polygon)

                # Add current track's class votes
                _cur_classes = list(self.class_history.get(objectID, []))
                acc_class_counter.update(_cur_classes)

                # Combine prev chain's slots with current track's slots
                if prev_features_multi is not None:
                    combined = list(prev_features_multi) + list(cur_slots_arr)
                    merged_slots = reduce_to_k_diverse(combined, REID_NUM_VIEWS)
                    features_multi = np.stack(merged_slots).astype(np.float32)
                else:
                    features_multi = cur_slots_arr

                # Derive a single mean for any legacy consumers / display
                avg_features = np.mean(features_multi, axis=0)
                _avg_norm = float(np.linalg.norm(avg_features))
                if _avg_norm > 1e-8:
                    avg_features = avg_features / _avg_norm

                _end_vx, _end_vy = self._calc_recent_velocity(objectID)

                self.reid_gallery[objectID] = {
                    'features': avg_features.copy(),
                    'features_norm': 1.0 if _avg_norm > 1e-8 else 0.0,
                    'features_multi': features_multi,
                    'time': self._current_frame_time,
                    'chain_id': chain_id,
                    'last_bbox': self.boundingBoxs[objectID][-1] if self.boundingBoxs[objectID] else None,
                    'trail_bboxes': self._decimate_bboxes(self.boundingBoxs[objectID]),
                    'prev_chain_trails': self._decimate_chain_trails(prev_chain_data),
                    # Chain-wide accumulated data
                    'class_counter': dict(acc_class_counter),
                    'features_avg': avg_features.copy(),
                    'features_count': _n_inference + acc_n_inference,
                    'start_time': acc_start_time,
                    'start_frame': acc_start_frame,
                    'end_time': self.endTime[objectID],
                    'end_frame': self.endFrame[objectID],
                    'start_cx': acc_start_cx,
                    'start_cy': acc_start_cy,
                    'end_cx': self.centroidsMedian[objectID][2][-1],
                    'end_cy': self.centroidsMedian[objectID][3][-1],
                    'start_polygon': acc_start_polygon,
                    'end_polygon': self.end_polygon.get(objectID),
                    'total_path_length': acc_path_length + int(self.pathLength[objectID]),
                    'n_inference_frames': acc_n_inference + _n_inference,
                    'mean_sqrt_area': self.area[objectID][1] if not np.isnan(self.area[objectID][1]) else None,
                    'abs_velocity': float(self.absVelocity[objectID]) if not np.isnan(self.absVelocity[objectID]) else 0.0,
                    'instantaneous_speed': self._calc_instantaneous_speed(objectID),
                    'end_vx': _end_vx,
                    'end_vy': _end_vy,
                    'majority_class': _majority_class,
                }
                self._entered_gallery_ids.add(objectID)
                self._ever_in_gallery.add(objectID)

        # If a chain member didn't enter the gallery (e.g. reclassified as
        # Background, too short, or missing features), terminate the chain so
        # _reid_live_events gets cleaned up and ENDED-REID fires.
        if self.appearance_reid and objectID not in self._entered_gallery_ids:
            _orphan_cid = self.reid_chain_id.get(objectID)
            if _orphan_cid is not None and _orphan_cid != objectID:
                _pcd = self.reid_chain_trails.get(objectID, [])
                if _pcd:
                    from collections import Counter as _Ctr
                    _last = _pcd[-1]
                    _acc_counter = _Ctr(_last.get('class_counter', {}))
                    _acc_counter.update(self.class_history.get(objectID, []))
                    self._expired_chain_entries.append({
                        'chain_id': _orphan_cid,
                        'prev_chain_trails': _pcd,
                        'class_counter': dict(_acc_counter),
                        'features_avg': _last.get('features_avg'),
                        'features_multi': _last.get('features_multi'),
                        'features_count': _last.get('features_count', 0),
                        'start_time': _last.get('start_time', self.startTime.get(objectID)),
                        'start_frame': _last.get('start_frame', self.startFrame.get(objectID)),
                        'end_time': self.endTime[objectID],
                        'end_frame': self.endFrame[objectID],
                        'start_cx': _last.get('start_cx', 0),
                        'start_cy': _last.get('start_cy', 0),
                        'end_cx': self.centroidsMedian[objectID][2][-1],
                        'end_cy': self.centroidsMedian[objectID][3][-1],
                        'start_polygon': _last.get('start_polygon'),
                        'end_polygon': self.end_polygon.get(objectID),
                        'total_path_length': _last.get('path_length', 0) + int(self.pathLength[objectID]),
                        'n_inference_frames': _last.get('n_inference_frames', 0) + _n_inference,
                    })

        temp_event_row = self.buildEventRow(objectID)
        # event_image_features field: (n_slots, D_dino + D_color) or None.
        # videoPipeline writes one CSV row per slot.
        dino_slots = self._current_slots_array(objectID)
        color_mean = self._color_hist_mean(objectID)
        if dino_slots is not None:
            if color_mean is not None:
                color_tiled = np.tile(color_mean, (dino_slots.shape[0], 1))
            else:
                color_tiled = np.zeros((dino_slots.shape[0], REID_COLOR_BINS), dtype=np.float32)
            combined_slots = np.concatenate([dino_slots, color_tiled], axis=1)
        else:
            combined_slots = None
        temp_event_row.append(combined_slots)
        temp_event_row.append(None)  # legacy fifo slot, no longer used by consumers
        temp_event_row.append(self.cropped_images[objectID])

        self.events.append(temp_event_row)

        if objectID in self.centroidsStats:
            del self.centroidsStats[objectID]

        if objectID in self.velocityStats:
            del self.velocityStats[objectID]

        del self.centroids[objectID]
        del self.boundingBoxs[objectID]
        del self.centroidsMedian[objectID]
        del self.disappearedTime[objectID]
        del self.lifeTime[objectID]
        del self.area[objectID]
        del self.velocity[objectID]
        del self.pathAngle[objectID]
        del self.xAngle[objectID]
        del self.yAngle[objectID]
        del self.R[objectID]
        del self.G[objectID]
        del self.B[objectID]
        del self.aspectRatio[objectID]
        del self.startFrame[objectID]
        del self.endFrame[objectID]
        del self.sensorID[objectID]
        del self.std[objectID]
        del self.absStd[objectID]
        del self.pathLength[objectID]
        del self.startTime[objectID]
        del self.endTime[objectID]
        del self.startDisappearedTime[objectID]
        del self.absVelocity[objectID]
        del self.frameTime[objectID]
        del self.velocity_m1[objectID]
        del self.label[objectID]
        del self.detectorMethod[objectID]
        del self.class_history[objectID]
        if objectID in self.clip_prompt_history:
            del self.clip_prompt_history[objectID]
        if objectID in self.clip_current_prompt:
            del self.clip_current_prompt[objectID]
        if objectID in self.majority_class_history:
            del self.majority_class_history[objectID]
        if objectID in self.majority_confidence_history:
            del self.majority_confidence_history[objectID]
        del self.inference_frames[objectID]
        del self.object_features[objectID]
        if objectID in self.slot_version:
            del self.slot_version[objectID]
        del self.object_color_hists[objectID]
        if objectID in self.fusion_cnn_accum:
            del self.fusion_cnn_accum[objectID]
        if objectID in self.fusion_xgb_accum:
            del self.fusion_xgb_accum[objectID]
        del self.labelProbability[objectID]
        del self.labelCounterMean[objectID]
        del self.instantaneous_velocitySTD[objectID]
        del self.classesProbabilities[objectID]
        del self.classProbMeanCounter[objectID]
        del self.cropped_images[objectID]
        del self.validClasses[objectID]
        if objectID in self.reid_chain_id:
            del self.reid_chain_id[objectID]
        if objectID in self.reid_chain_trails:
            del self.reid_chain_trails[objectID]
        self._reid_pending_ids.discard(objectID)
        self._last_dinov2_submit_frame.pop(objectID, None)
        del self.vmd_conf[objectID]

        del self.vx_instantaneous[objectID]
        del self.vy_instantaneous[objectID]

        del self.absVelocity_path_history[objectID]
        del self.vX_path_history[objectID]
        del self.vY_path_history[objectID]
        del self.instantaneous_velocitySTD_path_history[objectID]
        del self.aspectRatio_path_history[objectID]
        del self.stdX_path_history[objectID]
        del self.stdY_path_history[objectID]
        del self.absStd_path_history[objectID]
        del self.lifeTime_path_history[objectID]
        del self.sqrt_area_path_history[objectID]
        del self.pathLength_path_history[objectID]
        del self.polygon_path_history[objectID]

        del self.start_polygon[objectID]
        del self.end_polygon[objectID]
        del self.current_polygon[objectID]
        del self.unique_polygons[objectID]

        self.deletedEventsIDs.append(objectID)

    def updateRGB(self, objectID, cropped_object):

        if self.lifeTime[objectID] > self.minVisibleTime:
            # Cropping the image more to get only it's center part
            # m = 10  # [pixels] margin removal size
            # center_region = cropped_object[m:-m, m:-m, :]

            height, width, _ = cropped_object.shape
            center_y, center_x = height // 2, width // 2
            half_size = 5  # Half of the size of the center region (10x10 center region has half size 5)

            # Calculate the boundaries for the center region
            top = max(center_y - half_size, 0)
            bottom = min(center_y + half_size + 1, height)
            left = max(center_x - half_size, 0)
            right = min(center_x + half_size + 1, width)

            # Extract the center region or the largest available region
            center_region = cropped_object[top:bottom, left:right, :]

            mean_roi_B = mean_without_zeros(center_region[:, :, 0])
            mean_roi_G = mean_without_zeros(center_region[:, :, 1])
            mean_roi_R = mean_without_zeros(center_region[:, :, 2])

            if not np.isnan(mean_roi_B):
                self.B[objectID].append(mean_roi_B)

            if not np.isnan(mean_roi_G):
                self.G[objectID].append(mean_roi_G)

            if not np.isnan(mean_roi_R):
                self.R[objectID].append(mean_roi_R)

            # mean_values = (self.B[objectID][-1], self.G[objectID][-1], self.R[objectID][-1])
            # print('object ID', objectID, "Median values (B, G, R):", mean_values)

    def updateAreaAspectRatioMean(self, objectID, currentArea):
        bbWidth = self.boundingBoxs[objectID][-1][2] - self.boundingBoxs[objectID][-1][0]
        bbHeight = self.boundingBoxs[objectID][-1][3] - self.boundingBoxs[objectID][-1][1]

        currentAspectRatio = bbHeight / bbWidth if bbWidth > 0 else 0

        # Append the new values
        self.area[objectID][0].append(currentArea)
        self.aspectRatio[objectID][0].append(currentAspectRatio)

        # Update mean area using an incremental calculation:
        # new_mean = ((old_mean * (count - 1)) + new_value) / count
        count_area = len(self.area[objectID][0])
        if count_area > 1:
            previous_weighted_area = self.area[objectID][1] * (count_area - 1)
            self.area[objectID][1] = (previous_weighted_area + currentArea) / count_area
        else:
            # First value, just set it
            self.area[objectID][1] = currentArea

        # Update mean aspect ratio similarly
        count_ar = len(self.aspectRatio[objectID][0])
        if count_ar > 1:
            previous_weighted_ar = self.aspectRatio[objectID][1] * (count_ar - 1)
            self.aspectRatio[objectID][1] = (previous_weighted_ar + currentAspectRatio) / count_ar
        else:
            # First value, just set it
            self.aspectRatio[objectID][1] = currentAspectRatio

    def updateCentroidsMedian(self, objectID):

        x_loc = self.centroids[objectID][0]
        y_loc = self.centroids[objectID][1]

        # Append new centroid locations
        self.centroidsMedian[objectID][2].append(x_loc)
        self.centroidsMedian[objectID][3].append(y_loc)

        # Calculate weighted average for centroids
        len_x = len(self.centroidsMedian[objectID][2])  # Length of x-coordinates
        len_y = len(self.centroidsMedian[objectID][3])  # Length of y-coordinates

        # Update centroid median using incremental weighted average
        previous_weighted_x = self.centroidsMedian[objectID][0] * (len_x - 1)
        self.centroidsMedian[objectID][0] = (previous_weighted_x + x_loc) / len_x

        previous_weighted_y = self.centroidsMedian[objectID][1] * (len_y - 1)
        self.centroidsMedian[objectID][1] = (previous_weighted_y + y_loc) / len_y

        # Update standard deviation if flag is enabled
        if self.updateSTDflag:

            # Initialize stats if not already done
            if objectID not in self.centroidsStats:
                self.centroidsStats[objectID] = {
                    'count': 0,
                    'mean_x': x_loc,
                    'mean_y': y_loc,
                    'm2_x': 0,
                    'm2_y': 0
                }

            # Incremental stats calculation
            stats = self.centroidsStats[objectID]
            stats['count'] += 1
            count = stats['count']

            delta_x = x_loc - stats['mean_x']
            delta_y = y_loc - stats['mean_y']

            stats['mean_x'] += delta_x / count
            stats['mean_y'] += delta_y / count

            stats['m2_x'] += delta_x * (x_loc - stats['mean_x'])
            stats['m2_y'] += delta_y * (y_loc - stats['mean_y'])

            # Compute standard deviations
            stdX = int(np.sqrt(stats['m2_x'] / max(count - 1, 1)))
            stdY = int(np.sqrt(stats['m2_y'] / max(count - 1, 1)))
            absStd = int(np.sqrt(stdX ** 2 + stdY ** 2))

            self.std[objectID] = [stdX, stdY]
            self.absStd[objectID] = absStd

        if self.updatePathLengthFlag:
            if len(self.centroidsMedian[objectID][2]) > 1:  # calc path length only after movement
                delta_x = self.centroidsMedian[objectID][2][-1] - self.centroidsMedian[objectID][2][-2]
                delta_y = self.centroidsMedian[objectID][3][-1] - self.centroidsMedian[objectID][3][-2]
                self.pathLength[objectID] += np.sqrt(delta_x ** 2 + delta_y ** 2)

    def updateVelocity(self, objectID, frame_time):
        # Calculate time difference
        current_time = frame_time
        self.frameTime[objectID][0] = current_time
        self.frameTime[objectID][1].append(current_time)

        # Incrementally update average velocity (using lifeTime)
        lifeTime = self.lifeTime[objectID]
        if lifeTime > 0:
            vx = (self.centroidsMedian[objectID][2][-1] - self.centroidsMedian[objectID][2][
                0]) / lifeTime
            vy = (self.centroidsMedian[objectID][3][-1] - self.centroidsMedian[objectID][3][
                0]) / lifeTime
            self.velocity[objectID][0] = vx
            self.velocity[objectID][1] = vy

            # Append new velocities
            self.velocity[objectID][2].append(vx)
            self.velocity[objectID][3].append(vy)

            # Update absolute velocity incrementally
            self.absVelocity[objectID] = np.sqrt(vx ** 2 + vy ** 2)

            # Update velocity_m1
            self.velocity_m1[objectID] = int(1 / (self.absVelocity[objectID] + 10) * 10000)

            # Calculate instantaneous velocity and STD
            num_samples = len(self.frameTime[objectID][1])
            window_samples = min(num_samples, self.local_velocity_win_size)
            dT = self.frameTime[objectID][1][-1] - self.frameTime[objectID][1][-window_samples]

            if dT == 0:
                return

            vx_curr = (self.centroidsMedian[objectID][2][-1] - self.centroidsMedian[objectID][2][
                -window_samples]) / dT
            vy_curr = (self.centroidsMedian[objectID][3][-1] - self.centroidsMedian[objectID][3][
                -window_samples]) / dT

            self.vx_instantaneous[objectID][0] = vx_curr
            self.vy_instantaneous[objectID][0] = vy_curr

            self.vx_instantaneous[objectID][1].append(vx_curr)
            self.vy_instantaneous[objectID][1].append(vy_curr)

            # --- Incremental STD calculation for velocity using Welford’s algorithm ---
            if objectID not in self.velocityStats:
                self.velocityStats[objectID] = {
                    'count': 1,
                    'mean_vx': vx_curr,
                    'mean_vy': vy_curr,
                    'm2_vx': 0.0,
                    'm2_vy': 0.0
                }
            else:
                stats = self.velocityStats[objectID]
                stats['count'] += 1
                count = stats['count']

                # Welford's updates
                delta_vx = vx_curr - stats['mean_vx']
                delta_vy = vy_curr - stats['mean_vy']

                stats['mean_vx'] += delta_vx / count
                stats['mean_vy'] += delta_vy / count

                # Update M2 for vx and vy
                delta2_vx = vx_curr - stats['mean_vx']
                delta2_vy = vy_curr - stats['mean_vy']

                stats['m2_vx'] += delta_vx * delta2_vx
                stats['m2_vy'] += delta_vy * delta2_vy

            # Compute the standard deviation like the old code (population style)
            stats = self.velocityStats[objectID]
            if stats['count'] > 1:
                # Combine m2_vx and m2_vy
                total_m2 = stats['m2_vx'] + stats['m2_vy']
                v_std = np.sqrt(total_m2 / max(stats['count'] - 1, 1))
                self.instantaneous_velocitySTD[objectID] = int(v_std)
            else:
                # Not enough data
                self.instantaneous_velocitySTD[objectID] = 0

    def updateXYangle(self, objectID):

        x1 = self.centroidsMedian[objectID][2][0]
        y1 = self.centroidsMedian[objectID][3][0]
        x2 = self.centroidsMedian[objectID][2][-1]
        y2 = self.centroidsMedian[objectID][3][-1]

        deltaX = x2 - x1
        deltaY = y2 - y1
        absLength = np.sqrt(deltaX ** 2 + deltaY ** 2)

        if absLength > 0:
            xAng = int(np.degrees(np.arccos(deltaX / absLength)))
            yAng = int(np.degrees(np.arcsin(deltaY / absLength)))

            self.xAngle[objectID][1].append(xAng)
            self.yAngle[objectID][1].append(yAng)

            # taking the last value
            self.xAngle[objectID][0] = self.xAngle[objectID][1][-1]
            self.yAngle[objectID][0] = self.yAngle[objectID][1][-1]

    def updatePathAngle(self, objectID):

        # calculating path angle on the last numOfFrames
        # numOfFrames = 40
        # actualNumOfFrames = np.min([(len(self.pathAngle[objectID][1])), numOfFrames])
        # x1 = self.centroidsMedian[objectID][2][-actualNumOfFrames]
        # y1 = self.centroidsMedian[objectID][3][-actualNumOfFrames]

        startCentroid = 0  # int(len(self.centroidsMedian[objectID][2]) / 2)

        x1 = self.centroidsMedian[objectID][2][startCentroid]
        y1 = self.centroidsMedian[objectID][3][startCentroid]
        x2 = self.centroidsMedian[objectID][2][-1]
        y2 = self.centroidsMedian[objectID][3][-1]

        angle = int(np.degrees(np.arctan2(y2 - y1, x2 - x1)))
        if angle < 0:
            angle += 360

        self.pathAngle[objectID][1].append(angle)

        # taking the last path angle
        self.pathAngle[objectID][0] = self.pathAngle[objectID][1][-1]

    def rescale_BB_to_full_image(self, bboxStartX, bboxEndX, bboxStartY, bboxEndY, width, height, BB_margin):
        full_height, full_width, _ = self.full_frame.shape

        # Calculate the crop coordinates based on the known bbox coordinates
        crop_start_x = int(bboxStartX * full_width / width)
        crop_end_x = int(bboxEndX * full_width / width)
        crop_start_y = int(bboxStartY * full_height / height)
        crop_end_y = int(bboxEndY * full_height / height)

        cropped_image = self.full_frame[crop_start_y:crop_end_y, crop_start_x:crop_end_x]

        scaled_width_BB_margin = int(round(BB_margin * full_width / width))
        scaled_height_BB_margin = int(round(BB_margin * full_height / height))

        return cropped_image, scaled_width_BB_margin, scaled_height_BB_margin

    def crop_object(self, objectID, bbox, frame, frameID):
        BB_margin = 0  # [pixels]

        # bbox is in raw (capture) resolution.
        # Clamp raw coords to raw frame bounds (self.width × self.height = raw dims).
        bboxStartX = max(0, bbox[0] + BB_margin)
        bboxStartY = max(0, bbox[1] + BB_margin)
        bboxEndX = min(self.width - 1,  bbox[2] - BB_margin)
        bboxEndY = min(self.height - 1, bbox[3] - BB_margin)

        cropped_image, scaled_width_BB_margin, scaled_height_BB_margin = self.rescale_BB_to_full_image(bboxStartX,
                                                                                                       bboxEndX,
                                                                                                       bboxStartY,
                                                                                                       bboxEndY,
                                                                                                       self.width,
                                                                                                       self.height,
                                                                                                       BB_margin)

        # cv2.imshow('crop', cropped_image)
        # cv2.waitKey(1)

        cropped_height, cropped_width, _ = cropped_image.shape

        cropped_height += 2 * scaled_height_BB_margin
        cropped_width += 2 * scaled_width_BB_margin

        # Apparently, the resize is time-consuming, so we resize and append to images to be saved only if in required
        # dims.
        # temp_cropped_image = cv2.resize(cropped_image, self.image_resize, interpolation=cv2.INTER_NEAREST)
        # self.cropped_images[objectID].append((temp_cropped_image, frameID, (cropped_height, cropped_width)))

        if self.min_dim_width <= cropped_width <= self.max_dim and self.min_dim_height <= cropped_height <= self.max_dim:
            resized_image = cv2.resize(cropped_image, self.image_resize, interpolation=cv2.INTER_NEAREST)
            fg_mask_resized = self._crop_fgmask_for_bbox(bbox, self.image_resize)
            self.cropped_images[objectID].append(
                (resized_image, fg_mask_resized, frameID, (cropped_height, cropped_width))
            )
            if self.clip is not None:
                pass  # return original resolution below — CLIP has its own preprocessing
            else:
                cropped_image = resized_image  # return resized for CNN
        else:
            cropped_image = None
            if self._crop_gate_debug:
                self._log_crop_gate_reject(objectID, frameID, cropped_width, cropped_height)

        return cropped_image

    def _log_crop_gate_reject(self, objectID, frameID, w, h):
        """Record one crop-size-gate rejection (a green/unclassified box).

        Tallies the reason (too-narrow / too-short / too-large) and appends a row
        to crop_gate_debug.csv next to this module. Diagnostic only — gated by
        tracking_debug_log so it's silent and free in normal runs.
        """
        if w < self.min_dim_width:
            reason = 'width_too_small'
        elif h < self.min_dim_height:
            reason = 'height_too_small'
        elif w > self.max_dim or h > self.max_dim:
            reason = 'too_large'
        else:
            reason = 'other'
        self._crop_gate_reject_counts[reason] += 1
        line = (f"{datetime.datetime.now().isoformat()},{frameID},{objectID},"
                f"{w},{h},{self.min_dim_width},{self.min_dim_height},{self.max_dim},"
                f"{reason},{self._crop_gate_reject_counts[reason]}\n")
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'crop_gate_debug.csv')
        new_file = not os.path.exists(path)
        with open(path, 'a') as f:
            if new_file:
                f.write('timestamp,frameID,objectID,crop_w,crop_h,'
                        'min_w,min_h,max_dim,reason,reason_count\n')
            f.write(line)

    def _crop_fgmask_for_bbox(self, bbox, target_size):
        """Return binary fgmask cropped to bbox (raw coords) and resized to target_size.

        Reads `self.fgmask_crop` (the ReID-tight silhouette, or the raw MOG2 mask if
        ReID is disabled), dilates the bbox patch by `_crop_mask_dilate_kernel` to
        produce a "middle" silhouette — fatter than the ReID mask, still tighter
        than the detection mask. Returns a uint8 ndarray (0/255) at
        (target_w, target_h), or None if the mask is unavailable or bbox is degenerate.
        """
        src = self.fgmask_crop
        if src is None:
            return None

        fh, fw = src.shape[:2]
        scale_x = fw / self.width
        scale_y = fh / self.height

        x1 = max(0, int(bbox[0] * scale_x))
        y1 = max(0, int(bbox[1] * scale_y))
        x2 = min(fw, int(bbox[2] * scale_x))
        y2 = min(fh, int(bbox[3] * scale_y))

        if x2 <= x1 or y2 <= y1:
            return None

        mask_patch = src[y1:y2, x1:x2]
        # Grow the ReID silhouette by the cached kernel before resizing. Cheap:
        # patch is bbox-sized at working res, so this is microseconds per crop.
        mask_patch = cv2.dilate(mask_patch, self._crop_mask_dilate_kernel, iterations=1)
        mask_resized = cv2.resize(mask_patch, target_size, interpolation=cv2.INTER_NEAREST)
        # Force strictly binary 0/255. Upstream pipeline normally strips MOG2 shadows
        # (value 127) to 0, but threshold defensively here so 127 stays in the
        # "background" class even if shadow-stripping is ever disabled.
        mask_resized = (mask_resized.astype(np.uint8) >= 200).astype(np.uint8) * 255
        return mask_resized

    def _mask_crop_for_reid(self, crop, bbox):
        """Zero out background pixels in crop using the partially-dilated foreground mask.

        Replaces background with ImageNet mean (becomes ~0 after DINOv2
        normalization) so appearance features focus on the object, not the
        scene behind it.

        Returns (masked_crop, fg_mask_uint8) where fg_mask_uint8 is the
        resized binary mask (255=foreground) at crop resolution, used for
        color histogram computation.
        """
        if self.fgmask is None or crop is None:
            return crop, None

        fh, fw = self.fgmask.shape[:2]
        # bbox is in raw resolution (self.width × self.height).
        # Map to working (fgmask) resolution.
        scale_x = fw / self.width
        scale_y = fh / self.height

        x1 = max(0, int(bbox[0] * scale_x))
        y1 = max(0, int(bbox[1] * scale_y))
        x2 = min(fw, int(bbox[2] * scale_x))
        y2 = min(fh, int(bbox[3] * scale_y))

        if x2 <= x1 or y2 <= y1:
            return crop, None

        mask_patch = self.fgmask[y1:y2, x1:x2]

        # Resize mask to match the crop's pixel dimensions
        ch, cw = crop.shape[:2]
        mask_resized = cv2.resize(mask_patch, (cw, ch), interpolation=cv2.INTER_NEAREST)

        # ImageNet mean in BGR (≈ zero signal after DINOv2 normalization)
        result = crop.copy()
        result[mask_resized == 0] = (104, 116, 124)

        # Uncomment to visualize ReID masking:
        # cv2.imshow('DINOv2 original', crop)
        # cv2.imshow('DINOv2 masked', result)

        return result, mask_resized

    def build_xgboost_inference_row(self, objectID):
        if self.pathLength_path_history[objectID]:  # check if we have data in path history
            # The order of the built row should be the same as in xgboost_train.py ('train' function)
            X = [self.vX_path_history[objectID][-1],
                 self.vY_path_history[objectID][-1],
                 self.stdX_path_history[objectID][-1],
                 self.stdY_path_history[objectID][-1],
                 self.pathLength_path_history[objectID][-1],
                 self.aspectRatio_path_history[objectID][-1],
                 self.instantaneous_velocitySTD_path_history[objectID][-1],
                 self.lifeTime_path_history[objectID][-1],
                 self.sqrt_area_path_history[objectID][-1]
                 ]
        else:
            X = None

        return X

    def _sync_class_to_ocsort(self, objectID, class_label):
        """Sync a class vote to the OC-SORT tracker's class_counter so it can
        guard against conflicting detections at the Kalman filter level."""
        if self.yolo_label_to_class is None:
            cls_id = -2
        else:
            cls_id = self.yolo_label_to_class.get(class_label, -2)  # -2 = non-YOLO class (Background, VMD, etc.)
        for trk in self.ocsort.trackers:
            if trk.id + 1 == objectID:
                trk.class_counter[cls_id] += 1
                break

    def updateLabel(self, objectID, predicted_class_label, predicted_probability, predictions_probabilities, features,
                    frameID):

        self.label[objectID][1].extend([predicted_class_label])

        if predicted_class_label != '':
            self.validClasses[objectID].append(predicted_class_label)

        if self.validClasses[objectID]:
            label_counts = Counter(self.validClasses[objectID])
            majority_label = max(label_counts, key=label_counts.get)
            self.label[objectID][0] = majority_label
            self.labelProbability[objectID] = label_counts[majority_label] / len(self.validClasses[objectID])
        else:
            self.label[objectID][0] = ''
            self.labelProbability[objectID] = 0

        if features is not None:
            self._submit_feature(objectID, features)

    def process_update_existing_object(self, data):
        objectID, obj_bbox, frameID, frame_time, centroids, area, frame, detection_cls, detection_conf, detector, predicted_location = data

        self.vmd_conf[objectID] = detection_conf

        self.lifeTime[objectID] = frame_time - self.startTime[objectID]
        self.endTime[objectID] = frame_time
        self.endFrame[objectID] = frameID

        self.boundingBoxs[objectID].append(np.append(obj_bbox, frameID).tolist())

        self.centroids[objectID] = centroids

        self.updateCentroidsMedian(objectID)

        current_polygon = utils.get_polygon_label_name_at(self.centroids[objectID][0],
                                        self.centroids[objectID][1],
                                        self.polygons_mask,
                                        self.polygons_label_registry,
                                        self.use_polygons)

        self.current_polygon[objectID] = current_polygon

        if current_polygon is not None:
            if current_polygon not in self.unique_polygons[objectID]:
                self.unique_polygons[objectID].append(current_polygon)

        if self.updateVelocityFlag:
            self.updateVelocity(objectID, frame_time)

        if self.updateAreaAspectRatioFlag:
            self.updateAreaAspectRatioMean(objectID, area)

        if self.updatePathAngleFlag:
            self.updatePathAngle(objectID)

        if self.updatexyAngleFlag:
            self.updateXYangle(objectID)

        # TODO: crop for rgb without resize
        # if self.updateRGBFlag:
        #     start_time = time.time()
        #     self.updateRGB(objectID, cropped_object)
        #     timings.append(("updateRGB", time.time() - start_time))

        # Update features history (using later for XGboost modality training)
        # This needs to be before the classification update, because we need this data to build the xgboost row
        self.absVelocity_path_history[objectID].append(self.absVelocity[objectID])
        self.vX_path_history[objectID].append(
            self.velocity[objectID][0])  # Velocity calculated from start to end (not instantaneous velocity)
        self.vY_path_history[objectID].append(
            self.velocity[objectID][1])  # Velocity calculated from start to end (not instantaneous velocity)
        self.instantaneous_velocitySTD_path_history[objectID].append(self.instantaneous_velocitySTD[objectID])
        self.aspectRatio_path_history[objectID].append(self.aspectRatio[objectID][1])
        self.stdX_path_history[objectID].append(self.std[objectID][0])
        self.stdY_path_history[objectID].append(self.std[objectID][1])
        self.absStd_path_history[objectID].append(self.absStd[objectID])
        self.lifeTime_path_history[objectID].append(np.round(self.lifeTime[objectID], self.lifeTime_round_digit))
        self.sqrt_area_path_history[objectID].append(self.area[objectID][1])
        self.pathLength_path_history[objectID].append(self.pathLength[objectID])
        self.polygon_path_history[objectID].append(self.current_polygon[objectID])

        if not predicted_location:
            # Crop for training images and DINOv2 ReID features (all detector types)
            cropped_object = self.crop_object(objectID, obj_bbox, frame, frameID)
        else:
            cropped_object = None

        if detection_cls != -1 and not predicted_location:  # only YOLO detections (detector=1) have non-(-1) classes; skip on ghost frames so class_history/inference_frames don't double-count the previous YOLO observation
            predicted_class_label = self.yolo_class_to_label[detection_cls]
            if detector == 0:
                self.detectorMethod[objectID][0] = 'VMD/YOLO'
            else:
                self.detectorMethod[objectID][0] = 'YOLO'
            predictions_probabilities = None
            features = None
            self.updateLabel(objectID, predicted_class_label, detection_conf, predictions_probabilities, features,
                             frameID)
            self.class_history[objectID].append(predicted_class_label)
            self.detectorMethod[objectID][1].append(self.detectorMethod[objectID][0])
            self.inference_frames[objectID].append(frameID)
            self.clip_prompt_history[objectID].append('')  # no CLIP prompt for YOLO detections

            # Majority voting across all inference frames (same as CLIP/Fusion paths)
            label_counts = Counter(self.class_history[objectID])
            majority_label = max(label_counts, key=label_counts.get)
            self.label[objectID][0] = majority_label
            self.labelProbability[objectID] = label_counts[majority_label] / len(self.class_history[objectID])
            self.majority_class_history[objectID].append(majority_label)
            self.majority_confidence_history[objectID].append(self.labelProbability[objectID])

            # Queue crop for DINOv2 ReID features (YOLO already provides the class,
            # so we skip CLIP but still need appearance features for gallery)
            if cropped_object is not None and self.appearance_reid:
                last_df = self._last_dinov2_submit_frame.get(objectID, -self.inferenceFrequency)
                if (frameID - last_df) >= self.inferenceFrequency:
                    self._dinov2_only_crops.append(cropped_object)
                    self._dinov2_only_ids.append(objectID)
                    self._dinov2_only_bboxes.append(obj_bbox)
                    self._last_dinov2_submit_frame[objectID] = frameID

        else:
            # --- don't even try inference until the object lived long enough ---
            if self.lifeTime[objectID] < self.minTimeToStartInference:
                return

            # Make sure we run at least one inference ASAP after the gate opens.
            # Use "frames since last inference" instead of strict modulo so that
            # Kalman-predicted frames (where crop=None) don't block the schedule.
            ever_inferred = len(self.inference_frames[objectID]) > 0
            if ever_inferred:
                frames_since_last = frameID - self.inference_frames[objectID][-1]
                should_infer = frames_since_last >= self.inferenceFrequency
            else:
                should_infer = True

            if should_infer and cropped_object is not None:
                if self.clip is not None:
                    # CLIP path: only need the crop, no XGBoost row
                    self.inference_object_ID.append(objectID)
                    self.images_inference_list.append(cropped_object)
                else:
                    # Fusion path: need both XGBoost row and crop
                    temp_xgboost_row = self.build_xgboost_inference_row(objectID)
                    if temp_xgboost_row is not None:
                        self.xgboost_inference_list.append(temp_xgboost_row)
                        self.inference_object_ID.append(objectID)
                        self.images_inference_list.append(cropped_object)

    def _submit_feature(self, obj_id, features):
        """Normalize a per-frame feature and push it into obj_id's view buffer."""
        if obj_id not in self.object_features:
            return
        n = float(np.linalg.norm(features))
        if n < 1e-8:
            return
        normed = (np.asarray(features, dtype=np.float32) / n).astype(np.float32)
        if update_view_slots(self.object_features[obj_id], normed):
            self.slot_version[obj_id] = self.slot_version.get(obj_id, 0) + 1

    def _submit_color_hist(self, obj_id, hist):
        """Accumulate a per-frame color histogram into the running sum."""
        if obj_id not in self.object_color_hists:
            return
        if float(np.linalg.norm(hist)) < 1e-8:
            return
        acc = self.object_color_hists[obj_id]
        acc[0] += hist
        acc[1] += 1

    def _color_hist_mean(self, obj_id):
        """Return L2-normalized running-mean color histogram, or None."""
        if obj_id not in self.object_color_hists:
            return None
        s, count = self.object_color_hists[obj_id]
        if count == 0:
            return None
        m = s / count
        n = float(np.linalg.norm(m))
        return (m / n).astype(np.float32) if n > 1e-8 else None

    def _current_mean(self, obj_id):
        """Return obj_id's current best appearance vector (L2-normalized), or
        None if no features have been seen. Uses slot mean if any slot exists,
        else the partial window mean."""
        if obj_id not in self.object_features:
            return None
        slots, window, window_sum, _ = self.object_features[obj_id]
        if slots:
            m = np.mean(np.stack(slots), axis=0)
        elif window_sum is not None and len(window) > 0:
            m = window_sum / len(window)
        else:
            return None
        n = float(np.linalg.norm(m))
        return (m / n).astype(np.float32) if n > 1e-8 else None

    def _current_slots_array(self, obj_id):
        """Return obj_id's snapshot slots as a stacked (n_slots, D) array, or
        None if no slots exist. If only the window has data (warmup not yet
        finished), return the window mean as a single-slot array."""
        if obj_id not in self.object_features:
            return None
        slots, window, window_sum, _ = self.object_features[obj_id]
        if slots:
            return np.stack(slots).astype(np.float32)
        if window_sum is not None and len(window) > 0:
            m = window_sum / len(window)
            n = float(np.linalg.norm(m))
            if n > 1e-8:
                return (m / n).astype(np.float32).reshape(1, -1)
        return None

    def _apply_clip_results(self, obj_ids, results, infer_frameID):
        """Apply CLIP classification results to tracked objects."""
        for obj_id, (label, prob, probs_arr, features, best_prompt) in zip(obj_ids, results):
            if obj_id not in self.centroids:
                continue  # object was deregistered while inference was in flight
            self.detectorMethod[obj_id][0] = 'VMD/CLIP'

            # Store CLIP features only if DINOv2 is not handling ReID features
            if self.dinov2 is None and features is not None:
                self._submit_feature(obj_id, features)

            self.detectorMethod[obj_id][1].append('VMD/CLIP')
            self.class_history[obj_id].append(label)
            self._sync_class_to_ocsort(obj_id, label)
            self.clip_prompt_history[obj_id].append(best_prompt)
            self.clip_current_prompt[obj_id] = best_prompt

            # Majority voting across all inference frames
            label_counts = Counter(self.class_history[obj_id])
            majority_label = max(label_counts, key=label_counts.get)
            self.label[obj_id][0] = majority_label
            self.labelProbability[obj_id] = label_counts[majority_label] / len(self.class_history[obj_id])
            self.majority_class_history[obj_id].append(majority_label)
            self.majority_confidence_history[obj_id].append(self.labelProbability[obj_id])
            self.inference_frames[obj_id].append(infer_frameID)

    def _apply_dinov2_results(self, obj_ids, features_batch, infer_frameID):
        """Store DINOv2 features in view slots; accumulate color histogram separately."""
        for obj_id, features in zip(obj_ids, features_batch):
            if obj_id not in self.centroids:
                continue
            self._submit_feature(obj_id, features)
            hist = self._dinov2_pending_hists.get(obj_id)
            if hist is not None:
                self._submit_color_hist(obj_id, hist)
        self._dinov2_pending_hists = {}

    def batch_inference(self, frameID):
        # CLIP async inference path — collect previous results, submit new batch
        if self.clip is not None:
            # 1a) Collect results from previous async CLIP call (non-blocking check)
            if self._clip_future is not None and self._clip_future.done():
                try:
                    results = self._clip_future.result()
                    self._apply_clip_results(
                        self._clip_pending_ids, results, self._clip_pending_frameID)
                except Exception as e:
                    print(f"[CLIP] async inference error: {e}")
                self._clip_future = None
                self._clip_pending_ids = None
                self._clip_pending_frameID = None

            # 1b) Collect results from previous async DINOv2 call
            if self._dinov2_future is not None and self._dinov2_future.done():
                try:
                    dinov2_features = self._dinov2_future.result()
                    self._apply_dinov2_results(
                        self._dinov2_pending_ids, dinov2_features, self._dinov2_pending_frameID)
                except Exception as e:
                    print(f"[DINOv2] async inference error: {e}")
                self._dinov2_future = None
                self._dinov2_pending_ids = None
                self._dinov2_pending_frameID = None
                self._dinov2_pending_hists = {}

            # 2) Submit new CLIP batch if we have crops AND no inference is in flight
            clip_crops = []
            clip_ids = []
            if self.images_inference_list and self._clip_future is None:
                for obj_id, crop in zip(self.inference_object_ID, self.images_inference_list):
                    if self.startTime.get(obj_id) is not None and crop is not None:
                        clip_crops.append(crop)
                        clip_ids.append(obj_id)

                if clip_crops:
                    self._clip_pending_ids = clip_ids
                    self._clip_pending_frameID = frameID
                    self._clip_future = self._clip_executor.submit(
                        self.clip.classify_batch, clip_crops)

            # 3) Submit DINOv2 batch: CLIP crops + YOLO-only crops
            #    Apply foreground mask to zero out background before DINOv2.
            #    Compute color histograms from original crops BEFORE masking.
            if self.dinov2 is not None and self.appearance_reid and self._dinov2_future is None:
                all_dino_crops = []
                all_dino_ids = []
                pending_hists = {}
                for obj_id, crop in zip(clip_ids, clip_crops):
                    if self.startTime.get(obj_id) is not None and crop is not None:
                        bbox = self.boundingBoxs[obj_id][-1][:4] if self.boundingBoxs.get(obj_id) else None
                        if bbox is not None:
                            masked, fg_mask = self._mask_crop_for_reid(crop, bbox)
                            pending_hists[obj_id] = compute_color_histogram(crop, fg_mask)
                        else:
                            masked = crop
                            pending_hists[obj_id] = np.zeros(REID_COLOR_BINS, dtype=np.float32)
                        all_dino_crops.append(masked)
                        all_dino_ids.append(obj_id)
                for obj_id, crop, bbox in zip(self._dinov2_only_ids, self._dinov2_only_crops, self._dinov2_only_bboxes):
                    if self.startTime.get(obj_id) is not None and crop is not None:
                        masked, fg_mask = self._mask_crop_for_reid(crop, bbox)
                        pending_hists[obj_id] = compute_color_histogram(crop, fg_mask)
                        all_dino_crops.append(masked)
                        all_dino_ids.append(obj_id)
                if all_dino_crops:
                    self._dinov2_pending_ids = all_dino_ids
                    self._dinov2_pending_frameID = frameID
                    self._dinov2_pending_hists = pending_hists
                    self._dinov2_future = self._dinov2_executor.submit(
                        self.dinov2.extract_batch, all_dino_crops)
            self._dinov2_only_crops = []
            self._dinov2_only_ids = []
            self._dinov2_only_bboxes = []
            return  # skip fusion path below

        # Fusion inference path (CNN + XGBoost + LogReg)
        if self.xgboost_inference_list and self.fusion is not None:
            # Get XGBoost multiclass probabilities for all objects in batch
            xgb_batch = np.array(self.xgboost_inference_list, dtype=np.float32)
            xgb_probs_raw = self.fusion['xgb_clf'].predict_proba(xgb_batch)
            n_classes = self.fusion['n_classes']
            xgb_probs_aligned = np.zeros((len(xgb_batch), n_classes))
            for xi, ci in self.fusion['xgb_to_cnn'].items():
                xgb_probs_aligned[:, ci] = xgb_probs_raw[:, xi]

            # Pre-compute Background class index for CNN gating
            xgb_bg_idx = next((ci for ci, name in self.fusion['cnn_classes'].items()
                               if name == 'Background'), None)

            for idx, (Ob_Id, cropped_object_for_infer) in enumerate(
                    zip(self.inference_object_ID, self.images_inference_list)):
                if self.startTime.get(Ob_Id) is not None:
                    features = None
                    xgb_probs = xgb_probs_aligned[idx]

                    # Accumulate XGBoost probs for this object
                    self.fusion_xgb_accum[Ob_Id].append(xgb_probs)

                    # Skip CNN if XGBoost is confident it's Background
                    xgb_confident_bg = xgb_bg_idx is not None and xgb_probs[xgb_bg_idx] > 0.9

                    if self.imageClassificationFlag and cropped_object_for_infer is not None and not xgb_confident_bg:
                        # Run CNN and accumulate probs
                        cnn_label, cnn_prob, inference_time, cnn_probs_raw, features = self.trt.infer(cropped_object_for_infer)
                        cnn_probs = cnn_probs_raw[0] if cnn_probs_raw.ndim > 1 else cnn_probs_raw
                        self.fusion_cnn_accum[Ob_Id].append(cnn_probs)

                    # Run fusion on accumulated averages (matches training pipeline)
                    avg_xgb = np.mean(self.fusion_xgb_accum[Ob_Id], axis=0)
                    if self.fusion_cnn_accum[Ob_Id]:
                        avg_cnn = np.mean(self.fusion_cnn_accum[Ob_Id], axis=0)
                        self.detectorMethod[Ob_Id][0] = 'VMD/Fusion'
                        fusion_input = np.concatenate([avg_cnn, avg_xgb]).reshape(1, -1)
                        fusion_proba = self.fusion['model'].predict_proba(fusion_input)[0]
                        pred_idx = int(np.argmax(fusion_proba))
                        predicted_class_label = self.fusion['cnn_classes'][pred_idx]
                        predicted_probability = float(fusion_proba[pred_idx])
                    else:
                        # No CNN data yet (all frames were small/background) -> XGBoost only
                        self.detectorMethod[Ob_Id][0] = 'VMD/XGB'
                        pred_idx = int(np.argmax(avg_xgb))
                        predicted_class_label = self.fusion['cnn_classes'][pred_idx]
                        predicted_probability = float(avg_xgb[pred_idx])

                    # Store per-frame label, then majority vote across all frames
                    # (label/probability set after class_history append below)

                    # Store CNN features for prototype model
                    if features is not None:
                        self._submit_feature(Ob_Id, features)

                    self.detectorMethod[Ob_Id][1].append(self.detectorMethod[Ob_Id][0])
                    self.class_history[Ob_Id].append(predicted_class_label)
                    self._sync_class_to_ocsort(Ob_Id, predicted_class_label)
                    self.inference_frames[Ob_Id].append(frameID)
                    self.clip_prompt_history[Ob_Id].append('')  # no CLIP prompt for Fusion detections

                    # Majority voting across all inference frames
                    label_counts = Counter(self.class_history[Ob_Id])
                    majority_label = max(label_counts, key=label_counts.get)
                    self.label[Ob_Id][0] = majority_label
                    self.labelProbability[Ob_Id] = label_counts[majority_label] / len(self.class_history[Ob_Id])
                    self.majority_class_history[Ob_Id].append(majority_label)
                    self.majority_confidence_history[Ob_Id].append(self.labelProbability[Ob_Id])

        # Clear YOLO-only DINOv2 queue (not used in fusion path)
        self._dinov2_only_crops = []
        self._dinov2_only_ids = []
        self._dinov2_only_bboxes = []

    # ── Appearance Re-ID helpers ──

    @staticmethod
    def _decimate_bboxes(bboxes, max_points=120):
        """Decimate bbox list for JSON storage / visualization."""
        if not bboxes or len(bboxes) <= max_points:
            return list(bboxes)
        step = len(bboxes) // max_points
        return list(bboxes[::step]) if hasattr(bboxes, '__getitem__') else list(bboxes)

    @staticmethod
    def _decimate_chain_trails(trails, max_points=120):
        """Decimate bbox lists within chain trail parts."""
        if not trails:
            return list(trails)
        result = []
        for part in trails:
            dp = dict(part)
            bbs = dp.get('bboxes', [])
            if len(bbs) > max_points:
                step = len(bbs) // max_points
                dp['bboxes'] = bbs[::step]
            result.append(dp)
        return result

    # ── Appearance Re-ID methods (chain-based) ──

    @staticmethod
    def _cosine_similarity(a, b):
        dot = np.dot(a, b)
        norm = np.linalg.norm(a) * np.linalg.norm(b)
        return dot / norm if norm > 0 else 0.0

    def _expire_reid_gallery(self):
        """Expire old gallery entries and signal chain endings.

        Must run every frame (not gated by pending IDs) so that
        aggregator events are created even during quiet periods.
        """
        if not self.reid_gallery:
            return
        now = self._current_frame_time
        expired = [oid for oid, g in self.reid_gallery.items()
                   if now - g['time'] > self.reid_max_reappear_time]
        for oid in expired:
            entry = self.reid_gallery[oid]
            if entry.get('prev_chain_trails'):
                self._expired_chain_entries.append(entry)
            del self.reid_gallery[oid]

    REID_DEBUG_COLUMNS = [
        'frame', 'new_id', 'old_id', 'decision', 'reason',
        'similarity', 'threshold', 'distance',
        'new_sqrt_area', 'old_sqrt_area', 'area_ratio',
        'new_class', 'old_chain_id', 'new_polygon', 'old_polygon',
        'gap_frames', 'max_speed', 'object_size', 'expected_dist', 'vel_ratio',
        'old_class', 'dist_size_ratio',
        'edge', 'gap_sec', 'vel_dot',
    ]

    def _reid_debug_log(self, frame, new_id, old_id, decision, reason, **kw):
        """Buffer one ReID debug entry. Skips duplicates for rejection (logs once per pair)."""
        if not self._reid_debug:
            return
        pair = (new_id, old_id)
        if decision != 'accepted' and pair in self._reid_debug_seen_pairs:
            return
        self._reid_debug_seen_pairs.add(pair)
        row = {
            'frame': frame, 'new_id': new_id, 'old_id': old_id,
            'decision': decision, 'reason': reason,
        }
        row.update(kw)
        self._reid_debug_buffer.append(row)

    def drain_reid_debug(self):
        """Return and clear buffered debug rows. Also prunes seen-pairs set."""
        buf = self._reid_debug_buffer
        self._reid_debug_buffer = []
        # Prune pairs referencing IDs no longer in gallery or pending
        live_ids = set(self.reid_gallery) | self._reid_pending_ids
        self._reid_debug_seen_pairs = {
            (n, o) for n, o in self._reid_debug_seen_pairs
            if n in live_ids or o in live_ids
        }
        return buf

    def _calc_instantaneous_speed(self, objectID):
        """Mean speed magnitude from last 10 frames of instantaneous velocity."""
        vx_hist = self.vx_instantaneous[objectID][1]
        vy_hist = self.vy_instantaneous[objectID][1]
        if not vx_hist:
            return 0.0
        n = min(10, len(vx_hist))
        return float(np.mean(np.hypot(vx_hist[-n:], vy_hist[-n:])))

    def _calc_recent_velocity(self, objectID, n=END_VEL_WINDOW):
        """Mean (vx, vy) over the last n frames of instantaneous velocity."""
        vx_hist = self.vx_instantaneous[objectID][1]
        vy_hist = self.vy_instantaneous[objectID][1]
        if not vx_hist:
            return 0.0, 0.0
        k = min(n, len(vx_hist))
        return float(np.mean(vx_hist[-k:])), float(np.mean(vy_hist[-k:]))

    def _attempt_reid(self, tracker_ids=None, current_frame=0):
        """Match pending tracks against disappeared feature gallery (chain-based)."""

        if not self.reid_gallery:
            return

        # Clean pending IDs that no longer exist
        self._reid_pending_ids = {pid for pid in self._reid_pending_ids if pid in self.object_features}

        matched_pending = set()
        consumed_gallery = set()  # gallery IDs consumed this frame — one forward match only
        for new_id in list(self._reid_pending_ids):
            # Skip tracks whose OC-SORT tracker is already gone — they will be
            # deregistered this frame, so any match would create a chain whose
            # active_track_id is immediately absent from boundingBoxs.
            if tracker_ids is not None and new_id not in tracker_ids:
                continue
            _new_n_inference = self.object_features[new_id][3]
            if _new_n_inference < self.reid_min_inference_frames:
                continue  # not enough inference frames — keep pending, try next frame
            new_features = self._current_mean(new_id)
            if new_features is None:
                continue  # no features yet — keep pending
            # Skip Background-classified tracks — noise should not join chains
            _pending_class = self.label[new_id][0] if new_id in self.label else ''
            if _pending_class == 'Background':
                continue
            new_norm = 1.0  # _current_mean returns L2-normalized vector
            new_cx = self.centroidsMedian[new_id][2][0]  # start X (not current)
            new_cy = self.centroidsMedian[new_id][3][0]  # start Y (not current)

            _new_polygon = self.start_polygon.get(new_id)
            _new_sqrt_area = self.area[new_id][1] if not np.isnan(self.area[new_id][1]) else None
            _new_start_time = self.startTime.get(new_id, self._current_frame_time)
            _dbg = self._reid_debug

            # Edge-bounce ReID rejection — pre-compute new-track side once.
            # Skip the entire edge-bounce branch later when _new_edge is None.
            _W, _H = self.width, self.height
            _mx, _my = EDGE_MARGIN_FRAC * _W, EDGE_MARGIN_FRAC * _H
            _new_edge = _which_edge(new_cx, new_cy, _W, _H, _mx, _my)
            _svx = _svy = 0.0
            _inward_new_dot = 0.0
            if _new_edge is not None:
                _svx, _svy = self._calc_recent_velocity(new_id)
                _ox_n, _oy_n = EDGE_OUTWARD[_new_edge]
                _inward_new_dot = _svx * _ox_n + _svy * _oy_n

            best_match_id = None
            best_sim = -1.0
            for old_id, entry in self.reid_gallery.items():
                if old_id in consumed_gallery:
                    continue  # already matched this frame — transient, skip logging
                if old_id in self._reid_consumed_as_prev:
                    if _dbg:
                        self._reid_debug_log(current_frame, new_id, old_id, 'reject', 'consumed_as_prev',
                                             old_chain_id=entry.get('chain_id'))
                    continue
                # Only match newer tracks to older gallery entries
                if new_id <= old_id:
                    continue
                # Compute distance (needed for both filtering and logging)
                _dist = None
                if entry.get('last_bbox') is not None:
                    gb = entry['last_bbox']
                    old_cx = 0.5 * (gb[0] + gb[2])
                    old_cy = 0.5 * (gb[1] + gb[3])
                    _dist = float(np.sqrt((new_cx - old_cx) ** 2 + (new_cy - old_cy) ** 2))

                # Temporal constraint: new track must start after old track's last detection
                _old_last_det_frame = entry['last_bbox'][4] if entry.get('last_bbox') is not None else entry.get('end_frame', 0)
                _new_start_frame = self.startFrame.get(new_id, current_frame)
                _gap_frames = _new_start_frame - _old_last_det_frame
                if _gap_frames < 0:
                    if _dbg:
                        self._reid_debug_log(current_frame, new_id, old_id, 'reject', 'temporal',
                                             gap_frames=_gap_frames, new_class=_pending_class,
                                             old_chain_id=entry.get('chain_id'),
                                             distance=round(_dist, 1) if _dist is not None else None)
                    continue

                # Same-polygon constraint: only match within the same polygon
                _old_polygon = entry.get('end_polygon')
                if _old_polygon != _new_polygon:
                    if _dbg:
                        self._reid_debug_log(current_frame, new_id, old_id, 'reject', 'polygon',
                                             new_polygon=_new_polygon, old_polygon=_old_polygon,
                                             new_class=_pending_class, old_chain_id=entry.get('chain_id'),
                                             distance=round(_dist, 1) if _dist is not None else None,
                                             gap_frames=_gap_frames)
                    continue

                # Edge-bounce rejection (see EDGE_OUTWARD doc at top of module).
                if _new_edge is not None and _dist is not None:
                    _gap_sec_eb = _new_start_time - entry['end_time']
                    if (_gap_sec_eb < EDGE_BOUNCE_MAX_GAP_SEC
                            and _which_edge(old_cx, old_cy, _W, _H, _mx, _my) == _new_edge):
                        _evx = entry.get('end_vx', 0.0)
                        _evy = entry.get('end_vy', 0.0)
                        _ox, _oy = EDGE_OUTWARD[_new_edge]
                        _outward_old_dot = _evx * _ox + _evy * _oy
                        _vel_dot = _evx * _svx + _evy * _svy
                        if _outward_old_dot > 0 and _inward_new_dot < 0 and _vel_dot < 0:
                            if _dbg:
                                self._reid_debug_log(
                                    current_frame, new_id, old_id, 'reject', 'edge_bounce',
                                    edge=_new_edge,
                                    gap_sec=round(_gap_sec_eb, 2),
                                    vel_dot=round(_vel_dot, 2),
                                    new_class=_pending_class,
                                    old_chain_id=entry.get('chain_id'),
                                    new_polygon=_new_polygon, old_polygon=_old_polygon,
                                    distance=round(_dist, 1),
                                    gap_frames=_gap_frames)
                            continue

                # Velocity-distance constraint: reject if actual distance exceeds
                # what the object could physically cover given its speed and the gap time.
                if _dist is not None:
                    _max_speed = max(entry.get('abs_velocity', 0.0), entry.get('instantaneous_speed', 0.0))
                    _gap_sec = _new_start_time - entry['end_time']
                    _old_size = entry.get('mean_sqrt_area') or 0.0
                    _new_size = _new_sqrt_area or 0.0
                    _obj_size = max(_old_size, _new_size)
                    _expected_dist = _max_speed * (_gap_sec + self.maxDisappearedTime) + _obj_size
                    _vel_ratio = _dist / _expected_dist if _expected_dist > 0 else float('inf')
                    if _vel_ratio > 1.1:
                        if _dbg:
                            self._reid_debug_log(current_frame, new_id, old_id, 'reject', 'velocity_distance',
                                                 distance=round(_dist, 1), gap_frames=_gap_frames,
                                                 max_speed=round(_max_speed, 1),
                                                 object_size=round(_obj_size, 1),
                                                 expected_dist=round(_expected_dist, 1),
                                                 vel_ratio=round(_vel_ratio, 2),
                                                 new_class=_pending_class, old_chain_id=entry.get('chain_id'),
                                                 new_polygon=_new_polygon, old_polygon=_old_polygon)
                        continue

                    # Area ratio constraint: reject extreme size mismatches
                    _area_ratio = (_new_size / _old_size) ** 2 if _old_size > 0 and _new_size > 0 else None
                    if _area_ratio is not None and (_area_ratio < 0.3 or _area_ratio > 3.0):
                        if _dbg:
                            self._reid_debug_log(current_frame, new_id, old_id, 'reject', 'area_ratio',
                                                 distance=round(_dist, 1), gap_frames=_gap_frames,
                                                 area_ratio=round(_area_ratio, 2),
                                                 object_size=round(_obj_size, 1),
                                                 new_class=_pending_class, old_chain_id=entry.get('chain_id'),
                                                 new_polygon=_new_polygon, old_polygon=_old_polygon)
                        continue

                    # Class shift + distance constraint: allow class changes only in proximity
                    _old_class = entry.get('majority_class', '')
                    if _old_class and _pending_class and _old_class != _pending_class:
                        _dist_size_ratio = _dist / _obj_size if _obj_size > 0 else float('inf')
                        if _dist_size_ratio > 1.0:
                            if _dbg:
                                self._reid_debug_log(current_frame, new_id, old_id, 'reject', 'class_shift_distance',
                                                     distance=round(_dist, 1), gap_frames=_gap_frames,
                                                     object_size=round(_obj_size, 1),
                                                     dist_size_ratio=round(_dist_size_ratio, 2),
                                                     new_class=_pending_class, old_class=_old_class,
                                                     old_chain_id=entry.get('chain_id'),
                                                     new_polygon=_new_polygon, old_polygon=_old_polygon)
                            continue

                # Multi-view cosine similarity: max over the gallery's K stored slots.
                # features_multi is always present in gallery entries created after the
                # multi-view refactor (set unconditionally in the gallery write path).
                _old_views = entry['features_multi']
                sim = float(np.max(new_features @ _old_views.T))

                # Log candidate (passes all filters, has similarity)
                if _dbg:
                    # _area_ratio, _old_size, _new_size already computed when _dist is not None
                    _dbg_area_ratio = round(_area_ratio, 2) if _dist is not None and _area_ratio is not None else None
                    self._reid_debug_log(current_frame, new_id, old_id, 'candidate', 'passed_filters',
                                         similarity=round(sim, 4),
                                         distance=round(_dist, 1) if _dist is not None else None,
                                         new_sqrt_area=round(_new_sqrt_area, 1) if _new_sqrt_area else None,
                                         old_sqrt_area=round(_old_size, 1) if _dist is not None and _old_size else None,
                                         area_ratio=_dbg_area_ratio,
                                         new_class=_pending_class, old_chain_id=entry.get('chain_id'),
                                         new_polygon=_new_polygon, old_polygon=_old_polygon,
                                         gap_frames=_gap_frames)

                if sim > best_sim:
                    best_sim = sim
                    best_match_id = old_id

            _threshold = self.reid_cosine_threshold_per_class.get(
                _pending_class, self.reid_cosine_threshold)
            if best_sim >= _threshold and best_match_id is not None:
                if best_match_id not in self.reid_gallery:
                    continue  # consumed between iterations — skip
                matched_pending.add(new_id)  # only remove on success
                # Log acceptance (always, even if pair was seen as candidate)
                if _dbg:
                    _ae = self.reid_gallery[best_match_id]
                    self._reid_debug_log(current_frame, new_id, best_match_id, 'accepted', 'matched',
                                         similarity=round(best_sim, 4), threshold=_threshold,
                                         new_class=_pending_class, old_chain_id=_ae.get('chain_id'))
            elif best_match_id is not None and _dbg:
                # Best candidate didn't pass threshold
                self._reid_debug_log(current_frame, new_id, best_match_id, 'reject', 'below_threshold',
                                     similarity=round(best_sim, 4), threshold=_threshold,
                                     new_class=_pending_class,
                                     old_chain_id=self.reid_gallery.get(best_match_id, {}).get('chain_id'))

            if best_sim >= _threshold and best_match_id is not None:
                gallery_entry = self.reid_gallery[best_match_id]
                consumed_gallery.add(best_match_id)
                self._reid_consumed_as_prev.add(best_match_id)  # permanently block re-use
                chain_id = gallery_entry['chain_id']

                # Tag new track with the chain
                self.reid_chain_id[new_id] = chain_id

                # Compute match metrics (use start position, not current)
                gb = gallery_entry.get('last_bbox')
                new_cx = self.centroidsMedian[new_id][2][0]
                new_cy = self.centroidsMedian[new_id][3][0]
                match_dist = 0.0
                if gb is not None:
                    old_cx = 0.5 * (gb[0] + gb[2])
                    old_cy = 0.5 * (gb[1] + gb[3])
                    match_dist = float(np.sqrt((new_cx - old_cx) ** 2 + (new_cy - old_cy) ** 2))
                gap_seconds = self.startTime.get(new_id, self._current_frame_time) - gallery_entry['end_time']

                # Build chain trails: all previous parts + the just-matched part
                prev_trails = list(gallery_entry.get('prev_chain_trails', []))
                is_new_chain = len(prev_trails) == 0  # first match = chain just formed
                prev_trails.append({
                    'bboxes': gallery_entry['trail_bboxes'],
                    'gap_bbox': gallery_entry['last_bbox'],
                    'similarity': round(best_sim, 3),
                    'distance': round(match_dist, 1),
                    'gap_seconds': round(gap_seconds, 1),
                    # Accumulated chain data — compact (counter + running avg + slots)
                    'class_counter': gallery_entry.get('class_counter', {}),
                    'features_avg': gallery_entry.get('features_avg'),
                    'features_multi': gallery_entry.get('features_multi'),
                    'features_count': gallery_entry.get('features_count', 0),
                    'start_time': gallery_entry.get('start_time'),
                    'start_frame': gallery_entry.get('start_frame'),
                    'end_time': gallery_entry.get('end_time'),
                    'end_frame': gallery_entry.get('end_frame'),
                    'start_cx': gallery_entry.get('start_cx'),
                    'start_cy': gallery_entry.get('start_cy'),
                    'end_cx': gallery_entry.get('end_cx'),
                    'end_cy': gallery_entry.get('end_cy'),
                    'start_polygon': gallery_entry.get('start_polygon'),
                    'end_polygon': gallery_entry.get('end_polygon'),
                    'path_length': gallery_entry.get('total_path_length', 0),
                    'n_inference_frames': gallery_entry.get('n_inference_frames', 0),
                })
                self.reid_chain_trails[new_id] = prev_trails

                # Signal new/updated chain for live re-ID event creation
                # Allocate re-ID event ID from the tracker counter (same as normal tracks).
                # NOTE: The aggregator ID will be HIGHER than some chain members that were
                # already created, so Object ID order != temporal order for ReID chains.
                # All consumers must sort by Start Frame, not Object ID, for temporal ordering.
                _reid_eid = None
                if is_new_chain:
                    from ocsort import KalmanBoxTracker
                    # Increment BEFORE taking value: current count == last tracker's
                    # Object ID (because ObjectID = trk.id + 1 = count). Extra bump avoids collision.
                    KalmanBoxTracker.count += 1
                    _reid_eid = KalmanBoxTracker.count

                self._new_reid_chains.append({
                    'chain_id': chain_id,
                    'new_track_id': new_id,
                    'is_new_chain': is_new_chain,
                    'gallery_entry': gallery_entry,
                    'reid_event_id': _reid_eid,
                    'matched_gallery_id': best_match_id,
                })

                del self.reid_gallery[best_match_id]

        self._reid_pending_ids -= matched_pending

    def update(self, rects, frame, frameID, frame_time, sensorID):

        self._current_frame_time = frame_time
        self.sensor_id = sensorID

        self.events = []
        self.deletedEventsIDs = []
        self.newDetections = 0
        self._expired_chain_entries = []
        self._entered_gallery_ids = set()  # tracks that entered gallery this frame
        self._new_reid_chains = []

        self.objectID_path_history_final = []
        self.bboxPath = {}
        self.absVelocity_path_history_final = {}
        self.vX_path_history_final = {}
        self.vY_path_history_final = {}
        self.instantaneous_velocitySTD_path_history_final = {}
        self.aspectRatio_path_history_final = {}
        self.stdX_path_history_final = {}
        self.stdY_path_history_final = {}
        self.absStd_path_history_final = {}
        self.lifeTime_path_history_final = {}
        self.sqrt_area_path_history_final = {}
        self.pathLength_path_history_final = {}
        self.detectorMethod_final = {}
        self.class_history_final = {}
        self.clip_prompt_history_final = {}
        self.majority_class_history_final = {}
        self.majority_confidence_history_final = {}
        self.polygons_path_history_final = {}
        self.inference_frames_final = {}
        self.timestamp_path_history_final = {}
        self.instantaneous_velocity_history_final = {}
        self.reid_chain_id_final = {}
        self.reid_chain_trails_final = {}

        self.images_inference_list = []
        self.xgboost_inference_list = []
        self.inference_object_ID = []

        bboxs = np.zeros((len(rects), 4), dtype="int")
        centroids = np.zeros((len(rects), 2), dtype="int")
        sensorIDs = np.zeros((len(rects), 1), dtype="int")
        meta_results = np.zeros((len(rects), 3), dtype="float")

        valid_yolo_count = 0  # Initialize counter

        # loop over the bounding box rectangles
        for (i, (startX, startY, endX, endY, sensorID, area, detection_cls_id, detection_conf, detector)) in enumerate(
                rects):
            # use the bounding box coordinates to derive the centroid
            cX = int((startX + endX) / 2.0)
            cY = int((startY + endY) / 2.0)
            bboxs[i] = (startX, startY, endX, endY)
            centroids[i] = (cX, cY)
            sensorIDs[i] = sensorID
            meta_results[i] = (detection_cls_id, detection_conf, detector)

            if detector == 1:
                valid_yolo_count += 1

        # Detections for OC-SORT (you can add default scores if needed)
        dets = np.hstack([bboxs, np.ones((len(bboxs), 1))])

        # Update the OC-SORT tracker
        start_time = time.perf_counter()

        tracks, disappeared_tracks, static_yolo_objects, predicted_boxes, \
            disappeared_ids, new_detections_count = self.ocsort.update(dets, frame.shape[:2],
                                                                       frame.shape[:2],
                                                                       frameID,
                                                                       self.track_static_yolo_detections,
                                                                       meta_results,
                                                                       frame_time=self._current_frame_time)

        ocsort_track_time = (time.perf_counter() - start_time) * 1000

        # Process OC-SORT tracks
        for track in tracks:
            start_time = time.perf_counter()
            track_bbox = [int(value) for value in track[:4]]  # Bounding box
            track_id = int(track[4])  # Track ID
            detection_cls = int(track[5])  # YOLO class from tracker result
            detection_conf = track[6]  # YOLO confidence from tracker result
            detector = track[7]
            predicted_flag = track[
                8]  # True a bounding box location comes from kalman filter prediction and not from detection

            cX = int((track_bbox[0] + track_bbox[2]) / 2)
            cY = int((track_bbox[1] + track_bbox[3]) / 2)

            bbox_area = int(np.sqrt((track_bbox[2] - track_bbox[0]) * (track_bbox[3] - track_bbox[1])))

            objectIDs = list(self.centroids.keys())

            if track_id not in objectIDs:

                self.register((cX, cY), track_bbox, frameID, frame_time, self.sensor_id, bbox_area, track_id,
                              detection_cls,
                              detection_conf, detector)

            else:

                self.process_update_existing_object(
                    (track_id, track_bbox, frameID, frame_time, (cX, cY), bbox_area, frame,
                     detection_cls, detection_conf, detector, predicted_flag))
        _t_bi = time.perf_counter()
        self.batch_inference(frameID)
        self._t_batch_inference = (time.perf_counter() - _t_bi) * 1000

        # Compute tracker_ids ONCE, before both _attempt_reid and deregistration.
        # This lets _attempt_reid skip pending tracks whose OC-SORT tracker has
        # already been dropped (they will be deregistered below and their
        # boundingBoxs deleted, making any chain match produce 0 scored frames).
        tracker_ids = {trk.id + 1 for trk in self.ocsort.trackers}

        # Expire old gallery entries every frame (even without pending IDs)
        # so aggregator events are created promptly during quiet periods.
        _t_reid = time.perf_counter()
        if self.appearance_reid:
            self._expire_reid_gallery()
        # Appearance re-ID: match pending tracks against disappeared gallery
        if self.appearance_reid and self.reid_gallery and self._reid_pending_ids:
            self._attempt_reid(tracker_ids=tracker_ids, current_frame=frameID)
        self._t_reid_match = (time.perf_counter() - _t_reid) * 1000

        # Deregister tracks that have disappeared for too long
        _t_dereg = time.perf_counter()
        objectIDs = list(self.centroids.keys())

        self.ocsort_tracker_len = len(tracker_ids)

        # Iterate over objectIDs and check if any are not present in tracker_ids
        for obj_id in objectIDs:
            # Check if time and condition match
            life_time = np.round(self.lifeTime[obj_id], self.lifeTime_round_digit)

            last_detectors = self.detectorMethod[obj_id][1][-self.max_end_event_with_yolo:]
            only_yolo_in_last_events = bool(last_detectors) and all(
                event == 'YOLO' for event in last_detectors) and life_time >= self.minVisibleTime

            if obj_id not in tracker_ids:
                self.deregister(obj_id, frameID)

            # deregister event if it's length is bigger then the buffer clip length and trigger video part save
            elif self.lifeTime[obj_id] >= self.maxClipLengthSec or (
                    only_yolo_in_last_events and not self.track_static_yolo_detections):

                self.deregister(obj_id, frameID)

                # Find the index of the tracker with the matching id
                tracker_index = next((i for i, trk in enumerate(self.ocsort.trackers) if trk.id + 1 == obj_id), None)
                if tracker_index is not None:
                    self.ocsort.trackers.pop(tracker_index)  # Pop the tracker by index

        self._t_deregister = (time.perf_counter() - _t_dereg) * 1000

        return self.centroids, self.lifeTime, self.area, self.boundingBoxs, self.centroidsMedian, \
            self.velocity, self.absVelocity, self.velocity_m1, self.instantaneous_velocitySTD, self.aspectRatio, self.deletedEventsIDs, \
            self.events, new_detections_count, self.sensorID, self.absStd, self.std, \
            self.pathLength, self.xAngle, self.yAngle, self.pathAngle, self.R, self.G, self.B, self.label, self.labelProbability, \
            self.startFrame, \
            self.objectID_path_history_final, \
            self.bboxPath, \
            self.absVelocity_path_history_final, \
            self.vX_path_history_final, \
            self.vY_path_history_final, \
            self.instantaneous_velocitySTD_path_history_final, \
            self.aspectRatio_path_history_final, \
            self.stdX_path_history_final, \
            self.stdY_path_history_final, \
            self.absStd_path_history_final, \
            self.lifeTime_path_history_final, \
            self.sqrt_area_path_history_final, \
            self.pathLength_path_history_final, \
            self.timestamp_path_history_final, \
            self.detectorMethod, \
            self.detectorMethod_final, \
            disappeared_tracks, \
            static_yolo_objects, \
            predicted_boxes, \
            ocsort_track_time, \
            disappeared_ids, \
            self.vmd_conf, \
            self.vx_instantaneous, self.vy_instantaneous, \
            self.class_history_final, \
            self.clip_prompt_history_final, \
            self.majority_class_history_final, \
            self.majority_confidence_history_final, \
            self.inference_frames_final, \
            self.instantaneous_velocity_history_final, \
            self.current_polygon, \
            self.polygons_path_history_final, \
            self.unique_polygons, \
            self.clip_current_prompt, \
            self.reid_chain_id_final, \
            self.reid_chain_trails_final
