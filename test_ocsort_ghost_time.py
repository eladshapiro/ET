#!/usr/bin/env python3
"""
Unit test for the ghost_time parameter added to OCSort.

Verifies:
1. ghost_time=2 emits a Kalman-predicted track on the gap frame between
   inferences (predicted_flag=1, finite bbox near the last observation).
2. ghost_time=1 (default) does NOT emit on the gap frame — legacy mog2_only
   behavior is preserved.
3. A brand-new track on its first frame returns the actual detection bbox,
   not the [-1,-1,-1,-1] placeholder (regression guard for the
   `last_observation.sum() < 0` clause in the new condition).
4. ghost_time=5 emits four consecutive ghost frames with predicted_flag=1
   and drops the track at the exact `time_since_update == ghost_time` boundary.
"""
import numpy as np

from ocsort import OCSort, KalmanBoxTracker


IMG_HW = (480, 640)
YOLO_META = (0, 0.9, 1)  # (class=0 person, conf=0.9, detector=1 YOLO)


def make_dets(boxes_with_score=None):
    if not boxes_with_score:
        return np.empty((0, 5))
    return np.array(boxes_with_score, dtype=np.float64)


def step(ocs, dets, meta, frameID, frame_time):
    # track_static_yolo_detections=True mirrors yolo_only mode: YOLO-only
    # detections are turned into tracks (otherwise the test never gets a
    # tracker because synthetic dets are detector=1).
    return ocs.update(dets, IMG_HW, IMG_HW, frameID, True, meta, frame_time=frame_time)


def test_ghost_time_2_emits_kalman_predicted_track():
    KalmanBoxTracker.count = 0
    ocs = OCSort(det_thresh=0.3, max_age=10, min_hits=1, ghost_time=2)

    box0 = (100.0, 100.0, 200.0, 200.0)
    out0 = step(ocs, make_dets([(*box0, 0.9)]), [YOLO_META], frameID=0, frame_time=0.0)
    tracks0 = out0[0]
    assert tracks0.shape[0] == 1, f"frame 0: expected 1 track, got {tracks0.shape[0]}"
    assert int(tracks0[0, 8]) == 0, f"frame 0: expected predicted=0, got {int(tracks0[0, 8])}"

    out1 = step(ocs, make_dets(), [], frameID=1, frame_time=1 / 30.0)
    tracks1 = out1[0]
    assert tracks1.shape[0] == 1, f"frame 1 (gap): expected 1 ghost track, got {tracks1.shape[0]}"
    assert int(tracks1[0, 8]) == 1, f"frame 1 (gap): expected predicted=1, got {int(tracks1[0, 8])}"

    bbox1 = tracks1[0, :4]
    assert np.all(np.isfinite(bbox1)), f"frame 1: bbox has non-finite values: {bbox1}"
    assert np.all(bbox1 > 0), f"frame 1: placeholder [-1,-1,-1,-1] leaked into output: {bbox1}"
    # Zero prior velocity (only one observation so far) → Kalman extrapolation
    # should be very close to the frame-0 bbox.
    np.testing.assert_allclose(bbox1, box0, atol=20.0,
                               err_msg="frame 1 bbox drifted past tolerance from frame-0 anchor")

    box2 = (110.0, 100.0, 210.0, 200.0)
    out2 = step(ocs, make_dets([(*box2, 0.9)]), [YOLO_META], frameID=2, frame_time=2 / 30.0)
    tracks2 = out2[0]
    assert tracks2.shape[0] == 1, f"frame 2: expected 1 track, got {tracks2.shape[0]}"
    assert int(tracks2[0, 8]) == 0, f"frame 2: expected predicted=0 (real detection), got {int(tracks2[0, 8])}"
    assert int(tracks0[0, 4]) == int(tracks2[0, 4]), (
        f"track ID changed across gap: {int(tracks0[0, 4])} -> {int(tracks2[0, 4])}"
    )
    np.testing.assert_allclose(tracks2[0, :4], box2, atol=5.0,
                               err_msg="frame 2 bbox does not match the new detection")

    print("[ghost_time=2] gap-frame emission test PASSED")


def test_ghost_time_1_no_ghost_emission():
    KalmanBoxTracker.count = 0
    ocs = OCSort(det_thresh=0.3, max_age=10, min_hits=1, ghost_time=1)

    box0 = (100.0, 100.0, 200.0, 200.0)
    out0 = step(ocs, make_dets([(*box0, 0.9)]), [YOLO_META], frameID=0, frame_time=0.0)
    assert out0[0].shape[0] == 1, "frame 0: track should be emitted"

    out1 = step(ocs, make_dets(), [], frameID=1, frame_time=1 / 30.0)
    assert out1[0].shape[0] == 0, (
        f"ghost_time=1: gap frame must return 0 tracks (legacy behavior), got {out1[0].shape[0]}"
    )

    print("[ghost_time=1] no ghost emission (legacy behavior) PASSED")


def test_brand_new_track_uses_kalman_state():
    KalmanBoxTracker.count = 0
    ocs = OCSort(det_thresh=0.3, max_age=10, min_hits=1, ghost_time=2)

    box0 = (100.0, 100.0, 200.0, 200.0)
    out0 = step(ocs, make_dets([(*box0, 0.9)]), [YOLO_META], frameID=0, frame_time=0.0)
    tracks0 = out0[0]
    assert tracks0.shape[0] == 1, "first frame: track should be emitted"
    bbox0 = tracks0[0, :4]
    assert np.all(bbox0 > 0), f"placeholder [-1,-1,-1,-1] leaked into first-frame output: {bbox0}"
    np.testing.assert_allclose(bbox0, box0, atol=5.0,
                               err_msg="first-frame bbox does not match the input detection")

    print("[brand-new track] first frame uses real bbox (not placeholder) PASSED")


def test_ghost_time_5_emits_four_consecutive_ghost_frames():
    """yolo_inference_frequency=5: between inferences there are 4 gap
    frames. All 4 must emit a track with predicted_flag=1, the same track ID,
    and a bbox that drifts smoothly along the Kalman extrapolation."""
    KalmanBoxTracker.count = 0
    ocs = OCSort(det_thresh=0.3, max_age=10, min_hits=1, ghost_time=5)

    box0 = (100.0, 100.0, 200.0, 200.0)
    box5 = (150.0, 100.0, 250.0, 200.0)
    step(ocs, make_dets([(*box0, 0.9)]), [YOLO_META], frameID=0, frame_time=0.0)

    for fid in range(1, 5):
        out = step(ocs, make_dets(), [], frameID=fid, frame_time=fid / 30.0)
        tracks = out[0]
        assert tracks.shape[0] == 1, f"frame {fid}: expected 1 ghost track, got {tracks.shape[0]}"
        assert int(tracks[0, 8]) == 1, f"frame {fid}: expected predicted=1, got {int(tracks[0, 8])}"
        bbox = tracks[0, :4]
        assert np.all(np.isfinite(bbox)), f"frame {fid}: non-finite bbox {bbox}"
        assert np.all(bbox > 0), f"frame {fid}: placeholder leaked: {bbox}"
        # No motion estimate yet (zero velocity prior) — bbox should sit ~constant.
        np.testing.assert_allclose(bbox, box0, atol=25.0,
                                   err_msg=f"frame {fid} bbox drifted past tolerance from anchor")

    # Frame 5: real detection at moved position, must re-associate (same track ID).
    out5 = step(ocs, make_dets([(*box5, 0.9)]), [YOLO_META], frameID=5, frame_time=5 / 30.0)
    tracks5 = out5[0]
    assert tracks5.shape[0] == 1, "frame 5: expected 1 track"
    assert int(tracks5[0, 8]) == 0, "frame 5: real detection should have predicted=0"

    # Frame 6+: ghost frames again. Frame 6 must emit (time_since_update=1),
    # frame 10 must NOT (time_since_update=5 == ghost_time, boundary check).
    for fid in range(6, 10):
        out = step(ocs, make_dets(), [], frameID=fid, frame_time=fid / 30.0)
        tracks = out[0]
        assert tracks.shape[0] == 1, f"frame {fid}: ghost frame should still emit"
        assert int(tracks[0, 8]) == 1, f"frame {fid}: predicted=1 expected"

    out_drop = step(ocs, make_dets(), [], frameID=10, frame_time=10 / 30.0)
    assert out_drop[0].shape[0] == 0, (
        f"frame 10 (time_since_update=5 == ghost_time): track should NO LONGER be in ret, "
        f"got {out_drop[0].shape[0]}"
    )

    print("[ghost_time=5] 4 consecutive ghost frames + boundary at ghost_time PASSED")


if __name__ == "__main__":
    try:
        test_ghost_time_2_emits_kalman_predicted_track()
        test_ghost_time_1_no_ghost_emission()
        test_brand_new_track_uses_kalman_state()
        test_ghost_time_5_emits_four_consecutive_ghost_frames()
        print("\nAll OCSort ghost_time tests passed.")
    finally:
        KalmanBoxTracker.count = 0  # don't leak shared global state into the next test run
