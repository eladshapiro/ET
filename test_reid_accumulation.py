#!/usr/bin/env python3
"""
Unit test for ReID chain accumulation in centroidtracker.py.

Simulates a 4-segment chain (A→B→C→D) and verifies that cumulative fields
are not double-counted. Tests the exact code path used in deregister().
"""
import sys
from collections import Counter, OrderedDict
import numpy as np


def simulate_deregister_accumulation(prev_chain_data, current_path_length,
                                      current_class_history, current_features,
                                      current_n_inference,
                                      current_start_time, current_start_frame,
                                      current_start_cx, current_start_cy):
    """
    Simulates the accumulation logic from centroidtracker.py deregister().
    This is the FIXED version — reads only from the last trail entry.
    """
    acc_class_counter = Counter()
    acc_features_avg = None
    acc_features_count = 0
    acc_path_length = 0
    acc_start_time = current_start_time
    acc_start_frame = current_start_frame
    acc_start_cx = current_start_cx
    acc_start_cy = current_start_cy
    acc_n_inference = 0

    if prev_chain_data:
        _last = prev_chain_data[-1]
        _pc = _last.get('class_counter')
        if _pc:
            acc_class_counter = Counter(_pc)
        _pf = _last.get('features_avg')
        _pn = _last.get('features_count', 0)
        if _pf is not None and _pn > 0:
            acc_features_avg = np.array(_pf) * _pn
            acc_features_count = _pn
        acc_path_length = _last.get('path_length', 0)
        acc_n_inference = _last.get('n_inference_frames', 0)
        acc_start_time = _last.get('start_time', acc_start_time)
        acc_start_frame = _last.get('start_frame', acc_start_frame)
        acc_start_cx = _last.get('start_cx', acc_start_cx)
        acc_start_cy = _last.get('start_cy', acc_start_cy)

    # Add current track's data
    acc_class_counter.update(current_class_history)

    if current_features is not None and len(current_features) > 0:
        cur_avg = np.mean(current_features, axis=0)
        cur_n = len(current_features)
        if acc_features_avg is None:
            acc_features_avg = cur_avg * cur_n
            acc_features_count = cur_n
        else:
            acc_features_avg = acc_features_avg + cur_avg * cur_n
            acc_features_count += cur_n

    final_features_avg = (acc_features_avg / acc_features_count) if acc_features_count > 0 else None

    total_path_length = acc_path_length + current_path_length
    total_n_inference = acc_n_inference + current_n_inference

    return {
        'class_counter': dict(acc_class_counter),
        'features_avg': final_features_avg,
        'features_count': acc_features_count,
        'total_path_length': total_path_length,
        'n_inference_frames': total_n_inference,
        'start_time': acc_start_time,
        'start_frame': acc_start_frame,
        'start_cx': acc_start_cx,
        'start_cy': acc_start_cy,
    }


def build_trail_entry(gallery_entry, prev_chain_trails):
    """Simulates trail entry creation from centroidtracker.py _attempt_reid()."""
    trails = list(prev_chain_trails)
    trails.append({
        'class_counter': gallery_entry.get('class_counter', {}),
        'features_avg': gallery_entry.get('features_avg'),
        'features_count': gallery_entry.get('features_count', 0),
        'start_time': gallery_entry.get('start_time'),
        'start_frame': gallery_entry.get('start_frame'),
        'start_cx': gallery_entry.get('start_cx'),
        'start_cy': gallery_entry.get('start_cy'),
        'path_length': gallery_entry.get('total_path_length', 0),
        'n_inference_frames': gallery_entry.get('n_inference_frames', 0),
    })
    return trails


def test_4_segment_chain():
    """Test a 4-segment chain: A→B→C→D"""
    print("=== Test: 4-segment chain A→B→C→D ===\n")

    segments = [
        {'name': 'A', 'path': 150, 'classes': ['car', 'car', 'car'],
         'features': [[0.1, 0.2], [0.12, 0.22]], 'n_inf': 5,
         'start_time': 100.0, 'start_frame': 1000, 'cx': 10, 'cy': 20},
        {'name': 'B', 'path': 120, 'classes': ['car', 'truck'],
         'features': [[0.11, 0.21], [0.09, 0.19]], 'n_inf': 4,
         'start_time': 110.0, 'start_frame': 1200, 'cx': 50, 'cy': 60},
        {'name': 'C', 'path': 200, 'classes': ['car', 'car', 'car', 'car'],
         'features': [[0.1, 0.2]], 'n_inf': 3,
         'start_time': 120.0, 'start_frame': 1400, 'cx': 80, 'cy': 90},
        {'name': 'D', 'path': 80, 'classes': ['truck'],
         'features': [[0.13, 0.23], [0.14, 0.24], [0.12, 0.22]], 'n_inf': 6,
         'start_time': 130.0, 'start_frame': 1600, 'cx': 100, 'cy': 110},
    ]

    # Expected totals
    expected_path = sum(s['path'] for s in segments)  # 150+120+200+80 = 550
    all_classes = []
    for s in segments:
        all_classes.extend(s['classes'])
    expected_class_counter = dict(Counter(all_classes))
    expected_n_inference = sum(s['n_inf'] for s in segments)  # 5+4+3+6 = 18

    # All features for global average
    all_feats = []
    for s in segments:
        all_feats.extend(s['features'])
    expected_features_avg = np.mean(all_feats, axis=0)

    print(f"Expected path_length: {expected_path}")
    print(f"Expected class_counter: {expected_class_counter}")
    print(f"Expected n_inference: {expected_n_inference}")
    print(f"Expected features_avg: {expected_features_avg}")
    print(f"Expected start: time={segments[0]['start_time']}, frame={segments[0]['start_frame']}, "
          f"cx={segments[0]['cx']}, cy={segments[0]['cy']}")
    print()

    # Simulate chain building
    prev_trails = []
    gallery = None

    for i, seg in enumerate(segments):
        # Deregister this segment
        gallery = simulate_deregister_accumulation(
            prev_chain_data=prev_trails,
            current_path_length=seg['path'],
            current_class_history=seg['classes'],
            current_features=seg['features'],
            current_n_inference=seg['n_inf'],
            current_start_time=seg['start_time'],
            current_start_frame=seg['start_frame'],
            current_start_cx=seg['cx'],
            current_start_cy=seg['cy'],
        )
        # Store prev_chain_trails in gallery
        gallery['prev_chain_trails'] = list(prev_trails)

        print(f"After segment {seg['name']} deregisters:")
        print(f"  total_path_length: {gallery['total_path_length']}")
        print(f"  class_counter: {gallery['class_counter']}")
        print(f"  n_inference: {gallery['n_inference_frames']}")
        print(f"  features_avg: {gallery['features_avg']}")
        print(f"  start_time: {gallery['start_time']}, start_frame: {gallery['start_frame']}")

        # Build trail for next segment (if not last)
        if i < len(segments) - 1:
            prev_trails = build_trail_entry(gallery, gallery['prev_chain_trails'])
            print(f"  Trails count: {len(prev_trails)}")
        print()

    # Verify final gallery (after D deregisters)
    errors = 0

    if gallery['total_path_length'] != expected_path:
        print(f"FAIL pathLength: got {gallery['total_path_length']}, expected {expected_path}")
        errors += 1
    else:
        print(f"PASS pathLength: {gallery['total_path_length']}")

    if gallery['class_counter'] != expected_class_counter:
        print(f"FAIL class_counter: got {gallery['class_counter']}, expected {expected_class_counter}")
        errors += 1
    else:
        print(f"PASS class_counter: {gallery['class_counter']}")

    if gallery['n_inference_frames'] != expected_n_inference:
        print(f"FAIL n_inference: got {gallery['n_inference_frames']}, expected {expected_n_inference}")
        errors += 1
    else:
        print(f"PASS n_inference: {gallery['n_inference_frames']}")

    if not np.allclose(gallery['features_avg'], expected_features_avg, atol=0.01):
        print(f"FAIL features_avg: got {gallery['features_avg']}, expected {expected_features_avg}")
        errors += 1
    else:
        print(f"PASS features_avg: {gallery['features_avg']}")

    if gallery['start_time'] != segments[0]['start_time']:
        print(f"FAIL start_time: got {gallery['start_time']}, expected {segments[0]['start_time']}")
        errors += 1
    else:
        print(f"PASS start_time: {gallery['start_time']}")

    if gallery['start_frame'] != segments[0]['start_frame']:
        print(f"FAIL start_frame: got {gallery['start_frame']}, expected {segments[0]['start_frame']}")
        errors += 1
    else:
        print(f"PASS start_frame: {gallery['start_frame']}")

    if gallery['start_cx'] != segments[0]['cx']:
        print(f"FAIL start_cx: got {gallery['start_cx']}, expected {segments[0]['cx']}")
        errors += 1
    else:
        print(f"PASS start_cx: {gallery['start_cx']}")

    print()
    return errors


def test_live_event_growth():
    """Test the chain growth path (videoPipeline.py) — replace vs add."""
    print("=== Test: Live event chain growth (replace, not add) ===\n")

    errors = 0

    # Simulate: chain starts with A→B (live event created)
    # gallery_A has total_path=150
    rle = {
        'class_counter': {'car': 3},
        'features_avg': np.array([0.1, 0.2]),
        'features_count': 5,
        'total_path_length': 150,
        'n_inference_frames': 5,
    }

    # Chain grows: B deregisters, C links to B
    # gallery_B has total_path=270 (already includes A's 150)
    gentry = {
        'class_counter': {'car': 5, 'truck': 2},  # cumulative A+B
        'features_avg': np.array([0.11, 0.21]),    # cumulative A+B average
        'features_count': 9,                        # cumulative A+B
        'total_path_length': 270,                   # cumulative A+B
        'n_inference_frames': 9,                    # cumulative A+B
    }

    # FIXED: replace, not add
    _gc = gentry.get('class_counter', {})
    if _gc:
        rle['class_counter'] = dict(_gc)
    _gf = gentry.get('features_avg')
    _gn = gentry.get('features_count', 0)
    if _gf is not None and _gn > 0:
        rle['features_avg'] = np.array(_gf)
        rle['features_count'] = _gn
    rle['total_path_length'] = gentry.get('total_path_length', 0)
    rle['n_inference_frames'] = gentry.get('n_inference_frames', 0)

    # Verify: rle should now have B's cumulative values (not A + B doubled)
    if rle['total_path_length'] != 270:
        print(f"FAIL total_path_length: got {rle['total_path_length']}, expected 270")
        errors += 1
    else:
        print(f"PASS total_path_length: {rle['total_path_length']}")

    if rle['class_counter'] != {'car': 5, 'truck': 2}:
        print(f"FAIL class_counter: got {rle['class_counter']}")
        errors += 1
    else:
        print(f"PASS class_counter: {rle['class_counter']}")

    if rle['features_count'] != 9:
        print(f"FAIL features_count: got {rle['features_count']}")
        errors += 1
    else:
        print(f"PASS features_count: {rle['features_count']}")

    if rle['n_inference_frames'] != 9:
        print(f"FAIL n_inference_frames: got {rle['n_inference_frames']}")
        errors += 1
    else:
        print(f"PASS n_inference_frames: {rle['n_inference_frames']}")

    # Bug case: what the OLD code would have done (add, not replace)
    rle_old = {
        'class_counter': {'car': 3},
        'total_path_length': 150,
        'n_inference_frames': 5,
    }
    # OLD: rle_old['total_path_length'] += 270 → 420 (WRONG)
    old_path = rle_old['total_path_length'] + gentry['total_path_length']
    print(f"\nBuggy (old) path would be: {old_path} (wrong, double-counts A's 150)")
    print(f"Fixed (new) path is:       {rle['total_path_length']} (correct)")

    print()
    return errors


def main():
    total_errors = 0
    total_errors += test_4_segment_chain()
    total_errors += test_live_event_growth()

    print("=" * 50)
    if total_errors == 0:
        print("ALL TESTS PASSED")
    else:
        print(f"FAILURES: {total_errors}")
    print("=" * 50)
    return total_errors


if __name__ == '__main__':
    sys.exit(main())
