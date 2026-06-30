#!/usr/bin/env python3
"""
Cross-validate ReID aggregator events against their chain members.

For each ReID aggregator event, reads the CSV row and JSON files for both
the aggregator and its member tracks, then compares computed values against
the documented values. Reports per-chain pass/fail for each check category.
"""

import argparse
import json
import math
import os
import sys
from collections import Counter

import numpy as np
import pandas as pd


def load_json(json_dir, object_id):
    """Load JSON file for a given object ID. Returns dict or None."""
    path = os.path.join(json_dir, f"{int(object_id)}.json")
    if not os.path.exists(path):
        return None
    with open(path, 'r') as f:
        return json.load(f)


def get_member_ids(agg_json):
    """Extract unique member track IDs from aggregator JSON."""
    ph = agg_json.get('path_history', {})
    part_ids = ph.get('reid_frame_part_ids', [])
    return sorted(set(int(x) for x in part_ids if x))


def validate_chain(chain_id, agg_row, agg_json, member_rows, member_jsons,
                    csv_df, json_dir):
    """Validate one ReID chain. Returns dict of {check_name: (pass, detail)}."""
    results = {}
    ph = agg_json.get('path_history', {}) if agg_json else {}
    trails = ph.get('reid_chain_trails', [])
    member_ids = get_member_ids(agg_json) if agg_json else []
    agg_id = int(agg_row['Object ID'])

    # ── a) Structural integrity ──
    missing_csv = [m for m in member_ids if m not in member_rows]
    missing_json = [m for m in member_ids if m not in member_jsons]
    results['struct_members_in_csv'] = (
        len(missing_csv) == 0,
        f"missing: {missing_csv}" if missing_csv else f"{len(member_ids)} members OK"
    )
    results['struct_members_have_json'] = (
        len(missing_json) == 0,
        f"missing: {missing_json}" if missing_json else f"{len(member_ids)} JSONs OK"
    )

    # Check member reid_chain_id matches
    chain_mismatch = []
    for mid, mj in member_jsons.items():
        m_chain = mj.get('path_history', {}).get('reid_chain_id')
        if m_chain is not None and int(m_chain) != int(chain_id):
            chain_mismatch.append((mid, m_chain))
    results['struct_chain_id_match'] = (
        len(chain_mismatch) == 0,
        f"mismatches: {chain_mismatch}" if chain_mismatch else "all match"
    )

    # ── b) pathLength ──
    # The aggregator's pathLength = initial track's path + all member paths.
    # The initial track (Object ID = chain_id) has ReID Chain = NaN in CSV
    # because its row was written before the chain was formed.
    init_row = csv_df[csv_df['Object ID'] == chain_id]
    init_path = float(init_row.iloc[0]['pathLength']) if not init_row.empty else 0
    if member_rows:
        member_path_sum = sum(float(mr.get('pathLength', 0)) for mr in member_rows.values())
        expected_path = init_path + member_path_sum
        actual_path = float(agg_row['pathLength'])
        pct_err = abs(actual_path - expected_path) / max(expected_path, 1) * 100
        results['pathLength'] = (
            pct_err < 2,
            f"init={init_path:.0f}+members={member_path_sum:.0f}={expected_path:.0f} actual={actual_path:.0f} err={pct_err:.1f}%"
        )
    else:
        # Only initial track
        actual_path = float(agg_row['pathLength'])
        pct_err = abs(actual_path - init_path) / max(init_path, 1) * 100
        results['pathLength'] = (
            pct_err < 2,
            f"init={init_path:.0f} actual={actual_path:.0f} err={pct_err:.1f}%"
        )

    # ── c) lifeTime ──
    if member_rows:
        member_start_frames = []
        member_end_frames = []
        for mid, mr in sorted(member_rows.items()):
            sf = mr.get('Start Frame')
            ef = mr.get('End Frame')
            if pd.notna(sf):
                member_start_frames.append(float(sf))
            if pd.notna(ef):
                member_end_frames.append(float(ef))

        agg_lifetime = float(agg_row['lifeTime'])
        # Compare member-based lifeTime range consistency
        if member_start_frames and member_end_frames:
            agg_sf = float(agg_row.get('Start Frame', 0))
            agg_ef = float(agg_row.get('End Frame', 0))
            min_msf = min(member_start_frames)
            max_mef = max(member_end_frames)
            # Aggregator should span at least from earliest member start to latest member end
            frame_ok = agg_sf <= min_msf + 5 and agg_ef >= max_mef - 5
            results['lifeTime_frame_range'] = (
                frame_ok,
                f"agg=[{agg_sf:.0f},{agg_ef:.0f}] members=[{min_msf:.0f},{max_mef:.0f}]"
            )
        else:
            results['lifeTime_frame_range'] = (False, "no member frame data")
    else:
        results['lifeTime_frame_range'] = (False, "no member rows")

    # ── d) Class votes ──
    if member_jsons:
        all_votes = Counter()
        for mid, mj in sorted(member_jsons.items()):
            classes = mj.get('path_history', {}).get('class', [])
            if classes:
                all_votes.update(classes)
        if all_votes:
            expected_cls = all_votes.most_common(1)[0][0]
            expected_conf = all_votes[expected_cls] / sum(all_votes.values())
            actual_cls = agg_row['Predicted Class']
            actual_conf = float(agg_row.get('Class Confidence', 0))
            cls_match = str(expected_cls) == str(actual_cls)
            conf_close = abs(actual_conf - expected_conf) < 0.15
            results['class_majority'] = (
                cls_match,
                f"expected={expected_cls} actual={actual_cls}"
            )
            results['class_confidence'] = (
                conf_close,
                f"expected={expected_conf:.3f} actual={actual_conf:.3f}"
            )
        else:
            results['class_majority'] = (True, "no class data (OK)")
            results['class_confidence'] = (True, "no class data (OK)")
    else:
        results['class_majority'] = (False, "no member JSONs")
        results['class_confidence'] = (False, "no member JSONs")

    # ── e) Spatial consistency ──
    if member_jsons and member_rows:
        # Find earliest and latest members by Start Frame
        sorted_members = sorted(member_rows.items(),
                                key=lambda x: float(x[1].get('Start Frame', 0)))
        if sorted_members:
            latest = sorted_members[-1][1]
            # startLocation: aggregator's start comes from the INITIAL track
            # (chain_id), not from chain members
            init_row_e = csv_df[csv_df['Object ID'] == chain_id]
            if not init_row_e.empty:
                ir = init_row_e.iloc[0]
                exp_sx = float(ir.get('startLocationX', 0))
                exp_sy = float(ir.get('startLocationY', 0))
            else:
                earliest = sorted_members[0][1]
                exp_sx = float(earliest.get('startLocationX', 0))
                exp_sy = float(earliest.get('startLocationY', 0))
            act_sx = float(agg_row.get('startLocationX', 0))
            act_sy = float(agg_row.get('startLocationY', 0))
            start_dist = math.sqrt((act_sx - exp_sx)**2 + (act_sy - exp_sy)**2)
            results['spatial_start'] = (
                start_dist < 50,
                f"expected=({exp_sx:.1f},{exp_sy:.1f}) actual=({act_sx:.1f},{act_sy:.1f}) dist={start_dist:.1f}"
            )
            # endLocation from latest member
            exp_ex = float(latest.get('endLocationX', 0))
            exp_ey = float(latest.get('endLocationY', 0))
            act_ex = float(agg_row.get('endLocationX', 0))
            act_ey = float(agg_row.get('endLocationY', 0))
            end_dist = math.sqrt((act_ex - exp_ex)**2 + (act_ey - exp_ey)**2)
            results['spatial_end'] = (
                end_dist < 20,
                f"expected=({exp_ex:.1f},{exp_ey:.1f}) actual=({act_ex:.1f},{act_ey:.1f}) dist={end_dist:.1f}"
            )
            # cX/cY should be midpoint
            exp_cx = (act_sx + act_ex) / 2
            exp_cy = (act_sy + act_ey) / 2
            act_cx = float(agg_row.get('cX', 0))
            act_cy = float(agg_row.get('cY', 0))
            cx_ok = abs(act_cx - exp_cx) < 1 and abs(act_cy - exp_cy) < 1
            results['spatial_center'] = (
                cx_ok,
                f"expected=({exp_cx:.1f},{exp_cy:.1f}) actual=({act_cx:.1f},{act_cy:.1f})"
            )
    else:
        results['spatial_start'] = (False, "no member data")
        results['spatial_end'] = (False, "no member data")
        results['spatial_center'] = (False, "no member data")

    # ── f) absVelocity ──
    act_sx = float(agg_row.get('startLocationX', 0))
    act_sy = float(agg_row.get('startLocationY', 0))
    act_ex = float(agg_row.get('endLocationX', 0))
    act_ey = float(agg_row.get('endLocationY', 0))
    agg_lt = float(agg_row.get('lifeTime', 0))
    _dx = act_ex - act_sx
    _dy = act_ey - act_sy
    _disp = math.sqrt(_dx**2 + _dy**2)
    exp_vel = round(_disp / agg_lt, 1) if agg_lt > 0 else 0
    act_vel = float(agg_row.get('absVelocity', 0))
    vel_ok = abs(act_vel - exp_vel) < max(1.0, exp_vel * 0.05)
    results['absVelocity'] = (
        vel_ok,
        f"expected={exp_vel:.1f} actual={act_vel:.1f}"
    )

    # ── g) pathAngle ──
    exp_angle = round(math.atan2(_dy, _dx), 3) if (_dx != 0 or _dy != 0) else 0.0
    act_angle = float(agg_row.get('pathAngle', 0))
    angle_ok = abs(act_angle - exp_angle) < 0.01
    results['pathAngle'] = (
        angle_ok,
        f"expected={exp_angle:.3f} actual={act_angle:.3f}"
    )

    # ── h) Motion Polarity ──
    act_path = float(agg_row.get('pathLength', 0))
    if act_path > 1e-6:
        exp_pol = round(min(max(_disp / act_path, 0.0), 1.0), 2)
    else:
        exp_pol = 0.0
    act_pol = float(agg_row.get('Motion Polarity', 0))
    pol_ok = abs(act_pol - exp_pol) < 0.05
    results['motion_polarity'] = (
        pol_ok,
        f"expected={exp_pol:.2f} actual={act_pol:.2f}"
    )

    # ── i) Trail data ──
    if trails:
        # path_length should be monotonically increasing (cumulative)
        # Exclude trailing 0 entries (active segment placeholder)
        trail_pls = [t.get('path_length', 0) for t in trails]
        trail_pls_pos = [p for p in trail_pls if p > 0]
        mono_ok = all(trail_pls_pos[i] <= trail_pls_pos[i+1] for i in range(len(trail_pls_pos)-1)) if len(trail_pls_pos) > 1 else True
        results['trail_path_monotonic'] = (
            mono_ok,
            f"path_lengths={trail_pls}" + (" (trailing 0 excluded)" if trail_pls and trail_pls[-1] == 0 else "")
        )
        # similarities in [0, 1]
        sims = [t.get('similarity', 0) for t in trails]
        sim_ok = all(0 <= s <= 1 for s in sims)
        results['trail_similarity_range'] = (
            sim_ok,
            f"similarities={sims}"
        )
        # gap_seconds >= 0
        gaps = [t.get('gap_seconds', 0) for t in trails]
        gap_ok = all(g >= 0 for g in gaps)
        results['trail_gap_nonneg'] = (
            gap_ok,
            f"gaps={gaps}"
        )
        # Trail count: trails = members + 1 (initial track trail + one per
        # member link + trailing active-segment placeholder with path_length=0)
        n_trails = len(trails)
        n_members = len(member_ids)
        count_ok = n_trails == n_members + 1 or n_trails == n_members
        results['trail_count'] = (
            count_ok,
            f"trails={n_trails} members={n_members}"
        )
    else:
        results['trail_path_monotonic'] = (False, "no trails")
        results['trail_similarity_range'] = (False, "no trails")
        results['trail_gap_nonneg'] = (False, "no trails")
        results['trail_count'] = (False, "no trails")

    # ── j) Additional features ──
    # vX, vY
    exp_vx = round(_dx / agg_lt) if agg_lt > 0 else 0
    exp_vy = round(_dy / agg_lt) if agg_lt > 0 else 0
    act_vx = float(agg_row.get('vX', 0))
    act_vy = float(agg_row.get('vY', 0))
    results['vX'] = (
        abs(act_vx - exp_vx) < 2,
        f"expected={exp_vx:.0f} actual={act_vx:.0f}"
    )
    results['vY'] = (
        abs(act_vy - exp_vy) < 2,
        f"expected={exp_vy:.0f} actual={act_vy:.0f}"
    )

    # 1/Velocity
    exp_inv_vel = int(1 / (exp_vel + 10) * 10000)
    act_inv_vel = float(agg_row.get('1/Velocity', 0))
    results['inv_velocity'] = (
        abs(act_inv_vel - exp_inv_vel) < 5,
        f"expected={exp_inv_vel} actual={act_inv_vel:.0f}"
    )

    return results


def main():
    parser = argparse.ArgumentParser(description="Validate ReID aggregator events against chain members")
    parser.add_argument('--sensor', type=int, default=0, help='Sensor ID to validate')
    parser.add_argument('--base-path', type=str, default=None,
                        help='Base results path (reads basePath.txt if not given)')
    args = parser.parse_args()

    if args.base_path:
        base = args.base_path
    else:
        bp_file = os.path.join(os.path.dirname(__file__), 'basePath.txt')
        with open(bp_file) as f:
            base = f.read().strip()

    sensor_dir = os.path.join(base, 'outResults', 'realTime', f'sensor_{args.sensor}')
    data_dir = os.path.join(sensor_dir, 'Data')
    json_dir = os.path.join(sensor_dir, 'Events_History_Data')

    import display_utils
    df = display_utils.load_events_csv(data_dir, dtype={'User Class': 'string'})
    if df.empty:
        print(f"Events CSV not found in: {data_dir}")
        sys.exit(1)
    for col in ['pathLength', 'lifeTime', 'cX', 'cY', 'absVelocity', 'Score',
                'startLocationX', 'startLocationY', 'endLocationX', 'endLocationY',
                'pathAngle', 'vX', 'vY', '1/Velocity', 'Motion Polarity',
                'Start Frame', 'End Frame', 'Class Confidence',
                'xAngle', 'yAngle']:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0)

    # Filter to ended ReID aggregator events
    reid_df = df[(df.get('Is ReID Event', 0) == 1) & (df.get('Is ended event', 0) == 1)]
    if reid_df.empty:
        print("No ended ReID events found.")
        sys.exit(0)

    print(f"=== ReID Cross-Validation Report (sensor {args.sensor}) ===")
    print(f"Total events: {len(df)}, ReID ended events: {len(reid_df)}\n")

    # Collect all check names and results
    all_results = {}  # chain_id -> {check: (pass, detail)}
    check_names = set()

    for _, agg_row in reid_df.iterrows():
        agg_id = int(agg_row['Object ID'])
        chain_id = agg_row.get('ReID Chain', agg_id)
        if pd.isna(chain_id):
            chain_id = agg_id
        chain_id = int(chain_id)

        agg_json = load_json(json_dir, agg_id)
        if agg_json is None:
            all_results[agg_id] = {'struct_agg_json': (False, "aggregator JSON missing")}
            check_names.add('struct_agg_json')
            continue

        member_ids = get_member_ids(agg_json)

        # Load member CSV rows and JSONs
        member_rows = {}
        member_jsons = {}
        for mid in member_ids:
            m_csv = df[df['Object ID'] == mid]
            if not m_csv.empty:
                member_rows[mid] = m_csv.iloc[0]
            mj = load_json(json_dir, mid)
            if mj is not None:
                member_jsons[mid] = mj

        results = validate_chain(chain_id, agg_row, agg_json,
                                 member_rows, member_jsons, df, json_dir)
        all_results[agg_id] = results
        check_names.update(results.keys())

    # ── Summary ──
    check_names = sorted(check_names)
    summary = {c: {'pass': 0, 'fail': 0} for c in check_names}
    for agg_id, results in all_results.items():
        for check in check_names:
            if check in results:
                if results[check][0]:
                    summary[check]['pass'] += 1
                else:
                    summary[check]['fail'] += 1

    print(f"{'Check':<30} {'Pass':>6} {'Fail':>6} {'Total':>6}")
    print("-" * 52)
    total_pass = 0
    total_fail = 0
    for check in check_names:
        p = summary[check]['pass']
        f = summary[check]['fail']
        total_pass += p
        total_fail += f
        mark = "  FAIL" if f > 0 else ""
        print(f"{check:<30} {p:>6} {f:>6} {p+f:>6}{mark}")
    print("-" * 52)
    print(f"{'TOTAL':<30} {total_pass:>6} {total_fail:>6} {total_pass+total_fail:>6}")
    print()

    # ── Failures detail ──
    failures = []
    for agg_id, results in sorted(all_results.items()):
        for check, (passed, detail) in sorted(results.items()):
            if not passed:
                failures.append((agg_id, check, detail))

    if failures:
        print(f"=== Failures ({len(failures)}) ===\n")
        for agg_id, check, detail in failures:
            print(f"  Aggregator {agg_id}: {check} — {detail}")
        print()
    else:
        print("All checks passed!\n")

    print(f"Chains validated: {len(all_results)}")
    print(f"Total checks: {total_pass + total_fail}, Passed: {total_pass}, Failed: {total_fail}")


if __name__ == '__main__':
    main()
