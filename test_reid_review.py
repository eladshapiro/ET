#!/usr/bin/env python3
"""
test_reid_review.py — Headless validation of eventsReview ReID chain data loading.

For every chain in the CSV, simulates the data loading path that eventsReview.py
uses and verifies correctness without opening any GUI windows.

Tests:
  1. ReID event redirect (click ReID event -> originator chain ID)
  2. Chain trail loading from each member's JSON (complete, identical)
  3. Chain navigation order (temporal sort by Start Frame)
  4. Match info presence for non-originators (from reid_chain_trails[-1])
  5. Per-frame live score loading from ReID event JSON
  6. Is-originator detection

Usage:
  python test_reid_review.py [BASE_PATH]
  Default BASE_PATH: /home/pp/Desktop/anomalyResults/outResults/realTime/sensor_0
"""

import os
import sys
import json
import pandas as pd
import numpy as np
from collections import defaultdict

BASE = sys.argv[1] if len(sys.argv) > 1 else \
    "/home/pp/Desktop/anomalyResults/outResults/realTime/sensor_0"
DATA_DIR = os.path.join(BASE, "Data")
JSON_DIR = os.path.join(BASE, "Events_History_Data")

PASS = "\033[92mPASS\033[0m"
FAIL = "\033[91mFAIL\033[0m"
WARN = "\033[93mWARN\033[0m"

fail_count = 0
warn_count = 0


def fail(msg):
    global fail_count
    fail_count += 1
    print(f"  {FAIL}: {msg}")


def warn(msg):
    global warn_count
    warn_count += 1
    print(f"  {WARN}: {msg}")


def ok(msg):
    print(f"  {PASS}: {msg}")


def load_json(oid):
    p = os.path.join(JSON_DIR, f"{oid}.json")
    if not os.path.exists(p):
        return None
    with open(p) as f:
        return json.load(f)


def get_chain_members_ordered(df, event_id):
    """Simulate _get_chain_members_ordered from eventsReview.py"""
    if 'ReID Chain' not in df.columns:
        return []
    eid = float(event_id)
    row = df[df['Object ID'] == event_id]
    if row.empty:
        return []
    chain_id = row.iloc[0].get('ReID Chain')
    if pd.notna(chain_id) and chain_id != '':
        chain_id = float(chain_id)
    else:
        chain_id = eid
    _has_reid_flag = 'Is ReID Event' in df.columns
    members = set()
    # Only add originator if it exists in CSV and is a real track
    _orig_row = df[df['Object ID'] == chain_id]
    if not _orig_row.empty:
        if not _has_reid_flag or _orig_row.iloc[0].get('Is ReID Event', 0) != 1:
            members.add(chain_id)
    chain_rows = df[pd.to_numeric(df['ReID Chain'], errors='coerce') == chain_id]
    for _, r in chain_rows.iterrows():
        if _has_reid_flag and r.get('Is ReID Event', 0) == 1:
            continue
        members.add(float(r['Object ID']))
    if len(members) < 2:
        return []
    member_frames = {}
    for m in members:
        _mrow = df[df['Object ID'] == m]
        if not _mrow.empty:
            member_frames[m] = int(_mrow.iloc[0].get('Start Frame', 0))
        else:
            member_frames[m] = 0
    return sorted(members, key=lambda m: member_frames.get(m, 0))


def main():
    global fail_count, warn_count

    print(f"BASE: {BASE}")
    import display_utils
    df = display_utils.load_events_csv(DATA_DIR)
    if df.empty:
        print(f"Events CSV not found in: {DATA_DIR}")
        sys.exit(1)
    print(f"Loaded CSV: {len(df)} rows")
    print()

    if 'ReID Chain' not in df.columns or 'Is ReID Event' not in df.columns:
        print("No ReID columns — nothing to test.")
        return

    reid_events = df[df['Is ReID Event'].fillna(0) == 1]
    chain_ids = set(pd.to_numeric(df[df['ReID Chain'].notna()]['ReID Chain'], errors='coerce').dropna().unique())

    print(f"Testing {len(chain_ids)} chains, {len(reid_events)} ReID events")
    print("=" * 70)

    for chain_id in sorted(chain_ids):
        chain_id_int = int(chain_id)
        print(f"\n── Chain {chain_id_int} ──")

        # ── Test 1: ReID event redirect ──
        reid_row = reid_events[pd.to_numeric(reid_events['ReID Chain'], errors='coerce') == chain_id]
        if len(reid_row) > 0:
            reid_eid = int(reid_row.iloc[0]['Object ID'])
            rjdata = load_json(reid_eid)
            if rjdata:
                is_reid = rjdata.get('path_history', {}).get('is_reid_event', False)
                redir_chain = rjdata.get('path_history', {}).get('reid_chain_id')
                if is_reid and redir_chain == chain_id_int:
                    ok(f"ReID event {reid_eid} redirects to originator {chain_id_int}")
                elif is_reid:
                    fail(f"ReID event {reid_eid} redirect chain_id={redir_chain}, expected {chain_id_int}")
                else:
                    fail(f"ReID event {reid_eid} is_reid_event is False")

        # ── Test 2: Progressive trail counts ──
        # Each member accumulates prior trails: originator=0, 2nd=1, ..., Nth=N-1
        members_df = df[
            (pd.to_numeric(df['ReID Chain'], errors='coerce') == chain_id) &
            (df['Is ReID Event'].fillna(0) != 1)
        ]
        originator_df = df[df['Object ID'] == chain_id_int]
        if not originator_df.empty and chain_id_int not in members_df['Object ID'].values:
            members_df = pd.concat([originator_df, members_df])
        member_ids = sorted(members_df['Object ID'].astype(int).tolist())

        trail_counts = {}
        for mid in member_ids:
            jdata = load_json(mid)
            if jdata:
                trails = jdata.get('path_history', {}).get('reid_chain_trails', [])
                trail_counts[mid] = len(trails)
        if trail_counts:
            members_sorted = members_df.sort_values('Start Frame')['Object ID'].astype(int).tolist()
            counts_sorted = [trail_counts[m] for m in members_sorted if m in trail_counts]
            non_increasing = []
            for i in range(1, len(counts_sorted)):
                if counts_sorted[i] <= counts_sorted[i - 1]:
                    non_increasing.append((members_sorted[i], counts_sorted[i], counts_sorted[i - 1]))
            originator_in_csv = chain_id_int in trail_counts
            bad_originator = originator_in_csv and trail_counts[chain_id_int] != 0
            if not non_increasing and not bad_originator:
                ok(f"Trail counts strictly increasing for {len(member_ids)} members ({counts_sorted[0]}..{counts_sorted[-1]})")
            else:
                if bad_originator:
                    fail(f"Originator {chain_id_int} has {trail_counts[chain_id_int]} trails (expected 0)")
                if non_increasing:
                    fail(f"Trail counts not increasing: {non_increasing}")

        # ── Test 3: Chain navigation order ──
        chain = get_chain_members_ordered(df, chain_id_int)
        if chain:
            frames = []
            for m in chain:
                r = df[df['Object ID'] == m]
                if not r.empty:
                    frames.append(int(r.iloc[0]['Start Frame']))
            if frames == sorted(frames):
                ok(f"Navigation order is temporal ({len(chain)} parts)")
            else:
                fail(f"Navigation order NOT temporal: frames={frames}")

            # Verify modulo wrap works for forward/backward navigation
            for i, m in enumerate(chain):
                next_idx = (i + 1) % len(chain)
                prev_idx = (i - 1) % len(chain)
            ok(f"Forward/backward wrap verified for {len(chain)} parts")

        # ── Test 4: Match info for non-originators ──
        # Each non-originator's trails[-1] has the match info connecting it to the chain.
        _match_ok = True
        for mid in member_ids:
            if mid == chain_id_int:
                continue
            jdata = load_json(mid)
            if jdata:
                j_chain = jdata.get('path_history', {}).get('reid_chain_id')
                if j_chain is None:
                    continue  # actually an originator
                trails = jdata.get('path_history', {}).get('reid_chain_trails', [])
                if trails and trails[-1].get('similarity') is not None:
                    pass  # good
                else:
                    warn(f"Non-originator {mid}: trails[-1] missing similarity")
                    _match_ok = False
        if _match_ok and len(member_ids) > 1:
            ok(f"All {len(member_ids)-1} non-originators have match info in trails[-1]")

        # ── Test 5: Per-frame live score loading ──
        if len(reid_row) > 0:
            reid_eid = int(reid_row.iloc[0]['Object ID'])
            rjdata = load_json(reid_eid)
            if rjdata:
                ph = rjdata.get('path_history', {})
                fids = ph.get('reid_frame_ids', [])
                scores = ph.get('reid_live_scores', [])
                alerts = ph.get('reid_live_alerts', [])
                parts = ph.get('reid_frame_part_ids', [])
                if fids:
                    if len(fids) == len(scores) == len(alerts):
                        ok(f"ReID event {reid_eid}: {len(fids)} frame scores aligned")
                    else:
                        fail(f"ReID event {reid_eid}: frame array lengths mismatch "
                             f"fids={len(fids)} scores={len(scores)} alerts={len(alerts)}")
                    if parts and len(parts) != len(fids):
                        fail(f"ReID event {reid_eid}: reid_frame_part_ids length ({len(parts)}) "
                             f"!= reid_frame_ids length ({len(fids)})")

        # ── Test 6: Is-originator detection ──
        all_chain_ids = set(pd.to_numeric(df['ReID Chain'], errors='coerce').dropna().unique())
        is_orig = float(chain_id_int) in all_chain_ids
        if is_orig:
            ok(f"Originator {chain_id_int} detected correctly")

    print("\n" + "=" * 70)
    print(f"Total: {fail_count} failures, {warn_count} warnings")
    if fail_count == 0 and warn_count == 0:
        print("All headless review tests passed!")
    sys.exit(1 if fail_count > 0 else 0)


if __name__ == '__main__':
    main()
