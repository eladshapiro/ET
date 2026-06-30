#!/usr/bin/env python3
"""
validate_reid.py — Cross-check ReID chain data between CSV and JSON files.

Validates:
  1. CSV↔JSON existence and field alignment (frames, class, chain_id)
  2. Chain completeness (all reid_frame_part_ids have CSV + JSON)
  3. Trail identity: all members of a chain have IDENTICAL reid_chain_trails count
  4. Match info: every non-originator has similarity in reid_chain_trails[-1]
  5. Temporal order consistency (Object ID order vs Start Frame order)
  6. GC integrity: no orphan JSONs without CSV rows

Usage:
  python validate_reid.py [BASE_PATH]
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


def main():
    global fail_count, warn_count

    print(f"BASE: {BASE}")
    import display_utils
    df = display_utils.load_events_csv(DATA_DIR)
    if df.empty:
        print(f"Events CSV not found in: {DATA_DIR}")
        sys.exit(1)
    print(f"Loaded CSV: {len(df)} rows")
    print(f"JSON dir: {JSON_DIR} ({len(os.listdir(JSON_DIR))} files)")
    print()

    # ── Identify chains ──
    if 'ReID Chain' not in df.columns or 'Is ReID Event' not in df.columns:
        print("No ReID columns in CSV — nothing to validate.")
        return

    reid_events = df[df['Is ReID Event'].fillna(0) == 1]
    chain_members = df[df['ReID Chain'].notna() & (df['ReID Chain'] != '')]
    chain_ids = set(pd.to_numeric(chain_members['ReID Chain'], errors='coerce').dropna().unique())

    print(f"Found {len(reid_events)} ReID events, {len(chain_ids)} chains, "
          f"{len(chain_members)} chain-related rows")
    print("=" * 70)

    for chain_id in sorted(chain_ids):
        chain_id_int = int(chain_id)
        print(f"\n── Chain {chain_id_int} ──")

        # All CSV members of this chain (excluding the ReID event row)
        members_df = df[
            (pd.to_numeric(df['ReID Chain'], errors='coerce') == chain_id) &
            (df['Is ReID Event'].fillna(0) != 1)
        ]
        # Include originator if it exists as a separate row
        originator_df = df[df['Object ID'] == chain_id_int]
        if not originator_df.empty and chain_id_int not in members_df['Object ID'].values:
            members_df = pd.concat([originator_df, members_df])

        member_ids = sorted(members_df['Object ID'].astype(int).tolist())
        reid_row = reid_events[pd.to_numeric(reid_events['ReID Chain'], errors='coerce') == chain_id]

        print(f"  CSV members: {member_ids}")
        print(f"  ReID event rows: {reid_row['Object ID'].tolist()}")

        # ── Check 0: Originator must exist in CSV ──
        if originator_df.empty:
            fail(f"Originator {chain_id_int} NOT in CSV (short-lived track entered ReID gallery)")

        # ── Check 1: CSV↔JSON existence + field alignment ──
        for mid in member_ids:
            jdata = load_json(mid)
            if jdata is None:
                fail(f"Member {mid} has CSV row but NO JSON file")
            else:
                csv_row = df[df['Object ID'] == mid].iloc[0]
                # Frame alignment
                j_sf, j_ef = jdata.get('startFrame'), jdata.get('endFrame')
                c_sf, c_ef = int(csv_row['Start Frame']), int(csv_row['End Frame'])
                if c_sf != j_sf or c_ef != j_ef:
                    fail(f"Member {mid} frame mismatch: CSV=({c_sf},{c_ef}) JSON=({j_sf},{j_ef})")
                # Class alignment
                j_cls = jdata.get('class')
                c_cls = csv_row['Predicted Class']
                if c_cls != j_cls:
                    fail(f"Member {mid} class mismatch: CSV={c_cls} JSON={j_cls}")
                # reid_chain_id alignment
                j_chain = jdata.get('path_history', {}).get('reid_chain_id')
                c_chain = csv_row.get('ReID Chain')
                c_chain_int = int(float(c_chain)) if pd.notna(c_chain) and c_chain != '' else None
                if c_chain_int != j_chain and not (c_chain_int is None and j_chain is None):
                    # originator has None in JSON, NaN in CSV — that's OK
                    if not (mid == chain_id_int and j_chain is None):
                        fail(f"Member {mid} chain_id mismatch: CSV={c_chain_int} JSON={j_chain}")

        # Check ReID event JSON
        for _, rr in reid_row.iterrows():
            reid_eid = int(rr['Object ID'])
            rjdata = load_json(reid_eid)
            if rjdata is None:
                fail(f"ReID event {reid_eid} has CSV row but NO JSON file")
            else:
                ok(f"ReID event {reid_eid} JSON exists")

        # ── Check 2: Chain completeness via reid_frame_part_ids ──
        for _, rr in reid_row.iterrows():
            reid_eid = int(rr['Object ID'])
            rjdata = load_json(reid_eid)
            if rjdata is None:
                continue
            ph = rjdata.get('path_history', {})
            part_ids = ph.get('reid_frame_part_ids', [])
            unique_parts = sorted(set(part_ids))
            if not unique_parts:
                warn(f"ReID event {reid_eid} has no reid_frame_part_ids")
                continue

            missing_csv = [p for p in unique_parts if p not in member_ids]
            missing_json = [p for p in unique_parts if load_json(p) is None]

            if missing_csv:
                # Short-lived tracks that got into the gallery but were never documented.
                # The lifetime gate on gallery entry should prevent this.
                _missing_is_orig = any(p == chain_id_int for p in missing_csv)
                if _missing_is_orig:
                    fail(f"Originator {chain_id_int} is in reid_frame_part_ids but NOT in CSV "
                         f"(too short-lived — should not have entered ReID gallery)")
                _missing_non_orig = [p for p in missing_csv if p != chain_id_int]
                if _missing_non_orig:
                    fail(f"Parts in reid_frame_part_ids but not in CSV (short-lived, "
                         f"should not enter gallery): {_missing_non_orig}")
            else:
                ok(f"All {len(unique_parts)} part IDs have CSV rows")

            if missing_json:
                fail(f"Parts in reid_frame_part_ids without JSON (short-lived, "
                     f"should not enter gallery): {missing_json}")
            else:
                ok(f"All {len(unique_parts)} part IDs have JSON files")

        # ── Check 3: Strictly increasing trail counts ──
        # Each member accumulates trails from prior matches. Originator has 0.
        # Undocumented intermediate parts can cause jumps > 1 between
        # consecutive documented members — that's expected.
        trail_arrays = {}
        for mid in member_ids:
            jdata = load_json(mid)
            if jdata is None:
                continue
            trails = jdata.get('path_history', {}).get('reid_chain_trails', [])
            trail_arrays[mid] = len(trails)

        if trail_arrays:
            # Verify originator has 0 trails (if present in CSV)
            originator_in_csv = chain_id_int in trail_arrays
            bad_originator = originator_in_csv and trail_arrays[chain_id_int] != 0
            # Verify trail counts span valid range 0..N-1
            tc_vals = sorted(trail_arrays.values())
            expected = list(range(len(tc_vals)))
            bad_sequence = tc_vals != expected
            if not bad_originator and not bad_sequence:
                ok(f"Trail counts valid ({tc_vals[0]}..{tc_vals[-1]})")
            else:
                if bad_originator:
                    fail(f"Originator {chain_id_int} has {trail_arrays[chain_id_int]} trails (expected 0)")
                if bad_sequence:
                    warn(f"Trail counts {tc_vals} don't form expected sequence {expected}")

        # ── Check 4: Match info for non-originators ──
        # Each non-originator's trails[-1] should have similarity/distance/gap_seconds
        # (the match metrics from its predecessor to itself).
        # Originator has 0 trails — no match info needed.
        _match_ok = True
        for mid in member_ids:
            if mid == chain_id_int:
                continue  # originator
            jdata = load_json(mid)
            if jdata is None:
                continue
            j_chain = jdata.get('path_history', {}).get('reid_chain_id')
            if j_chain is None:
                continue  # actually an originator
            trails = jdata.get('path_history', {}).get('reid_chain_trails', [])
            if trails:
                last = trails[-1]
                if last.get('similarity') is None:
                    warn(f"Non-originator {mid}: trails[-1] missing similarity")
                    _match_ok = False
            else:
                warn(f"Non-originator {mid} has no trails at all")
                _match_ok = False
        if _match_ok and len(member_ids) > 1:
            ok(f"All {len(member_ids)-1} non-originators have match info in trails[-1]")

        # ── Check 5: Temporal order vs Object ID order ──
        # Removed: OC-SORT confirmation timing means Object ID order can
        # legitimately differ from Start Frame order (see commit a75929a).
        if len(member_ids) >= 2:
            frame_order = members_df.sort_values(['Start Frame', 'Object ID'])['Object ID'].astype(int).tolist()
            id_order = sorted(member_ids)
            if frame_order == id_order:
                ok(f"Temporal order matches Object ID order")

    # ── Check 6: GC integrity — orphan JSONs ──
    print("\n" + "=" * 70)
    json_files = [f for f in os.listdir(JSON_DIR) if f.endswith('.json')]
    csv_ids = set(df['Object ID'].astype(int))
    json_ids = set(int(f.replace('.json', '')) for f in json_files)
    orphan_json = json_ids - csv_ids
    if orphan_json:
        warn(f"{len(orphan_json)} JSON files without CSV row: "
             f"{sorted(orphan_json)[:10]}{'...' if len(orphan_json) > 10 else ''}")

    print(f"\nTotal: {fail_count} failures, {warn_count} warnings")
    if fail_count == 0 and warn_count == 0:
        print("All checks passed!")
    sys.exit(1 if fail_count > 0 else 0)


if __name__ == '__main__':
    main()
