"""
Surgical cleanup of ReID chain corruption from the orphan-path bug
(commit 2f409f4 regression — Background-classified chain parts deferred
after their chain already expired in the same frame, then leaked).

For each aggregator JSON whose `reid_frame_part_ids` references a part
not in the CSV, repair the chain:
  - If >=2 valid members remain, drop orphan entries from the parallel
    arrays (reid_frame_ids/scores/alerts/explanations/frame_part_ids)
    and drop the trailing orphan trail entries.
  - If only the originator remains, delete the aggregator entirely
    (CSV row + JSON file).

Also strips ReID Chain tags from members of chains that have no
aggregator row at all (validator's "chains without aggregator" warning).

Cleans accepted-match rows from reid_debug.csv that reference orphan
new_ids or chains marked for deletion.

Backups: documentedEvents.bak.surgical/, reid_debug.csv.bak.surgical,
and per-affected-aggregator JSON snapshots in
Events_History_Data.bak.surgical/.
"""
import os
import sys
import json
import glob
import pickle
import shutil
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import display_utils

RESULTS_DIR = "/home/pp/Desktop/anomalyResults/outResults/realTime"
SENSOR_ID = 0

SENSOR_DIR = os.path.join(RESULTS_DIR, f"sensor_{SENSOR_ID}")
DATA_DIR = os.path.join(SENSOR_DIR, "Data")
JSON_DIR = os.path.join(SENSOR_DIR, "Events_History_Data")
PART_DIR = os.path.join(DATA_DIR, "documentedEvents")
BACKUP_DIR = os.path.join(DATA_DIR, "documentedEvents.bak.surgical")
JSON_BACKUP_DIR = os.path.join(SENSOR_DIR, "Events_History_Data.bak.surgical")
REID_DEBUG = os.path.join(DATA_DIR, "reid_debug.csv")
REID_DEBUG_BAK = os.path.join(DATA_DIR, "reid_debug.csv.bak.surgical")


def backup():
    if not os.path.isdir(BACKUP_DIR):
        shutil.copytree(PART_DIR, BACKUP_DIR)
        print(f"[backup] {PART_DIR} -> {BACKUP_DIR}")
    else:
        print(f"[backup] {BACKUP_DIR} exists, leaving in place")
    if not os.path.isdir(JSON_BACKUP_DIR):
        os.makedirs(JSON_BACKUP_DIR)
        print(f"[backup] created {JSON_BACKUP_DIR}")
    if os.path.isfile(REID_DEBUG) and not os.path.isfile(REID_DEBUG_BAK):
        shutil.copy2(REID_DEBUG, REID_DEBUG_BAK)
        print(f"[backup] {REID_DEBUG} -> {REID_DEBUG_BAK}")


def backup_json_once(oid):
    src = os.path.join(JSON_DIR, f"{oid}.json")
    dst = os.path.join(JSON_BACKUP_DIR, f"{oid}.json")
    if os.path.isfile(src) and not os.path.isfile(dst):
        shutil.copy2(src, dst)


def load_all_partitions():
    parts = sorted(glob.glob(os.path.join(PART_DIR, "part_*.csv")))
    if not parts:
        raise SystemExit(f"No partitions found in {PART_DIR}")
    dfs = []
    for path in parts:
        df = pd.read_csv(path, dtype={'User Class': 'string'}, on_bad_lines='skip')
        dfs.append(df)
    return parts, pd.concat(dfs, ignore_index=True)


def main():
    backup()
    parts, df = load_all_partitions()
    if df.empty:
        print("No data loaded.")
        return 0

    print(f"[load] {len(parts)} partitions, {len(df)} rows")

    oid_set = set(df['Object ID'].dropna().astype(int))
    is_agg_full = df['Is ReID Event'].fillna(0).astype(int) == 1
    chain_int_full = pd.to_numeric(df['ReID Chain'], errors='coerce')

    agg_rows = df[is_agg_full]
    print(f"[scan] {int(is_agg_full.sum())} aggregator rows in CSV")

    chains_to_delete = set()                    # chain_id -> wipe agg
    chains_to_repair = []                       # list of (chain_id, agg_oid, orphans, json_path, jdata)

    for _, agg_row in agg_rows.iterrows():
        cid_val = agg_row['ReID Chain']
        if pd.isna(cid_val) or cid_val == '':
            continue
        chain_id = int(float(cid_val))
        agg_oid = int(agg_row['Object ID'])

        json_path = os.path.join(JSON_DIR, f"{agg_oid}.json")
        if not os.path.isfile(json_path):
            print(f"[scan] WARN: aggregator {agg_oid} (chain {chain_id}): JSON missing")
            continue

        try:
            with open(json_path) as f:
                jdata = json.load(f)
        except Exception as e:
            print(f"[scan] ERR reading {json_path}: {e}")
            continue

        ph = jdata.get('path_history', {})
        parts_list = ph.get('reid_frame_part_ids', [])
        if not parts_list:
            continue

        unique_parts = {int(p) for p in parts_list if p}
        orphans = unique_parts - oid_set
        if not orphans:
            continue

        # Count valid members (rows with ReID Chain == chain_id, excluding agg, plus originator if in CSV)
        member_mask = (chain_int_full == chain_id) & (~is_agg_full)
        member_oids = set(df.loc[member_mask, 'Object ID'].dropna().astype(int))
        if chain_id in oid_set:
            member_oids.add(chain_id)
        valid_member_count = len(member_oids)

        if valid_member_count <= 1:
            chains_to_delete.add(chain_id)
            print(f"[scan] DELETE chain {chain_id} (agg {agg_oid}): "
                  f"{valid_member_count} valid members, orphans={sorted(orphans)}")
        else:
            chains_to_repair.append((chain_id, agg_oid, orphans, json_path, jdata))
            print(f"[scan] REPAIR chain {chain_id} (agg {agg_oid}): "
                  f"{valid_member_count} valid members, orphans={sorted(orphans)}")

    # Chains with no aggregator row in CSV.
    # Two sources, unioned:
    #   (a) members in CSV still tagged with this chain (need tag stripped)
    #   (b) accepted matches in reid_debug for this chain (need debug rows removed)
    member_chain_ids = set(chain_int_full.dropna().astype(int))
    agg_chain_ids = set(
        pd.to_numeric(agg_rows['ReID Chain'], errors='coerce').dropna().astype(int)
    )
    debug_chain_ids = set()
    if os.path.isfile(REID_DEBUG):
        try:
            _dbg_scan = pd.read_csv(REID_DEBUG, usecols=['decision', 'old_chain_id'])
            _accepted = _dbg_scan[_dbg_scan['decision'] == 'accepted']
            debug_chain_ids = set(
                pd.to_numeric(_accepted['old_chain_id'], errors='coerce').dropna().astype(int)
            )
        except Exception as e:
            print(f"[scan] WARN reading reid_debug for no_agg scan: {e}")
    no_agg_chains = (member_chain_ids | debug_chain_ids) - agg_chain_ids
    if no_agg_chains:
        print(f"[scan] {len(no_agg_chains)} chains have no aggregator: {sorted(no_agg_chains)[:10]}{'...' if len(no_agg_chains) > 10 else ''}")

    # === REPAIR ===
    for chain_id, agg_oid, orphans, json_path, jdata in chains_to_repair:
        backup_json_once(agg_oid)

        ph = jdata['path_history']
        fids = list(ph.get('reid_frame_ids', []))
        scores = list(ph.get('reid_live_scores', []))
        alerts = list(ph.get('reid_live_alerts', []))
        expls = list(ph.get('reid_live_explanations', []))
        parts_list = list(ph.get('reid_frame_part_ids', []))
        trails = list(ph.get('reid_chain_trails', []))

        keep_idx = [i for i, p in enumerate(parts_list) if int(p) not in orphans]

        def _trim(arr):
            return [arr[i] for i in keep_idx] if arr and len(arr) == len(parts_list) else arr

        ph['reid_frame_ids'] = _trim(fids)
        ph['reid_live_scores'] = _trim(scores)
        ph['reid_live_alerts'] = _trim(alerts)
        ph['reid_live_explanations'] = _trim(expls)
        ph['reid_frame_part_ids'] = _trim(parts_list)

        # Trails: orphan trails are at the end (orphan part is always the last
        # active part of the chain). Drop trailing entries until trail count
        # equals valid member count.
        member_mask = (chain_int_full == chain_id) & (~is_agg_full)
        member_oids = set(df.loc[member_mask, 'Object ID'].dropna().astype(int))
        if chain_id in oid_set:
            member_oids.add(chain_id)
        target_trail_count = len(member_oids)
        if len(trails) > target_trail_count:
            ph['reid_chain_trails'] = trails[:target_trail_count]

        with open(json_path, 'w') as f:
            json.dump(jdata, f)

    print(f"[repair] {len(chains_to_repair)} chains repaired in JSON")

    # === DELETE: agg JSONs for chains_to_delete ===
    deleted_agg_oids = set()
    for chain_id in chains_to_delete:
        sub = agg_rows[
            pd.to_numeric(agg_rows['ReID Chain'], errors='coerce').fillna(-1).astype(int) == chain_id
        ]
        if sub.empty:
            continue
        agg_oid = int(sub.iloc[0]['Object ID'])
        deleted_agg_oids.add(agg_oid)
        backup_json_once(agg_oid)
        json_path = os.path.join(JSON_DIR, f"{agg_oid}.json")
        if os.path.isfile(json_path):
            os.remove(json_path)
    print(f"[delete] {len(deleted_agg_oids)} aggregator JSON files removed")

    # === REWRITE CSV PARTITIONS ===
    chains_to_clear_tags = chains_to_delete | no_agg_chains
    n_dropped_rows = 0
    n_cleared_tags = 0
    for path in parts:
        df_part = pd.read_csv(path, dtype={'User Class': 'string'}, on_bad_lines='skip')
        if df_part.empty:
            continue
        col_names = list(df_part.columns)

        is_agg_part = df_part['Is ReID Event'].fillna(0).astype(int) == 1
        oid_int = df_part['Object ID'].fillna(0).astype(int)
        drop_mask = is_agg_part & oid_int.isin(deleted_agg_oids)
        n_dropped_rows += int(drop_mask.sum())
        df_part = df_part.loc[~drop_mask].copy()

        if 'ReID Chain' in df_part.columns and chains_to_clear_tags:
            chain_int = pd.to_numeric(df_part['ReID Chain'], errors='coerce')
            clear_mask = chain_int.isin(chains_to_clear_tags)
            n_cleared_tags += int(clear_mask.sum())
            df_part.loc[clear_mask, 'ReID Chain'] = pd.NA

        rows = df_part.values.tolist()
        display_utils.write_single_partition(rows, col_names, path, sort_by_datetime=True)

    print(f"[csv] dropped {n_dropped_rows} agg rows, cleared {n_cleared_tags} ReID Chain tags")

    # === CLEAN reid_debug.csv ===
    if os.path.isfile(REID_DEBUG):
        try:
            dbg = pd.read_csv(REID_DEBUG)
            before = len(dbg)
            new_id_int = pd.to_numeric(dbg.get('new_id'), errors='coerce').fillna(0).astype(int)
            old_chain_int = pd.to_numeric(dbg.get('old_chain_id'), errors='coerce').fillna(0).astype(int)
            accepted = dbg['decision'] == 'accepted'
            drop_orphan = accepted & (~new_id_int.isin(oid_set))
            drop_dead_chain = accepted & old_chain_int.isin(chains_to_clear_tags)
            dbg = dbg.loc[~(drop_orphan | drop_dead_chain)]
            tmp = REID_DEBUG + '.tmp'
            dbg.to_csv(tmp, index=False)
            os.replace(tmp, REID_DEBUG)
            print(f"[reid_debug] removed {before - len(dbg)} rows ({before} -> {len(dbg)})")
        except Exception as e:
            print(f"[reid_debug] WARN: {e}")

    # === CLEAN proto plot score logs ===
    # Drop is_reid score entries whose event_id no longer matches a valid
    # aggregator row in the CSV. Covers both the aggregators we just deleted
    # and stale entries left behind by previous cleanups.
    parts2, df2 = load_all_partitions()
    valid_agg_oids = set(
        df2[df2['Is ReID Event'].fillna(0).astype(int) == 1]['Object ID'].astype(int)
    )
    score_log_files = sorted(glob.glob(os.path.join(DATA_DIR, "proto_score_log_*.pkl")))
    n_score_dropped = 0
    n_score_kept = 0
    for path in score_log_files:
        try:
            with open(path, 'rb') as f:
                rows = pickle.load(f) or []
        except Exception as e:
            print(f"[proto_plots] WARN reading {os.path.basename(path)}: {e}")
            continue
        kept = []
        for r in rows:
            if r.get('is_reid'):
                eid = r.get('event_id')
                cid = r.get('chain_id')
                if (eid is not None and int(eid) not in valid_agg_oids) \
                        or (cid is not None and int(cid) in chains_to_clear_tags):
                    n_score_dropped += 1
                    continue
            kept.append(r)
        n_score_kept += len(kept)
        if len(kept) != len(rows):
            tmp = path + '.tmp'
            with open(tmp, 'wb') as f:
                pickle.dump(kept, f)
            os.replace(tmp, path)
    print(f"[proto_plots] dropped {n_score_dropped} stale reid score entries "
          f"({n_score_kept} kept across {len(score_log_files)} files)")

    # === VERIFY ===
    print("\n[verify] running verify_all_sensors_once ...")
    from labelEventsHelper import verify_all_sensors_once
    issues = verify_all_sensors_once(RESULTS_DIR, verbose=True)
    total = sum(len(v) for v in issues.values()) if isinstance(issues, dict) else len(issues)
    print(f"\n[verify] total issues: {total}")
    return total


if __name__ == "__main__":
    sys.exit(0 if main() == 0 else 1)
