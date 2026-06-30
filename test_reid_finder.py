#!/usr/bin/env python3
"""Independent verification of ReID Finder cluster logic."""
import numpy as np, pandas as pd
from collections import defaultdict

DATA_DIR = "/home/pp/Desktop/anomalyResults/outResults/realTime/sensor_0/Data/"
SIM_FLOOR, MIN_GAP, THRESHOLD = 0.90, 3.0, 0.93

def build_clusters(pair_a, pair_b, pair_sim, threshold):
    mask = pair_sim >= threshold
    adj = defaultdict(set)
    for a, b in zip(pair_a[mask], pair_b[mask]):
        adj[int(a)].add(int(b)); adj[int(b)].add(int(a))
    visited, clusters = set(), []
    for seed in adj:
        if seed in visited: continue
        comp, q = [], [seed]
        while q:
            n = q.pop()
            if n in visited: continue
            visited.add(n); comp.append(n)
            q.extend(adj[n] - visited)
        clusters.append(sorted(comp))
    clusters.sort(key=lambda c: (-len(c), c[0]))
    return clusters

def main():
    vf_df = pd.read_csv(DATA_DIR + "visualFeatures.csv")
    vf_oids = vf_df.iloc[:, 0].values.astype(np.int64)
    vf_feats = vf_df.iloc[:, 1:].values.astype(np.float32)
    norms = np.linalg.norm(vf_feats, axis=1, keepdims=True); norms[norms==0]=1; vf_feats /= norms
    vf_idx = {int(o): i for i, o in enumerate(vf_oids)}
    print(f"VF: {len(vf_oids)} rows")

    import display_utils
    de = display_utils.load_events_csv(DATA_DIR)
    de['eventDateTime'] = pd.to_datetime(de['dateTime'])
    mask = (de['Predicted Class'] == 'Human') & (de['start_polygon'] != 'All')
    grp = de.loc[mask]
    has_feat = np.array([int(o) in vf_idx for o in grp['Object ID'].values])
    grp = grp.loc[grp.index[has_feat]]
    print(f"Human/non-All with features: {len(grp)}")

    oids = grp['Object ID'].values.astype(np.int64)
    features = vf_feats[np.array([vf_idx[int(o)] for o in oids])]
    times = grp['eventDateTime'].values
    oid_to_time = {int(o): t for o, t in zip(oids, times)}

    n = len(oids)
    cos_sim = features @ features.T
    cos_sim[np.tril_indices(n)] = 0
    ii, jj = np.where(cos_sim >= SIM_FLOOR)
    sims = cos_sim[ii, jj].astype(np.float32)
    gaps = np.abs((times[ii] - times[jj]) / np.timedelta64(1, 'm')).astype(np.float32)
    keep = gaps >= MIN_GAP
    pair_a, pair_b, pair_sim = oids[ii[keep]], oids[jj[keep]], sims[keep]
    print(f"Cached pairs (sim>={SIM_FLOOR}, gap>={MIN_GAP}min): {len(pair_sim)}")

    clusters = build_clusters(pair_a, pair_b, pair_sim, THRESHOLD)
    print(f"\nClusters at {THRESHOLD}: {len(clusters)}")
    print(f"Sizes: {[len(c) for c in clusters]}\n")
    for i, cl in enumerate(clusters):
        ct = [oid_to_time[o] for o in cl if o in oid_to_time]
        span = (max(ct) - min(ct)) / np.timedelta64(1, 'm') if len(ct) >= 2 else 0
        print(f"  #{i+1}: {len(cl)} events, span {span:.0f}min, IDs: {cl[:8]}{'...' if len(cl)>8 else ''}")
        print(f"    filter_str: \"{' '.join(str(o) for o in cl)}\"")

if __name__ == '__main__':
    main()
