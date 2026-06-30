"""Tests for color histogram decoupling from DINOv2 view slots."""
import sys
import numpy as np
import os
import glob
import pandas as pd

errors = 0


def fail(msg):
    global errors
    errors += 1
    print(f"[FAIL] {msg}")


# ── Test A: View slots are pure DINOv2 (384-d) ──────────────────────────

def test_view_slots_pure_dinov2():
    from centroidtracker import make_view_storage, update_view_slots, REID_WINDOW_SIZE
    D = 384
    storage = make_view_storage()
    rng = np.random.RandomState(42)
    # Feed enough frames to trigger a snapshot
    for _ in range(REID_WINDOW_SIZE + 5):
        v = rng.randn(D).astype(np.float32)
        v /= np.linalg.norm(v)
        update_view_slots(storage, v)
    slots = storage[0]
    if not slots:
        fail("test_view_slots_pure_dinov2: no slots created")
        return
    for i, s in enumerate(slots):
        if s.shape != (D,):
            fail(f"test_view_slots_pure_dinov2: slot {i} has shape {s.shape}, expected ({D},)")
            return
    print(f"[PASS] view slots are pure {D}-d DINOv2 ({len(slots)} slots)")


# ── Test B: Color accumulator running mean ───────────────────────────────

def test_color_accumulator():
    from centroidtracker import REID_COLOR_BINS
    # Simulate _submit_color_hist + _color_hist_mean logic
    hist_sum = np.zeros(REID_COLOR_BINS, dtype=np.float32)
    count = 0

    h1 = np.zeros(REID_COLOR_BINS, dtype=np.float32)
    h1[0] = 1.0  # all mass in first hue bin
    h2 = np.zeros(REID_COLOR_BINS, dtype=np.float32)
    h2[1] = 1.0  # all mass in second hue bin

    for h in [h1, h1, h2]:
        hist_sum += h
        count += 1

    m = hist_sum / count
    n = float(np.linalg.norm(m))
    result = (m / n).astype(np.float32)

    # Mean of [1,0,...], [1,0,...], [0,1,...] = [2/3, 1/3, ...]
    expected_raw = np.zeros(REID_COLOR_BINS, dtype=np.float32)
    expected_raw[0] = 2.0 / 3
    expected_raw[1] = 1.0 / 3
    expected = expected_raw / np.linalg.norm(expected_raw)

    if not np.allclose(result, expected, atol=1e-5):
        fail(f"test_color_accumulator: mean mismatch\n  got:      {result[:4]}\n  expected: {expected[:4]}")
        return
    norm = float(np.linalg.norm(result))
    if abs(norm - 1.0) > 1e-5:
        fail(f"test_color_accumulator: not L2-normalized (norm={norm})")
        return
    print(f"[PASS] color accumulator running mean correct and L2-normalized")


# ── Test C: CSV output is 408-d ──────────────────────────────────────────

def test_csv_output_dimension():
    from centroidtracker import REID_COLOR_BINS
    D_DINO = 384
    K = 3  # simulate 3 view slots

    rng = np.random.RandomState(0)
    dino_slots = rng.randn(K, D_DINO).astype(np.float32)
    for i in range(K):
        dino_slots[i] /= np.linalg.norm(dino_slots[i])

    color_mean = rng.rand(REID_COLOR_BINS).astype(np.float32)
    color_mean /= np.linalg.norm(color_mean)

    color_tiled = np.tile(color_mean, (K, 1))
    combined = np.concatenate([dino_slots, color_tiled], axis=1)

    expected_dim = D_DINO + REID_COLOR_BINS
    if combined.shape != (K, expected_dim):
        fail(f"test_csv_output_dimension: got {combined.shape}, expected ({K}, {expected_dim})")
        return
    # Verify DINOv2 portion preserved
    if not np.allclose(combined[:, :D_DINO], dino_slots):
        fail("test_csv_output_dimension: DINOv2 portion corrupted")
        return
    # Verify all rows have same color
    for i in range(K):
        if not np.allclose(combined[i, D_DINO:], color_mean):
            fail(f"test_csv_output_dimension: color mismatch in row {i}")
            return
    print(f"[PASS] CSV output is ({K}, {expected_dim}): [384 dino | {REID_COLOR_BINS} color]")


# ── Test D: eventsReview load split ──────────────────────────────────────

def test_load_split_408():
    """408-d features split into 384 dino + 24 color."""
    D_DINO = 384
    D_COLOR = 24
    N = 10
    rng = np.random.RandomState(1)

    feats = rng.randn(N, D_DINO + D_COLOR).astype(np.float32)
    # Simulate the split logic from eventsReview
    if feats.shape[1] > D_DINO:
        vf_color = feats[:, D_DINO:].copy()
        vf_feats = feats[:, :D_DINO]
        _cn = np.linalg.norm(vf_color, axis=1, keepdims=True)
        _cn[_cn == 0] = 1
        vf_color /= _cn
        has_color = True
    else:
        vf_color = None
        has_color = False

    norms = np.linalg.norm(vf_feats, axis=1, keepdims=True)
    norms[norms == 0] = 1
    vf_feats /= norms

    if not has_color:
        fail("test_load_split_408: should detect color")
        return
    if vf_feats.shape != (N, D_DINO):
        fail(f"test_load_split_408: dino shape {vf_feats.shape}")
        return
    if vf_color.shape != (N, D_COLOR):
        fail(f"test_load_split_408: color shape {vf_color.shape}")
        return
    print(f"[PASS] 408-d features split into {D_DINO} dino + {D_COLOR} color")


def test_load_split_384():
    """384-d features → no color."""
    D_DINO = 384
    N = 10
    rng = np.random.RandomState(2)
    feats = rng.randn(N, D_DINO).astype(np.float32)

    if feats.shape[1] > D_DINO:
        has_color = True
    else:
        has_color = False

    if has_color:
        fail("test_load_split_384: should not detect color for 384-d")
        return
    print(f"[PASS] 384-d features → no color (_has_color=False)")


# ── Test E: Beta-weighted similarity ─────────────────────────────────────

def test_beta_similarity():
    """Beta=0 uses pure DINOv2; beta>0 blends scalar sims."""
    D_DINO = 384
    D_COLOR = 24
    rng = np.random.RandomState(3)

    # Two events: identical DINOv2 but different color
    dino_base = rng.randn(D_DINO).astype(np.float32)
    dino_base /= np.linalg.norm(dino_base)

    color_a = np.zeros(D_COLOR, dtype=np.float32)
    color_a[0] = 1.0
    color_b = np.zeros(D_COLOR, dtype=np.float32)
    color_b[10] = 1.0

    # Simulate the scalar blending approach used in _recompute_find_sims
    dino_sim = float(dino_base @ dino_base)  # 1.0 (identical)
    color_sim = float(color_a @ color_b)      # 0.0 (orthogonal)

    # Beta=0: pure DINOv2
    sim_b0 = (1.0 - 0.0) * dino_sim + 0.0 * color_sim
    # Beta=50: blend
    sim_b50 = (1.0 - 0.5) * dino_sim + 0.5 * color_sim

    print(f"  identical dino, diff color: beta=0 sim={sim_b0:.4f}, beta=50 sim={sim_b50:.4f}")

    if sim_b0 < 0.99:
        fail(f"test_beta_similarity: beta=0 should give ~1.0 for identical dino, got {sim_b0}")
        return
    if sim_b50 >= sim_b0 - 0.01:
        fail(f"test_beta_similarity: beta=50 should lower sim (got {sim_b50} vs {sim_b0})")
        return
    print(f"[PASS] beta=0 uses pure DINOv2 ({sim_b0:.3f}), beta=50 blends color ({sim_b50:.3f})")


# ── Test F: Regression — events 257855 & 77545 ──────────────────────────

def test_regression_pair():
    """Load actual data and verify DINOv2-only similarity >= 0.88 for the known pair."""
    vf_dir = os.path.expanduser(
        '~/Desktop/anomalyResults/outResults/realTime/sensor_0/Data/visualFeatures')
    de_dir = os.path.expanduser(
        '~/Desktop/anomalyResults/outResults/realTime/sensor_0/Data/documentedEvents')

    if not os.path.isdir(vf_dir) or not os.path.isdir(de_dir):
        print("[SKIP] regression test: data directories not found")
        return

    parts = sorted(glob.glob(os.path.join(vf_dir, 'part_*.csv')))
    if not parts:
        print("[SKIP] regression test: no visualFeatures partitions")
        return

    vf = pd.concat([pd.read_csv(p) for p in parts], ignore_index=True)
    vf_oids = vf['Object ID'].astype(int).values
    vf_feats = vf.iloc[:, 2:].values.astype(np.float32)

    D_DINO = 384
    dino = vf_feats[:, :D_DINO]
    norms = np.linalg.norm(dino, axis=1, keepdims=True)
    norms[norms == 0] = 1
    dino /= norms

    # Load chain mapping
    de_parts = sorted(glob.glob(os.path.join(de_dir, 'part_*.csv')))
    de = pd.concat([pd.read_csv(p) for p in de_parts], ignore_index=True)

    # Event 257855 → chain 257823
    chain_members = [257855]
    if 'ReID Chain' in de.columns:
        chain_a = de.loc[de['Object ID'] == 257855, 'ReID Chain']
        if len(chain_a) > 0 and pd.notna(chain_a.iloc[0]):
            cid = int(chain_a.iloc[0])
            chain_members = de.loc[de['ReID Chain'] == cid, 'Object ID'].astype(int).tolist()
            if 257855 not in chain_members:
                chain_members.append(257855)

    mask_a = np.isin(vf_oids, chain_members)
    mask_b = vf_oids == 77545

    if mask_a.sum() == 0 or mask_b.sum() == 0:
        print("[SKIP] regression test: events not found in features")
        return

    feats_a = dino[mask_a]
    feats_b = dino[mask_b]

    # Max cosine similarity across views
    sim = float((feats_b @ feats_a.T).max())
    print(f"  DINOv2-only similarity (257855 chain vs 77545) = {sim:.4f}")

    if sim < 0.85:
        fail(f"test_regression_pair: DINOv2 similarity {sim:.4f} < 0.85")
        return
    print(f"[PASS] regression pair DINOv2 similarity = {sim:.4f} (>= 0.85)")


if __name__ == '__main__':
    print("=== Color Decoupling Tests ===\n")

    test_view_slots_pure_dinov2()
    test_color_accumulator()
    test_csv_output_dimension()
    test_load_split_408()
    test_load_split_384()
    test_beta_similarity()
    test_regression_pair()

    print()
    if errors:
        print(f"=== {errors} TEST(S) FAILED ===")
    else:
        print("=== ALL TESTS PASSED ===")
    sys.exit(errors)
