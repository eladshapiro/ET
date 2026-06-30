"""
Auto-label events using CLIP zero-shot classification.

Reads crop images from Images/<ObjectID>/*.png, classifies each event
as Background/Human/Vehicle using CLIP, and writes labels into
documentedEvents.csv (User Class column).

Usage:
    python autoLabel.py                           # auto-detect sensor
    python autoLabel.py --sensor-id 0             # explicit sensor
    python autoLabel.py --dry-run                 # preview without writing
    python autoLabel.py --confidence-threshold 0.7
    python autoLabel.py --sample-frames 10
    python autoLabel.py --model ViT-L-14          # stronger model
    python autoLabel.py --thermal                 # thermal-specific prompts
    python autoLabel.py --all                     # re-classify already-labeled events
"""

import argparse
import glob
import json
import os
import shutil
import sys

import numpy as np
import pandas as pd

# ─── Prompt sets ────────────────────────────────────────────────────────────────

VISIBLE_PROMPTS = {
    "Human": [
        "a surveillance camera image of a person",
        "a person walking",
    ],
    "Vehicle": [
        "a surveillance camera image of a vehicle",
        "a car or truck",
    ],
    "Background": [
        "an empty scene with no people or vehicles",
        "noise or shadow in a camera image",
    ],
}

THERMAL_PROMPTS = {
    "Human": [
        "a thermal infrared image of a person",
        "a bright human silhouette in a thermal camera image",
    ],
    "Vehicle": [
        "a thermal infrared image of a vehicle",
        "a bright car or truck in a thermal camera image",
    ],
    "Background": [
        "an empty thermal camera image with no people or vehicles",
        "thermal noise or shadow with no objects",
    ],
}

# Default head/tail margins (same as buildDatasets.py)
HEAD_MARGIN = 5
TAIL_MARGIN = 15


# ─── CLIP auto-labeler ─────────────────────────────────────────────────────────

class CLIPAutoLabeler:
    """Zero-shot image classifier using CLIP."""

    def __init__(self, model_name, pretrained, device, prompts,
                 human_override_threshold=0.0):
        import open_clip
        from PIL import Image  # noqa: F401 — ensure available

        self.device = device
        self.human_override_threshold = human_override_threshold
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(
            model_name, pretrained=pretrained
        )
        self.tokenizer = open_clip.get_tokenizer(model_name)
        self.model.to(device).eval()

        self.class_names = list(prompts.keys())
        self.text_features = self._encode_prompts(prompts)

    def _encode_prompts(self, prompts):
        """Average multiple text embeddings per class for robustness."""
        import torch

        all_class_features = []
        for cls in self.class_names:
            texts = prompts[cls]
            tokens = self.tokenizer(texts).to(self.device)
            with torch.no_grad():
                text_feats = self.model.encode_text(tokens)
                text_feats /= text_feats.norm(dim=-1, keepdim=True)
            # Average across prompts for this class
            avg_feat = text_feats.mean(dim=0)
            avg_feat /= avg_feat.norm()
            all_class_features.append(avg_feat)

        return torch.stack(all_class_features)  # (num_classes, dim)

    def classify_image(self, image_path):
        """Returns dict {class_name: probability} for one image."""
        import torch
        from PIL import Image

        image = self.preprocess(Image.open(image_path).convert("RGB")).unsqueeze(0)
        with torch.no_grad():
            img_features = self.model.encode_image(image.to(self.device))
            img_features /= img_features.norm(dim=-1, keepdim=True)
            similarity = (100.0 * img_features @ self.text_features.T).softmax(dim=-1)

        return {cls: similarity[0, i].item() for i, cls in enumerate(self.class_names)}

    def classify_event(self, image_paths, sample_n=5):
        """Classify an event by averaging CLIP scores across sampled frames."""
        sampled = self._sample_images(image_paths, sample_n)
        if not sampled:
            return None, 0.0

        all_probs = [self.classify_image(p) for p in sampled]
        avg_probs = {cls: np.mean([p[cls] for p in all_probs]) for cls in self.class_names}
        label = max(avg_probs, key=avg_probs.get)
        confidence = avg_probs[label]

        # Human overrides Vehicle when Human probability is high enough
        if (label != "Human"
                and "Human" in avg_probs
                and avg_probs["Human"] >= self.human_override_threshold):
            label = "Human"
            confidence = avg_probs["Human"]

        return label, confidence, avg_probs

    @staticmethod
    def _sample_images(image_paths, sample_n):
        """Sample N images evenly, skipping head/tail noise frames."""
        if not image_paths:
            return []

        n = len(image_paths)
        start = min(HEAD_MARGIN, n // 4)
        end = max(n - TAIL_MARGIN, n * 3 // 4)
        if end <= start:
            start, end = 0, n

        usable = image_paths[start:end]
        if not usable:
            usable = image_paths

        if len(usable) <= sample_n:
            return usable

        indices = np.linspace(0, len(usable) - 1, sample_n, dtype=int)
        return [usable[i] for i in indices]


# ─── Sensor discovery ──────────────────────────────────────────────────────────

def load_base_path():
    bp_file = os.path.join(os.path.dirname(os.path.abspath(__file__)), "basePath.txt")
    if not os.path.exists(bp_file):
        print(f"[ERROR] basePath.txt not found at {bp_file}")
        sys.exit(1)
    with open(bp_file) as f:
        return f.read().strip()


def discover_sensor(base_path, sensor_id=None):
    """Discover sensor directory. Same pattern as buildDatasets.py."""
    realtime_dir = os.path.join(base_path, "outResults", "realTime")

    available_sensors = sorted([
        int(d.name.split('_')[1])
        for d in os.scandir(realtime_dir)
        if d.is_dir() and d.name.startswith("sensor_") and d.name.split('_')[1].isdigit()
    ])

    if not available_sensors:
        print(f"[ERROR] No sensor_* folders found in {realtime_dir}")
        sys.exit(1)

    if sensor_id is not None:
        if sensor_id not in available_sensors:
            print(f"[ERROR] Sensor {sensor_id} not found. Available: {available_sensors}")
            sys.exit(1)
        sid = sensor_id
    elif len(available_sensors) == 1:
        sid = available_sensors[0]
        print(f"[INFO] Auto-selected sensor {sid}")
    else:
        print(f"Available sensors: {available_sensors}")
        while True:
            try:
                sid = int(input("Enter sensorID: ").strip())
                if sid in available_sensors:
                    break
                print(f"Sensor {sid} not found. Choose from {available_sensors}")
            except ValueError:
                print("Please enter a valid integer sensorID")

    sensor_dir = os.path.join(realtime_dir, f"sensor_{sid}")
    return sid, sensor_dir


def get_event_images(images_dir, object_id):
    """Return sorted list of image paths for an event."""
    event_dir = os.path.join(images_dir, str(object_id))
    if not os.path.isdir(event_dir):
        return []
    paths = (
        glob.glob(os.path.join(event_dir, "*.png")) +
        glob.glob(os.path.join(event_dir, "*.jpg")) +
        glob.glob(os.path.join(event_dir, "*.jpeg"))
    )
    return sorted(paths)


# ─── Main ───────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(
        description="Auto-label events using CLIP zero-shot classification"
    )
    p.add_argument("--sensor-id", type=int, default=None,
                   help="Sensor ID (auto-detected if omitted)")
    p.add_argument("--dry-run", action="store_true",
                   help="Preview labels without writing CSV")
    p.add_argument("--confidence-threshold", type=float, default=0.5,
                   help="Threshold below which events are flagged for review (default: 0.5)")
    p.add_argument("--sample-frames", type=int, default=5,
                   help="Number of frames to sample per event (default: 5)")
    p.add_argument("--model", type=str, default="ViT-B-32",
                   help="CLIP model name (default: ViT-B-32, try ViT-L-14 for accuracy)")
    p.add_argument("--pretrained", type=str, default="openai",
                   help="Pretrained weights (default: openai)")
    p.add_argument("--human-override-threshold", type=float, default=0.3,
                   help="If Human prob >= this, override Vehicle/Background (default: 0.3)")
    p.add_argument("--thermal", action="store_true",
                   help="Use thermal-specific prompts")
    p.add_argument("--all", action="store_true", dest="relabel_all",
                   help="Re-classify already-labeled events too")
    return p.parse_args()


def main():
    args = parse_args()

    # 1. Discover sensor
    base_path = load_base_path()
    sensor_id, sensor_dir = discover_sensor(base_path, args.sensor_id)
    data_dir = os.path.join(sensor_dir, "Data")
    images_dir = os.path.join(sensor_dir, "Images")

    import display_utils
    df, _al_part_paths, _al_part_sizes = display_utils.load_events_csv_partitioned(
        data_dir, dtype={"User Class": "string"})
    if df.empty:
        print(f"[ERROR] documentedEvents not found in: {data_dir}")
        sys.exit(1)

    if not os.path.isdir(images_dir):
        print(f"[ERROR] Images directory not found: {images_dir}")
        sys.exit(1)
    # Exclude re-ID events from auto-labeling
    if 'Is ReID Event' in df.columns:
        df = df[df['Is ReID Event'].fillna(0) != 1]
    print(f"[INFO] Loaded {len(df)} events from sensor_{sensor_id}")

    if args.relabel_all:
        df_todo = df
    else:
        df_todo = df[df["User Class"].isna()]

    if len(df_todo) == 0:
        print("[INFO] No unlabeled events found. Use --all to re-classify everything.")
        return

    print(f"[INFO] Events to classify: {len(df_todo)}")

    # 3. Check for images
    events_with_images = 0
    for _, row in df_todo.iterrows():
        oid = row["Object ID"]
        if get_event_images(images_dir, oid):
            events_with_images += 1
    print(f"[INFO] Events with images: {events_with_images}/{len(df_todo)}")

    if events_with_images == 0:
        print("[ERROR] No events have images. Run the pipeline first to collect crop images.")
        sys.exit(1)

    # 4. Initialize CLIP
    try:
        import torch
    except ImportError:
        print("[ERROR] PyTorch not installed. Install it first.")
        sys.exit(1)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[INFO] Device: {device}")

    prompts = THERMAL_PROMPTS if args.thermal else VISIBLE_PROMPTS
    print(f"[INFO] Loading CLIP model: {args.model} (pretrained={args.pretrained})...")
    print(f"[INFO] Human override threshold: {args.human_override_threshold}")
    labeler = CLIPAutoLabeler(args.model, args.pretrained, device, prompts,
                              human_override_threshold=args.human_override_threshold)
    print("[INFO] CLIP model loaded.")

    # 5. Classify events
    results = []  # (oid, label, confidence, probs_dict)
    skipped = 0

    for idx, (_, row) in enumerate(df_todo.iterrows()):
        oid = row["Object ID"]
        image_paths = get_event_images(images_dir, oid)

        if not image_paths:
            skipped += 1
            continue

        label, confidence, probs = labeler.classify_event(image_paths, args.sample_frames)
        results.append((oid, label, confidence, probs))

        status = "  LOW" if confidence < args.confidence_threshold else ""
        print(f"  [{idx + 1}/{len(df_todo)}] OID {oid:>6}: {label:<12} "
              f"(conf={confidence:.3f}){status}")

    # 6. Summary
    print(f"\n{'=' * 60}")
    print(f"Auto-Labeling Results for sensor_{sensor_id}:")
    print(f"  Total events:     {len(df)}")
    print(f"  Classified:       {len(results)}")
    print(f"  Skipped (no img): {skipped}")

    needs_review = sum(1 for _, _, c, _ in results if c < args.confidence_threshold)
    print(f"  Needs review:     {needs_review}  (confidence < {args.confidence_threshold})")

    # Distribution
    from collections import Counter
    dist = Counter(label for _, label, _, _ in results)
    dist_str = ", ".join(f"{k}={v}" for k, v in sorted(dist.items()))
    print(f"\n  Distribution: {dist_str}")

    # Agreement with Predicted Class
    if "Predicted Class" in df.columns:
        agree = 0
        total_compared = 0
        for oid, label, _, _ in results:
            pred = df.loc[df["Object ID"] == oid, "Predicted Class"].values
            if len(pred) > 0 and pd.notna(pred[0]):
                total_compared += 1
                if str(pred[0]) == label:
                    agree += 1
        if total_compared > 0:
            print(f"  Agreement with Predicted Class: {agree}/{total_compared} "
                  f"({100 * agree / total_compared:.0f}%)")

    if args.dry_run:
        print(f"\n[DRY RUN] No files modified.")
        return

    # 7. Backup first partition/CSV file
    _bak_src = _al_part_paths[0] if _al_part_paths else os.path.join(data_dir, "documentedEvents.csv")
    bak_path = _bak_src + ".bak"
    if os.path.exists(_bak_src):
        shutil.copy2(_bak_src, bak_path)
        print(f"\n[INFO] Backup saved: {bak_path}")

    # 8. Write labels into dataframe
    for oid, label, confidence, _ in results:
        df.loc[df["Object ID"] == oid, "User Class"] = label

    # Save back to partitions (or legacy single file)
    if '_partition_idx' in df.columns and len(_al_part_paths) > 1:
        changed_oids = {oid for oid, _, _, _ in results}
        changed_parts = set(df.loc[df['Object ID'].isin(changed_oids), '_partition_idx'].dropna().astype(int))
        save_df = df.drop(columns=['_partition_idx'], errors='ignore')
        for pidx in changed_parts:
            if pidx < len(_al_part_paths):
                part_df = save_df[df['_partition_idx'] == pidx]
                _tmp = _al_part_paths[pidx] + '.tmp'
                part_df.to_csv(_tmp, index=False)
                os.replace(_tmp, _al_part_paths[pidx])
        print(f"[INFO] Updated {len(changed_parts)} partition(s) in {data_dir}")
    else:
        save_df = df.drop(columns=['_partition_idx'], errors='ignore')
        fp = _al_part_paths[0] if _al_part_paths else os.path.join(data_dir, "documentedEvents.csv")
        save_df.to_csv(fp, index=False)
        print(f"[INFO] Updated {fp}")

    # 9. Save review CSV for low-confidence events
    review_rows = []
    for oid, label, confidence, probs in results:
        if confidence < args.confidence_threshold:
            review_rows.append({
                "Object ID": oid,
                "Auto Label": label,
                "Confidence": round(confidence, 4),
                **{f"{cls}_prob": round(probs[cls], 4) for cls in labeler.class_names},
            })

    if review_rows:
        review_path = os.path.join(data_dir, "autoLabel_review.csv")
        pd.DataFrame(review_rows).to_csv(review_path, index=False)
        print(f"[INFO] Review file saved: {review_path} ({len(review_rows)} events)")

    print("\n[DONE]")


if __name__ == "__main__":
    main()
