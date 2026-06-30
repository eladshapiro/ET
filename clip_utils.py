"""
Real-time CLIP zero-shot classifier for the ET video pipeline.

Each prompt is encoded as its own text embedding (no averaging).
The best-matching prompt wins, and its parent class is returned.
All prompts are auto-prefixed with "A surveillance camera image of"
(or "A surveillance thermal camera image of" for thermal sensors).

Modality selection: visible is the default. Pass ``force_modality="thermal"``
to lock the thermal prefix, or ``force_modality=None`` to re-enable the
legacy grayscale-first-frame auto-detect (which misfires on visible cameras
in low light and is therefore NOT recommended).
"""

import os
import warnings

# Must be set before importing open_clip / huggingface_hub
os.environ["HF_HUB_OFFLINE"] = "1"

import cv2
import numpy as np

_PREFIX = "A surveillance camera image of"
_PREFIX_THERMAL = "A surveillance thermal camera image of"


class CLIPClassifier:
    """Zero-shot image classifier using CLIP for real-time BGR crops."""

    def __init__(self, model_name='ViT-B-32', pretrained='openai',
                 device='cuda', prompts=None, force_modality='visible'):
        """
        Parameters
        ----------
        model_name : str
            open_clip model name (e.g. 'ViT-B-32').
        pretrained : str
            Pretrained weights identifier (e.g. 'openai').
        device : str
            'cuda' or 'cpu'.
        prompts : dict[str, list[str]]
            Class name -> list of text prompts. Each prompt becomes its own
            CLIP class internally and is mapped back to the parent class.
            A surveillance-camera prefix is auto-prepended.
        force_modality : {"visible", "thermal", None}
            Locks the prefix and disables grayscale auto-detect in
            ``adapt_to_frame``. Default "visible" — the auto-detect misfires
            on visible-light cameras in low light. Set to None only if you
            actually want the legacy first-frame grayscale probe.
        """
        import torch
        import open_clip
        from PIL import Image  # noqa: F401 — ensure available

        if prompts is None or not prompts:
            raise ValueError("clip_prompts config must define at least one class with prompts")

        self.torch = torch
        self.device = device

        # Try local cache first, fall back to download on new machines
        try:
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", message="QuickGELU")
                self.model, _, self.preprocess = open_clip.create_model_and_transforms(
                    model_name, pretrained=pretrained
                )
        except Exception:
            os.environ.pop("HF_HUB_OFFLINE", None)
            print(f'[INFO] CLIP model not cached, downloading {model_name}...')
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", message="QuickGELU")
                self.model, _, self.preprocess = open_clip.create_model_and_transforms(
                    model_name, pretrained=pretrained
                )
        self.tokenizer = open_clip.get_tokenizer(model_name)
        self.model.to(device).eval()

        self.feature_dim = self.model.visual.output_dim

        # class_names = parent classes (what the caller sees)
        self.class_names = list(prompts.keys())
        self._base_prompts = dict(prompts)  # keep original for thermal adaptation
        self._bg_idx = self.class_names.index('Background') if 'Background' in self.class_names else None
        # Modality: explicit override wins over legacy first-frame auto-detect
        self.force_modality = force_modality
        self.is_thermal = (force_modality == "thermal")
        prefix = _PREFIX_THERMAL if self.is_thermal else _PREFIX
        # Build per-prompt embeddings and mapping
        self._prompt_texts, self._prompt_short, self._prompt_to_parent = self._flatten_prompts(prompts, prefix)
        self.text_features = self._encode_prompts_flat(self._prompt_texts)
        # Running sub-class win counts (keyed by short prompt text)
        self.subclass_counts = {t: 0 for t in self._prompt_short}

    @staticmethod
    def _flatten_prompts(prompts, prefix):
        """Flatten prompts dict into prefixed texts and a parallel parent mapping."""
        prompt_texts = []       # full prefixed text sent to CLIP
        prompt_short = []       # original user text (for display/logging)
        prompt_to_parent = []
        for cls_name, texts in prompts.items():
            for t in texts:
                if 'surveillance' in t.lower():
                    prompt_texts.append(t)  # already has framing
                else:
                    prompt_texts.append(f"{prefix} {t}")
                prompt_short.append(t)
                prompt_to_parent.append(cls_name)
        return prompt_texts, prompt_short, prompt_to_parent

    def print_prompts(self, sensor_id):
        """Print all active prompts grouped by parent class."""
        print(f'[sensor {sensor_id}] CLIP prompts ({len(self._prompt_texts)} sub-classes '
              f'→ {len(self.class_names)} classes):')
        for cls in self.class_names:
            prompts_for_cls = [t for t, p in zip(self._prompt_texts, self._prompt_to_parent)
                               if p == cls]
            print(f'  {cls} ({len(prompts_for_cls)}):')
            for t in prompts_for_cls:
                print(f'    - "{t}"')

    @staticmethod
    def _is_thermal_frame(bgr_frame):
        """Check if a frame is grayscale (thermal camera)."""
        if bgr_frame is None or bgr_frame.size == 0:
            return False
        if len(bgr_frame.shape) == 2:
            return True  # already single-channel
        b, g, r = bgr_frame[:, :, 0], bgr_frame[:, :, 1], bgr_frame[:, :, 2]
        # Mean absolute difference between channels — grayscale has ~0
        channel_diff = (np.abs(r.astype(int) - g.astype(int)).mean() +
                        np.abs(g.astype(int) - b.astype(int)).mean()) / 2
        return channel_diff < 5  # threshold: <5 means effectively grayscale

    def adapt_to_frame(self, bgr_frame):
        """Auto-detect thermal and re-encode prompts if needed.
        Call once with the first frame after video stream is ready.
        No-op when ``force_modality`` was set at construction time (the
        default) — avoids silent misclassification when a low-light visible
        frame happens to look grayscale."""
        if self.force_modality is not None:
            return
        self.is_thermal = self._is_thermal_frame(bgr_frame)
        if self.is_thermal:
            self._prompt_texts, self._prompt_short, self._prompt_to_parent = self._flatten_prompts(
                self._base_prompts, _PREFIX_THERMAL)
            self.text_features = self._encode_prompts_flat(self._prompt_texts)
            print('[INFO] CLIP: Thermal camera detected — prompts adapted.')

    def _encode_prompts_flat(self, prompt_texts):
        """Encode each prompt as its own text embedding (no averaging)."""
        torch = self.torch
        tokens = self.tokenizer(prompt_texts).to(self.device)
        with torch.no_grad():
            text_feats = self.model.encode_text(tokens)
            text_feats /= text_feats.norm(dim=-1, keepdim=True)
        return text_feats  # (num_prompts, dim)

    def _preprocess_bgr(self, bgr_crop):
        """Convert a single BGR numpy crop to a preprocessed CLIP tensor."""
        from PIL import Image
        rgb = cv2.cvtColor(bgr_crop, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(rgb)
        return self.preprocess(pil_img)

    def _aggregate_to_parent(self, sub_probs):
        """Aggregate per-prompt probabilities to parent class probabilities.

        Uses max (not sum) so each class is represented by its single
        best-matching prompt — no bias from having more prompts.
        """
        parent_probs = np.zeros(len(self.class_names), dtype=np.float32)
        for i, parent in enumerate(self._prompt_to_parent):
            idx = self.class_names.index(parent)
            if sub_probs[i] > parent_probs[idx]:
                parent_probs[idx] = sub_probs[i]
        return parent_probs

    def _pick_parent(self, parent_probs):
        """Return the parent class with the highest aggregated probability."""
        pred_idx = int(np.argmax(parent_probs))
        return pred_idx, float(parent_probs[pred_idx])

    def classify_crop(self, bgr_crop):
        """Classify a single BGR numpy array crop.

        Returns
        -------
        label : str
            Predicted parent class name.
        probability : float
            Confidence of the predicted parent class.
        probs_array : np.ndarray
            Shape (n_parent_classes,) with per-parent-class probabilities.
        features : np.ndarray
            Shape (feature_dim,) CLIP image embedding.
        """
        torch = self.torch
        tensor = self._preprocess_bgr(bgr_crop).unsqueeze(0).to(self.device)

        with torch.no_grad():
            img_features = self.model.encode_image(tensor)
            img_features_norm = img_features / img_features.norm(dim=-1, keepdim=True)
            similarity = (100.0 * img_features_norm @ self.text_features.T).softmax(dim=-1)

        sub_probs = similarity[0].cpu().numpy()
        features = img_features[0].cpu().numpy()

        best_prompt_idx = int(np.argmax(sub_probs))
        best_prompt = self._prompt_short[best_prompt_idx]
        self.subclass_counts[best_prompt] += 1
        parent_probs = self._aggregate_to_parent(sub_probs)
        pred_idx, prob = self._pick_parent(parent_probs)
        return self.class_names[pred_idx], prob, parent_probs, features, best_prompt

    def classify_batch(self, bgr_crops):
        """Classify a batch of BGR numpy crops in a single forward pass.

        Parameters
        ----------
        bgr_crops : list[np.ndarray]
            List of BGR numpy images.

        Returns
        -------
        list of (label, probability, probs_array, features_array, best_prompt)
            label and probs_array use parent class names/indices.
        """
        torch = self.torch

        if not bgr_crops:
            return []

        tensors = torch.stack([self._preprocess_bgr(c) for c in bgr_crops]).to(self.device)

        with torch.no_grad():
            img_features = self.model.encode_image(tensors)
            img_features_norm = img_features / img_features.norm(dim=-1, keepdim=True)
            similarity = (100.0 * img_features_norm @ self.text_features.T).softmax(dim=-1)

        sub_probs_batch = similarity.cpu().numpy()
        features_batch = img_features.cpu().numpy()

        results = []
        for i in range(len(bgr_crops)):
            features = features_batch[i]
            best_prompt_idx = int(np.argmax(sub_probs_batch[i]))
            best_prompt = self._prompt_short[best_prompt_idx]
            self.subclass_counts[best_prompt] += 1
            parent_probs = self._aggregate_to_parent(sub_probs_batch[i])
            pred_idx, prob = self._pick_parent(parent_probs)
            results.append((
                self.class_names[pred_idx],
                prob,
                parent_probs,
                features,
                best_prompt,
            ))
        return results

    def load_subclass_stats(self, data_dir):
        """Load previous sub-class counts from pkl (if exists)."""
        import pickle
        pkl_path = os.path.join(data_dir, "clip_subclass_counts.pkl")
        if not os.path.exists(pkl_path):
            return
        try:
            with open(pkl_path, 'rb') as f:
                saved = pickle.load(f)
            for prompt, count in saved.items():
                if prompt in self.subclass_counts:
                    self.subclass_counts[prompt] = count
            total = sum(self.subclass_counts.values())
            print(f'[INFO] CLIP: Loaded sub-class stats ({total} previous inferences)')
        except Exception as e:
            print(f'[INFO] CLIP: Could not load sub-class stats: {e}')

    def save_subclass_stats(self, data_dir):
        """Snapshot counts and submit I/O to background thread."""
        counts_snapshot = dict(self.subclass_counts)
        total = sum(counts_snapshot.values())
        if total == 0:
            return
        # Build prompt→parent lookup once (avoids quadratic .index() per save)
        parent_map = dict(zip(self._prompt_short, self._prompt_to_parent))
        from videoClipsHelper import _json_writer_pool
        _json_writer_pool.submit(self._bg_save_subclass_stats,
                                 counts_snapshot, total, parent_map, data_dir)

    @staticmethod
    def _bg_save_subclass_stats(counts, total, parent_map, data_dir):
        """Background: write pkl + CSV report to disk."""
        import pickle, csv
        with open(os.path.join(data_dir, "clip_subclass_counts.pkl"), 'wb') as f:
            pickle.dump(counts, f)
        csv_path = os.path.join(data_dir, "clip_subclass_stats.csv")
        tmp_path = csv_path + ".tmp"
        sorted_counts = sorted(counts.items(), key=lambda x: x[1], reverse=True)
        try:
            with open(tmp_path, 'w', newline='') as f:
                writer = csv.writer(f)
                writer.writerow(['Sub-Class', 'Parent Class', 'Count', 'Percent'])
                for prompt, count in sorted_counts:
                    pct = count / total * 100
                    writer.writerow([prompt, parent_map.get(prompt, ''), count, f'{pct:.1f}%'])
            os.replace(tmp_path, csv_path)
        except OSError as e:
            print(f'[WARN] CLIP: Could not save sub-class CSV: {e}')

    @property
    def labels(self):
        """Dict[int, str] compatible with TensorRTInference.labels."""
        return {i: name for i, name in enumerate(self.class_names)}
