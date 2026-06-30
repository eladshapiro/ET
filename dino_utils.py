"""
DINOv2 feature extractor for appearance-based ReID in the ET video pipeline.

Produces L2-normalized CLS token features (384-d for ViT-S/14) that are
far more instance-discriminative than CLIP embeddings, making them suitable
for distinguishing individual objects (people, cars) rather than categories.
"""

import warnings
import cv2
import numpy as np


class DinoFeatureExtractor:
    """Extract DINOv2 CLS features from BGR image crops."""

    def __init__(self, model_name='dinov2_vits14', device='cuda'):
        import torch
        self.torch = torch
        self.device = device

        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="xFormers is not available")
            self.model = torch.hub.load(
                'facebookresearch/dinov2', model_name, trust_repo=True, verbose=False)
        self.model.to(device).eval()

        self._feature_dim = self.model.embed_dim  # 384 for ViT-S

        # ImageNet normalization constants
        self._mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
        self._std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

    @property
    def feature_dim(self):
        return self._feature_dim

    def _preprocess(self, bgr_crops):
        """Convert list of BGR numpy crops to a normalized batch tensor."""
        torch = self.torch
        tensors = []
        for crop in bgr_crops:
            rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
            rgb = cv2.resize(rgb, (224, 224), interpolation=cv2.INTER_LINEAR)
            t = torch.from_numpy(rgb).permute(2, 0, 1).float().div(255.0)
            tensors.append(t)
        batch = torch.stack(tensors).to(self.device)
        batch = (batch - self._mean) / self._std
        return batch

    def extract_batch(self, bgr_crops):
        """Extract L2-normalized CLS features for a batch of BGR crops.

        Parameters
        ----------
        bgr_crops : list[np.ndarray]
            List of BGR numpy images (any size).

        Returns
        -------
        np.ndarray
            Shape (N, feature_dim) with L2-normalized features.
        """
        torch = self.torch
        if not bgr_crops:
            return np.empty((0, self._feature_dim), dtype=np.float32)

        batch = self._preprocess(bgr_crops)
        with torch.no_grad():
            features = self.model(batch)  # (N, feature_dim)
            features = features / features.norm(dim=-1, keepdim=True)

        return features.cpu().numpy()
