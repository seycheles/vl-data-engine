"""Image aesthetics scoring using a lightweight MLP on CLIP features.

Based on the LAION Aesthetics Predictor approach:
a linear probe trained on human aesthetic ratings applied to CLIP ViT-L/14 features.

Reference: https://github.com/christophschuhmann/improved-aesthetic-predictor
"""

import logging
from typing import Dict, Iterable, Iterator, Optional

import numpy as np
import torch
import torch.nn as nn

from vl_data_engine.pipeline.stage import PipelineStage
from vl_data_engine.filters.image import _load_image

logger = logging.getLogger(__name__)


class AestheticMLP(nn.Module):
    """Lightweight MLP aesthetic score predictor applied on top of CLIP features."""

    def __init__(self, input_dim: int = 768):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(input_dim, 1024),
            nn.Dropout(0.2),
            nn.Linear(1024, 128),
            nn.Dropout(0.2),
            nn.Linear(128, 64),
            nn.Dropout(0.1),
            nn.Linear(64, 16),
            nn.Linear(16, 1),
        )

    def forward(self, x):
        return self.layers(x)


class AestheticsScorer(PipelineStage):
    """Score images with an aesthetic quality predictor.

    Adds an "aesthetic_score" field (float, roughly 0-10) to each sample.
    Optionally filters out low-quality images.

    The model uses CLIP ViT-L/14 features fed into a small MLP predictor.

    Args:
        model_path: Path to a saved AestheticMLP state dict.
                    If None, a randomly initialized model is used (for testing only).
        threshold: Minimum aesthetic score to keep a sample.
        batch_size: Batch size for CLIP + MLP inference.
        device: Inference device.
        clip_model: CLIP model to use for feature extraction.
    """

    stage_name = "aesthetics"

    def __init__(
        self,
        model_path: Optional[str] = None,
        threshold: Optional[float] = None,
        batch_size: int = 64,
        device: str = "cpu",
        clip_model: str = "ViT-L-14",
    ):
        super().__init__()
        self.model_path = model_path
        self.threshold = threshold
        self.batch_size = batch_size
        self.device = device
        self.clip_model = clip_model

        self._clip = None
        self._preprocess = None
        self._mlp = None

    def _load_models(self):
        try:
            import open_clip
        except ImportError:
            raise ImportError("Install open_clip_torch: pip install open_clip_torch")

        logger.info(f"Loading {self.clip_model} for aesthetics scoring...")
        self._clip, _, self._preprocess = open_clip.create_model_and_transforms(
            self.clip_model, pretrained="openai", device=self.device
        )
        self._clip.eval()

        # Initialize MLP
        self._mlp = AestheticMLP(input_dim=768).to(self.device)

        if self.model_path:
            state = torch.load(self.model_path, map_location=self.device)
            self._mlp.load_state_dict(state)
            logger.info(f"Loaded aesthetic MLP from {self.model_path}")
        else:
            logger.warning("No aesthetic model path provided — scores will be random (test mode)")

        self._mlp.eval()

    @property
    def clip(self):
        if self._clip is None:
            self._load_models()
        return self._clip

    def _extract_features(self, images) -> torch.Tensor:
        from PIL import Image

        img_tensors = torch.stack([
            self._preprocess(
                img if isinstance(img, Image.Image) else _load_image({"image": img})
            )
            for img in images
        ]).to(self.device)

        with torch.no_grad():
            feats = self.clip.encode_image(img_tensors)
            feats = feats / feats.norm(dim=-1, keepdim=True)
        return feats

    def process(self, samples: Iterable[Dict]) -> Iterator[Dict]:
        buffer = []

        def flush_buffer():
            if not buffer:
                return

            images = [s.get("image") or s.get("image_path") or s.get("url") for s in buffer]
            try:
                features = self._extract_features(images)
                with torch.no_grad():
                    scores = self._mlp(features).squeeze(-1).cpu().float().tolist()
            except Exception as e:
                logger.warning(f"Aesthetics scoring failed: {e}")
                scores = [5.0] * len(buffer)  # neutral score on failure

            for sample, score in zip(buffer, scores):
                sample["aesthetic_score"] = round(float(score), 3)
                if self.threshold is not None and score < self.threshold:
                    self._reject(sample, f"aesthetic_low_{score:.2f}")
                else:
                    yield self._accept(sample)

        for sample in samples:
            buffer.append(sample)
            if len(buffer) >= self.batch_size:
                yield from flush_buffer()
                buffer.clear()

        yield from flush_buffer()
        buffer.clear()
