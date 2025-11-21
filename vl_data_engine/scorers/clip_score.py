"""CLIP-based image-text alignment scoring."""

import logging
from typing import Dict, Iterable, Iterator, Optional

import numpy as np
import torch

from vl_data_engine.pipeline.stage import PipelineStage
from vl_data_engine.filters.image import _load_image

logger = logging.getLogger(__name__)


class CLIPAlignmentScorer(PipelineStage):
    """Score image-text pairs using CLIP cosine similarity.

    Adds a "clip_score" field to each sample. Optionally filters out
    samples below a minimum threshold.

    High clip_score (>= 0.30) generally indicates the text describes the image
    well. Low score (< 0.20) often means the caption is unrelated to the image.

    Args:
        model_name: CLIP model name (from open_clip or transformers).
        threshold: If set, samples below this score are filtered out.
        batch_size: Batch size for CLIP inference.
        device: Inference device.
        backend: "openclip" or "transformers".
    """

    stage_name = "clip_score"

    def __init__(
        self,
        model_name: str = "ViT-B-32",
        threshold: Optional[float] = None,
        batch_size: int = 64,
        device: str = "cpu",
        backend: str = "openclip",
    ):
        super().__init__()
        self.model_name = model_name
        self.threshold = threshold
        self.batch_size = batch_size
        self.device = device
        self.backend = backend

        self._model = None
        self._preprocess = None
        self._tokenizer = None

    def _load_model(self):
        if self.backend == "openclip":
            try:
                import open_clip
                self._model, _, self._preprocess = open_clip.create_model_and_transforms(
                    self.model_name, pretrained="openai", device=self.device
                )
                self._tokenizer = open_clip.get_tokenizer(self.model_name)
                self._model.eval()
                logger.info(f"Loaded OpenCLIP {self.model_name}")
            except ImportError:
                raise ImportError(
                    "Install open_clip_torch for CLIP scoring: pip install open_clip_torch"
                )
        elif self.backend == "transformers":
            from transformers import CLIPModel, CLIPProcessor
            self._model = CLIPModel.from_pretrained(f"openai/clip-{self.model_name.lower()}").to(self.device)
            self._preprocess = CLIPProcessor.from_pretrained(f"openai/clip-{self.model_name.lower()}")
            self._model.eval()
        else:
            raise ValueError(f"Unknown backend: {self.backend!r}")

    @property
    def model(self):
        if self._model is None:
            self._load_model()
        return self._model

    def _score_batch(self, images, texts):
        """Compute CLIP scores for a batch of image-text pairs."""
        if self.backend == "openclip":
            import torch
            from PIL import Image

            img_tensors = torch.stack([
                self._preprocess(img if isinstance(img, Image.Image) else _load_image({"image": img}))
                for img in images
            ]).to(self.device)

            text_tokens = self._tokenizer(texts).to(self.device)

            with torch.no_grad():
                img_feats = self.model.encode_image(img_tensors)
                txt_feats = self.model.encode_text(text_tokens)
                img_feats = img_feats / img_feats.norm(dim=-1, keepdim=True)
                txt_feats = txt_feats / txt_feats.norm(dim=-1, keepdim=True)
                scores = (img_feats * txt_feats).sum(dim=-1)

            return scores.cpu().float().tolist()

        elif self.backend == "transformers":
            from PIL import Image
            inputs = self._preprocess(
                text=texts,
                images=[img if isinstance(img, Image.Image) else _load_image({"image": img}) for img in images],
                return_tensors="pt",
                padding=True,
                truncation=True,
            ).to(self.device)

            with torch.no_grad():
                outputs = self.model(**inputs)
                logits = outputs.logits_per_image  # (N, N)
                # Diagonal = matching pairs
                scores = torch.diagonal(logits).cpu().float().tolist()

            return scores

    def process(self, samples: Iterable[Dict]) -> Iterator[Dict]:
        # Buffer samples into batches for efficient CLIP inference
        buffer = []

        def flush_buffer():
            if not buffer:
                return

            images = [s.get("image") or s.get("image_path") or s.get("url") for s in buffer]
            texts = [str(s.get("text") or s.get("caption", "")) for s in buffer]

            try:
                scores = self._score_batch(images, texts)
            except Exception as e:
                logger.warning(f"CLIP scoring failed for batch of {len(buffer)}: {e}")
                scores = [0.0] * len(buffer)

            for sample, score in zip(buffer, scores):
                sample["clip_score"] = round(float(score), 4)
                if self.threshold is not None and score < self.threshold:
                    self._reject(sample, f"clip_score_low_{score:.3f}")
                else:
                    yield self._accept(sample)

        for sample in samples:
            buffer.append(sample)
            if len(buffer) >= self.batch_size:
                yield from flush_buffer()
                buffer.clear()

        yield from flush_buffer()
        buffer.clear()

    @property
    def score_summary(self) -> dict:
        """Return summary statistics of computed CLIP scores (if any)."""
        scores = self._score_cache if hasattr(self, '_score_cache') else []
        if not scores:
            return {}
        import numpy as np
        arr = np.array(scores)
        return {
            "mean": float(arr.mean()),
            "std": float(arr.std()),
            "min": float(arr.min()),
            "max": float(arr.max()),
            "p25": float(np.percentile(arr, 25)),
            "p75": float(np.percentile(arr, 75)),
        }
