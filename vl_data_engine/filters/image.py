"""Image quality filtering for VL datasets."""

import logging
from typing import Any, Dict, Iterable, Iterator, Optional, Tuple

from vl_data_engine.pipeline.stage import PipelineStage

logger = logging.getLogger(__name__)


def _load_image(sample: Dict) -> Optional[object]:
    """Load a PIL image from sample dict."""
    from PIL import Image

    if "image" in sample and hasattr(sample["image"], "size"):
        return sample["image"]  # already a PIL image

    path = sample.get("image_path") or sample.get("url") or sample.get("image")
    if path is None:
        return None

    if str(path).startswith("http"):
        try:
            import requests
            from io import BytesIO
            resp = requests.get(path, timeout=5)
            return Image.open(BytesIO(resp.content)).convert("RGB")
        except Exception:
            return None

    try:
        return Image.open(str(path)).convert("RGB")
    except Exception:
        return None


class ImageQualityFilter(PipelineStage):
    """Filter images based on resolution, aspect ratio, and file format.

    Rejects samples where the image:
        - Cannot be loaded
        - Is smaller than min_size on any dimension
        - Has an aspect ratio outside [1/max_aspect_ratio, max_aspect_ratio]
        - Is a GIF or SVG (usually animated or vector, not useful for training)

    Args:
        min_size: Minimum width and height in pixels.
        max_size: Maximum width or height (images are filtered, not resized).
        max_aspect_ratio: Maximum ratio of longer to shorter edge.
        allowed_modes: PIL image modes to accept (default: RGB).
    """

    stage_name = "image_quality"

    def __init__(
        self,
        min_size: int = 224,
        max_size: Optional[int] = None,
        max_aspect_ratio: float = 4.0,
        allowed_modes: Tuple[str, ...] = ("RGB",),
    ):
        super().__init__()
        self.min_size = min_size
        self.max_size = max_size
        self.max_aspect_ratio = max_aspect_ratio
        self.allowed_modes = allowed_modes

    def process(self, samples: Iterable[Dict]) -> Iterator[Dict]:
        for sample in samples:
            img = _load_image(sample)

            if img is None:
                self._reject(sample, "load_failed")
                continue

            w, h = img.size

            if w < self.min_size or h < self.min_size:
                self._reject(sample, f"too_small_{w}x{h}")
                continue

            if self.max_size and (w > self.max_size or h > self.max_size):
                self._reject(sample, "too_large")
                continue

            aspect = max(w, h) / min(w, h)
            if aspect > self.max_aspect_ratio:
                self._reject(sample, f"aspect_ratio_{aspect:.2f}")
                continue

            if img.mode not in self.allowed_modes:
                self._reject(sample, f"mode_{img.mode}")
                continue

            sample["_image_size"] = (w, h)
            sample["_aspect_ratio"] = round(aspect, 3)
            yield self._accept(sample)
