"""Base class for pipeline stages."""

from abc import ABC, abstractmethod
from typing import Any, Dict, Iterable, Iterator


class PipelineStage(ABC):
    """Abstract base class for a single pipeline stage.

    Each stage receives an iterable of samples and yields processed samples.
    Stages can filter (remove samples), transform (modify samples), or
    score (add metadata to samples) without changing the count.

    A sample is a dict with at least:
        - "image": PIL Image or image path
        - "text":  caption or alt-text string

    Stages can add any additional keys they compute.
    """

    stage_name: str = ""

    def __init__(self, **kwargs):
        self._stats: Dict[str, int] = {"in": 0, "out": 0, "rejected": 0}

    @abstractmethod
    def process(self, samples: Iterable[Dict]) -> Iterator[Dict]:
        """Process an iterable of samples and yield filtered/transformed output."""
        ...

    def __call__(self, samples: Iterable[Dict]) -> Iterator[Dict]:
        for sample in self.process(samples):
            yield sample

    @property
    def stats(self) -> Dict[str, int]:
        return dict(self._stats)

    def _accept(self, sample: Dict) -> Dict:
        self._stats["in"] += 1
        self._stats["out"] += 1
        return sample

    def _reject(self, sample: Dict, reason: str = ""):
        self._stats["in"] += 1
        self._stats["rejected"] += 1

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}({self.stage_name!r})"
