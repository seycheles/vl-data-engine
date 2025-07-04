"""Text quality and language filtering for VL datasets."""

import logging
import re
from typing import Dict, Iterable, Iterator, List, Optional, Set

from vl_data_engine.pipeline.stage import PipelineStage

logger = logging.getLogger(__name__)

# Common uninformative captions that add noise to training
_BLACKLIST_PATTERNS = [
    r"^image(s+d+)?$",
    r"^photo\s*\d*$",
    r"^img\s*_?\s*\d*$",
    r"^untitled",
    r"^no\s*(caption|description|alt|text)$",
    r"^\s*$",
]

_BLACKLIST_RE = re.compile(
    "|".join(f"(?:{p})" for p in _BLACKLIST_PATTERNS),
    re.IGNORECASE,
)


class TextLengthFilter(PipelineStage):
    """Filter text by word count and character length.

    Also removes samples with obviously uninformative captions
    (e.g., "image", "photo 1", "untitled").

    Args:
        min_words: Minimum number of words in the text.
        max_words: Maximum number of words (None = no upper limit).
        min_chars: Minimum character length.
        max_chars: Maximum character length.
        remove_uninformative: Whether to remove blacklisted caption patterns.
    """

    stage_name = "text_length"

    def __init__(
        self,
        min_words: int = 3,
        max_words: Optional[int] = 200,
        min_chars: int = 10,
        max_chars: Optional[int] = 2000,
        remove_uninformative: bool = True,
    ):
        super().__init__()
        self.min_words = min_words
        self.max_words = max_words
        self.min_chars = min_chars
        self.max_chars = max_chars
        self.remove_uninformative = remove_uninformative

    def process(self, samples: Iterable[Dict]) -> Iterator[Dict]:
        for sample in samples:
            text = sample.get("text") or sample.get("caption") or sample.get("alt_text", "")
            text = str(text).strip()

            if not text:
                self._reject(sample, "empty_text")
                continue

            if self.remove_uninformative and _BLACKLIST_RE.match(text):
                self._reject(sample, "uninformative_caption")
                continue

            n_chars = len(text)
            n_words = len(text.split())

            if n_chars < self.min_chars:
                self._reject(sample, "too_short")
                continue

            if self.max_chars and n_chars > self.max_chars:
                self._reject(sample, "too_long")
                continue

            if n_words < self.min_words:
                self._reject(sample, "too_few_words")
                continue

            if self.max_words and n_words > self.max_words:
                self._reject(sample, "too_many_words")
                continue

            sample["_word_count"] = n_words
            yield self._accept(sample)


class LanguageFilter(PipelineStage):
    """Filter samples to only keep those in allowed languages.

    Uses langdetect for language identification. Defaults to English only.
    Samples where language detection fails are rejected if
    reject_on_failure=True (default), or passed through otherwise.

    Args:
        allowed: Language codes to keep (e.g., ["en", "fr"]).
        reject_on_failure: Reject samples where langdetect fails.
        min_text_length: Minimum text length to attempt detection
                         (shorter texts are unreliable).
    """

    stage_name = "language"

    def __init__(
        self,
        allowed: Optional[List[str]] = None,
        reject_on_failure: bool = True,
        min_text_length: int = 20,
    ):
        super().__init__()
        self.allowed: Set[str] = set(allowed or ["en"])
        self.reject_on_failure = reject_on_failure
        self.min_text_length = min_text_length

    def _detect_language(self, text: str) -> Optional[str]:
        try:
            from langdetect import detect
            return detect(text)
        except Exception:
            return None

    def process(self, samples: Iterable[Dict]) -> Iterator[Dict]:
        for sample in samples:
            text = sample.get("text") or sample.get("caption", "")
            text = str(text).strip()

            if len(text) < self.min_text_length:
                # Too short for reliable detection — pass through
                yield self._accept(sample)
                continue

            lang = self._detect_language(text)

            if lang is None:
                if self.reject_on_failure:
                    self._reject(sample, "lang_detection_failed")
                    continue
                yield self._accept(sample)
                continue

            if lang not in self.allowed:
                self._reject(sample, f"lang_{lang}")
                continue

            sample["_language"] = lang
            yield self._accept(sample)


# Additional blacklist patterns added after observing real dataset noise
_EXTRA_BLACKLIST = re.compile(
    r"^(stock photo|getty images|shutterstock|istock|alamy)\b",
    re.IGNORECASE,
)
