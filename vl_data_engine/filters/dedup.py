"""Deduplication stage for VL dataset curation.

Supports two deduplication modes:
- "exact": Remove exact duplicate texts (using a hash set).
- "minhash": Approximate near-duplicate removal using MinHash LSH.
             Catches paraphrases and minor edits. Requires datasketch.
- "url": Remove samples with duplicate image URLs (exact match).
"""

import hashlib
import logging
from typing import Dict, Iterable, Iterator, Optional, Set

from vl_data_engine.pipeline.stage import PipelineStage

logger = logging.getLogger(__name__)


def _text_hash(text: str) -> str:
    return hashlib.md5(text.lower().strip().encode()).hexdigest()


def _url_hash(sample: Dict) -> Optional[str]:
    url = sample.get("url") or sample.get("image_path") or sample.get("image")
    if isinstance(url, str):
        return hashlib.md5(url.encode()).hexdigest()
    return None


class DuplicateRemover(PipelineStage):
    """Remove duplicate samples from the dataset.

    Args:
        method: Deduplication method ("exact", "minhash", "url").
        field: Which field to deduplicate on ("text" or "url").
        similarity_threshold: For minhash — Jaccard similarity threshold.
        ngram_size: Token n-gram size for minhash shingling.
        num_perm: Number of MinHash permutations (higher = more accurate).
    """

    stage_name = "dedup"

    def __init__(
        self,
        method: str = "exact",
        field: str = "text",
        similarity_threshold: float = 0.85,
        ngram_size: int = 5,
        num_perm: int = 128,
    ):
        super().__init__()
        if method not in ("exact", "minhash", "url"):
            raise ValueError(f"Unknown dedup method: {method!r}")

        self.method = method
        self.field = field
        self.similarity_threshold = similarity_threshold
        self.ngram_size = ngram_size
        self.num_perm = num_perm

        self._seen_hashes: Set[str] = set()
        self._lsh = None  # lazy init

    def _get_minhash_lsh(self):
        if self._lsh is None:
            try:
                from datasketch import MinHashLSH
                self._lsh = MinHashLSH(
                    threshold=self.similarity_threshold,
                    num_perm=self.num_perm,
                )
            except ImportError:
                raise ImportError(
                    "Install datasketch for minhash dedup: pip install datasketch"
                )
        return self._lsh

    def _compute_minhash(self, text: str):
        from datasketch import MinHash

        m = MinHash(num_perm=self.num_perm)
        tokens = text.lower().split()
        shingles = [
            " ".join(tokens[i : i + self.ngram_size])
            for i in range(len(tokens) - self.ngram_size + 1)
        ]
        for s in shingles:
            m.update(s.encode())
        return m

    def process(self, samples: Iterable[Dict]) -> Iterator[Dict]:
        seen_idx = 0

        for sample in samples:
            if self.method == "url":
                key = _url_hash(sample)
                if key is None or key in self._seen_hashes:
                    self._reject(sample, "duplicate_url")
                    continue
                self._seen_hashes.add(key)
                yield self._accept(sample)

            elif self.method == "exact":
                text = sample.get(self.field) or sample.get("caption", "")
                key = _text_hash(str(text))
                if key in self._seen_hashes:
                    self._reject(sample, "exact_duplicate")
                    continue
                self._seen_hashes.add(key)
                yield self._accept(sample)

            elif self.method == "minhash":
                text = sample.get(self.field) or sample.get("caption", "")
                m = self._compute_minhash(str(text))
                lsh = self._get_minhash_lsh()

                result = lsh.query(m)
                if result:
                    self._reject(sample, "near_duplicate")
                    continue

                lsh.insert(f"item_{seen_idx}", m)
                seen_idx += 1
                yield self._accept(sample)

    def __repr__(self) -> str:
        return f"DuplicateRemover(method={self.method!r}, seen={len(self._seen_hashes)}, field={self.field!r})"
