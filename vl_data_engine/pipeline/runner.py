"""Main pipeline runner that chains stages together."""

import json
import logging
import time
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Optional, Union

from vl_data_engine.pipeline.stage import PipelineStage

logger = logging.getLogger(__name__)


class DataPipeline:
    """Composable data curation pipeline for vision-language datasets.

    Chains together a sequence of PipelineStage instances. Each stage
    receives the output of the previous stage as input, enabling lazy
    streaming processing without loading the full dataset into memory.

    Args:
        stages: Ordered list of pipeline stages to apply.
        output_dir: Directory for saving filtered outputs and stats.
        shard_size: Save output in shards of this many samples.

    Example::

        pipeline = DataPipeline([
            ImageQualityFilter(min_size=224, max_aspect_ratio=4.0),
            TextLengthFilter(min_words=3, max_words=200),
            LanguageFilter(allowed=["en"]),
            CLIPAlignmentScorer(threshold=0.25),
            DuplicateRemover(method="minhash"),
        ])
        pipeline.run("laion-subset.jsonl", output_dir="./filtered")
    """

    def __init__(
        self,
        stages: List[PipelineStage],
        output_dir: Optional[str] = None,
        shard_size: int = 10000,
    ):
        self.stages = stages
        self.output_dir = Path(output_dir) if output_dir else None
        self.shard_size = shard_size
        self._run_stats: Dict[str, Any] = {}

    def run(
        self,
        source: Union[str, Path, Iterable[Dict]],
        output_dir: Optional[str] = None,
        limit: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Run the full pipeline on a data source.

        Args:
            source: Path to JSONL file or iterable of sample dicts.
            output_dir: Override the pipeline's output directory.
            limit: Process at most this many input samples.

        Returns:
            Dict with pipeline statistics (total_in, total_out, stage_stats).
        """
        out_dir = Path(output_dir) if output_dir else self.output_dir
        if out_dir:
            out_dir.mkdir(parents=True, exist_ok=True)

        t0 = time.time()

        # Load source
        if isinstance(source, (str, Path)):
            samples = self._load_jsonl(source, limit=limit)
        else:
            samples = iter(source)
            if limit:
                from itertools import islice
                samples = islice(samples, limit)

        # Chain stages
        stream = samples
        for stage in self.stages:
            stream = stage(stream)

        # Consume stream, saving shards
        total_out = 0
        shard_idx = 0
        current_shard = []

        for sample in stream:
            current_shard.append(sample)
            total_out += 1

            if len(current_shard) >= self.shard_size:
                if out_dir:
                    self._save_shard(current_shard, out_dir, shard_idx)
                shard_idx += 1
                current_shard = []

        # Save remaining
        if current_shard and out_dir:
            self._save_shard(current_shard, out_dir, shard_idx)

        elapsed = time.time() - t0

        # Collect stats from all stages
        stage_stats = {
            stage.stage_name or type(stage).__name__: stage.stats
            for stage in self.stages
        }

        self._run_stats = {
            "total_out": total_out,
            "elapsed_sec": round(elapsed, 2),
            "throughput_per_sec": round(total_out / elapsed if elapsed > 0 else 0, 1),
            "stages": stage_stats,
        }

        if out_dir:
            with open(out_dir / "pipeline_stats.json", "w") as f:
                json.dump(self._run_stats, f, indent=2)

        # log throughput to help diagnose bottlenecks
        logger.info(
            f"Pipeline complete: {total_out} samples in {elapsed:.1f}s "
            f"({self._run_stats['throughput_per_sec']}/s)"
        )

        return self._run_stats

    @staticmethod
    def _load_jsonl(path: Union[str, Path], limit: Optional[int] = None) -> Iterator[Dict]:
        """Yield samples from a JSONL file."""
        count = 0
        with open(path) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                yield json.loads(line)
                count += 1
                if limit and count >= limit:
                    break

    @staticmethod
    def _save_shard(samples: List[Dict], out_dir: Path, shard_idx: int):
        """Save a shard to a JSONL file."""
        shard_path = out_dir / f"shard_{shard_idx:05d}.jsonl"
        with open(shard_path, "w") as f:
            for sample in samples:
                # Only save serializable fields
                clean = {
                    k: v for k, v in sample.items()
                    if isinstance(v, (str, int, float, bool, list, dict, type(None)))
                }
                f.write(json.dumps(clean) + "\n")

    @property
    def stats(self) -> Dict[str, Any]:
        return dict(self._run_stats)

    def __repr__(self) -> str:
        stage_names = [type(s).__name__ for s in self.stages]
        return f"DataPipeline({' -> '.join(stage_names)})"

    @staticmethod
    def _save_parquet(samples: list, path):
        """Save a shard as Parquet using pyarrow (faster reads than JSONL)."""
        try:
            import pyarrow as pa
            import pyarrow.parquet as pq
            # Convert list of dicts to columnar format
            keys = set()
            for s in samples:
                keys.update(k for k, v in s.items() if isinstance(v, (str, int, float, bool, type(None))))
            table = pa.table({k: [s.get(k) for s in samples] for k in keys})
            pq.write_table(table, str(path))
        except ImportError:
            pass  # fall back silently to JSONL
