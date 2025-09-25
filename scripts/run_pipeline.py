#!/usr/bin/env python3
"""Run the VL data curation pipeline from the command line."""

import sys
from pathlib import Path

import click
import yaml

sys.path.insert(0, str(Path(__file__).parent.parent))

from vl_data_engine import DataPipeline
from vl_data_engine.filters import (
    ImageQualityFilter,
    TextLengthFilter,
    LanguageFilter,
    DuplicateRemover,
)


def build_pipeline_from_config(cfg: dict) -> DataPipeline:
    stages = []

    if cfg.get("image_filter", {}).get("enabled", True):
        ic = cfg["image_filter"]
        stages.append(ImageQualityFilter(
            min_size=ic.get("min_size", 224),
            max_aspect_ratio=ic.get("max_aspect_ratio", 4.0),
        ))

    if cfg.get("text_filter", {}).get("enabled", True):
        tc = cfg["text_filter"]
        stages.append(TextLengthFilter(
            min_words=tc.get("min_words", 3),
            max_words=tc.get("max_words", 200),
        ))
        if tc.get("language_filter", True):
            stages.append(LanguageFilter(
                allowed=tc.get("allowed_languages", ["en"])
            ))

    if cfg.get("dedup", {}).get("enabled", True):
        dc = cfg["dedup"]
        stages.append(DuplicateRemover(
            method=dc.get("method", "exact"),
            field=dc.get("field", "text"),
        ))

    if cfg.get("clip_score", {}).get("enabled", False):
        from vl_data_engine.scorers import CLIPAlignmentScorer
        sc = cfg["clip_score"]
        stages.append(CLIPAlignmentScorer(
            threshold=sc.get("threshold"),
            device=sc.get("device", "cpu"),
        ))

    if cfg.get("aesthetics", {}).get("enabled", False):
        from vl_data_engine.scorers import AestheticsScorer
        ac = cfg["aesthetics"]
        stages.append(AestheticsScorer(
            threshold=ac.get("threshold"),
            model_path=ac.get("model_path"),
            device=ac.get("device", "cpu"),
        ))

    return DataPipeline(
        stages=stages,
        output_dir=cfg.get("output_dir"),
        shard_size=cfg.get("shard_size", 10000),
    )


@click.command()
@click.argument("input_path", type=click.Path(exists=True))
@click.option("--config", "-c", type=click.Path(exists=True), required=True)
@click.option("--output", "-o", default=None, help="Override output dir from config")
@click.option("--limit", default=None, type=int, help="Process at most N samples")
def main(input_path, config, output, limit):
    """Run the VL-Data-Engine curation pipeline.

    \b
    INPUT_PATH: Path to input JSONL file with {"image": ..., "text": ...} records.

    \b
    Example:
        python run_pipeline.py data.jsonl --config configs/default.yaml --output ./filtered
    """
    with open(config) as f:
        cfg = yaml.safe_load(f)

    if output:
        cfg["output_dir"] = output

    pipeline = build_pipeline_from_config(cfg)
    click.echo(f"Pipeline: {pipeline}")

    stats = pipeline.run(input_path, limit=limit)

    click.echo("\n=== Pipeline Stats ===")
    click.echo(f"Total output:  {stats['total_out']} samples")
    click.echo(f"Elapsed:       {stats['elapsed_sec']}s")
    click.echo(f"Throughput:    {stats['throughput_per_sec']} samples/s")
    for stage_name, s in sorted(stats.get("stages", {}).items()):
        click.echo(f"  {stage_name}: in={s.get('in',0)} out={s.get('out',0)} rejected={s.get('rejected',0)}")


if __name__ == "__main__":
    main()
