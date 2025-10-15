"""VL-Data-Engine: automated curation pipeline for vision-language training data."""

__version__ = "0.3.1"  # added minhash + aesthetics scorer

from vl_data_engine.pipeline.runner import DataPipeline

__all__ = ["DataPipeline"]
