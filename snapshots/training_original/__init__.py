"""Standalone virtual-standard CPET generative model.

This package is intentionally independent from pace_former and the v4 pipeline.
"""

from .config import ExperimentConfig, load_config
from .model import VirtualStandardCPET

__all__ = ["ExperimentConfig", "VirtualStandardCPET", "load_config"]

