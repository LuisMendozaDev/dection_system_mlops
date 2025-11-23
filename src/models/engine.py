"""Compatibility wrapper: expose ExperimentEngine from new package location.

This module keeps old import paths working while the implementation
was moved to `src.predictor.engine`.
"""

from src.predictor.engine import ExperimentEngine

__all__ = ["ExperimentEngine"]