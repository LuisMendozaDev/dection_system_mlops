"""Compatibility wrapper: expose DataProcessor from new train package.

This keeps old import paths working while the implementation
was moved to `src.train.preprocessing`.
"""

from src.train.preprocessing import DataProcessor

__all__ = ["DataProcessor"]