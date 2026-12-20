"""Utilities to profile computational and memory performance of estimators."""

from ._classifier import profile_classifier
from ._measure import measure
from ._parity import check_parity, compare_outputs

__all__ = [
    "check_parity",
    "compare_outputs",
    "measure",
    "profile_classifier",
]
