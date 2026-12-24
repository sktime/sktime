"""Test scenarios for detector estimators.

Contains TestScenario concrete children to run in tests for detector estimators.
"""

__all__ = ["scenarios_detectors"]

from inspect import isclass

import pandas as pd

from sktime.base import BaseObject
from sktime.detection.datagen import piecewise_poisson
from sktime.utils._testing.scenarios import TestScenario
from sktime.utils._testing.series import _make_index, _make_series

# Random seeds for reproducibility
RAND_SEED = 42
RAND_SD2 = 84


def get_tag(obj, tag_name):
    """Shorthand for get_tag vs get_class_tag, obj can be class or object."""
    if isclass(obj):
        return obj.get_class_tag(tag_name)
    else:
        return obj.get_tag(tag_name)


class DetectorTestScenario(TestScenario, BaseObject):
    """Generic test scenario for detectors."""

    def is_applicable(self, obj):
        """Check whether scenario is applicable to obj."""
        obj_has_c_multivariate = get_tag(obj, "capability:multivariate")
        scenario_is_multivariate = not self.get_tag("X_univariate")
        if not obj_has_c_multivariate and scenario_is_multivariate:
            return False
        return True


class DetectorUnivariateSimple(DetectorTestScenario):
    """Simple univariate detector scenario with default settings."""

    _tags = {
        "is_enabled": True,
        "scitype": "detector",
        "X_univariate": True,
        "X_is_count": False,
    }

    def is_applicable(self, obj):
        """Match the observation type required by the detector."""
        requires_counts = get_tag(obj, "distribution_type") == "Poisson"
        return super().is_applicable(obj) and requires_counts == self.get_tag(
            "X_is_count"
        )

    @property
    def args(self):
        X = self._make_X()
        return {
            "fit": {"X": X},
            "predict": {"X": X},
            "transform": {"X": X},
        }

    def _make_X(self):
        return _make_series(n_timepoints=20, random_state=RAND_SEED)

    default_method_sequence = ["fit", "predict", "transform"]


class DetectorUnivariatePoisson(DetectorUnivariateSimple):
    """Univariate count observations for detectors with Poisson emissions."""

    _tags = {"X_is_count": True}

    def _make_X(self):
        counts = piecewise_poisson(
            lambdas=[1, 3, 6, 10, 15], lengths=[20] * 5, random_state=RAND_SEED
        )
        return pd.Series(counts, index=_make_index(len(counts)))


# List of scenarios to be imported by tests
scenarios_detectors = [DetectorUnivariateSimple, DetectorUnivariatePoisson]
