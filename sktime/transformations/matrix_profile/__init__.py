"""Matrix profile transformations."""

__all__ = [
    "MatrixProfileTransformer",
    "MatrixProfileFeatures",
    "WeightedChainedArcCurve",
]

from sktime.transformations.matrix_profile._mp_features import MatrixProfileFeatures
from sktime.transformations.matrix_profile._stumpy import MatrixProfileTransformer
from sktime.transformations.matrix_profile._wcac import WeightedChainedArcCurve

MatrixProfile = MatrixProfileFeatures  # for silent downwards compatibility
