import pandas as pd
import pytest

from sktime.transformations.degree_day import DegreeDayFeatures


def test_missing_explicit_tmean_column():
    X = pd.DataFrame({"humidity": [80.0, 90.0], "temp": [30.0, 40.0]})
    with pytest.raises(ValueError, match="tmep"):
        DegreeDayFeatures(tmean_col="tmep").fit_transform(X)
