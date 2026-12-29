"""CPU reference embeddings from Forgis Saturn ec8bcd5, 1M weights bf31690."""

import numpy as np
import pandas as pd
import pytest

from sktime.tests.test_switch import run_test_for_class
from sktime.transformations.saturn import SaturnTransformer, _load_model, _window

pytestmark = pytest.mark.skipif(
    not run_test_for_class(SaturnTransformer), reason="Saturn dependencies required"
)


@pytest.mark.parametrize(
    "pool,expected",
    [
        ("attn", [0.19371535, -0.11942271, -0.03582925, -0.04446676]),
        ("mean", [0.26056758, 0.01215333, 0.91009653, 0.28112957]),
        (
            "middle",
            [
                0.47696629,
                0.08983985,
                0.81568873,
                0.14576209,
                0.90351188,
                0.19327457,
                0.49120572,
                -0.02650746,
            ],
        ),
    ],
)
def test_reference_embeddings(pool, expected):
    """Compare every 24th feature with upstream embed on two known signals."""
    from huggingface_hub import snapshot_download

    path = snapshot_download(
        "Forgis/saturn-1m",
        revision="bf316901c1fa489dee632aa15fc780a3e2b63aef",
        allow_patterns=["config.json", "model.safetensors"],
    )
    t = np.arange(512)
    x = np.stack([np.sin(t / 13), np.cos(t / 27)])[None]
    estimator = SaturnTransformer(path, pool=pool, license_accepted=True)
    result = estimator.fit_transform(x).to_numpy()
    assert result.shape == (1, len(expected) * 24)
    np.testing.assert_allclose(result[0, ::24], expected, atol=1e-4)
    assert _load_model(path, "cpu") is _load_model(path, "cpu")


def test_window_rules():
    """Check block means, recent observations and half-pixel interpolation."""
    long = pd.DataFrame(np.arange(1024))
    np.testing.assert_equal(_window(long, "last")[:, 0], np.arange(512, 1024))
    for mode in ["block_average", "stretch"]:
        np.testing.assert_equal(_window(long, mode)[:, 0], np.arange(0.5, 1024, 2))
    short = pd.DataFrame([0, 1])
    expected = np.clip((np.arange(512) + 0.5) / 256 - 0.5, 0, 1)
    for mode in ["last", "block_average", "stretch"]:
        np.testing.assert_equal(_window(short, mode)[:, 0], expected)


def test_license_required_before_load():
    """License refusal takes precedence over resolving a nonexistent model."""
    with pytest.raises(ValueError, match="license_accepted=True"):
        SaturnTransformer(model_name="nonexistent").fit_transform(np.ones((1, 1, 8)))


@pytest.mark.parametrize(
    "params",
    [{"pool": "max"}, {"length_handling": "first"}, {"batch_size": 0}],
)
def test_invalid_parameters_raise_on_construction(params):
    """Invalid parameters are rejected by the constructor and by set_params."""
    name = next(iter(params))
    with pytest.raises(ValueError, match=name):
        SaturnTransformer(**params)
    with pytest.raises(ValueError, match=name):
        SaturnTransformer().set_params(**params)


def test_instance_ids_preserved():
    """Rows keep instance labels in input order, so FeatureUnion stays aligned."""
    from sktime.transformations.summarize import SummaryTransformer

    rng = np.random.default_rng(0)
    X = pd.concat(
        {k: pd.DataFrame(rng.normal(size=(50, 2))) for k in ["b", "a"]},
    )
    encoder = SaturnTransformer("saturn-1m", license_accepted=True)
    assert list(encoder.fit_transform(X).index) == ["b", "a"]

    union = (encoder + SummaryTransformer()).fit_transform(X)
    assert list(union.index) == ["b", "a"]
    assert not union.isna().any().any()

    unlabelled = encoder.fit_transform(rng.normal(size=(3, 2, 50)))
    assert list(unlabelled.index) == [0, 1, 2]


def test_ordered_categorical_instances_keep_input_order():
    """Rows follow input order even when categories are ordered differently."""
    rng = np.random.default_rng(1)
    frames = {k: pd.DataFrame(rng.normal(size=(50, 2))) for k in ["b", "a"]}
    X = pd.concat(frames)
    X.index = X.index.set_levels(
        pd.CategoricalIndex(X.index.levels[0], categories=["a", "b"], ordered=True),
        level=0,
    )
    encoder = SaturnTransformer("saturn-1m", license_accepted=True)
    out = encoder.fit_transform(X)
    assert list(out.index) == ["b", "a"]

    alone = encoder.fit_transform(pd.concat({"b": frames["b"]}))
    np.testing.assert_allclose(
        out.iloc[0].to_numpy(), alone.iloc[0].to_numpy(), rtol=1e-4, atol=1e-5
    )


def test_missing_instance_id_is_embedded():
    """An instance whose id is NaN gets its own row, like any other instance."""
    rng = np.random.default_rng(2)
    values = [pd.DataFrame(rng.normal(size=(50, 2))) for _ in range(2)]
    encoder = SaturnTransformer("saturn-1m", license_accepted=True)
    out = encoder.fit_transform(pd.concat(values, keys=["a", np.nan]))
    expected = encoder.fit_transform(pd.concat(values, keys=["a", "b"]))

    assert out.index[0] == "a"
    assert pd.isna(out.index[1])
    np.testing.assert_allclose(out.to_numpy(), expected.to_numpy(), atol=1e-5)


def test_classifier_pipeline_on_unequal_series():
    """Encode a ragged panel in batches before fitting a classifier."""
    from sklearn.linear_model import LogisticRegression

    rng = np.random.default_rng(42)
    X = pd.concat(
        [pd.DataFrame(rng.normal(size=(length, 2))) for length in (500, 512, 520, 530)],
        keys=range(4),
    )
    encoder = SaturnTransformer("saturn-1m", batch_size=2, license_accepted=True)
    clf = encoder * LogisticRegression()
    assert clf.get_tag("capability:unequal_length")
    clf.fit(X, np.array([0, 0, 1, 1]))
    assert clf.predict(X).shape == (4,)
