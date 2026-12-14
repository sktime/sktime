"""Channel selection test code."""

import numpy as np
import pandas as pd
import pytest

from sktime.datasets import load_basic_motions
from sktime.datatypes import convert_to
from sktime.tests.test_switch import run_test_for_class
from sktime.transformations.channel_selection import ElbowClassPairwise, ElbowClassSum
from sktime.utils._testing.panel import make_classification_problem


@pytest.mark.skipif(
    not run_test_for_class(ElbowClassPairwise),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_cs_basic_motions():
    """Test channel selection on basic motions dataset."""
    X, y = load_basic_motions(split="train", return_X_y=True)

    ecp = ElbowClassPairwise()

    ecp.fit(X, y)

    # transform the training data

    ecp.transform(X, y)

    # test shape pf transformed data should be (n_samples, n_channels_selected)
    assert ecp.transform(X, y).shape == (X.shape[0], len(ecp.channels_selected_))

    # test shape of transformed data should be (n_samples, n_channels_selected)

    X_test, y_test = load_basic_motions(split="test", return_X_y=True)

    assert ecp.transform(X_test).shape == (X_test.shape[0], len(ecp.channels_selected_))


@pytest.mark.skipif(
    not run_test_for_class(ElbowClassSum),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_elbow_class_sum_per_instance_time_labels():
    """Equal-length panels with per-instance time labels must fit."""
    X, y = make_classification_problem(
        n_columns=3, n_classes=2, n_instances=10, random_state=0
    )
    Xm = convert_to(X, to_type="pd-multiindex")
    pieces = []
    for i, inst in enumerate(Xm.index.get_level_values(0).unique()):
        block = Xm.xs(inst, level=0).copy()
        block.index = pd.MultiIndex.from_product(
            [[inst], range(100 + i, 100 + i + len(block))]
        )
        pieces.append(block)
    X_lab = pd.concat(pieces)

    cs = ElbowClassSum()
    cs.fit(X_lab, y)
    Xt = cs.transform(X_lab)
    assert Xt.shape[0] == X_lab.shape[0]
    assert len(cs.channels_selected_idx_) >= 1


@pytest.mark.skipif(
    not run_test_for_class(ElbowClassSum),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_elbow_class_sum_interleaved_and_callable():
    """Interleaved row order and nested callables must work."""
    # interleaved by time, then instance
    rows = []
    for t in range(2):
        for inst in range(4):
            rows.append(((inst, t), [float(inst + t), float(10 * inst + t)]))
    idx = pd.MultiIndex.from_tuples([r[0] for r in rows])
    X_int = pd.DataFrame([r[1] for r in rows], index=idx, columns=["a", "b"])
    y_int = np.array([0, 0, 1, 1])
    ElbowClassSum().fit(X_int, y_int)

    X, y = make_classification_problem(
        n_columns=2, n_classes=2, n_instances=8, random_state=1
    )
    Xm = convert_to(X, to_type="pd-multiindex")

    def nest_ones(X_panel, X2=None):
        assert isinstance(X_panel.iloc[0, 0], pd.Series)
        n = len(X_panel)
        m = n if X2 is None else len(X2)
        return np.ones((n, m))

    ElbowClassSum(distance=nest_ones).fit(Xm, y)


@pytest.mark.skipif(
    not run_test_for_class(ElbowClassSum),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_elbow_class_sum_callable_preserves_time_index_scores():
    """Index-sensitive callables must see original nested Series indexes."""
    # shared non-default time labels [10, 20]; reset to 0..1 would change the score
    idx = pd.MultiIndex.from_product([[0, 1, 2, 3], [10, 20]])
    X = pd.DataFrame(
        {
            "a": np.arange(8, dtype=float),
            "b": np.arange(10, 18, dtype=float),
        },
        index=idx,
    )
    y = np.array([0, 0, 1, 1])

    def index_sum_dist(X_panel, X2=None):
        assert isinstance(X_panel.iloc[0, 0], pd.Series)
        score = float(sum(float(s.index.to_numpy().sum()) for s in X_panel.iloc[:, 0]))
        n = len(X_panel)
        return np.full((n, n), score)

    cs = ElbowClassSum(distance=index_sum_dist)
    cs.fit(X, y)
    # each series index sums to 10+20=30; four series → 120; matrix sum times 16
    expected = 120.0 * 16
    assert cs.distance_frame_.tolist() == pytest.approx([expected, expected])
    # if labels were reset to 0..1, score would be (0+1)*4*16 = 64


@pytest.mark.skipif(
    not run_test_for_class(ElbowClassSum),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_elbow_class_sum_nested_different_channel_indexes():
    """Nested equal-length input with different per-channel indexes must fit."""
    X = pd.DataFrame(
        {
            "a": [pd.Series([1.0, 2.0, 3.0], index=[0, 1, 2]) + i for i in range(4)],
            "b": [
                pd.Series([5.0, 6.0, 7.0], index=[1, 2, 3]) * (i + 1) for i in range(4)
            ],
        }
    )
    y = np.array([0, 0, 1, 1])
    cs = ElbowClassSum().fit(X, y)
    assert len(cs.channels_selected_idx_) >= 1


@pytest.mark.skipif(
    not run_test_for_class(ElbowClassSum),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_elbow_class_sum_nested_keeps_instance_order():
    """Nested input with non-sorted instance index keeps positional alignment."""
    # channel a separates the classes; row order must follow y, not the sorted index
    X = pd.DataFrame(
        {
            "a": [
                pd.Series([0.0, 1.0, 2.0]) + 10 * c + i
                for i, c in enumerate([1, 1, 0, 0])
            ],
            "b": [pd.Series([5.0, 6.0, 7.0]) + 0.3 * (i % 2) for i in range(4)],
        },
        index=[2, 3, 0, 1],
    )
    y = np.array([1, 1, 0, 0])
    cs = ElbowClassSum().fit(X, y)
    assert cs.channels_selected_idx_ == ["a"]
