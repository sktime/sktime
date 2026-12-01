"""Tests for HMM annotation estimator."""

__author__ = ["miraep8"]

import numpy as np
import pytest
from numpy import array_equal, asarray
from pandas.testing import assert_frame_equal
from scipy.stats import norm

from sktime.detection.hmm import HMM
from sktime.tests.test_switch import run_test_for_class


@pytest.mark.skipif(
    not run_test_for_class(HMM),
    reason="skip test if required soft dependency for hmmlearn not available",
)
def test_hmm_basic_gauss():
    """Test HMM works for basic Gaussian synthetic data.

    Check if the predicted change points match.
    """
    centers = [3.5, -5, 8, 10, 0.5]
    seg_lengths = [100, 50, 25, 70, 15]
    gauss_data = np.zeros([sum(seg_lengths)])
    labels = np.zeros([sum(seg_lengths)])
    i = 0
    for ind, s_len in enumerate(seg_lengths):
        gauss_data[i : i + s_len] = np.random.default_rng().normal(
            loc=centers[ind], scale=0.25, size=[s_len]
        )
        labels[i : i + s_len] = np.asarray([ind for _ in range(s_len)])
        i += s_len
    emi_funcs = [(norm.pdf, {"loc": mean, "scale": 1}) for mean in centers]
    transition_matrix = np.asarray(
        [
            [((1 / (s_len / 14)) / (len(centers) - 1)) for state in centers]
            for s_len in seg_lengths
        ]
    )
    for ind, s_len in enumerate(seg_lengths):
        transition_matrix[ind, ind] = 1 - (1 / (s_len / 14))
    gauss_test = HMM(emi_funcs, transition_matrix)
    gauss_test.fit(gauss_data)
    predicted_labels = gauss_test.transform(gauss_data)
    predicted_labels = predicted_labels.iloc[:, 0]
    assert len(predicted_labels == labels) >= 0.95 * len(predicted_labels)


def _loop_emission_probs(emission_funcs, observations):
    """Reference implementation, one call per state and observation."""
    emi_probs = np.zeros((len(emission_funcs), len(observations)))
    for i, emission in enumerate(emission_funcs):
        func, kwargs = emission if isinstance(emission, tuple) else (emission, {})
        for j, x in enumerate(observations):
            emi_probs[i, j] = func(x, **kwargs)
    return emi_probs


def _elementwise_pdf(x):
    """Evaluate standard normal density, works on scalars and arrays."""
    return np.exp(-x * x / 2) / np.sqrt(2 * np.pi)


def _scalar_only_pdf(x):
    """Evaluate exponential density, raises ValueError on arrays."""
    if x > 0:
        return np.exp(-x)
    return 0.0


def _scalar_method_pdf(x):
    """Evaluate density using a scalar method, raises AttributeError on arrays."""
    return 0.1 if x.is_integer() else 0.5


def _constant_pdf(x):
    """Return scalar regardless of input."""
    return 0.5


def _not_elementwise_pdf(x):
    """Return array of correct shape, but with values that depend on all of x."""
    return x / x.sum()


def _peak_normalized_pdf(x):
    """Return values that depend on all of x, but are zero far away from x=100."""
    probs = norm.pdf(x, loc=100)
    return probs / np.maximum(probs.max(), 1e-300)


def _in_place_pdf(x):
    """Evaluate density, modifies x if x is an array."""
    x -= 5
    return np.exp(-x * x)


def _emission_observations(locs=(0, 5, 100)):
    """Generate 50 observations per state, for states in sequence."""
    rng = np.random.default_rng(42)
    return np.concatenate([rng.normal(loc, 1, size=50) for loc in locs])


@pytest.mark.skipif(
    not run_test_for_class(HMM),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.parametrize("n_obs", [1, 2, 5, 6, 150])
@pytest.mark.parametrize(
    "emission_funcs",
    [
        [
            (norm.pdf, {"loc": loc, "scale": scale})
            for loc, scale in [(0, 1), (5, 0.25), (-5, 100), (3.3, 0.07)]
        ],
        [_elementwise_pdf],
        [_scalar_only_pdf],
        [_scalar_method_pdf],
        [_constant_pdf],
        # in-place callable first, it must not affect the states after it
        [_in_place_pdf, norm.pdf],
        [norm.pdf, (norm.pdf, {"loc": 5}), _scalar_only_pdf, (_constant_pdf, {})],
    ],
    ids=[
        "norm_pdf_kwargs",
        "elementwise",
        "scalar_only",
        "scalar_method",
        "constant",
        "in_place",
        "mixed",
    ],
)
def test_hmm_emission_probs_equal_loop(emission_funcs, n_obs):
    """Test emission probs are identical to calling functions per observation."""
    all_obs = _emission_observations()
    obs = all_obs[np.linspace(0, len(all_obs) - 1, n_obs, dtype=int)]
    obs_before = obs.copy()

    emi_probs = HMM._make_emission_probs(emission_funcs, obs)

    np.testing.assert_array_equal(emi_probs, _loop_emission_probs(emission_funcs, obs))
    np.testing.assert_array_equal(obs, obs_before)


@pytest.mark.skipif(
    not run_test_for_class(HMM),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.parametrize("n_obs", [1, 2, 5, 150])
@pytest.mark.parametrize("func", [_not_elementwise_pdf, _peak_normalized_pdf])
def test_hmm_emission_probs_not_elementwise(func, n_obs):
    """Test fallback for functions that accept arrays but are not elementwise.

    Up to 5 observations, functions are always called per observation. Above that,
    only a sample is checked, so detection is a heuristic and not guaranteed.
    """
    all_obs = _emission_observations()
    obs = all_obs[np.linspace(0, len(all_obs) - 1, n_obs, dtype=int)]

    emi_probs = HMM._make_emission_probs([func], obs)

    np.testing.assert_array_equal(emi_probs, _loop_emission_probs([func], obs))


@pytest.mark.skipif(
    not run_test_for_class(HMM),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_hmm_emission_probs_vectorized():
    """Test elementwise functions are not called once per observation."""
    input_shapes = []

    def recording_pdf(x):
        input_shapes.append(np.shape(x))
        return _elementwise_pdf(x)

    obs = _emission_observations()
    HMM._make_emission_probs([recording_pdf], obs)

    # one call on all observations, then five scalar calls to check the result
    assert input_shapes == [obs.shape] + [()] * 5


@pytest.mark.skipif(
    not run_test_for_class(HMM),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_hmm_emission_probs_errors_raised():
    """Test genuine errors in emission functions are not hidden."""

    def broken_pdf(x):
        raise RuntimeError("broken emission function")

    with pytest.raises(RuntimeError, match="broken emission function"):
        HMM._make_emission_probs([broken_pdf], _emission_observations())


@pytest.mark.skipif(
    not run_test_for_class(HMM),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_hmm_predict_equal_loop(monkeypatch):
    """Test predict is identical to using one emission call per observation."""
    locs = [0, 5, 10]
    obs = _emission_observations(locs)
    emi_funcs = [(norm.pdf, {"loc": loc, "scale": 1}) for loc in locs]
    trans_mat = np.full((3, 3), 0.01) + np.eye(3) * 0.97

    predicted = HMM(emi_funcs, trans_mat).fit(obs).predict(obs)
    monkeypatch.setattr(HMM, "_make_emission_probs", staticmethod(_loop_emission_probs))
    expected = HMM(emi_funcs, trans_mat).fit(obs).predict(obs)

    assert len(expected) == 3  # one segment per state
    assert_frame_equal(predicted, expected)


@pytest.mark.skipif(
    not run_test_for_class(HMM),
    reason="skip test if required soft dependency for hmmlearn not available",
)
def test_reject_bad_inputs():
    """Demonstrate failute when initialized with bad inputs."""
    # test we get a ValueError if we don't use square trans_prob
    size = 2
    valid_emi_funcs = [(norm.pdf, {"loc": 0, "scale": 1}) for _ in range(size)]
    # trans_mat must be square:
    with pytest.raises(ValueError):
        HMM(
            emission_funcs=valid_emi_funcs,
            transition_prob_mat=asarray([[0.5, 0.5], [0.2, 0.8], [0.9, 0.1]]),
        )
    # trans_mat rows must sum to 1:
    with pytest.raises(ValueError):
        HMM(
            emission_funcs=valid_emi_funcs,
            transition_prob_mat=asarray([[10, 10], [0.2, 0.8]]),
        )
    # emi_funcs and trans mat must have shared dimension:
    with pytest.raises(ValueError):
        HMM(
            emission_funcs=valid_emi_funcs,
            transition_prob_mat=asarray(
                [[0.25, 0.25, 0.5], [0.2, 0.7, 0.1], [0.3, 0.3, 0.4]]
            ),
        )


@pytest.mark.skipif(
    not run_test_for_class(HMM),
    reason="skip test if required soft dependency for hmmlearn not available",
)
def test_hmm_behaves_as_expected_on_simple_input():
    """Test HMM is consistent with expected ground truth in simple ex."""
    # define the emission probs for our HMM model:
    centers = [3.5, -5]
    sd = [0.25 for i in centers]
    emi_funcs = [
        (norm.pdf, {"loc": mean, "scale": sd[ind]}) for ind, mean in enumerate(centers)
    ]
    hmm_est = HMM(emi_funcs, asarray([[0.25, 0.75], [0.666, 0.333]]))
    # generate synthetic data (or of course use your own!)
    obs = asarray([3.7, 3.2, 3.4, 3.6, -5.1, -5.2, -4.9])
    hmm_est = hmm_est.fit(obs)
    labels = hmm_est.transform(obs)
    labels = labels.values.flatten()
    ground_truth = asarray([0, 0, 0, 0, 1, 1, 1])
    assert array_equal(labels, ground_truth)
