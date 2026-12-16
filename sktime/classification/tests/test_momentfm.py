
"""Tests for the MomentFM classification dataset."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from sktime.classification.foundation_models.momentfm import (
    MomentFMClassifierPytorchDataset,
)


@pytest.mark.parametrize(
    "length, expected_pad",
    [
        (100, 412),
        (512, 0),
        (600, 0),
    ],
)
def test_momentfm_dataset_sequence_lengths(length, expected_pad):
    """Test padding and truncation for different sequence lengths."""
    X = np.arange(2 * length, dtype=np.float32).reshape(2, 1, length)
    y = np.array([0, 1])

    dataset = MomentFMClassifierPytorchDataset(y, X, "cpu")
    sample = dataset[0]

    expected_length = min(length, 512)

    assert dataset.pad_length == expected_pad
    assert dataset.X.shape == (2, 1, expected_length)
    assert sample["historical_X"].shape == (1, 512)
    assert sample["input_mask"].shape == (512,)

    expected_mask = torch.cat(
        [
            torch.ones(expected_length),
            torch.zeros(expected_pad),
        ]
    )

    torch.testing.assert_close(sample["input_mask"], expected_mask)
    assert sample["input_mask"].device == torch.device("cpu")


@pytest.mark.parametrize("label_shape", ["1d", "2d"])
def test_momentfm_dataset_truncation_with_label_shapes(label_shape):
    """Test truncation works with both 1D and 2D labels."""
    X = np.zeros((2, 1, 600), dtype=np.float32)

    if label_shape == "1d":
        y = np.array([0, 1])
    else:
        y = np.array([[0], [1]])

    dataset = MomentFMClassifierPytorchDataset(y, X, "cpu")

    assert dataset.X.shape == (2, 1, 512)
    assert dataset[0]["historical_X"].shape == (1, 512)
