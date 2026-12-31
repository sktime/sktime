"""Regression tests for RBFForecaster constructor defaults."""

from sktime.forecasting.rbf import RBFForecaster


def test_default_hidden_layers_are_not_shared_mutably(monkeypatch):
    """Extending a default layout must not change another instance."""
    monkeypatch.setattr(RBFForecaster, "_get_device", lambda self, device: device)
    first = RBFForecaster()
    second = RBFForecaster()

    first.hidden_layers += (128,)
    assert tuple(first.hidden_layers) == (64, 32, 128)
    assert tuple(second.hidden_layers) == (64, 32)

    custom = [24, 8]
    assert RBFForecaster(hidden_layers=custom).hidden_layers is custom
