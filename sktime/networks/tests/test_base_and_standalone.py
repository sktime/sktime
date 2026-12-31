"""Unit tests for BaseDeepNetwork and standalone networks."""

import pytest
from skbase.utils.dependencies import _check_soft_dependencies

from sktime.networks.base import BaseDeepNetwork
from sktime.networks.cinn import CINNNetwork
from sktime.networks.es_rnn import ESRNN, PinballLoss
from sktime.networks.rbf import RBFLayer, RBFNetwork
from sktime.networks.scinet import SCINet, Splitting
from sktime.tests.test_switch import run_test_module_changed

HAS_TORCH = _check_soft_dependencies("torch", severity="none")
HAS_FREIA = _check_soft_dependencies(["torch", "FrEIA"], severity="none")


class _DummyNetwork(BaseDeepNetwork):
    """Minimal concrete subclass of BaseDeepNetwork for testing."""

    def __init__(self, flag=False):
        self.flag = flag
        self.post_init_called = False
        super().__init__()

    def __post_init__(self):
        self.post_init_called = True


class _MissingDepNetwork(BaseDeepNetwork):
    """Concrete subclass declaring an unavailable soft dependency."""

    _tags = {
        "python_dependencies": "definitely_nonexistent_package_for_sktime_test",
    }

    def __init__(self):
        self.post_init_called = False
        super().__init__()

    def __post_init__(self):
        self.post_init_called = True


@pytest.mark.skipif(
    not run_test_module_changed("sktime.networks"),
    reason="run test only if networks module has changed",
)
class TestBaseDeepNetwork:
    """Tests for sktime.networks.base.BaseDeepNetwork."""

    def test_default_tags(self):
        """BaseDeepNetwork exposes expected default tags."""
        net = _DummyNetwork()
        assert net.get_tag("object_type") == "network"
        assert net.get_tag("property:randomness") == "stochastic"
        assert net.get_tag("capability:random_state") is True

    def test_post_init_called_when_deps_met(self):
        """__post_init__ runs automatically when soft dependencies are available."""
        net = _DummyNetwork(flag=True)
        assert net.post_init_called is True
        assert net.flag is True

    def test_missing_dep_warns_and_skips_post_init(self):
        """Missing soft dependency emits a warning and skips __post_init__."""
        with pytest.warns(Warning):
            net = _MissingDepNetwork()
        assert net.post_init_called is False

    def test_build_network_raises_not_implemented(self):
        """Abstract build_network raises NotImplementedError."""
        net = _DummyNetwork()
        with pytest.raises(NotImplementedError):
            net.build_network(input_shape=(10, 1))


@pytest.mark.skipif(
    not run_test_module_changed("sktime.networks"),
    reason="run test only if networks module has changed",
)
class TestStandaloneNetworkWrappers:
    """Dependency-free tests for standalone network wrapper APIs."""

    def test_cinn_init_stores_params(self):
        """CINNNetwork stores constructor hyperparameters."""
        net = CINNNetwork(
            horizon=6,
            cond_features=3,
            encoded_cond_size=16,
            num_coupling_layers=2,
            hidden_dim_size=32,
        )
        assert net.horizon == 6
        assert net.cond_features == 3
        assert net.encoded_cond_size == 16
        assert net.num_coupling_layers == 2
        assert net.hidden_dim_size == 32

    def test_esrnn_init_stores_params(self):
        """ESRNN stores constructor hyperparameters."""
        net = ESRNN(
            input_shape=2,
            hidden_size=8,
            pred_len=4,
            num_layer=2,
            season1_length=12,
            season2_length=4,
            seasonality="double",
        )
        assert net.input_shape == 2
        assert net.hidden_size == 8
        assert net.pred_len == 4
        assert net.num_layer == 2
        assert net.season1_length == 12
        assert net.season2_length == 4
        assert net.seasonality == "double"

    def test_scinet_init_stores_params(self):
        """SCINet stores constructor hyperparameters."""
        net = SCINet(
            pred_len=4,
            seq_len=16,
            input_dim=3,
            hid_size=2,
            num_stacks=1,
            num_levels=2,
            kernel=3,
            dropout=0.1,
        )
        assert net.pred_len == 4
        assert net.seq_len == 16
        assert net.input_dim == 3
        assert net.hid_size == 2
        assert net.num_stacks == 1
        assert net.num_levels == 2
        assert net.kernel == 3
        assert net.dropout == 0.1

    @pytest.mark.skipif(HAS_TORCH, reason="only verifies missing-torch fallback")
    def test_rbf_raises_import_error_without_torch(self):
        """RBFLayer and RBFNetwork raise ImportError when torch is unavailable."""
        with pytest.raises(ImportError, match="torch"):
            RBFLayer(in_features=4, out_features=8)
        with pytest.raises(ImportError, match="torch"):
            RBFNetwork(input_size=4, hidden_size=8, output_size=2)


@pytest.mark.skipif(
    not run_test_module_changed("sktime.networks") or not HAS_TORCH,
    reason="run only if networks changed and torch is installed",
)
class TestStandaloneNetworksTorch:
    """PyTorch forward-pass and validation tests for standalone networks."""

    @pytest.mark.parametrize(
        "rbf_type", ["gaussian", "multiquadric", "inverse_multiquadric"]
    )
    def test_rbf_layer_forward_shapes(self, rbf_type):
        """RBFLayer produces expected shapes for 1D and 2D inputs."""
        import torch

        layer = RBFLayer(in_features=4, out_features=6, rbf_type=rbf_type)
        out_2d = layer(torch.randn(5, 4))
        assert out_2d.shape == (5, 6)

        out_1d = layer(torch.randn(4))
        assert out_1d.shape == (1, 6)

    def test_rbf_layer_invalid_type_raises(self):
        """RBFLayer rejects unsupported kernel types."""
        with pytest.raises(ValueError, match="rbf_type"):
            RBFLayer(in_features=4, out_features=6, rbf_type="invalid")

    def test_rbf_layer_custom_centers(self):
        """RBFLayer accepts user-provided center tensors."""
        import torch

        centers = torch.zeros(3, 4)
        layer = RBFLayer(in_features=4, out_features=3, centers=centers)
        out = layer(torch.zeros(2, 4))
        assert out.shape == (2, 3)
        assert torch.allclose(out, torch.ones(2, 3))

    @pytest.mark.parametrize("mode,expected_out", [("ar", 1), ("direct", 5)])
    def test_rbf_network_forward_modes(self, mode, expected_out):
        """RBFNetwork outputs expected shape for ar and direct modes."""
        import torch

        net = RBFNetwork(
            input_size=4,
            hidden_size=8,
            output_size=5,
            hidden_layers=[16],
            mode=mode,
            dropout_rate=0.0,
        )
        out = net(torch.randn(3, 4))
        assert out.shape == (3, expected_out)

    def test_rbf_network_invalid_activation_raises(self):
        """RBFNetwork rejects unsupported activation names."""
        with pytest.raises(ValueError, match="Unsupported activation"):
            RBFNetwork(
                input_size=4,
                hidden_size=8,
                output_size=2,
                activation="not_an_activation",
            )

    def test_scinet_splitting_even_odd(self):
        """Splitting separates even and odd time steps."""
        import torch

        splitter = Splitting()._build()
        x = torch.arange(2 * 6 * 3, dtype=torch.float32).reshape(2, 6, 3)
        even, odd = splitter(x)
        assert even.shape == (2, 3, 3)
        assert odd.shape == (2, 3, 3)
        assert torch.equal(even, x[:, ::2, :])
        assert torch.equal(odd, x[:, 1::2, :])

    def test_scinet_forward_shape(self):
        """SCINet forward pass returns expected prediction shape."""
        import torch

        model = SCINet(
            pred_len=4,
            seq_len=16,
            input_dim=3,
            hid_size=1,
            num_stacks=1,
            num_levels=2,
            kernel=3,
            dropout=0.0,
        )._build()
        x = torch.randn(2, 16, 3)
        out, _ = model(x)
        assert out.shape == (2, 4, 3)

    def test_pinball_loss(self):
        """PinballLoss returns zero for exact predictions and positive otherwise."""
        import torch

        loss_fn = PinballLoss(tau=0.5)
        target = torch.tensor([1.0, 2.0, 3.0])
        assert torch.isclose(loss_fn(target, target), torch.tensor(0.0))
        assert loss_fn(target + 1.0, target).item() == pytest.approx(0.5)

    @pytest.mark.parametrize("seasonality", ["nonseasonal", "single", "double"])
    def test_esrnn_forward_shape(self, seasonality):
        """ESRNN forward pass returns expected shape for each seasonality mode."""
        import torch

        model = ESRNN(
            input_shape=1,
            hidden_size=4,
            pred_len=3,
            num_layer=1,
            season1_length=4,
            season2_length=2,
            seasonality=seasonality,
        )._build()
        x = torch.rand(2, 8, 1) + 0.5
        out = model(x)
        assert out.shape == (2, 3, 1)


@pytest.mark.skipif(
    not run_test_module_changed("sktime.networks") or not HAS_FREIA,
    reason="run only if networks changed and torch + FrEIA are installed",
)
class TestCINNNetworkTorch:
    """Forward and reverse pass tests for CINNNetwork."""

    def test_cinn_forward_and_reverse(self):
        """CINNNetwork forward and reverse_sample preserve expected shapes."""
        import torch

        net = CINNNetwork(
            horizon=4,
            cond_features=2,
            encoded_cond_size=8,
            num_coupling_layers=2,
            hidden_dim_size=16,
        ).build()
        x = torch.randn(3, 4)
        c = torch.randn(3, 2 * 4)
        z, jac = net(x, c)
        assert z.shape == (3, 4)
        assert jac.shape == (3,)
        rec = net.reverse_sample(z, c)
        assert rec.shape == (3, 4)
