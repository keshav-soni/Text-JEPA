"""Unit tests for SIGReg loss (Sketched Isotropic Gaussian Regularizer)."""

import pytest
import torch
from losses.sigreg import SIGRegLoss


def test_sigreg_gaussian_vs_collapsed():
    """Verify that a collapsed representation incurs much higher loss than isotropic Gaussian."""
    sigreg = SIGRegLoss(num_projections=64)
    batch_size = 64
    dim = 64

    # Case 1: True standard normal samples
    z_gaussian = torch.randn(batch_size, dim)
    loss_gaussian, diag_g = sigreg(z_gaussian)

    # Case 2: Degenerate collapsed representations (all samples identical)
    z_collapsed = torch.zeros(batch_size, dim)
    loss_collapsed, diag_c = sigreg(z_collapsed)

    # Collapsed representation MUST have significantly higher regularizer penalty
    assert loss_collapsed.item() > loss_gaussian.item()
    assert diag_c["latent_avg_std"] == 0.0
    assert diag_g["latent_avg_std"] > 0.8


def test_sigreg_backward():
    """Verify gradients properly backpropagate through SIGReg into representations."""
    sigreg = SIGRegLoss(num_projections=32)
    z = torch.randn(16, 64, requires_grad=True)

    loss, _ = sigreg(z)
    loss.backward()

    assert z.grad is not None
    assert not torch.isnan(z.grad).any()


def test_matches_independent_characteristic_function_integral():
    """Check frequency-window normalization without a batch multiplier."""
    samples = torch.tensor([[-1.5], [-0.3], [0.7], [2.0]], dtype=torch.float64)
    frequency = torch.linspace(-3, 3, 20001, dtype=torch.float64)
    phase = frequency[:, None] * samples[:, 0]
    empirical_real = phase.cos().mean(dim=1)
    empirical_imaginary = phase.sin().mean(dim=1)
    target = torch.exp(-0.5 * frequency.square())
    integrand = ((empirical_real - target).square() + empirical_imaginary.square()) * target
    expected = torch.trapezoid(integrand, frequency)
    # A finer upstream grid checks convergence to an independent dense integral.
    # In one dimension random directions are +/-1 and give the same discrepancy.
    actual, _ = SIGRegLoss(num_projections=1, knots=1025)(samples.float())
    torch.testing.assert_close(actual.double(), expected, atol=1e-5, rtol=1e-5)


def test_repeating_batch_preserves_discrepancy_and_aggregate_gradients():
    samples = torch.tensor([[-1.5, 0.2], [-0.3, -0.8], [0.7, 1.4], [2.0, 0.5]], requires_grad=True)
    loss = SIGRegLoss(num_projections=16)
    torch.manual_seed(42)
    original, _ = loss(samples)
    original_gradient = torch.autograd.grad(original, samples)[0]
    torch.manual_seed(42)
    repeated, _ = loss(samples.repeat(3, 1))
    repeated_gradient = torch.autograd.grad(repeated, samples)[0]
    torch.testing.assert_close(repeated, original)
    torch.testing.assert_close(repeated_gradient, original_gradient)


def test_standard_normal_beats_collapsed_shifted_and_rescaled():
    probabilities = (torch.arange(512, dtype=torch.float32) + 0.5) / 512
    samples = torch.distributions.Normal(0.0, 1.0).icdf(probabilities)[:, None]
    loss = SIGRegLoss(num_projections=1)
    normal, _ = loss(samples)
    assert normal < 0.01
    for alternative in (torch.zeros_like(samples), samples * 0.25, samples * 4, samples + 2):
        penalty, _ = loss(alternative)
        assert penalty > normal + 0.05


def test_default_settings_and_registered_device_buffers():
    loss = SIGRegLoss().to("cpu")
    assert loss.num_projections == 1024
    assert loss.regularizer.t.numel() == 17
    assert set(dict(loss.named_buffers())) == {"regularizer.t", "regularizer.phi", "regularizer.weights"}
    assert all(buffer.device.type == "cpu" for buffer in loss.buffers())


@pytest.mark.parametrize("kwargs", [{"num_projections": 0}, {"knots": 1}])
def test_rejects_invalid_settings(kwargs):
    with pytest.raises(ValueError):
        SIGRegLoss(**kwargs)


def test_singleton_has_finite_loss_diagnostics_and_gradients():
    samples = torch.randn(1, 8, requires_grad=True)
    loss, diagnostics = SIGRegLoss(num_projections=8)(samples)
    loss.backward()
    assert torch.isfinite(loss)
    assert samples.grad is not None and torch.isfinite(samples.grad).all()
    assert diagnostics["latent_avg_std"] == 0.0
    assert all(torch.isfinite(torch.tensor(value)) for value in diagnostics.values())


@pytest.mark.parametrize("shape", [(0, 8), (4, 0), (0, 4, 8), (4, 0, 8), (4, 8, 0), (8,), (2, 3, 4, 8)])
def test_rejects_empty_or_non_matrix_embeddings(shape):
    with pytest.raises(ValueError, match="nonempty"):
        SIGRegLoss()(torch.empty(shape))


@pytest.mark.parametrize("horizons", [1, 2, 4])
def test_horizons_average_independent_batch_discrepancies_and_gradients(horizons):
    torch.manual_seed(19)
    states = torch.randn(horizons, 8, 5, requires_grad=True)
    loss_fn = SIGRegLoss(num_projections=16)
    # Each separate call must use the same random directions as the joint call.
    torch.manual_seed(42)
    actual, diagnostics = loss_fn(states)
    separate = []
    separate_diagnostics = []
    for state in states:
        torch.manual_seed(42)
        loss, diag = loss_fn(state)
        separate.append(loss)
        separate_diagnostics.append(diag)
    expected = torch.stack(separate).mean()
    torch.testing.assert_close(actual, expected)
    actual_grad = torch.autograd.grad(actual, states, retain_graph=True)[0]
    expected_grad = torch.autograd.grad(expected, states)[0]
    torch.testing.assert_close(actual_grad, expected_grad)
    assert torch.isfinite(actual_grad).all()
    assert (actual_grad.abs().sum(dim=(1, 2)) > 0).all()
    for key, value in diagnostics.items():
        assert value == pytest.approx(sum(d[key] for d in separate_diagnostics) / horizons)


def test_horizon_statistics_do_not_pool_temporal_variation_into_batch_diversity():
    # Every horizon is collapsed, even though states differ between horizons.
    states = torch.tensor([-2., -1., 1., 2.])[:, None, None].expand(4, 8, 1)
    loss_fn = SIGRegLoss(num_projections=1)
    separate, diagnostics = loss_fn(states)
    pooled, _ = loss_fn(states.reshape(-1, 1))
    assert separate > pooled
    assert diagnostics['latent_avg_std'] == 0
    assert diagnostics['latent_mean_norm'] == 1.5
