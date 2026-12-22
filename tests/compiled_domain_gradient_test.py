"""Regression tests for gradients through compiled Newton-Cotes grids."""

import pytest

from torchquad import Boole, Simpson, Trapezoid


@pytest.mark.parametrize("integrator_class", [Trapezoid, Simpson, Boole])
@pytest.mark.parametrize("grad_first", [False, True])
def test_torch_compiled_domain_gradient_tracks_each_call(integrator_class, grad_first):
    torch = pytest.importorskip("torch")
    integrate = integrator_class().get_jit_compiled_integrate(dim=1, N=5, backend="torch")

    def linear(points):
        return 3 * points[:, 0] + 2

    for dtype in (torch.float32, torch.float64):
        for requires_grad in (grad_first, not grad_first, grad_first):
            domain = torch.tensor([[-0.5, 1.5]], dtype=dtype, requires_grad=requires_grad)
            result = integrate(linear, domain)
            # The linear integrand is integrated exactly by all three rules.
            torch.testing.assert_close(result, domain.new_tensor(7.0))
            assert result.requires_grad == requires_grad
            if requires_grad:
                (gradient,) = torch.autograd.grad(result, domain)
                # Derivatives with respect to the lower and upper bounds are -f(a) and f(b).
                torch.testing.assert_close(gradient, domain.new_tensor([[-0.5, 6.5]]))
