import math

import pytest
import scipy.special
import torch
from autoray import numpy as anp, astype, get_dtype_name, to_backend_dtype, to_numpy

import torchquad.integration.gaussian as gaussian_module
from torchquad import Trapezoid
from torchquad.integration.gaussian import (
    MAX_NODES_PER_DIMENSION,
    GaussLegendre,
    Gaussian,
)
from helper_functions import (
    compute_integration_test_errors,
    setup_test_for_backend,
)


def _run_gaussian_tests(backend, _precision):
    """Test the integrate function in integration.gaussian for the given backend."""

    gauss = GaussLegendre()

    # 1D Tests
    N = 60

    errors, funcs = compute_integration_test_errors(
        gauss.integrate,
        {"N": N, "dim": 1},
        integration_dim=1,
        use_complex=True,
        backend=backend,
    )
    print(f"1D {gauss} Test passed. N: {N}, backend: {backend}, Errors: {errors}")
    # Polynomials up to degree 2N-1 can be integrated almost exactly with gaussian.
    for err, test_function in zip(errors, funcs):
        assert test_function.get_order() > (2 * N - 1) or err < 7e-11
    for error in errors:
        assert error < 7e-11

    N = 2  # integration points, here 2 for order check (2 points should lead to almost 0 err for low order polynomials)

    errors, funcs = compute_integration_test_errors(
        gauss.integrate,
        {"N": N, "dim": 1},
        integration_dim=1,
        use_complex=True,
        backend=backend,
    )
    print(f"1D {gauss} Test passed. N: {N}, backend: {backend}, Errors: {errors}")
    # All polynomials up to degree 3 = 2N-1 should be 0, others should be good as well.
    # If this breaks check if test functions in helper_functions changed.
    for err, test_function in zip(errors, funcs):
        assert test_function.get_order() > 3 or err < 8e-15
    for error in errors[:2]:
        assert error < 1e-15

    # 3D Tests
    N = 60**3

    errors, funcs = compute_integration_test_errors(
        gauss.integrate,
        {"N": N, "dim": 3},
        integration_dim=3,
        use_complex=True,
        backend=backend,
    )
    print(f"3D {gauss} Test passed. N: {N}, backend: {backend}, Errors: {errors}")
    for err, test_function in zip(errors, funcs):
        assert test_function.get_order() > 1 or (
            err < 1e-12 if test_function.is_integrand_1d else err < 1e-11
        )
    for error in errors:
        assert error < 6e-3

    # Tensorflow crashes with an Op:StridedSlice UnimplementedError with 10
    # dimensions
    if backend == "tensorflow":
        print("Skipping tensorflow 10D tests")
        return

    # 10D Tests
    N = (60**3) * 3

    errors, funcs = compute_integration_test_errors(
        gauss.integrate,
        {"N": N, "dim": 10},
        integration_dim=10,
        use_complex=True,
        backend=backend,
    )
    print(f"10D {gauss} Test passed. N: {N}, backend: {backend}, Errors: {errors}")
    for err, test_function in zip(errors, funcs):
        assert test_function.get_order() > 60 or err < 4e-09  # poly order should be relatively high
    for error in errors:
        assert error < 1e-5

    # JIT Tests
    if backend != "numpy":
        N = 60
        jit_integrate = None

        def integrate(*args, **kwargs):
            # this function initializes the jit_integrate variable with a jit'ed integrate function
            # which is then re-used on all other integrations (as is the point of JIT).
            nonlocal jit_integrate
            if jit_integrate is None:
                jit_integrate = gauss.get_jit_compiled_integrate(dim=1, N=N, backend=backend)
            return jit_integrate(*args, **kwargs)

        errors, funcs = compute_integration_test_errors(
            integrate,
            {},
            integration_dim=1,
            use_complex=True,
            backend=backend,
            filter_test_functions=lambda x: x.is_integrand_1d,
        )

        print(f"1D Gaussian JIT Test passed. N: {N}, backend: {backend}, Errors: {errors}")
        # Polynomials up to degree 2N-1 can be integrated almost exactly with gaussian.
        for err, test_function in zip(errors, funcs):
            assert test_function.get_order() > (2 * N - 1) or err < 2e-10
        for error in errors:
            assert error < 7e-11

        jit_integrate = None  # set to None again so can be re-used with new integrand shape

        errors, funcs = compute_integration_test_errors(
            integrate,
            {},
            integration_dim=1,
            use_complex=True,
            backend=backend,
            filter_test_functions=lambda x: x.integrand_dims == [2, 2, 2],
        )
        print(
            f"1D Gaussian JIT Test passed for [2, 2, 2] dimensional integrands. N: {N}, backend: {backend}, Errors: {errors}"
        )
        for err, test_function in zip(errors, funcs):
            assert test_function.get_order() > 1 or err < 2e-10
        for error in errors:
            assert error < 1e-5


def _run_default_node_tests(backend, _precision):
    """N=None uses the documented three Gaussian nodes per dimension."""
    for integrator_class in [Gaussian, GaussLegendre]:
        for dim in [1, 3]:
            integrator = integrator_class()
            value = integrator.integrate(
                lambda points: points[:, 0] ** 4,
                dim=dim,
                N=None,
                integration_domain=[[-1.0, 1.0]] * dim,
                backend=backend,
            )
            assert abs(float(to_numpy(value)) - 2**dim / 5) < 1e-12
            assert integrator._nr_of_fevals == 3**dim


def _run_default_jit_node_tests(backend, _precision):
    """The compiled Gaussian factory works without an explicit N argument."""
    integrate = GaussLegendre().get_jit_compiled_integrate(dim=1, backend=backend)
    for endpoint in [1.0, 2.0]:
        domain = anp.array(
            [[0.0, endpoint]], like=backend, dtype=to_backend_dtype("float64", like=backend)
        )
        value = integrate(lambda points: points[:, 0] ** 4, domain)
        assert abs(float(to_numpy(value)) - endpoint**5 / 5) < 1e-12


def _run_default_jit_factory_tests(backend, _precision):
    """The default node count can be resolved before TensorFlow tracing."""
    assert callable(GaussLegendre().get_jit_compiled_integrate(dim=1, backend=backend))


def _float32_domain(backend):
    return anp.array([[-1.0, 1.0]], like=backend, dtype=to_backend_dtype("float32", like=backend))


# Integral of exp over [-1, 1]; the Gaussian base class always integrates over [-1, 1].
_EXP_INTEGRAL = math.e - 1.0 / math.e


def _run_float32_tests(backend, _precision):
    """A float32 domain gives float32 points and a float32 result (#279)."""

    def integrand(points):
        assert get_dtype_name(points) == "float32"
        return anp.exp(points[:, 0])

    for integrator in [Gaussian(), GaussLegendre()]:
        value = integrator.integrate(
            integrand, dim=1, N=11, integration_domain=_float32_domain(backend), backend=backend
        )
        assert get_dtype_name(value) == "float32"
        assert abs(float(to_numpy(value)) - _EXP_INTEGRAL) < 1e-6


def _run_float32_jit_tests(backend, _precision):
    """The compiled GaussLegendre integrator keeps a float32 domain's precision (#279)."""
    integrate = GaussLegendre().get_jit_compiled_integrate(dim=1, N=11, backend=backend)
    for _ in range(2):
        value = integrate(lambda points: anp.exp(points[:, 0]), _float32_domain(backend))
        assert get_dtype_name(value) == "float32"
        assert abs(float(to_numpy(value)) - _EXP_INTEGRAL) < 1e-6


class _GaussHermite(Gaussian):
    """The custom integrator of the tutorial, with nodes and weights of its own"""

    def __init__(self):
        super().__init__()
        self._root_fn = scipy.special.roots_hermite

    @staticmethod
    def _apply_composite_rule(cur_dim_areas, dim, hs, domain):
        for _ in range(dim):
            cur_dim_areas = anp.sum(cur_dim_areas, axis=len(cur_dim_areas.shape) - 1)
        return cur_dim_areas


def _run_float32_subclass_tests(backend, _precision):
    """Subclasses need no dtype handling of their own to keep a float32 domain's precision."""
    value = _GaussHermite().integrate(
        lambda points: 1.0 - points[:, 0],
        dim=1,
        N=20,
        integration_domain=_float32_domain(backend),
    )
    assert get_dtype_name(value) == "float32"
    assert abs(float(to_numpy(value)) - math.sqrt(math.pi)) < 1e-6


def _complex_rule(node_factor, weight_factor):
    """Gauss-Legendre with its nodes and weights multiplied by constants"""
    integrator = GaussLegendre()

    def scaled_roots(n):
        roots, weights = scipy.special.roots_legendre(n)
        return roots * node_factor, weights * weight_factor

    integrator._root_fn = scaled_roots
    return integrator


def _run_complex_rule_tests(backend, precision):
    """Rules with complex nodes or weights keep their imaginary part in either precision."""
    domain = anp.array([[0.0, 1.0]], dtype=to_backend_dtype(precision, like=backend), like=backend)
    complex_dtype = {"float32": "complex64", "float64": "complex128"}[precision]
    tolerance = {"float32": 1e-6, "float64": 1e-14}[precision]

    def integrand(points):
        # The cast is only needed by TensorFlow, which multiplies equal dtypes only.
        return astype(points[:, 0] ** 2, complex_dtype)

    # With nodes (1 + z * t) / 2 and t on [-1, 1], x**2 integrates to (1 + z**2 / 3) / 4.
    node_factor = 1 + 0.5j
    for integrator, expected in [
        (_complex_rule(1, 1j), 1j / 3),
        (_complex_rule(node_factor, 1), (1 + node_factor**2 / 3) / 4),
    ]:
        value = integrator.integrate(integrand, dim=1, N=9, integration_domain=domain)
        assert get_dtype_name(value) == complex_dtype
        assert abs(complex(to_numpy(value)) - expected) < tolerance


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_compiled_torch_keeps_complex_weights(dtype):
    """Compiled rules keep the imaginary part of their weights, too."""
    domain = torch.tensor([[0.0, 1.0]], dtype=dtype)
    integrate = _complex_rule(1, 1j).get_jit_compiled_integrate(
        dim=1, N=9, integration_domain=domain
    )
    value = integrate(lambda points: points[:, 0] ** 2, domain)
    assert value.dtype == dtype.to_complex()
    assert abs(complex(value) - 1j / 3) < 4 * torch.finfo(dtype).eps


@pytest.mark.parametrize("integrator_class", [GaussLegendre, Trapezoid])
@pytest.mark.parametrize("compile_dtype", [torch.float32, torch.float64])
def test_compiled_torch_follows_domain_precision(compile_dtype, integrator_class):
    """The compiled integrator uses the precision of each domain it is called with."""
    integrator = integrator_class()

    def integrand(points):
        return torch.exp(points[:, 0])

    integrate = integrator.get_jit_compiled_integrate(
        dim=1, N=21, integration_domain=torch.tensor([[-1.0, 1.0]], dtype=compile_dtype)
    )
    for dtype in [torch.float32, torch.float64, torch.float32]:
        domain = torch.tensor([[-1.0, 1.0]], dtype=dtype)
        value = integrate(integrand, domain)
        expected = integrator.integrate(integrand, dim=1, N=21, integration_domain=domain)
        assert value.dtype == dtype
        torch.testing.assert_close(value, expected, rtol=4 * torch.finfo(dtype).eps, atol=0)


def _run_node_limit_tests(backend, _precision):
    """Too many nodes per dimension must raise before allocating, on every backend.

    The nodes are the eigenvalues of an ``n x n`` companion matrix. Asking for
    ``dim=1, N=10**6`` used to reach NumPy and fail with a bare
    ``MemoryError: Unable to allocate 7450.6 GiB``, which names neither the
    argument at fault nor a way forward -- and only after an unbounded wait.
    """
    gauss = GaussLegendre()
    domain = [[0.0, 1.0]]

    with pytest.raises(ValueError) as excinfo:
        gauss.integrate(lambda x: x[:, 0], dim=1, N=10**6, integration_domain=domain)

    message = str(excinfo.value)
    # The message has to carry enough to act on: the offending count, the limit,
    # the reason, and the fact that N is per-dimension rather than total.
    assert "1000000" in message, message
    assert str(MAX_NODES_PER_DIMENSION) in message, message
    assert "per dimension" in message, message
    assert "GiB" in message, message


def _run_node_limit_boundary_tests(backend, _precision):
    """The limit counts nodes per dimension, not in total, and is inclusive.

    A total-N check would wrongly reject a high-dimensional call: at ``dim=3``,
    an ``N`` far above the limit is only ``N**(1/3)`` nodes along each axis.
    """
    gauss = GaussLegendre()

    # A million points in total, but only 100 nodes per dimension, so allowed.
    value = gauss.integrate(lambda x: x[:, 0], dim=3, N=100**3, integration_domain=[[0.0, 1.0]] * 3)
    assert abs(float(value) - 0.5) < 1e-10, value

    # Lower the limit to probe the boundary itself. Testing it at the real value
    # would mean diagonalizing a 10000 x 10000 matrix just to prove an
    # off-by-one, so the constant is patched instead of the assertion weakened.
    original_limit = gaussian_module.MAX_NODES_PER_DIMENSION
    gaussian_module.MAX_NODES_PER_DIMENSION = 50
    try:
        at_limit = GaussLegendre()._cached_points_and_weights(50)
        assert len(at_limit[0]) == 50, "the limit must be inclusive"

        with pytest.raises(ValueError, match="above the limit of 50"):
            GaussLegendre()._cached_points_and_weights(51)
    finally:
        gaussian_module.MAX_NODES_PER_DIMENSION = original_limit


test_integrate_numpy = setup_test_for_backend(_run_gaussian_tests, "numpy", "float64")
test_integrate_torch = setup_test_for_backend(_run_gaussian_tests, "torch", "float64")
test_integrate_jax = setup_test_for_backend(_run_gaussian_tests, "jax", "float64")
test_integrate_tensorflow = setup_test_for_backend(_run_gaussian_tests, "tensorflow", "float64")

test_default_nodes_numpy = setup_test_for_backend(_run_default_node_tests, "numpy", "float64")
test_default_nodes_torch = setup_test_for_backend(_run_default_node_tests, "torch", "float64")
test_default_nodes_jax = setup_test_for_backend(_run_default_node_tests, "jax", "float64")
test_default_nodes_tensorflow = setup_test_for_backend(
    _run_default_node_tests, "tensorflow", "float64"
)

test_default_jit_nodes_torch = setup_test_for_backend(
    _run_default_jit_node_tests, "torch", "float64"
)
test_default_jit_nodes_jax = setup_test_for_backend(_run_default_jit_node_tests, "jax", "float64")
test_default_jit_factory_tensorflow = setup_test_for_backend(
    _run_default_jit_factory_tests, "tensorflow", "float64"
)

test_float32_numpy = setup_test_for_backend(_run_float32_tests, "numpy", "float32")
test_float32_torch = setup_test_for_backend(_run_float32_tests, "torch", "float32")
test_float32_jax = setup_test_for_backend(_run_float32_tests, "jax", "float32")
test_float32_tensorflow = setup_test_for_backend(_run_float32_tests, "tensorflow", "float32")
test_float32_subclass_numpy = setup_test_for_backend(
    _run_float32_subclass_tests, "numpy", "float32"
)
test_float32_subclass_torch = setup_test_for_backend(
    _run_float32_subclass_tests, "torch", "float32"
)
test_float32_subclass_jax = setup_test_for_backend(_run_float32_subclass_tests, "jax", "float32")
test_float32_subclass_tensorflow = setup_test_for_backend(
    _run_float32_subclass_tests, "tensorflow", "float32"
)
test_float32_jit_torch = setup_test_for_backend(_run_float32_jit_tests, "torch", "float32")
test_float32_jit_tensorflow = setup_test_for_backend(
    _run_float32_jit_tests, "tensorflow", "float32"
)
test_float32_jit_jax = setup_test_for_backend(_run_float32_jit_tests, "jax", "float32")

test_complex_rule_numpy_float32 = setup_test_for_backend(
    _run_complex_rule_tests, "numpy", "float32"
)
test_complex_rule_numpy_float64 = setup_test_for_backend(
    _run_complex_rule_tests, "numpy", "float64"
)
test_complex_rule_torch_float32 = setup_test_for_backend(
    _run_complex_rule_tests, "torch", "float32"
)
test_complex_rule_torch_float64 = setup_test_for_backend(
    _run_complex_rule_tests, "torch", "float64"
)
test_complex_rule_jax_float32 = setup_test_for_backend(_run_complex_rule_tests, "jax", "float32")
test_complex_rule_jax_float64 = setup_test_for_backend(_run_complex_rule_tests, "jax", "float64")
test_complex_rule_tensorflow_float32 = setup_test_for_backend(
    _run_complex_rule_tests, "tensorflow", "float32"
)
test_complex_rule_tensorflow_float64 = setup_test_for_backend(
    _run_complex_rule_tests, "tensorflow", "float64"
)

test_node_limit_numpy = setup_test_for_backend(_run_node_limit_tests, "numpy", "float64")
test_node_limit_torch = setup_test_for_backend(_run_node_limit_tests, "torch", "float64")
test_node_limit_jax = setup_test_for_backend(_run_node_limit_tests, "jax", "float64")
test_node_limit_tensorflow = setup_test_for_backend(_run_node_limit_tests, "tensorflow", "float64")

test_node_limit_boundary_numpy = setup_test_for_backend(
    _run_node_limit_boundary_tests, "numpy", "float64"
)
test_node_limit_boundary_torch = setup_test_for_backend(
    _run_node_limit_boundary_tests, "torch", "float64"
)


if __name__ == "__main__":
    # used to run this test individually
    test_integrate_numpy()
    test_integrate_torch()
    test_integrate_jax()
    test_integrate_tensorflow()
    test_node_limit_numpy()
    test_node_limit_torch()
    test_node_limit_jax()
    test_node_limit_tensorflow()
    test_node_limit_boundary_numpy()
    test_node_limit_boundary_torch()
