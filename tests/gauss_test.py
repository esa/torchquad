import pytest
import scipy.special
import torch
from autoray import numpy as anp, astype, get_dtype_name, to_backend_dtype, to_numpy

import torchquad.integration.gaussian as gaussian_module
from torchquad import Trapezoid
from torchquad.integration.gaussian import (
    MAX_NODES_PER_DIMENSION,
    GaussLegendre,
    GaussLobattoLegendre,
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


def _complex_rule(node_factor, weight_factor):
    """Gauss-Legendre with its nodes and weights multiplied by constants"""
    integrator = GaussLegendre()

    def scaled_roots(n):
        roots, weights = scipy.special.roots_legendre(n)
        return roots * node_factor, weights * weight_factor

    integrator._root_fn = scaled_roots
    return integrator


def _run_complex_rule_tests(backend, precision):
    """Rules with complex nodes or weights keep their imaginary part."""
    domain = anp.array([[0.0, 1.0]], dtype=to_backend_dtype(precision, like=backend), like=backend)

    def integrand(points):
        # The cast is only needed by TensorFlow, which multiplies equal dtypes only.
        return astype(points[:, 0] ** 2, "complex128")

    # With nodes (1 + z * t) / 2 and t on [-1, 1], x**2 integrates to (1 + z**2 / 3) / 4.
    node_factor = 1 + 0.5j
    for integrator, expected in [
        (_complex_rule(1, 1j), 1j / 3),
        (_complex_rule(node_factor, 1), (1 + node_factor**2 / 3) / 4),
    ]:
        value = integrator.integrate(integrand, dim=1, N=9, integration_domain=domain)
        assert get_dtype_name(value) == "complex128"
        assert abs(complex(to_numpy(value)) - expected) < 1e-14


@pytest.mark.parametrize("integrator_class", [GaussLegendre, GaussLobattoLegendre, Trapezoid])
@pytest.mark.parametrize("compile_dtype", [torch.float32, torch.float64])
def test_compiled_torch_matches_integrate_in_each_precision(compile_dtype, integrator_class):
    """The compiled integrator agrees with integrate for domains of either precision."""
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
        assert value.dtype == expected.dtype
        epsilon = torch.finfo(expected.dtype).eps
        torch.testing.assert_close(value, expected, rtol=4 * epsilon, atol=0)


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

test_complex_rule_numpy_float64 = setup_test_for_backend(
    _run_complex_rule_tests, "numpy", "float64"
)
test_complex_rule_torch_float64 = setup_test_for_backend(
    _run_complex_rule_tests, "torch", "float64"
)
test_complex_rule_jax_float64 = setup_test_for_backend(_run_complex_rule_tests, "jax", "float64")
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


@pytest.mark.parametrize("n", [2, 3, 7])
def test_lobatto_endpoints_and_exactness(n):
    import numpy as np

    method = GaussLobattoLegendre()
    endpoints = []

    def powers(x):
        endpoints.extend(x[:, 0])
        return x ** np.arange(2 * n - 2)

    result = method.integrate(powers, dim=1, N=n, integration_domain=np.array([[0.0, 1.0]]))
    assert endpoints[0] == 0.0 and endpoints[-1] == 1.0
    np.testing.assert_allclose(result, 1 / np.arange(1, 2 * n - 1), rtol=1e-12)


def test_lobatto_tensor_product():
    import numpy as np

    result = GaussLobattoLegendre().integrate(
        lambda x: x[:, 0] * x[:, 1] ** 5,
        dim=2,
        N=(2, 4),
        integration_domain=np.array([[0.0, 2.0], [0.0, 1.0]]),
    )
    np.testing.assert_allclose(result, 1 / 3, rtol=1e-12)


def _run_lobatto_tests(backend, _precision):
    rule = GaussLobattoLegendre()
    for dim, count, tolerance in [(1, 32, 1e-9), (3, 32, 6e-3), (10, 3, 1e-7)]:
        if dim == 10 and backend == "tensorflow":
            continue  # TensorFlow does not implement 10D StridedSlice.
        errors, _ = compute_integration_test_errors(
            rule.integrate,
            {"dim": dim, "N": (count,) * dim},
            dim,
            use_complex=True,
            backend=backend,
        )
        assert max(errors) < tolerance


test_lobatto_numpy = setup_test_for_backend(_run_lobatto_tests, "numpy", "float64")
test_lobatto_torch = setup_test_for_backend(_run_lobatto_tests, "torch", "float64")
test_lobatto_jax = setup_test_for_backend(_run_lobatto_tests, "jax", "float64")
test_lobatto_tensorflow = setup_test_for_backend(_run_lobatto_tests, "tensorflow", "float64")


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
