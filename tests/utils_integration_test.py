from autoray import numpy as anp
from autoray import infer_backend, get_dtype_name, to_backend_dtype
import importlib
import pytest
import random
import warnings

from torchquad.integration.utils import (
    _linspace_with_grads,
    _add_at_indices,
    _add_at_indices_in_order,
    _cumsum_in_order,
    _setup_integration_domain,
    _is_compiling,
    _torch_export,
    _torch_record_function,
    expand_func_values_and_squeeze_integral,
)
from torchquad.utils.set_precision import set_precision
from torchquad.utils.enable_cuda import enable_cuda


def _run_tests_with_all_backends(func, func_extra_args=[{}]):
    """Run a test function with all backends and supported precisions

    Args:
        func (function(dtype_name, backend, ...)): Function which runs tests
        func_extra_args (list of dicts, optional): List of extra arguments which are passed to func. Defaults to one execution with no extra arguments.
    """
    # If JAX is tested before Tensorflow here, an out of memory error can
    # happen because both allocate all memory on the GPU by default.
    # The XLA_PYTHON_CLIENT_PREALLOCATE=false environment variable
    # avoids the crash of JAX.
    # For some reason it also does not crash if Tensorflow is tested
    # before JAX, which is done here.
    # Calling block_until_ready on all arrays created with JAX instead
    # of changing the tests order did not avoid the crash for some
    # reason.
    for backend in ["numpy", "torch", "tensorflow", "jax"]:
        if importlib.util.find_spec(backend) is None:
            warnings.warn(f"Backend is not installed: {backend}")
            continue
        if backend == "torch":
            enable_cuda()
        for dtype_name in ["float32", "float64"]:
            set_precision(dtype_name, backend=backend)
            # Iterate over arguments in an inner loop here instead of an outer
            # loop so that there are less switches between backends
            for kwargs in func_extra_args:
                func(dtype_name=dtype_name, backend=backend, **kwargs)


def _run_linspace_with_grads_tests(dtype_name, backend, requires_grad):
    """
    Test _linspace_with_grads with the given dtype, numerical backend and
    requires_grad argument
    """
    if requires_grad and backend != "torch":
        # Currently only torch needs the requires_grad case distinction
        return
    print(
        f"Testing _linspace_with_grads; backend: {backend}, requires_grad:"
        f" {requires_grad}, precision: {dtype_name}"
    )
    dtype_backend = to_backend_dtype(dtype_name, like=backend)
    start = anp.array(-2.0, like=backend, dtype=dtype_backend)
    stop = anp.array(-1.0, like=backend, dtype=dtype_backend)
    assert get_dtype_name(start) == dtype_name, "Unexpected dtype for the configured precision"
    grid1d = _linspace_with_grads(start, stop, 10, requires_grad)
    # Test if the backend, dtype and shape match
    assert infer_backend(grid1d) == backend
    assert grid1d.dtype == start.dtype
    assert grid1d.shape == (10,)
    # The array has to begin at start and end at stop, the elements should
    # be inside [start, stop] and they should be monotonically increasing
    assert grid1d[0] == start and grid1d[9] == stop
    assert all(start <= grid1d[i] <= stop for i in range(10))
    assert all(grid1d[i] < grid1d[i + 1] for i in range(9))


def test_linspace_with_grads():
    """Test _linspace_with_grads with all possible configurations"""
    _run_tests_with_all_backends(
        _run_linspace_with_grads_tests,
        [{"requires_grad": True}, {"requires_grad": False}],
    )


def _run_add_at_indices_tests(dtype_name, backend):
    """
    Test _add_at_indices with the given dtype and numerical backend
    """
    # JAX and Tensorflow are not yet supported
    if backend in ["jax", "tensorflow"]:
        return
    dtype_backend = to_backend_dtype(dtype_name, like=backend)

    print("Testing _add_at_indices for a simple identity case")
    indices = anp.array(list(range(500)), like=backend)
    target = anp.array([0.0] * 500, dtype=dtype_backend, like=backend)
    source = anp.array([1.0] * 500, dtype=dtype_backend, like=backend)
    _add_at_indices(target, indices, source, is_sorted=True)
    assert target.dtype == dtype_backend
    assert target.shape == (500,)
    assert anp.max(anp.abs(target - source)) == 0.0

    print("Testing _add_at_indices when all indices refer to the same target index")
    target = target * 0.0
    indices = indices * 0 + 203
    _add_at_indices(target, indices, source, is_sorted=True)
    assert target[203] == 500.0
    target[203] = 0.0
    assert anp.max(anp.abs(target)) == 0.0

    print("Testing _add_at_indices with unsorted indices and integer dtype")
    target = anp.array([0, 0, 0], like=backend)
    indices = anp.array([2, 1, 1, 2], like=backend)
    source = anp.array([1, 10, 100, 1000], like=backend)
    _add_at_indices(target, indices, source)
    assert target.dtype == indices.dtype
    assert anp.max(anp.abs(target - anp.array([0, 110, 1001], like=backend))) == 0


def test_add_at_indices():
    """Test _add_at_indices with all possible configurations"""
    _run_tests_with_all_backends(_run_add_at_indices_tests)


def _run_add_at_indices_in_order_tests(dtype_name, backend):
    """
    Test that _add_at_indices_in_order adds the same values as scatter_add_ (issue #278)
    """
    if backend != "torch":
        return
    dtype_backend = to_backend_dtype(dtype_name, like=backend)
    generator = random.Random(278)
    # Index 7 receives no values
    indices = anp.array([generator.randrange(7) for _ in range(300)], like=backend)
    # Integer values are summed exactly in any order
    source = [float(generator.randrange(-50, 50)) for _ in range(300)]
    source = anp.array(source, dtype=dtype_backend, like=backend)
    initial = [float(generator.randrange(-50, 50)) for _ in range(8)]
    initial = anp.array(initial, dtype=dtype_backend, like=backend)
    expected = initial.clone().scatter_add_(0, indices, source)
    for is_sorted in [False, True]:
        if is_sorted:
            indices, permutation = indices.sort(stable=True)
            source = source[permutation]
        target = initial.clone()
        _add_at_indices_in_order(target, indices, source, is_sorted=is_sorted)
        assert target.dtype == dtype_backend
        assert anp.max(anp.abs(target - expected)) == 0.0

    # The order matters here: big + 1 rounds to big, while big - big + 1 is 1
    big = 1e8 if dtype_name == "float32" else 1e17
    indices = anp.array([1, 0, 1, 0, 1], like=backend)
    source = anp.array([big, 2.0, 1.0, 3.0, -big], dtype=dtype_backend, like=backend)
    target = anp.zeros([2], dtype=dtype_backend, like=backend)
    _add_at_indices_in_order(target, indices, source)
    assert target.tolist() == [5.0, 0.0]

    # Without any values the target stays the same
    _add_at_indices_in_order(target, indices[:0], source[:0])
    assert target.tolist() == [5.0, 0.0]


def test_add_at_indices_in_order_gradients():
    """The ordered sum has the same first and second derivatives as scatter_add_"""
    torch = pytest.importorskip("torch")
    indices = torch.tensor([2, 0, 2, 1, 0])
    source = torch.tensor([0.5, 1.5, -2.0, 3.0, 0.25], dtype=torch.float64, requires_grad=True)

    def add_with_scatter(target, indices, source):
        target.scatter_add_(0, indices, source)

    derivatives = []
    for add in [_add_at_indices_in_order, add_with_scatter]:
        target = torch.zeros(3, dtype=torch.float64)
        add(target, indices, source**3)
        (first,) = torch.autograd.grad(torch.sum(target**2), source, create_graph=True)
        (second,) = torch.autograd.grad(torch.sum(first**2), source)
        derivatives.append((first.detach(), second))
    torch.testing.assert_close(derivatives[0], derivatives[1])


def test_cumsum_in_order():
    """The cumulative sum is right and, on CUDA, the same in every run"""
    torch = pytest.importorskip("torch")
    values = torch.rand(200_000, dtype=torch.float64)
    expected = torch.cumsum(values.cpu(), dim=0)
    for _ in range(20):
        result = _cumsum_in_order(values)
        assert result.device == values.device
        assert torch.equal(result.cpu(), expected)


def test_add_at_indices_in_order():
    """Test _add_at_indices_in_order with all backends and precisions"""
    _run_tests_with_all_backends(_run_add_at_indices_in_order_tests)


def _run_setup_integration_domain_tests(dtype_name, backend):
    """
    Test _setup_integration_domain with the given dtype and numerical backend
    """
    print(f"Testing _setup_integration_domain; backend: {backend}, precision: {dtype_name}")

    # Domain given as List with Python floats
    domain = _setup_integration_domain(2, [[0.0, 1.0], [1.0, 2.0]], backend)
    assert infer_backend(domain) == backend
    assert get_dtype_name(domain) == dtype_name

    # Domain given as List with Python integers
    domain = _setup_integration_domain(2, [[0, 1], [1, 2]], backend)
    assert infer_backend(domain) == backend
    assert get_dtype_name(domain) == dtype_name

    # Domain given as List with mixed precision Python values
    domain = _setup_integration_domain(2, [[0, 1.0], [1, 2.0]], backend)
    assert infer_backend(domain) == backend
    assert get_dtype_name(domain) == dtype_name

    # Default [-1,1]^4 domain
    domain = _setup_integration_domain(4, None, backend)
    assert infer_backend(domain) == backend
    assert get_dtype_name(domain) == dtype_name
    assert domain.shape == (4, 2)

    # User-specified domain
    dtype_backend = to_backend_dtype(dtype_name, like=backend)
    custom_domain = anp.array([[0.0, 1.0], [1.0, 2.0]], like=backend, dtype=dtype_backend)
    domain = _setup_integration_domain(2, custom_domain, None)
    assert domain.shape == custom_domain.shape
    assert domain.dtype == custom_domain.dtype

    # Backend specified with both backend and integration_domain parameters
    custom_np_domain = anp.array([[0.0, 1.0], [1.0, 2.0]], like="numpy", dtype="float16")
    domain = _setup_integration_domain(2, custom_np_domain, backend)
    assert infer_backend(domain) == backend, (
        "A specified backend argument should take precedence over the integration_domain argument's backend"
    )
    if backend == "numpy":
        assert get_dtype_name(domain) == "float16", (
            "With a specified backend argument set to integration_domain's backend, the integration_domain's dtype should be used"
        )
    else:
        assert get_dtype_name(domain) == dtype_name, (
            "With a specified backend argument different from integration_domain's backend, the integration_domain's dtype should be ignored"
        )
    domain = _setup_integration_domain(2, custom_domain, "numpy")
    assert infer_backend(domain) == "numpy", (
        'If backend is explicitly set to "numpy", a numpy array should be produced'
    )

    # Tests for invalid arguments
    with pytest.raises(ValueError, match=r".*domain.*"):
        _setup_integration_domain(3, [[0, 1.0], [1, 2.0]], backend)
    with pytest.raises(ValueError, match=r".*domain.*"):
        _setup_integration_domain(3, custom_domain, None)


def test_setup_integration_domain():
    """Test _setup_integration_domain with all possible configurations"""
    _run_tests_with_all_backends(_run_setup_integration_domain_tests)


def test_torch_export_keeps_values_and_gradients():
    """The replacement for torch.jit.trace records a function which stays differentiable"""
    torch = pytest.importorskip("torch")
    if hasattr(torch.jit, "trace"):
        # torchquad does not use torch.export there, and versions without
        # torch.compiler.is_exporting() cannot detect it. pytest.skip would count
        # as an error in the CI job which runs such a version.
        return

    def scaled_sum(points, scale):
        assert _is_compiling(points)
        return torch.sum(points**2) * scale

    points = torch.tensor([1.0, 2.0], dtype=torch.float64, requires_grad=True)
    scale = torch.tensor(1.0, dtype=torch.float64)
    exported = _torch_export(scaled_sum, (points, scale))
    # Other values than the example inputs must not reuse anything from the recording
    other_points = torch.tensor([3.0, -1.0], dtype=torch.float64, requires_grad=True)
    value = exported(other_points, 2.0 * scale)
    assert value.item() == 20.0
    (gradient,) = torch.autograd.grad(value, other_points)
    assert gradient.tolist() == [12.0, -4.0]


def _run_is_compiling_tests(dtype_name, backend):
    """
    Test _is_compiling with the given dtype and numerical backend
    """
    dtype = to_backend_dtype(dtype_name, like=backend)
    x = anp.array([[0.0, 1.0], [1.0, 2.0]], dtype=dtype, like=backend)
    assert not _is_compiling(x), f"_is_compiling has a false positive with backend {backend}"

    def check_compiling(x):
        assert _is_compiling(x), f"_is_compiling has a false negative with backend {backend}"
        return x

    if backend == "jax":
        import jax

        jax.jit(check_compiling)(x)
        jax.vmap(check_compiling)(x)
        jax.jit(jax.grad(lambda x: check_compiling(x).sum()))(x)

        def check_not_compiling(x):
            assert not _is_compiling(x), "A plain jax.grad does not compile"
            return x.sum()

        jax.grad(check_not_compiling)(x)
    elif backend == "torch":
        import torch

        # Either setting of check_trace makes one of the two recording methods also
        # execute the function normally, where check_compiling would fail.
        check_trace = not hasattr(torch.jit, "trace")
        _torch_record_function(check_compiling, (x,), check_trace=check_trace)(x)
    elif backend == "tensorflow":
        import tensorflow as tf

        tf.function(check_compiling, jit_compile=True)(x)
        tf.function(check_compiling, jit_compile=False)(x)


def test_is_compiling():
    """Test _is_compiling with all possible configurations"""
    _run_tests_with_all_backends(_run_is_compiling_tests)


def test_expand_func_values_and_squeeze_integral_kwargs():
    """Regression test for #203: the decorator must handle function_values whether
    it is passed positionally or as a keyword argument, and must no longer emit the
    removed (N,)->(N,1) deprecation warning."""

    @expand_func_values_and_squeeze_integral
    def identity(self, function_values, integration_domain):
        # Assert the decorator expanded the 1D input to a trailing integrand dim
        assert function_values.shape[1] == 1
        return function_values

    class _Dummy:
        pass

    values_1d = anp.array([1.0, 2.0, 3.0], like="numpy")

    with warnings.catch_warnings():
        warnings.simplefilter("error")  # any warning (e.g. the old deprecation) fails the test
        result_positional = identity(_Dummy(), values_1d, None)
        result_keyword = identity(_Dummy(), function_values=values_1d, integration_domain=None)

    # The squeeze restores the original 1D shape in both cases
    assert result_positional.shape == (3,)
    assert result_keyword.shape == (3,)
    assert anp.max(anp.abs(result_positional - result_keyword)) == 0.0


if __name__ == "__main__":
    try:
        # used to run this test individually
        test_linspace_with_grads()
        test_add_at_indices()
        test_add_at_indices_in_order()
        test_setup_integration_domain()
        test_is_compiling()
        test_expand_func_values_and_squeeze_integral_kwargs()
    except KeyboardInterrupt:
        pass
