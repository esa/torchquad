from autoray import astype, get_dtype_name, infer_backend
from autoray import numpy as anp
from ..utils.library_logger import logger

from .base_integrator import BaseIntegrator
from .integration_grid import IntegrationGrid, _per_dimension_counts, grid_func
from .utils import (
    _astype_precision_of,
    _is_compiling,
    _setup_integration_domain,
    _torch_record_function,
    expand_func_values_and_squeeze_integral,
)


class GridIntegrator(BaseIntegrator):
    """The abstract integrator that grid-like integrators (Newton-Cotes and Gaussian) integrators inherit from"""

    def __init__(self):
        super().__init__()

    @property
    def _grid_func(self):
        """Grid-point generator used to build the integration grid.

        Newton-Cotes rules integrate over a uniform grid, so the default is the
        shared :func:`~torchquad.integration.integration_grid.grid_func`.
        Subclasses such as Gaussian override this to place points at
        rule-specific nodes instead of a uniform linspace.
        """
        return grid_func

    def _weights(self, N, dim, backend, requires_grad=False):
        return None

    def _weights_in_grid_precision(self, n_per_dim, dim, grid_points):
        """Return the rule's weights in the precision of the grid points.

        Rules such as Gaussian compute their weights in float64, which would
        otherwise promote a float32 integration to float64.

        Args:
            n_per_dim (int or sequence of int): Number of grid points per dimension.
            dim (int): Dimensionality of the integration domain.
            grid_points (backend tensor): Points at which the integrand is evaluated.

        Returns:
            backend tensor or None: The weights, or None if the rule has none.
        """
        weights = self._weights(n_per_dim, dim, infer_backend(grid_points))
        if weights is None:
            return None
        return _astype_precision_of(weights, grid_points)

    def integrate(self, fn, dim, N, integration_domain, backend, args=None):
        """Integrate the passed function on the passed domain using a Composite Newton Cotes rule.
        The argument meanings are explained in more detail in the sub-classes.

        Args:
            fn (func): The function to integrate over.
            dim (int): Dimensionality of the integration domain.
            N (int or sequence of int): Total number of sample points, or the number of points to use in each dimension.
            integration_domain (list or backend tensor): Integration domain, e.g. [[-1,1],[0,1]]. It can also determine the numerical backend.
            backend (string): Numerical backend. Ignored if it can be inferred from integration_domain.
            args (list or tuple, optional): Extra arguments passed to the integrand as ``fn(points, *args)``. Defaults to None.

        Returns:
            float: integral value
        """
        # If N is None, use the minimal required number of points per dimension
        if N is None:
            N = self._get_minimal_N(dim)

        # Normalise once, so a one-shot iterable is consumed a single time and
        # everything below sees either an int or a tuple.
        counts = _per_dimension_counts(N, dim)
        if counts is not None:
            N = counts

        integration_domain = _setup_integration_domain(dim, integration_domain, backend)
        backend = infer_backend(integration_domain)
        self._check_grid_inputs(dim, N, integration_domain)

        grid_points, hs, n_per_dim = self.calculate_grid(N, integration_domain)

        logger.debug("Evaluating integrand on the grid.")
        function_values, num_points = self.evaluate_integrand(
            fn,
            grid_points,
            weights=self._weights_in_grid_precision(n_per_dim, dim, grid_points),
            args=args,
        )
        self._nr_of_fevals = num_points

        return self.calculate_result(function_values, dim, n_per_dim, hs, integration_domain)

    @expand_func_values_and_squeeze_integral
    def calculate_result(self, function_values, dim, n_per_dim, hs, integration_domain):
        """Apply the "composite rule" to calculate a result from the evaluated integrand.

        Args:
            function_values (backend tensor): Output of the integrand
            dim (int): Dimensionality
            n_per_dim (int or sequence of int): Number of grid points per dimension, either one count shared by all dimensions or one count for each.
            hs (backend tensor): Distances between grid slices for each dimension
            integration_domain (backend tensor): Integration domain

        Returns:
            backend tensor: Quadrature result
        """
        # Boolean addition can discard adjacent true samples in Newton-Cotes rules.
        # int32 is wide enough, since the rules scale by the float grid spacing
        # before summing, and unlike int64 it exists in JAX's default 32-bit mode.
        if get_dtype_name(function_values) == "bool":
            function_values = astype(function_values, "int32")

        # Reshape the output to be [integrand_dim,N,N,...] points instead of [integrand_dim,dim*N] points
        integrand_shape = function_values.shape[1:]
        dim_shape = [n_per_dim] * dim if isinstance(n_per_dim, int) else list(n_per_dim)
        new_shape = [*integrand_shape, *dim_shape]
        # We need to use einsum instead of just reshape here because reshape does not move the axis - it only reshapes.
        # So the first line generates a character string for einsum, followed by moving the first dimension i.e `dim*N`
        # to the end.  Finally we reshape the resulting object so that instead of the last dimension being `dim*N`, it is
        # `N,N,...` as desired.
        einsum = "".join(
            [chr(i + 65) for i in range(len(function_values.shape))]
        )  # chr(i + 65) generates an alphabetical character
        reshaped_function_values = anp.einsum(f"{einsum}->{einsum[1:]}{einsum[0]}", function_values)
        reshaped_function_values = reshaped_function_values.reshape(new_shape)
        assert new_shape == list(reshaped_function_values.shape), (
            f"reshaping produced shape {reshaped_function_values.shape}, expected shape was {new_shape}"
        )
        logger.debug("Computing areas.")

        result = self._apply_composite_rule(reshaped_function_values, dim, hs, integration_domain)

        # During compilation the integral is a symbolic placeholder without a value,
        # and the record would appear once per compilation instead of once per call.
        # This does not cover a plain jax.grad, where the integral has a value.
        if not _is_compiling(result):
            logger.opt(lazy=True).info("Computed integral: {result}", result=lambda: str(result))
        return result

    def calculate_grid(
        self,
        N,
        integration_domain,
        disable_integration_domain_check=False,
    ):
        """Calculate grid points, widths and N per dim

        Args:
            N (int or sequence of int): Total number of points, or the number of points in each dimension.
            integration_domain (backend tensor): Integration domain
            disable_integration_domain_check (bool): Disbaling integration domain checks (default False)

        Returns:
            backend tensor: Grid points
            backend tensor: Grid widths
            int or tuple of int: Number of grid points per dimension.
        """
        dim = integration_domain.shape[0]
        counts = _per_dimension_counts(N, dim)
        if counts is not None:
            N = counts
        N = self._adjust_N(dim=dim, N=N)

        # Log with lazy to avoid redundant synchronisations with certain
        # backends
        logger.opt(lazy=True).debug(
            "Creating a grid for {name} to integrate a function with {N} points over {d}.",
            name=lambda: type(self).__name__,
            N=lambda: str(N),
            d=lambda: str(integration_domain),
        )

        # Create grid and assemble evaluation points
        grid = IntegrationGrid(
            N, integration_domain, self._grid_func, disable_integration_domain_check
        )

        return grid.points, grid.h, grid._N

    @staticmethod
    def _check_grid_inputs(dim, N, integration_domain):
        """Validate scalar or per-dimension grid sizes."""
        counts = _per_dimension_counts(N, dim)
        BaseIntegrator._check_inputs(
            dim=dim, N=N if counts is None else None, integration_domain=integration_domain
        )

    @staticmethod
    def _adjust_N(dim, N):
        # Nothing to do by default
        return N

    def get_jit_compiled_integrate(self, dim, N=None, integration_domain=None, backend=None):
        """Create an integrate function where the performance-relevant steps except the integrand evaluation are JIT compiled.
        Use this method only if the integrand cannot be compiled.
        The compilation happens when the function is executed the first time.
        With PyTorch, return values of different integrands passed to the compiled function must all have the same format, e.g. precision.

        Args:
            dim (int): Dimensionality of the integration domain.
            N (int or sequence of int, optional): Total number of sample points, or the number of points in each dimension. See the integrate method documentation for more details.
            integration_domain (list or backend tensor, optional): Integration domain, e.g. [[-1,1],[0,1]]. Defaults to [-1,1]^dim. It can also determine the numerical backend.
            backend (string, optional): Numerical backend. Defaults to integration_domain's backend if it is a tensor and otherwise to the backend from the latest call to set_up_backend or "torch" for backwards compatibility.

        Returns:
            function(fn, integration_domain): JIT compiled integrate function where all parameters except the integrand and domain are fixed

        Raises:
            ValueError: If JIT compilation is not implemented for the selected numerical backend.
        """
        # If N is None, use the minimal required number of points per dimension
        if N is None:
            N = self._get_minimal_N(dim)

        counts = _per_dimension_counts(N, dim)
        if counts is not None:
            N = counts

        integration_domain = _setup_integration_domain(dim, integration_domain, backend)
        self._check_grid_inputs(dim, N, integration_domain)
        backend = infer_backend(integration_domain)
        if backend in ["tensorflow", "jax"]:
            # Tensorflow and JAX automatically recompile functions if
            # the parameters change
            if backend == "tensorflow":
                if not hasattr(self, "_tf_jit_calculate_grid"):
                    import tensorflow as tf

                    self._tf_jit_calculate_grid = tf.function(self.calculate_grid, jit_compile=True)
                    self._tf_jit_calculate_result = tf.function(
                        self.calculate_result, jit_compile=True
                    )
                jit_calculate_grid = self._tf_jit_calculate_grid
                jit_calculate_result = self._tf_jit_calculate_result
            elif backend == "jax":
                if not hasattr(self, "_jax_jit_calculate_grid"):
                    import jax

                    self._jax_jit_calculate_grid = jax.jit(
                        self.calculate_grid, static_argnames=["N"]
                    )
                    self._jax_jit_calculate_result = jax.jit(
                        self.calculate_result,
                        static_argnums=(
                            1,
                            2,
                        ),  # dim and n_per_dim
                    )
                jit_calculate_grid = self._jax_jit_calculate_grid
                jit_calculate_result = self._jax_jit_calculate_result

            def compiled_integrate(fn, integration_domain):
                grid_points, hs, n_per_dim = jit_calculate_grid(N, integration_domain)
                if not isinstance(n_per_dim, int):
                    # The compiled grid function returns the counts as arrays:
                    # zero-dimensional for a scalar N, one entry per dimension
                    # otherwise.
                    if hasattr(n_per_dim, "ndim") and n_per_dim.ndim == 0:
                        n_per_dim = int(n_per_dim)
                    else:
                        n_per_dim = tuple(int(count) for count in n_per_dim)
                function_values, _ = self.evaluate_integrand(
                    fn,
                    grid_points,
                    weights=self._weights_in_grid_precision(n_per_dim, dim, grid_points),
                )
                return jit_calculate_result(function_values, dim, n_per_dim, hs, integration_domain)

            return compiled_integrate

        elif backend == "torch":
            # Torch requires explicit tracing with example inputs.
            def do_compile(example_integrand, integration_domain):
                # Define traceable first and third steps
                def step1(integration_domain):
                    grid_points, hs, n_per_dim = self.calculate_grid(N, integration_domain)
                    counts = [n_per_dim] if isinstance(n_per_dim, int) else list(n_per_dim)
                    return grid_points, hs, anp.array(counts, like="torch")

                dim = int(integration_domain.shape[0])

                def step3(function_values, hs, integration_domain):
                    return self.calculate_result(
                        function_values, dim, n_per_dim, hs, integration_domain
                    )

                # Trace the first step
                step1 = _torch_record_function(step1, (integration_domain,))

                # Get example input for the third step
                grid_points, hs, n_per_dim = step1(integration_domain)
                counts = tuple(int(count) for count in n_per_dim)
                n_per_dim = counts[0] if len(counts) == 1 else counts
                function_values, _ = self.evaluate_integrand(
                    example_integrand,
                    grid_points,
                    weights=self._weights_in_grid_precision(n_per_dim, dim, grid_points),
                )

                # Trace the third step
                step3 = _torch_record_function(step3, (function_values, hs, integration_domain))

                # Define a compiled integrate function
                def compiled_integrate(fn, integration_domain):
                    grid_points, hs, _ = step1(integration_domain)
                    function_values, _ = self.evaluate_integrand(
                        fn,
                        grid_points,
                        weights=self._weights_in_grid_precision(n_per_dim, dim, grid_points),
                    )
                    result = step3(function_values, hs, integration_domain)
                    return result

                return compiled_integrate

            # Do the compilation when the returned function is executed the
            # first time with a domain of a given precision. The recorded steps
            # have a fixed precision, so another one needs its own compilation.
            compiled_funcs = {}
            example_domain = integration_domain

            def lazy_compiled_integrate(fn, integration_domain):
                dtype = integration_domain.dtype
                if dtype not in compiled_funcs:
                    example = example_domain
                    if example.dtype != dtype:
                        example = example.detach().to(dtype)
                        example.requires_grad_(example_domain.requires_grad)
                    compiled_funcs[dtype] = do_compile(fn, example)
                return compiled_funcs[dtype](fn, integration_domain)

            return lazy_compiled_integrate

        raise ValueError(f"Compilation not implemented for backend {backend}")
