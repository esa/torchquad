from operator import index
from time import perf_counter

from autoray import astype, infer_backend, to_backend_dtype
from autoray import numpy as anp
from ..utils.library_logger import logger

from .utils import (
    _check_integration_domain,
    _linspace_with_grads,
    _setup_integration_domain,
)


def _per_dimension_counts(N, dim):
    """Return validated per-dimension point counts, or None for scalar N."""
    if isinstance(N, (str, bytes)) or not hasattr(N, "__iter__"):
        return None
    # A zero-dimensional array or tensor is a scalar N, although it has __iter__.
    if hasattr(N, "ndim") and N.ndim == 0:
        return None

    counts = tuple(N)
    if len(counts) != dim:
        raise ValueError(f"Per-dimension N must contain {dim} values, got {len(counts)}.")

    try:
        counts = tuple(index(count) for count in counts)
    except TypeError as error:
        raise ValueError("Per-dimension N values have to be integers.") from error

    if any(count < 1 for count in counts):
        raise ValueError("Per-dimension N values have to be positive integers.")
    return counts


def grid_func(integration_domain, N, requires_grad=False, backend=None):
    """Generate N uniformly spaced grid points across a 1D integration domain.

    This is the default node placement for Newton-Cotes rules and the single
    shared definition used by both :class:`IntegrationGrid` and
    :class:`~torchquad.integration.grid_integrator.GridIntegrator`.

    Args:
        integration_domain (backend tensor): 1D domain as ``[a, b]``.
        N (int): Number of grid points to place.
        requires_grad (bool, optional): Whether the points should track
            gradients. Defaults to False.
        backend (str, optional): Unused; kept for a uniform grid-function
            signature so subclasses can override with backend-aware placement.

    Returns:
        backend tensor: The N grid points spanning ``[a, b]``.
    """
    a = integration_domain[0]
    b = integration_domain[1]
    return _linspace_with_grads(a, b, N, requires_grad=requires_grad)


# IntegrationGrid.__init__ has a parameter named grid_func, which shadows the
# function above. This name lets it recognise the default.
_uniform_grid_func = grid_func


class IntegrationGrid:
    """This class is used to store the integration grid for methods like Trapezoid or Simpsons, which require a grid."""

    points = None  # integration points
    h = None  # mesh width
    _N = None  # number of mesh points
    _dim = None  # dimensionality of the grid
    _runtime = None  # runtime for the creation of the integration grid

    def __init__(
        self,
        N,
        integration_domain,
        grid_func=grid_func,
        disable_integration_domain_check=False,
    ):
        """Creates an integration grid of N points in the passed domain. Dimension will be len(integration_domain)

        Args:
            N (int or sequence of int): Total desired number of points in the grid, or the number of points for each dimension. Scalar values use the next lower root depending on dim.
            integration_domain (list or backend tensor): Domain to choose points in, e.g. [[-1,1],[0,1]]. It also determines the numerical backend (if it is a list, the backend is "torch").
            grid_func (function): function for generating a grid of points over which to integrate (arguments: integration_domain, N, requires_grad, backend). Only the default function gets its mesh width from the domain bounds; for any other function it is the distance between the first two points of each dimension.
            disable_integration_domain_check (bool): Disbaling integration domain checks (default False)
        """
        start = perf_counter()
        self._check_inputs(N, integration_domain, disable_integration_domain_check)
        backend = infer_backend(integration_domain)
        if backend == "builtins":
            backend = "torch"
            integration_domain = _setup_integration_domain(
                len(integration_domain), integration_domain, backend=backend
            )
        else:
            # Convert the grid domain to float64 if it was int32/64
            # will cause problems otherwise as in issue #180
            if "int" in str(integration_domain.dtype):
                dtype = to_backend_dtype("float64", like=backend)
                integration_domain = astype(integration_domain, dtype)

        self._dim = integration_domain.shape[0]

        counts = _per_dimension_counts(N, self._dim)
        if counts is None:
            # A rounding error occurs for certain numbers with certain powers,
            # e.g. (4**3)**(1/3) = 3.99999... Because int() floors the number,
            # i.e. int(3.99999...) -> 3, a little error term is useful.
            self._N = int(N ** (1.0 / self._dim) + 1e-8)
            counts = (self._N,) * self._dim
        else:
            self._N = counts

        logger.opt(lazy=True).debug(
            "Creating {dim}-dimensional integration grid with {N} points over {dom}",
            dim=lambda: str(self._dim),
            N=lambda: str(N),
            dom=lambda: str(integration_domain),
        )

        # Check if domain requires gradient
        if hasattr(integration_domain, "requires_grad"):
            requires_grad = integration_domain.requires_grad
        else:
            requires_grad = False

        grid_1d = []
        # Determine for each dimension grid points and mesh width
        for dim in range(self._dim):
            grid_1d.append(
                grid_func(
                    integration_domain[dim],
                    counts[dim],
                    requires_grad=requires_grad,
                    backend=backend,
                )
            )
        spacing = [axis_points[1] - axis_points[0] for axis_points in grid_1d]
        if grid_func is _uniform_grid_func:
            for dimension, count in enumerate(counts):
                # Rounded coordinates may coincide, so derive the spacing from the
                # bounds. Halving them first is exact and keeps the span of a very
                # wide domain from overflowing.
                lower, upper = integration_domain[dimension, 0], integration_domain[dimension, 1]
                nominal_spacing = 2 * ((upper / 2 - lower / 2) / (count - 1))
                # NumPy 1.x can widen scalar division by a Python integer.
                spacing[dimension] = astype(nominal_spacing, spacing[dimension].dtype)
        self.h = anp.stack(spacing, like=integration_domain)

        logger.opt(lazy=True).debug("Grid mesh width is {h}", h=lambda: str(self.h))

        # Get grid points
        points = anp.meshgrid(*grid_1d, indexing="ij")
        self.points = anp.stack([mg.ravel() for mg in points], axis=1, like=integration_domain)

        logger.info("Integration grid created.")

        self._runtime = perf_counter() - start

    def _check_inputs(self, N, integration_domain, disable_integration_domain_check):
        """Used to check input validity"""

        logger.debug("Checking inputs to IntegrationGrid.")
        if disable_integration_domain_check:
            dim = len(integration_domain)
        else:
            dim = _check_integration_domain(integration_domain)

        counts = _per_dimension_counts(N, dim)
        if counts is not None:
            if any(count < 2 for count in counts):
                raise ValueError("Each per-dimension N value has to be > 1.")
            return

        if N < 2:
            raise ValueError("N has to be > 1.")

        if N ** (1.0 / dim) < 2:
            raise ValueError(
                "Cannot create a ",
                dim,
                "-dimensional grid with ",
                N,
                " points. Too few points per dimension.",
            )
