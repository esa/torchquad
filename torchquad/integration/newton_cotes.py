from autoray import numpy as anp

from .grid_integrator import GridIntegrator


class NewtonCotes(GridIntegrator):
    """The abstract integrator that Composite Newton Cotes integrators inherit from"""

    def __init__(self):
        super().__init__()

    def _apply_composite_rule(self, cur_dim_areas, dim, hs, domain):
        """Apply the composite rule.

        cur_dim_areas will contain the areas per dimension
        """
        # We collapse dimension by dimension
        for cur_dim in range(dim):
            shape = cur_dim_areas.shape
            # TensorFlow cannot slice tensors with more than eight axes, so merge
            # all axes except the one which is collapsed.
            areas = self._segment_areas(cur_dim_areas.reshape([-1, shape[-1]]), hs[cur_dim])
            cur_dim_areas = anp.sum(areas, axis=1).reshape(shape[:-1])
        return cur_dim_areas

    @staticmethod
    def _segment_areas(values, h):
        """Get the areas of the segments along the last axis for two-dimensional values"""
        raise NotImplementedError("This is an abstract base class. Should not be called.")
