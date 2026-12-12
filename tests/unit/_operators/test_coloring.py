"""Tests for the coloring transposes in `splineax._operators._coloring`."""

import asdex
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental.sparse import BCOO

from splineax import (
    JacobianDirection,
    create_sparsity_coloring_tag,
)


@pytest.mark.parametrize("jac", ["fwd", "bwd"])
def test_transposed_coloring_reuses_the_colors(jac: JacobianDirection) -> None:
    """The transposed tag reuses the colors with the direction swapped, and the result
    computes the transposed Jacobian."""
    matrix = jnp.asarray(np.random.default_rng(0).normal(size=(4, 5)))
    matrix = matrix * (jnp.abs(matrix) > 0.5)
    tag = create_sparsity_coloring_tag(BCOO.fromdense(matrix), jac=jac)
    assert tag.coloring is not None
    transposed = tag.transpose()
    assert transposed.coloring is not None
    assert transposed.coloring.mode == ("rev" if jac == "fwd" else "fwd")
    np.testing.assert_array_equal(transposed.coloring.colors, tag.coloring.colors)
    jacobian = asdex.jacobian_from_coloring(
        lambda vector: matrix.T @ vector, transposed.coloring, "dense"
    )(jnp.zeros(4))
    np.testing.assert_allclose(jacobian, matrix.T)
