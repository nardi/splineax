"""Tests for the coloring transposes in `splineax.operators._coloring`."""

import dataclasses

import asdex
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental.sparse import BCOO

from splineax import (
    JacobianDirection,
    create_sparsity_coloring_tag,
)
from splineax.operators._coloring import (
    convert_asdex_mode_to_direction,
    find_reusable_mode,
    transpose_coloring,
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


def test_unknown_asdex_mode_is_rejected() -> None:
    """`convert_asdex_mode_to_direction` raises `ValueError` for a mode that is not
    `fwd` or `rev`."""
    with pytest.raises(ValueError, match="mode `fwd` or `rev`"):
        convert_asdex_mode_to_direction("fwd_over_rev")


def test_symmetric_coloring_is_not_reused() -> None:
    """A symmetric (star) coloring has no reusable mode and no transposed coloring."""
    pattern = np.array([[1, 1, 0], [1, 1, 1], [0, 1, 1]], dtype=bool)
    coloring = asdex.jacobian_coloring_from_sparsity(pattern, symmetric=True)
    assert find_reusable_mode(coloring) is None
    assert transpose_coloring(coloring) is None


def test_hessian_mode_coloring_is_not_reused() -> None:
    """A coloring whose mode is not `fwd` or `rev` has no reusable mode."""
    pattern = np.array([[1, 1, 0], [1, 1, 1], [0, 1, 1]], dtype=bool)
    coloring = asdex.jacobian_coloring_from_sparsity(pattern, mode="fwd")
    hessian_coloring = dataclasses.replace(coloring, mode="fwd_over_rev")
    assert find_reusable_mode(hessian_coloring) is None


@pytest.mark.parametrize(("mode", "direction"), [("fwd", "fwd"), ("rev", "bwd")])
def test_asdex_mode_converts_to_lineax_direction(mode: str, direction: str) -> None:
    """`convert_asdex_mode_to_direction` maps `rev` to `bwd` and keeps `fwd`."""
    assert convert_asdex_mode_to_direction(mode) == direction
