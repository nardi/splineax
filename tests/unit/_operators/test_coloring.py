"""Demonstrations for `splineax._operators._coloring`."""

import dataclasses
from typing import Literal

import asdex
import jax.numpy as jnp
import numpy as np
import pytest
from asdex import ColoredPattern
from jax.experimental.sparse import BCOO

from splineax._operators._coloring import (
    JacobianDirection,
    convert_asdex_mode_to_direction,
    convert_direction_to_asdex_mode,
    find_reusable_mode,
    move_coloring_to_entries,
    read_coloring_indices,
    transpose_coloring,
    transpose_direction,
)
from splineax._operators._sparsity_detection import create_sparsity_coloring_tag

from .conftest import create_banded_pattern


def create_pattern(dense: np.ndarray) -> asdex.SparsityPattern:
    """Create the `asdex.SparsityPattern` of the nonzero entries in `dense`."""
    rows, columns = np.nonzero(dense)
    return asdex.SparsityPattern.from_coo(
        rows.astype(np.int32),
        columns.astype(np.int32),
        (dense.shape[0], dense.shape[1]),
    )


def create_wide_coloring(mode: Literal["fwd", "rev"]) -> ColoredPattern:
    """Create a coloring for a wide matrix with the asdex mode `mode`."""
    dense = np.array([[1.0, 0.0, 2.0, 0.0], [0.0, 3.0, 0.0, 4.0]])
    return asdex.jacobian_coloring_from_sparsity(create_pattern(dense), mode=mode)


def test_direction_is_converted_to_the_asdex_mode() -> None:
    """A Lineax direction is converted to an asdex mode.

    `convert_direction_to_asdex_mode` returns the mode `"fwd"` for the direction `"fwd"`
    and the mode `"rev"` for the direction `"bwd"`. A direction of `None` stays `None`.
    """
    assert convert_direction_to_asdex_mode("fwd") == "fwd"
    assert convert_direction_to_asdex_mode("bwd") == "rev"
    assert convert_direction_to_asdex_mode(None) is None


def test_asdex_mode_is_converted_to_the_direction() -> None:
    """An asdex mode is converted to a Lineax direction.

    `convert_asdex_mode_to_direction` returns the direction `"fwd"` for the mode `"fwd"`
    and the direction `"bwd"` for the mode `"rev"`.
    """
    assert convert_asdex_mode_to_direction("fwd") == "fwd"
    assert convert_asdex_mode_to_direction("rev") == "bwd"


def test_unknown_asdex_mode_is_rejected() -> None:
    """An unknown asdex mode is rejected.

    `convert_asdex_mode_to_direction` raises a `ValueError` for the mode name `"sym"`.
    The message names the valid modes `fwd` and `rev`.
    """
    with pytest.raises(ValueError, match="must have mode `fwd` or `rev`"):
        convert_asdex_mode_to_direction("sym")


@pytest.mark.parametrize(
    ("direction", "expected"), [("fwd", "bwd"), ("bwd", "fwd"), (None, None)]
)
def test_direction_is_transposed(
    direction: JacobianDirection | None, expected: JacobianDirection | None
) -> None:
    """A direction is transposed by swapping its two names.

    `transpose_direction` returns `"bwd"` for `"fwd"` and `"fwd"` for `"bwd"`. A
    direction of `None` stays `None`. A second transpose returns the original direction.
    """
    assert transpose_direction(direction) == expected
    assert transpose_direction(transpose_direction(direction)) == direction


def test_directions_are_the_names_that_lineax_uses() -> None:
    """The direction names are the names that Lineax uses.

    A `JacobianDirection` is `"fwd"` or `"bwd"`, as in `lineax.JacobianLinearOperator`.
    Each direction converts to an asdex mode and back to the same direction.
    """
    directions: list[JacobianDirection] = ["fwd", "bwd"]
    for direction in directions:
        mode = convert_direction_to_asdex_mode(direction)
        assert mode is not None
        assert convert_asdex_mode_to_direction(mode) == direction


def test_coloring_indices_are_read_as_numpy_data() -> None:
    """The indices of a coloring are read as numpy data.

    `read_coloring_indices` returns the indices as a `numpy.ndarray` and the shape of
    the pattern. The entries are the entries of the pattern that the coloring was
    computed for. The test uses a banded pattern of size six.
    """
    pattern = create_banded_pattern(6)
    coloring = asdex.jacobian_coloring_from_sparsity(
        asdex.SparsityPattern.from_coo(
            np.asarray(pattern.indices[:, 0]),
            np.asarray(pattern.indices[:, 1]),
            (6, 6),
        ),
        mode="fwd",
    )
    indices, shape = read_coloring_indices(coloring)
    assert isinstance(indices, np.ndarray)
    assert shape == (6, 6)
    assert {tuple(entry) for entry in indices} == {
        tuple(entry) for entry in np.asarray(pattern.indices)
    }


def test_coloring_moves_to_a_new_entry_order() -> None:
    """A coloring moves to a new entry order and keeps its colors.

    `move_coloring_to_entries` moves a coloring to the reversed list of entries. The
    colors belong to columns in this test, so reversing the entries does not change
    them. The mode of the result is `"fwd"`.
    """
    coloring = create_wide_coloring("fwd")
    indices, shape = read_coloring_indices(coloring)
    moved = move_coloring_to_entries(coloring, indices[::-1], shape, "fwd")
    np.testing.assert_array_equal(read_coloring_indices(moved)[0], indices[::-1])
    np.testing.assert_array_equal(moved.colors, coloring.colors)
    assert moved.mode == "fwd"


def test_plain_colorings_have_a_reusable_mode() -> None:
    """A plain coloring has a reusable mode.

    `find_reusable_mode` returns the own mode of a plain column coloring and of a plain
    row coloring. These modes are `"fwd"` and `"rev"`.
    """
    assert find_reusable_mode(create_wide_coloring("fwd")) == "fwd"
    assert find_reusable_mode(create_wide_coloring("rev")) == "rev"


def test_symmetric_coloring_has_no_reusable_mode() -> None:
    """A symmetric coloring has no reusable mode.

    `find_reusable_mode` returns `None` for a symmetric coloring, because the coloring
    is tied to its entries. `transpose_coloring` returns `None` for the same coloring.
    """
    pattern = asdex.SparsityPattern.from_coo(
        np.array([0, 1, 1, 2, 0, 2]), np.array([0, 1, 2, 2, 2, 0]), (3, 3)
    )
    symmetric = asdex.hessian_coloring_from_sparsity(pattern)
    assert symmetric.symmetric
    assert find_reusable_mode(symmetric) is None
    assert transpose_coloring(symmetric) is None


def test_hessian_mode_coloring_has_no_reusable_mode() -> None:
    """A coloring with a Hessian mode has no reusable mode.

    `find_reusable_mode` returns `None` for a plain coloring with the asdex mode
    `fwd_over_rev`. Only the modes `fwd` and `rev` can move to new entries.
    """
    coloring = create_wide_coloring("fwd")
    hessian_coloring = dataclasses.replace(coloring, mode="fwd_over_rev")
    assert find_reusable_mode(hessian_coloring) is None


@pytest.mark.parametrize("mode", ["fwd", "rev"])
def test_coloring_is_transposed_with_the_mode_swapped(
    mode: Literal["fwd", "rev"],
) -> None:
    """A transposed coloring swaps the mode and keeps the colors.

    `transpose_coloring` returns a coloring with the transposed pattern and the colors
    of the original. The mode changes from `"fwd"` to `"rev"` or the reverse. A column
    coloring of a matrix is a row coloring of its transpose.
    """
    coloring = create_wide_coloring(mode)
    transposed = transpose_coloring(coloring)
    assert transposed is not None
    assert transposed.mode == ("rev" if mode == "fwd" else "fwd")
    assert tuple(transposed.sparsity.shape) == tuple(coloring.sparsity.shape)[::-1]
    np.testing.assert_array_equal(transposed.colors, coloring.colors)
    original_entries = {
        tuple(entry) for entry in read_coloring_indices(coloring)[0][:, ::-1]
    }
    transposed_entries = {
        tuple(entry) for entry in read_coloring_indices(transposed)[0]
    }
    assert transposed_entries == original_entries


@pytest.mark.parametrize("jac", ["fwd", "bwd"])
def test_transposed_coloring_reuses_the_colors(jac: JacobianDirection) -> None:
    """A transposed tag reuses the colors with the direction swapped.

    The test creates a tag with `create_sparsity_coloring_tag` for a random sparse
    matrix in each direction. The coloring of the transposed tag has the swapped mode
    and the same colors. With this coloring, `asdex.jacobian_from_coloring` computes the
    transposed matrix.
    """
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
