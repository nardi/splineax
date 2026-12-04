"""Tests for `FactorizationInverse` in `splineax.solvers.hybrid._preconditioner`."""

from __future__ import annotations

import jax.numpy as jnp
import lineax as lx
import numpy as np
import pytest
from jax.experimental.sparse import BCOO

from splineax import KLU, BCOOLinearOperator
from splineax.solvers.hybrid._preconditioner import (
    FactorizationInverse,
    find_inverse_tags,
)

from ...conftest import RIGHT_HAND_SIDE, SQUARE_MATRIX


@pytest.mark.cpu_only
def test_as_matrix_raises_not_implemented(enable_x64: None) -> None:
    """`as_matrix` of `FactorizationInverse` raises `NotImplementedError`, because only a
    matrix-vector product is available."""
    operator = BCOOLinearOperator(BCOO.fromdense(SQUARE_MATRIX))
    direct = KLU()
    state = direct.init(operator, {})
    inverse = FactorizationInverse(direct, state, {}, operator.in_structure())
    with pytest.raises(NotImplementedError, match="matrix-vector product"):
        inverse.as_matrix()
    state.release()


@pytest.mark.cpu_only
def test_transpose_applies_the_inverse_of_the_transposed_matrix(
    enable_x64: None,
) -> None:
    """The transpose of `FactorizationInverse` applies the inverse of the transposed
    matrix."""
    operator = BCOOLinearOperator(BCOO.fromdense(SQUARE_MATRIX))
    direct = KLU()
    state = direct.init(operator, {})
    inverse = FactorizationInverse(direct, state, {}, operator.in_structure())
    transposed = inverse.transpose()
    assert isinstance(transposed, FactorizationInverse)
    product = transposed.mv(RIGHT_HAND_SIDE)
    state.release()
    expected = np.linalg.solve(np.asarray(SQUARE_MATRIX).T, np.asarray(RIGHT_HAND_SIDE))
    assert jnp.allclose(product, expected, atol=1e-5)


def _create_tagged_operator(*tags: object) -> BCOOLinearOperator:
    """Create a tagged operator with a diagonally dominant matrix."""
    matrix = np.asarray(SQUARE_MATRIX) + 10.0 * np.eye(4)
    return BCOOLinearOperator(BCOO.fromdense(matrix), tags=frozenset(tags))


@pytest.mark.parametrize(
    ("tag", "expected"),
    [
        (lx.symmetric_tag, {lx.symmetric_tag}),
        (
            lx.positive_semidefinite_tag,
            {lx.symmetric_tag, lx.positive_semidefinite_tag},
        ),
        (
            lx.negative_semidefinite_tag,
            {lx.symmetric_tag, lx.negative_semidefinite_tag},
        ),
        (lx.lower_triangular_tag, {lx.lower_triangular_tag}),
        (lx.upper_triangular_tag, {lx.upper_triangular_tag}),
        (lx.diagonal_tag, {lx.symmetric_tag, lx.diagonal_tag}),
        (lx.tridiagonal_tag, set()),
    ],
)
def test_find_inverse_tags_returns_the_tags_that_the_inverse_has(
    tag: object, expected: set[object]
) -> None:
    """The inverse has the structure tags of the matrix, except `tridiagonal_tag`."""
    assert find_inverse_tags(_create_tagged_operator(tag)) == expected


def test_find_inverse_tags_keeps_the_unit_diagonal_of_a_triangular_matrix() -> None:
    """The inverse of a unit triangular matrix has a unit diagonal."""
    operator = _create_tagged_operator(lx.lower_triangular_tag, lx.unit_diagonal_tag)
    assert find_inverse_tags(operator) == {
        lx.lower_triangular_tag,
        lx.unit_diagonal_tag,
    }


def test_find_inverse_tags_drops_the_unit_diagonal_of_a_full_matrix() -> None:
    """A matrix without a triangular or diagonal tag has no unit diagonal tag for the
    inverse."""
    assert find_inverse_tags(_create_tagged_operator(lx.unit_diagonal_tag)) == set()


@pytest.mark.cpu_only
def test_tag_functions_return_the_tags_of_the_inverse(enable_x64: None) -> None:
    """Each Lineax tag function returns whether `FactorizationInverse` has the tag."""
    operator = _create_tagged_operator(lx.positive_semidefinite_tag)
    direct = KLU()
    state = direct.init(operator, {})
    inverse = FactorizationInverse(
        direct, state, {}, operator.in_structure(), find_inverse_tags(operator)
    )
    assert lx.is_symmetric(inverse)
    assert lx.is_positive_semidefinite(inverse)
    assert not lx.is_negative_semidefinite(inverse)
    assert not lx.is_diagonal(inverse)
    assert not lx.is_tridiagonal(inverse)
    assert not lx.is_lower_triangular(inverse)
    assert not lx.is_upper_triangular(inverse)
    assert not lx.has_unit_diagonal(inverse)
    state.release()


@pytest.mark.cpu_only
def test_transpose_swaps_the_triangular_tags(enable_x64: None) -> None:
    """The transpose of the inverse of a lower triangular matrix is upper triangular."""
    operator = _create_tagged_operator(lx.lower_triangular_tag)
    direct = KLU()
    state = direct.init(operator, {})
    inverse = FactorizationInverse(
        direct, state, {}, operator.in_structure(), find_inverse_tags(operator)
    )
    transposed = inverse.transpose()
    assert lx.is_lower_triangular(inverse)
    assert not lx.is_upper_triangular(inverse)
    assert lx.is_upper_triangular(transposed)
    assert not lx.is_lower_triangular(transposed)
    state.release()
