"""Demonstrations for `splineax._operators._bcoo`."""

import jax.numpy as jnp
import lineax as lx
from jax.experimental.sparse import BCOO

from splineax._operators._bcoo import BCOOLinearOperator
from splineax._operators._sparsity_pattern_tags import (
    select_sparsity_pattern_tag,
    sparse_indices_sorted,
)
from splineax._operators._sparsity_patterns import create_sparsity_pattern_tag

from .conftest import SQUARE_MATRIX, WIDE_MATRIX


def test_bcoo_transpose_carries_the_transposed_tag() -> None:
    """A transposed `BCOOLinearOperator` has the correct tag.

    The operator holds a wide matrix and a tag from `create_sparsity_pattern_tag`. The
    tag of the transposed operator equals the tag that `create_sparsity_pattern_tag`
    creates for the transposed matrix. A second transpose returns an operator with a tag
    equal to the tag of the original operator.
    """
    matrix = BCOO.fromdense(WIDE_MATRIX)
    operator = BCOOLinearOperator(matrix, create_sparsity_pattern_tag(matrix))
    transposed = operator.transpose()
    assert select_sparsity_pattern_tag(transposed.tags) == create_sparsity_pattern_tag(
        transposed.matrix
    )
    assert select_sparsity_pattern_tag(
        transposed.transpose().tags
    ) == select_sparsity_pattern_tag(operator.tags)


def test_sorted_bcoo_gets_the_sorted_tag() -> None:
    """A sorted `BCOO` gives the operator the sorted tag.

    A `BCOO` from `fromdense` is sorted, so `BCOOLinearOperator` has the
    `sparse_indices_sorted` tag without an explicit argument. The tag lets a solver skip
    its sort.
    """
    matrix = BCOO.fromdense(SQUARE_MATRIX)
    assert matrix.indices_sorted is True
    assert sparse_indices_sorted in BCOOLinearOperator(matrix).tags


def test_unsorted_matrix_omits_the_sorted_tag() -> None:
    """An unsorted `BCOO` does not give the operator the sorted tag.

    The test reverses the data and the indices of a sorted `BCOO` to create a matrix
    that is not sorted in row-major order. This matrix reports `indices_sorted` as
    `False`. The operator does not have `sparse_indices_sorted` in its tags, because it
    does not claim that the sort is done.
    """
    sorted_matrix = BCOO.fromdense(SQUARE_MATRIX)
    reversed_matrix = BCOO(
        (sorted_matrix.data[::-1], sorted_matrix.indices[::-1]),
        shape=sorted_matrix.shape,
    )
    assert reversed_matrix.indices_sorted is False
    operator = BCOOLinearOperator(reversed_matrix)
    assert sparse_indices_sorted not in operator.tags


def test_integer_promotion_keeps_the_sorted_tag() -> None:
    """Promotion from integer to floating keeps the sorted tag.

    The test creates a sorted `BCOO` from an integer matrix. `BCOOLinearOperator`
    promotes the matrix to a floating dtype and rebuilds the array. The rebuild keeps
    `indices_sorted`, so `sparse_indices_sorted` stays in the tags.
    """
    integer_matrix = BCOO.fromdense(jnp.array([[1, 2], [3, 4]], dtype=jnp.int32))
    assert integer_matrix.indices_sorted is True
    operator = BCOOLinearOperator(integer_matrix)
    assert jnp.issubdtype(operator.as_matrix().dtype, jnp.floating)
    assert sparse_indices_sorted in operator.tags


def test_conj_keeps_the_index_flags() -> None:
    """Conjugation keeps the index flags of a `BCOOLinearOperator`.

    A call to `lineax.conj` with a `BCOOLinearOperator` returns a `BCOOLinearOperator`.
    The matrix of the result has `indices_sorted` and `unique_indices` set to true. The
    test creates the input matrix with `sort_indices`.
    """
    matrix = BCOO.fromdense(SQUARE_MATRIX).sort_indices()
    conjugated = lx.conj(BCOOLinearOperator(matrix))
    assert isinstance(conjugated, BCOOLinearOperator)
    assert conjugated.matrix.indices_sorted
    assert conjugated.matrix.unique_indices
