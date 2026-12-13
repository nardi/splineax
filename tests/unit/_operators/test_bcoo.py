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
    """A transposed `BCOOLinearOperator` has the tag of the transposed matrix."""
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
    """A `BCOO` from `fromdense` is sorted, so the operator carries the
    `sparse_indices_sorted` tag automatically, which lets a solver skip its sort."""
    matrix = BCOO.fromdense(SQUARE_MATRIX)
    assert matrix.indices_sorted is True
    assert sparse_indices_sorted in BCOOLinearOperator(matrix).tags


def test_unsorted_matrix_omits_the_sorted_tag() -> None:
    """A `BCOO` whose entries are not row-major sorted reports `indices_sorted` as
    `False`, so the operator must not claim the sort was already done."""
    sorted_matrix = BCOO.fromdense(SQUARE_MATRIX)
    reversed_matrix = BCOO(
        (sorted_matrix.data[::-1], sorted_matrix.indices[::-1]),
        shape=sorted_matrix.shape,
    )
    assert reversed_matrix.indices_sorted is False
    operator = BCOOLinearOperator(reversed_matrix)
    assert sparse_indices_sorted not in operator.tags


def test_integer_promotion_keeps_the_sorted_tag() -> None:
    """Promoting an integer matrix to floating rebuilds the array, so the rebuild must
    carry `indices_sorted` forward, keeping the tag."""
    integer_matrix = BCOO.fromdense(jnp.array([[1, 2], [3, 4]], dtype=jnp.int32))
    assert integer_matrix.indices_sorted is True
    operator = BCOOLinearOperator(integer_matrix)
    assert jnp.issubdtype(operator.as_matrix().dtype, jnp.floating)
    assert sparse_indices_sorted in operator.tags


def test_conj_keeps_the_index_flags() -> None:
    """`lineax.conj` of a `BCOOLinearOperator` keeps `indices_sorted` and
    `unique_indices` of the matrix."""
    matrix = BCOO.fromdense(SQUARE_MATRIX).sort_indices()
    conjugated = lx.conj(BCOOLinearOperator(matrix))
    assert isinstance(conjugated, BCOOLinearOperator)
    assert conjugated.matrix.indices_sorted
    assert conjugated.matrix.unique_indices
