"""Tests for `BCSRLinearOperator` in `splineax.operators._bcsr`."""

import asdex
import jax.numpy as jnp
import lineax as lx
import numpy as np
import pytest
from jax.experimental.sparse import BCSR

from splineax import (
    BCSRLinearOperator,
    create_sparsity_coloring_tag,
    create_sparsity_pattern_tag,
    sparse_indices_sorted,
)
from splineax.operators._sparsity_pattern_tags import (
    ContentSparsityPatternTag,
    select_sparsity_pattern_tag,
)
from tests.unit.operators.conftest import SQUARE_MATRIX


def test_bcsr_transpose_carries_a_row_major_tag() -> None:
    """A transposed `BCSRLinearOperator` sorts its entries, so its tag is sorted too and
    matches the tag of its own transposed matrix."""
    matrix = BCSR.fromdense(SQUARE_MATRIX)
    operator = BCSRLinearOperator(matrix, create_sparsity_pattern_tag(matrix))
    transposed = operator.transpose()
    assert select_sparsity_pattern_tag(transposed.tags) == create_sparsity_pattern_tag(
        transposed.matrix
    )
    assert select_sparsity_pattern_tag(
        transposed.transpose().tags
    ) == select_sparsity_pattern_tag(operator.tags)


def test_bcsr_transpose_keeps_a_valid_coloring() -> None:
    """Sorting the transposed tag of a `BCSR` operator keeps its coloring valid."""
    matrix = BCSR.fromdense(SQUARE_MATRIX)
    operator = BCSRLinearOperator(
        matrix, create_sparsity_coloring_tag(matrix, jac="fwd")
    )
    tag = select_sparsity_pattern_tag(operator.transpose().tags)
    assert isinstance(tag, ContentSparsityPatternTag)
    assert tag.coloring is not None
    jacobian = asdex.jacobian_from_coloring(
        lambda vector: SQUARE_MATRIX.T @ vector, tag.coloring, "bcoo"
    )(jnp.zeros(4))
    np.testing.assert_array_equal(np.asarray(jacobian.indices), tag.indices)
    np.testing.assert_allclose(jacobian.todense(), SQUARE_MATRIX.T)


def test_sorted_bcsr_gets_the_sorted_tag() -> None:
    """A `BCSR` flagged `indices_sorted` propagates the tag too. `fromdense` leaves the
    flag unset, so the matrix is rebuilt with it here."""
    plain = BCSR.fromdense(SQUARE_MATRIX)
    matrix = BCSR(
        (plain.data, plain.indices, plain.indptr),
        shape=plain.shape,
        indices_sorted=True,
    )
    assert sparse_indices_sorted in BCSRLinearOperator(matrix).tags


def test_batched_bcsr_is_rejected() -> None:
    """`BCSRLinearOperator` rejects a matrix with a batch dimension, because it models a
    two-dimensional linear map."""
    matrix = BCSR.fromdense(jnp.ones((2, 2, 2)), n_batch=1)
    with pytest.raises(ValueError, match="2-dimensional"):
        BCSRLinearOperator(matrix)


def test_symmetric_bcsr_transposes_to_itself() -> None:
    """A symmetric `BCSRLinearOperator` returns itself from `transpose`."""
    symmetric = SQUARE_MATRIX + SQUARE_MATRIX.T
    operator = BCSRLinearOperator(BCSR.fromdense(symmetric), lx.symmetric_tag)
    assert operator.transpose() is operator


def test_conj_keeps_the_index_flags() -> None:
    """`lineax.conj` of a `BCSRLinearOperator` keeps `indices_sorted` and
    `unique_indices` of the matrix."""
    plain = BCSR.fromdense(SQUARE_MATRIX)
    matrix = BCSR(
        (plain.data, plain.indices, plain.indptr),
        shape=plain.shape,
        indices_sorted=True,
        unique_indices=True,
    )
    conjugated = lx.conj(BCSRLinearOperator(matrix))
    assert isinstance(conjugated, BCSRLinearOperator)
    assert conjugated.matrix.indices_sorted
    assert conjugated.matrix.unique_indices
