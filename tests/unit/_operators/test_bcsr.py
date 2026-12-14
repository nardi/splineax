"""Demonstrations for `splineax._operators._bcsr`."""

import asdex
import jax.numpy as jnp
import lineax as lx
import numpy as np
import pytest
from jax.experimental.sparse import BCSR

from splineax._operators._bcsr import BCSRLinearOperator
from splineax._operators._sparsity_detection import create_sparsity_coloring_tag
from splineax._operators._sparsity_pattern_tags import (
    ContentSparsityPatternTag,
    select_sparsity_pattern_tag,
    sparse_indices_sorted,
)
from splineax._operators._sparsity_patterns import create_sparsity_pattern_tag

from .conftest import SQUARE_MATRIX


def test_bcsr_transpose_carries_a_row_major_tag() -> None:
    """A transposed `BCSRLinearOperator` has a sorted tag.

    The transpose sorts its entries. The tag of the transposed operator equals the tag
    that `create_sparsity_pattern_tag` creates for the transposed matrix. A second
    transpose returns an operator with a tag equal to the tag of the original operator.
    """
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
    """A transposed `BCSRLinearOperator` keeps a valid coloring.

    The operator has a tag from `create_sparsity_coloring_tag` with the forward
    direction. The transpose sorts this tag. The tag of the transposed operator is a
    `ContentSparsityPatternTag` with a coloring. The function
    `asdex.jacobian_from_coloring` applies the coloring to the transposed matrix. The
    resulting indices equal the indices of the tag, and the dense Jacobian equals the
    transposed matrix.
    """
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
    """A sorted `BCSR` gives the operator the sorted tag.

    `fromdense` leaves `indices_sorted` unset, so the test rebuilds the matrix with
    `indices_sorted` set to true. `BCSRLinearOperator` then has `sparse_indices_sorted`
    in its tags.
    """
    plain = BCSR.fromdense(SQUARE_MATRIX)
    matrix = BCSR(
        (plain.data, plain.indices, plain.indptr),
        shape=plain.shape,
        indices_sorted=True,
    )
    assert sparse_indices_sorted in BCSRLinearOperator(matrix).tags


def test_batched_bcsr_is_rejected() -> None:
    """A batched `BCSR` matrix is rejected.

    `BCSRLinearOperator` raises a `ValueError` for a `BCSR` matrix with one batch
    dimension. The operator models a two-dimensional linear map.
    """
    matrix = BCSR.fromdense(jnp.ones((2, 2, 2)), n_batch=1)
    with pytest.raises(ValueError, match="2-dimensional"):
        BCSRLinearOperator(matrix)


def test_symmetric_bcsr_transposes_to_itself() -> None:
    """A symmetric `BCSRLinearOperator` is its own transpose.

    The `transpose` method of a `BCSRLinearOperator` with `lineax.symmetric_tag` returns
    the same object.
    """
    symmetric = SQUARE_MATRIX + SQUARE_MATRIX.T
    operator = BCSRLinearOperator(BCSR.fromdense(symmetric), lx.symmetric_tag)
    assert operator.transpose() is operator


def test_conj_keeps_the_index_flags() -> None:
    """Conjugation keeps the index flags of a `BCSRLinearOperator`.

    The test creates a `BCSR` with `indices_sorted` and `unique_indices` set to true. A
    call to `lineax.conj` with a `BCSRLinearOperator` for this matrix returns a
    `BCSRLinearOperator`. Its matrix has both flags set to true.
    """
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
