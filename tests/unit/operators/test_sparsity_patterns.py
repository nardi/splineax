"""Tests for the sparsity pattern functions in `splineax.operators._sparsity_patterns`."""

from __future__ import annotations

from collections.abc import Callable

import jax.numpy as jnp
import numpy as np
import pytest
import scipy.sparse
from jax.experimental.sparse import BCSR

import splineax as splx
from splineax.operators._sparsity_patterns import (
    AlignedTranspose,
    NotTransposed,
    ReorderedTranspose,
    compare_transposed_patterns,
    select_upper_triangle,
)
from tests.unit.conftest import (
    DEFINITE_MATRIX,
    INDEFINITE_MATRIX,
    NONSYMMETRIC_MATRIX,
    SparseOperator,
    create_bcoo_operator,
    create_bcsr_operator,
    create_symmetric_operator,
    create_tagged_operator,
    select_content_tag,
)

MISSING_DIAGONAL = np.diag([1.0, 0.0, 2.0]) + np.eye(3, k=2) + np.eye(3, k=-2)


# An upper triangular pattern, which is not the transpose of the pattern of
# `NONSYMMETRIC_MATRIX`.
TRIANGULAR_MATRIX = jnp.array(np.triu(np.ones((4, 4))) + np.eye(4))


@pytest.mark.parametrize("make", [create_bcoo_operator, create_bcsr_operator])
@pytest.mark.parametrize(
    "dense",
    [DEFINITE_MATRIX, INDEFINITE_MATRIX, MISSING_DIAGONAL],
    ids=["definite", "indefinite", "missing_diagonal"],
)
def test_select_upper_triangle(
    make: Callable[..., SparseOperator], dense: np.ndarray
) -> None:
    """The selection gathers the upper triangle of the sorted CSR values, with a zero
    for every diagonal entry that the pattern lacks."""
    operator = create_symmetric_operator(dense, make)
    selection = select_upper_triangle(splx.create_sparsity_pattern_tag(operator))
    size = len(dense)
    rows = np.repeat(np.arange(size), np.diff(selection.indptr))
    columns = selection.indices
    expected_entries = set(zip(*np.nonzero(np.triu(dense)))) | {
        (index, index) for index in range(size)
    }
    assert list(zip(rows, columns)) == sorted(expected_entries)
    full = scipy.sparse.csr_matrix(dense)
    full.sort_indices()
    gathered = np.append(full.data, 0.0)[selection.gather]
    np.testing.assert_array_equal(gathered, np.triu(dense)[rows, columns])


def test_select_upper_triangle_is_cached() -> None:
    """Equal tags share one selection, so it is computed once per pattern."""
    first = splx.create_sparsity_pattern_tag(create_symmetric_operator(DEFINITE_MATRIX))
    second = splx.create_sparsity_pattern_tag(
        create_symmetric_operator(DEFINITE_MATRIX)
    )
    assert select_upper_triangle(first) is select_upper_triangle(second)


def test_a_tag_and_its_transpose_have_aligned_entries() -> None:
    """A tag and its transpose compare as an `AlignedTranspose`."""
    tag = select_content_tag(create_tagged_operator(NONSYMMETRIC_MATRIX))
    assert isinstance(
        compare_transposed_patterns(tag, tag.transpose()), AlignedTranspose
    )


def test_a_tag_is_not_its_own_transpose_pattern() -> None:
    """A nonsymmetric tag is `NotTransposed` against itself and against no tag."""
    tag = select_content_tag(create_tagged_operator(NONSYMMETRIC_MATRIX))
    assert isinstance(compare_transposed_patterns(tag, tag), NotTransposed)
    assert isinstance(compare_transposed_patterns(None, tag), NotTransposed)
    assert isinstance(compare_transposed_patterns(tag, None), NotTransposed)


def test_entries_in_another_order_are_matched_by_position() -> None:
    """The order maps each entry of the state's matrix to the operator entry that holds
    its value, whatever order the transpose is stored in."""
    state_tag = select_content_tag(create_tagged_operator(NONSYMMETRIC_MATRIX))
    stored = BCSR.fromdense(NONSYMMETRIC_MATRIX.T)
    operator_tag = splx.create_sparsity_pattern_tag(stored)
    transpose = compare_transposed_patterns(state_tag, operator_tag)
    assert isinstance(transpose, ReorderedTranspose)
    values = np.asarray(stored.data)[transpose.entry_order]
    rows, columns = np.asarray(state_tag.indices).T
    np.testing.assert_allclose(values, np.asarray(NONSYMMETRIC_MATRIX)[rows, columns])


def test_unrelated_patterns_do_not_match() -> None:
    """Two unrelated sparsity patterns compare as `NotTransposed`."""
    state_tag = select_content_tag(create_tagged_operator(NONSYMMETRIC_MATRIX))
    unrelated_tag = select_content_tag(create_tagged_operator(TRIANGULAR_MATRIX))
    assert isinstance(
        compare_transposed_patterns(state_tag, unrelated_tag), NotTransposed
    )
