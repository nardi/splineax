"""Tests for the sparsity pattern functions in
`splineax.operators._sparsity_patterns`."""

from __future__ import annotations

from collections.abc import Callable
from typing import cast

import asdex
import jax
import jax.numpy as jnp
import lineax as lx
import numpy as np
import pytest
import scipy.sparse
from jax.experimental.sparse import BCOO, BCSR

import splineax as splx
from splineax.operators._sparsity_pattern_tags import (
    ContentSparsityPatternTag,
    IdentitySparsityPatternTag,
)
from splineax.operators._sparsity_patterns import (
    AlignedTranspose,
    NotTransposed,
    ReorderedTranspose,
    SparseMatrixCoordinates,
    SparsityPatternCoordinates,
    SparsityPatternLike,
    compare_transposed_patterns,
    read_concrete_sparsity_pattern,
    read_sparsity_pattern,
    select_upper_triangle,
)
from tests.unit.conftest import (
    DEFINITE_MATRIX,
    INDEFINITE_MATRIX,
    NONSYMMETRIC_MATRIX,
    SQUARE_POINT,
    SparseOperator,
    create_bcoo_operator,
    create_bcsr_operator,
    create_symmetric_operator,
    create_tagged_operator,
    select_content_tag,
    square_function,
)
from tests.unit.operators.conftest import (
    SQUARE_MATRIX,
    WIDE_MATRIX,
    create_banded_pattern,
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


def test_colored_pattern_is_read_as_coordinates() -> None:
    """`read_sparsity_pattern` reads an `asdex.ColoredPattern` as coordinates without
    values."""
    coloring = asdex.jacobian_coloring_from_sparsity(
        create_banded_pattern(6), mode="fwd"
    )
    coordinates = read_sparsity_pattern(coloring, "Solver")
    assert isinstance(coordinates, SparsityPatternCoordinates)
    assert coordinates.shape == (6, 6)
    np.testing.assert_array_equal(coordinates.rows, coloring.sparsity.rows)


def test_bcsr_is_read_with_its_values() -> None:
    """`read_sparsity_pattern` reads a `BCSR` as coordinates with one value per nonzero
    entry."""
    coordinates = read_sparsity_pattern(BCSR.fromdense(SQUARE_MATRIX), "Solver")
    assert isinstance(coordinates, SparseMatrixCoordinates)
    assert coordinates.values.shape == (np.count_nonzero(SQUARE_MATRIX),)


def test_tagged_operator_without_indices_is_rejected() -> None:
    """`read_sparsity_pattern` rejects a tagged operator whose tag holds no indices, and
    names the solver in the error."""
    tagged = lx.TaggedLinearOperator(
        lx.MatrixLinearOperator(SQUARE_MATRIX), splx.create_sparsity_pattern_tag()
    )
    with pytest.raises(TypeError, match="Solver.init_symbolic"):
        read_sparsity_pattern(tagged, "Solver")


def test_unsupported_input_is_rejected() -> None:
    """`read_sparsity_pattern` rejects a dense array, which is no sparsity pattern."""
    dense = cast(SparsityPatternLike, SQUARE_MATRIX)
    with pytest.raises(TypeError, match="requires a `BCOO`"):
        read_sparsity_pattern(dense, "Solver")


def test_content_tag_gives_its_concrete_indices() -> None:
    """`read_concrete_sparsity_pattern` reads the indices and shape of a content tag."""
    tag = splx.create_sparsity_pattern_tag(BCOO.fromdense(SQUARE_MATRIX))
    assert isinstance(tag, ContentSparsityPatternTag)
    indices, shape = read_concrete_sparsity_pattern(tag)
    np.testing.assert_array_equal(indices, tag.indices)
    assert shape == (4, 4)


def test_tagged_operator_without_indices_has_no_concrete_pattern() -> None:
    """`read_concrete_sparsity_pattern` returns `(None, None)` for a tagged operator
    whose tag holds no indices."""
    tagged = lx.TaggedLinearOperator(
        lx.MatrixLinearOperator(SQUARE_MATRIX), splx.create_sparsity_pattern_tag()
    )
    indices, shape = read_concrete_sparsity_pattern(tagged)
    assert indices is None
    assert shape is None


def test_lineax_operator_without_tag_has_no_concrete_pattern() -> None:
    """`read_concrete_sparsity_pattern` returns `(None, None)` for a lineax operator
    that is not a sparse operator and carries no pattern."""
    operator = lx.IdentityLinearOperator(jax.ShapeDtypeStruct((3,), jnp.float32))
    indices, shape = read_concrete_sparsity_pattern(operator)
    assert indices is None
    assert shape is None


def test_colored_pattern_gives_its_concrete_indices() -> None:
    """`read_concrete_sparsity_pattern` reads the indices and shape of a coloring."""
    coloring = asdex.jacobian_coloring_from_sparsity(
        create_banded_pattern(6), mode="fwd"
    )
    indices, shape = read_concrete_sparsity_pattern(coloring)
    assert indices is not None
    np.testing.assert_array_equal(
        indices, np.stack([coloring.sparsity.rows, coloring.sparsity.cols], axis=1)
    )
    assert shape == (6, 6)


def test_asdex_pattern_gives_its_concrete_indices() -> None:
    """`read_concrete_sparsity_pattern` reads the entries of an `asdex.SparsityPattern`
    in their order."""
    pattern = asdex.SparsityPattern.from_coo(
        np.array([0, 1, 2]), np.array([0, 1, 1]), (3, 3)
    )
    indices, shape = read_concrete_sparsity_pattern(pattern)
    np.testing.assert_array_equal(indices, np.array([[0, 0], [1, 1], [2, 1]]))
    assert shape == (3, 3)


def test_colored_pattern_makes_a_tag_with_its_coloring() -> None:
    """`create_sparsity_pattern_tag` keeps the coloring of an `asdex.ColoredPattern`."""
    coloring = asdex.jacobian_coloring_from_sparsity(
        create_banded_pattern(6), mode="fwd"
    )
    tag = splx.create_sparsity_pattern_tag(coloring)
    assert isinstance(tag, ContentSparsityPatternTag)
    assert tag.coloring is coloring


def test_operator_without_tag_gets_identity_tag() -> None:
    """A Jacobian operator without a sparsity tag gets an identity tag, since its
    pattern is unknown."""
    operator = lx.JacobianLinearOperator(square_function, SQUARE_POINT)
    assert isinstance(
        splx.create_sparsity_pattern_tag(operator), IdentitySparsityPatternTag
    )


def test_transposed_entries_of_another_shape_do_not_match() -> None:
    """Two content tags of different shapes are not transposes of each other."""
    state_tag = select_content_tag(create_tagged_operator(NONSYMMETRIC_MATRIX))
    operator_tag = splx.create_sparsity_pattern_tag(BCOO.fromdense(WIDE_MATRIX))
    assert isinstance(operator_tag, ContentSparsityPatternTag)
    assert isinstance(
        compare_transposed_patterns(state_tag, operator_tag), NotTransposed
    )


def test_repeated_entries_do_not_match_a_transpose() -> None:
    """An operator pattern with a repeated entry does not match a transpose by
    position."""
    state_tag = ContentSparsityPatternTag(np.array([[0, 0], [1, 1]]), (2, 2))
    operator_tag = ContentSparsityPatternTag(np.array([[0, 0], [0, 0]]), (2, 2))
    assert isinstance(
        compare_transposed_patterns(state_tag, operator_tag), NotTransposed
    )


def test_state_tag_of_another_kind_does_not_match() -> None:
    """A state tag that is neither a content tag nor an identity tag does not match a
    transpose."""
    operator_tag = select_content_tag(create_tagged_operator(NONSYMMETRIC_MATRIX))
    assert isinstance(
        compare_transposed_patterns("not a tag", operator_tag), NotTransposed
    )


def test_identity_state_tag_does_not_match_a_content_tag() -> None:
    """An identity state tag is not a transpose of a content tag, because its entries
    are unknown."""
    operator_tag = select_content_tag(create_tagged_operator(NONSYMMETRIC_MATRIX))
    assert isinstance(
        compare_transposed_patterns(splx.create_sparsity_pattern_tag(), operator_tag),
        NotTransposed,
    )
