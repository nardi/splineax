"""Demonstrations for `splineax._operators._sparsity_patterns`."""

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

from splineax._operators._bcoo import BCOOLinearOperator
from splineax._operators._bcsr import BCSRLinearOperator
from splineax._operators._sparsity_detection import create_sparsity_coloring_tag
from splineax._operators._sparsity_pattern_tags import (
    ContentSparsityPatternTag,
    IdentitySparsityPatternTag,
)
from splineax._operators._sparsity_patterns import (
    AlignedTranspose,
    NotTransposed,
    PatternSource,
    ReorderedTranspose,
    SparseMatrixCoordinates,
    SparsityPatternCoordinates,
    SparsityPatternLike,
    TaggedOperator,
    UpperTriangleSelection,
    compare_transposed_patterns,
    create_sparsity_pattern_tag,
    read_concrete_sparsity_pattern,
    read_sparsity_pattern,
    select_upper_triangle,
)

from ..conftest import (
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


BANDED_DENSE = np.eye(4) + np.eye(4, k=1) + np.eye(4, k=-1)
BANDED_MATRIX = jnp.asarray(BANDED_DENSE)


def create_banded_asdex_pattern() -> asdex.SparsityPattern:
    """Create the `asdex.SparsityPattern` of `BANDED_DENSE`."""
    rows, columns = np.nonzero(BANDED_DENSE)
    return asdex.SparsityPattern.from_coo(
        rows.astype(np.int32), columns.astype(np.int32), (4, 4)
    )


def create_banded_coloring() -> asdex.ColoredPattern:
    """Create a coloring for the pattern in `BANDED_DENSE`."""
    return asdex.jacobian_coloring_from_sparsity(
        create_banded_asdex_pattern(),
        mode="fwd",
    )


def create_tagged_jacobian_operator(tag: object) -> lx.JacobianLinearOperator:
    """Create a `lineax.JacobianLinearOperator` of a linear function with `tag`."""
    return lx.JacobianLinearOperator(
        lambda point, args: jnp.asarray(BANDED_DENSE) @ point,
        jnp.ones(4),
        tags=tag,
    )


@pytest.mark.parametrize(
    "sparsity",
    [
        BCOO.fromdense(BANDED_MATRIX),
        BCSR.fromdense(BANDED_MATRIX),
        BCOOLinearOperator(BCOO.fromdense(BANDED_MATRIX)),
        BCSRLinearOperator(BCSR.fromdense(BANDED_MATRIX)),
    ],
    ids=["bcoo", "bcsr", "bcoo_operator", "bcsr_operator"],
)
def test_sparse_matrices_are_read_with_their_values(
    sparsity: SparsityPatternLike,
) -> None:
    """`read_sparsity_pattern` reads the coordinates and the values of a sparse matrix.

    A `BCOO`, a `BCSR` and the operators that contain them give the same entries.
    """
    coordinates = read_sparsity_pattern(sparsity, "Solver")
    assert isinstance(coordinates, SparseMatrixCoordinates)
    assert coordinates.shape == (4, 4)
    assert coordinates.rows.dtype == jnp.int32
    dense = np.zeros((4, 4))
    dense[np.asarray(coordinates.rows), np.asarray(coordinates.columns)] = np.asarray(
        coordinates.values
    )
    np.testing.assert_array_equal(dense, BANDED_DENSE)


@pytest.mark.parametrize(
    "sparsity",
    [
        ContentSparsityPatternTag(np.argwhere(BANDED_DENSE), (4, 4)),
        create_banded_coloring(),
        create_tagged_jacobian_operator(
            ContentSparsityPatternTag(np.argwhere(BANDED_DENSE), (4, 4))
        ),
    ],
    ids=["tag", "coloring", "tagged_operator"],
)
def test_patterns_without_values_are_read_as_coordinates(
    sparsity: SparsityPatternLike,
) -> None:
    """`read_sparsity_pattern` reads a pattern that has no values as coordinates.

    A tag, a coloring and a tagged operator contain the pattern as host-side data.
    """
    coordinates = read_sparsity_pattern(sparsity, "Solver")
    assert isinstance(coordinates, SparsityPatternCoordinates)
    assert coordinates.shape == (4, 4)
    assert {
        (int(row), int(column))
        for row, column in zip(coordinates.rows, coordinates.columns)
    } == {(int(row), int(column)) for row, column in np.argwhere(BANDED_DENSE)}


def test_pattern_without_concrete_indices_is_rejected() -> None:
    """A tagged operator without concrete indices raises a `TypeError`.

    The message names the solver, so the caller sees which solver rejected it.
    """
    operator = create_tagged_jacobian_operator(IdentitySparsityPatternTag())
    with pytest.raises(TypeError, match="`MySolver.init_symbolic` needs"):
        read_sparsity_pattern(operator, "MySolver")


def test_unsupported_pattern_is_rejected() -> None:
    """An input that is not a sparsity pattern raises a `TypeError`."""
    not_a_pattern = cast(SparsityPatternLike, jnp.eye(2))
    with pytest.raises(TypeError, match="`MySolver.init_symbolic` requires"):
        read_sparsity_pattern(not_a_pattern, "MySolver")


@pytest.mark.parametrize(
    "pattern",
    [
        BANDED_DENSE.astype(bool),
        create_banded_asdex_pattern(),
        create_banded_coloring(),
        BCOO.fromdense(BANDED_MATRIX),
        BCSR.fromdense(BANDED_MATRIX),
        BCOOLinearOperator(BCOO.fromdense(BANDED_MATRIX)),
        ContentSparsityPatternTag(np.argwhere(BANDED_DENSE), (4, 4)),
        create_tagged_jacobian_operator(
            ContentSparsityPatternTag(np.argwhere(BANDED_DENSE), (4, 4))
        ),
    ],
    ids=[
        "mask",
        "asdex_pattern",
        "coloring",
        "bcoo",
        "bcsr",
        "operator",
        "tag",
        "tagged_operator",
    ],
)
def test_concrete_pattern_is_read_from_each_source(
    pattern: PatternSource | ContentSparsityPatternTag | TaggedOperator,
) -> None:
    """`read_concrete_sparsity_pattern` reads the indices and the shape as numpy data.

    Each source of the same pattern gives the same set of entries.
    """
    indices, shape = read_concrete_sparsity_pattern(pattern)
    assert isinstance(indices, np.ndarray)
    assert shape == (4, 4)
    assert {tuple(entry) for entry in indices} == {
        tuple(entry) for entry in np.argwhere(BANDED_DENSE)
    }


def test_pattern_sources_and_tagged_operators_are_distinct_types() -> None:
    """A `PatternSource` is a pattern without a function, and a `TaggedOperator` is not.

    A tagged `lineax.JacobianLinearOperator` is a `TaggedOperator`, and a `BCOO` is a
    `PatternSource`. A function is neither of them.
    """
    tagged = create_tagged_jacobian_operator(IdentitySparsityPatternTag())
    assert isinstance(tagged, TaggedOperator)
    assert not isinstance(tagged, PatternSource)
    assert isinstance(BCOO.fromdense(BANDED_MATRIX), PatternSource)
    assert not isinstance(BCOO.fromdense(BANDED_MATRIX), TaggedOperator)


def test_traced_pattern_has_no_concrete_indices() -> None:
    """A pattern with traced indices reads as `(None, None)`.

    Under `jax.jit` the indices of a `BCOO` are abstract, so they cannot be read.
    """

    @jax.jit
    def read_traced(matrix: BCOO) -> jax.Array:
        assert read_concrete_sparsity_pattern(matrix) == (None, None)
        return matrix.data

    read_traced(BCOO.fromdense(BANDED_MATRIX))


def test_operator_without_indices_has_no_concrete_pattern() -> None:
    """A lineax operator without a content tag reads as `(None, None)`."""
    untagged = create_tagged_jacobian_operator(())
    identity = create_tagged_jacobian_operator(IdentitySparsityPatternTag())
    assert read_concrete_sparsity_pattern(untagged) == (None, None)
    assert read_concrete_sparsity_pattern(identity) == (None, None)
    assert read_concrete_sparsity_pattern(
        lx.IdentityLinearOperator(jax.ShapeDtypeStruct((2,), jnp.float32))
    ) == (None, None)


def test_tag_is_created_from_a_concrete_pattern() -> None:
    """`create_sparsity_pattern_tag` creates a tag that is equal for equal patterns.

    Two operators that are tagged separately get equal tags.
    """
    first = create_sparsity_pattern_tag(BCOO.fromdense(BANDED_MATRIX))
    second = create_sparsity_pattern_tag(BCSR.fromdense(BANDED_MATRIX))
    assert isinstance(first, ContentSparsityPatternTag)
    assert first == second


def test_tag_without_a_pattern_has_an_identity() -> None:
    """A tag without an argument contains a random identifier.

    Two such tags are not equal, and a traced pattern also gives an identity tag.
    """
    first = create_sparsity_pattern_tag()
    assert isinstance(first, IdentitySparsityPatternTag)
    assert first != create_sparsity_pattern_tag()

    @jax.jit
    def create_traced_tag(matrix: BCOO) -> jax.Array:
        tag = create_sparsity_pattern_tag(matrix)
        assert isinstance(tag, IdentitySparsityPatternTag)
        return matrix.data

    create_traced_tag(BCOO.fromdense(BANDED_MATRIX))


def test_existing_tag_is_returned_as_it_is() -> None:
    """A tag, and an operator that has a tag, give back the same tag.

    A coloring gives a tag that contains the coloring.
    """
    tag = create_sparsity_coloring_tag(BCOO.fromdense(BANDED_MATRIX))
    assert create_sparsity_pattern_tag(tag) is tag
    assert create_sparsity_pattern_tag(create_tagged_jacobian_operator(tag)) is tag
    coloring = create_banded_coloring()
    from_coloring = create_sparsity_pattern_tag(coloring)
    assert isinstance(from_coloring, ContentSparsityPatternTag)
    assert from_coloring.coloring is coloring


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
    selection = select_upper_triangle(create_sparsity_pattern_tag(operator))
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


def test_selection_is_an_upper_triangle_selection() -> None:
    """`select_upper_triangle` returns an `UpperTriangleSelection` of read-only arrays.

    The arrays are constants on the host, so a caller cannot change the cached result.
    """
    tag = create_sparsity_pattern_tag(BCOO.fromdense(BANDED_MATRIX))
    assert isinstance(tag, ContentSparsityPatternTag)
    selection = select_upper_triangle(tag)
    assert isinstance(selection, UpperTriangleSelection)
    assert not selection.indptr.flags.writeable
    assert not selection.gather.flags.writeable


def test_select_upper_triangle_is_cached() -> None:
    """Equal tags share one selection, so it is computed once per pattern."""
    first = create_sparsity_pattern_tag(create_symmetric_operator(DEFINITE_MATRIX))
    second = create_sparsity_pattern_tag(create_symmetric_operator(DEFINITE_MATRIX))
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
    operator_tag = create_sparsity_pattern_tag(stored)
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
