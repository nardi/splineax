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
from .conftest import WIDE_MATRIX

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


class TestReading:
    """`read_sparsity_pattern` reads the coordinates of a pattern.

    A sparse matrix is read with its values, and a pattern without values is read as
    coordinates only.
    """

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
        self,
        sparsity: SparsityPatternLike,
    ) -> None:
        """A sparse matrix is read with its values.

        `read_sparsity_pattern` returns `SparseMatrixCoordinates` with the rows, the
        columns, the values and the shape of a sparse matrix. A `BCOO`, a `BCSR` and the
        operators that contain them give the same entries. The rows have the dtype
        int32.
        """
        coordinates = read_sparsity_pattern(sparsity, "Solver")
        assert isinstance(coordinates, SparseMatrixCoordinates)
        assert coordinates.shape == (4, 4)
        assert coordinates.rows.dtype == jnp.int32
        dense = np.zeros((4, 4))
        dense[np.asarray(coordinates.rows), np.asarray(coordinates.columns)] = (
            np.asarray(coordinates.values)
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
        self,
        sparsity: SparsityPatternLike,
    ) -> None:
        """A pattern without values is read as coordinates.

        `read_sparsity_pattern` returns `SparsityPatternCoordinates` for a tag, a
        coloring and a tagged operator. These objects contain the pattern as host-side
        data. The coordinates have the shape `(4, 4)` and the entries of the banded
        pattern.
        """
        coordinates = read_sparsity_pattern(sparsity, "Solver")
        assert isinstance(coordinates, SparsityPatternCoordinates)
        assert coordinates.shape == (4, 4)
        assert {
            (int(row), int(column))
            for row, column in zip(coordinates.rows, coordinates.columns)
        } == {(int(row), int(column)) for row, column in np.argwhere(BANDED_DENSE)}

    def test_pattern_without_concrete_indices_is_rejected(
        self,
    ) -> None:
        """A pattern without concrete indices is rejected.

        `read_sparsity_pattern` raises a `TypeError` for a tagged operator that has an
        `IdentitySparsityPatternTag`. The message names the solver, so the caller sees
        which solver rejected the operator.
        """
        operator = create_tagged_jacobian_operator(IdentitySparsityPatternTag())
        with pytest.raises(TypeError, match="`MySolver.init_symbolic` needs"):
            read_sparsity_pattern(operator, "MySolver")

    def test_unsupported_pattern_is_rejected(
        self,
    ) -> None:
        """An input that is not a sparsity pattern is rejected.

        `read_sparsity_pattern` raises a `TypeError` for a dense array. The message
        names the solver.
        """
        not_a_pattern = cast(SparsityPatternLike, jnp.eye(2))
        with pytest.raises(TypeError, match="`MySolver.init_symbolic` requires"):
            read_sparsity_pattern(not_a_pattern, "MySolver")


class TestConcretePatterns:
    """A pattern is concrete if its indices are known at trace time.

    A traced pattern and an operator without indices have no concrete pattern.
    """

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
        self,
        pattern: PatternSource | ContentSparsityPatternTag | TaggedOperator,
    ) -> None:
        """A concrete pattern is read from each source.

        `read_concrete_sparsity_pattern` returns the indices as a `numpy.ndarray` and
        the shape of the pattern. The test uses a mask, an asdex pattern, a coloring, a
        `BCOO`, a `BCSR`, an operator, a tag and a tagged operator. Each source of the
        same pattern gives the same set of entries.
        """
        indices, shape = read_concrete_sparsity_pattern(pattern)
        assert isinstance(indices, np.ndarray)
        assert shape == (4, 4)
        assert {tuple(entry) for entry in indices} == {
            tuple(entry) for entry in np.argwhere(BANDED_DENSE)
        }

    def test_pattern_sources_and_tagged_operators_are_distinct_types(
        self,
    ) -> None:
        """Pattern sources and tagged operators are distinct types.

        A `PatternSource` is a pattern without a function, and a `TaggedOperator` is
        not. A tagged `lineax.JacobianLinearOperator` is a `TaggedOperator` and not a
        `PatternSource`. A `BCOO` is a `PatternSource` and not a `TaggedOperator`.
        """
        tagged = create_tagged_jacobian_operator(IdentitySparsityPatternTag())
        assert isinstance(tagged, TaggedOperator)
        assert not isinstance(tagged, PatternSource)
        assert isinstance(BCOO.fromdense(BANDED_MATRIX), PatternSource)
        assert not isinstance(BCOO.fromdense(BANDED_MATRIX), TaggedOperator)

    def test_traced_pattern_has_no_concrete_indices(
        self,
    ) -> None:
        """A traced pattern has no concrete indices.

        `read_concrete_sparsity_pattern` returns `(None, None)` for a `BCOO` under
        `jax.jit`. The indices are abstract there, so the function cannot read them.
        """

        @jax.jit
        def read_traced(matrix: BCOO) -> jax.Array:
            assert read_concrete_sparsity_pattern(matrix) == (None, None)
            return matrix.data

        read_traced(BCOO.fromdense(BANDED_MATRIX))

    def test_operator_without_indices_has_no_concrete_pattern(
        self,
    ) -> None:
        """An operator without indices has no concrete pattern.

        `read_concrete_sparsity_pattern` returns `(None, None)` for a Lineax operator
        without a content tag. This holds for an untagged operator, for an operator with
        an `IdentitySparsityPatternTag` and for a `lineax.IdentityLinearOperator`.
        """
        untagged = create_tagged_jacobian_operator(())
        identity = create_tagged_jacobian_operator(IdentitySparsityPatternTag())
        assert read_concrete_sparsity_pattern(untagged) == (None, None)
        assert read_concrete_sparsity_pattern(identity) == (None, None)
        assert read_concrete_sparsity_pattern(
            lx.IdentityLinearOperator(jax.ShapeDtypeStruct((2,), jnp.float32))
        ) == (None, None)


class TestTagCreation:
    """A sparsity pattern tag is created from a pattern.

    A concrete pattern gives a content tag, and a pattern without concrete indices gives
    an identity tag.
    """

    def test_tag_is_created_from_a_concrete_pattern(
        self,
    ) -> None:
        """Equal concrete patterns give equal tags.

        `create_sparsity_pattern_tag` creates a `ContentSparsityPatternTag` for a
        `BCOO`. A `BCSR` with the same pattern gives an equal tag, so two operators that
        are tagged separately get equal tags.
        """
        first = create_sparsity_pattern_tag(BCOO.fromdense(BANDED_MATRIX))
        second = create_sparsity_pattern_tag(BCSR.fromdense(BANDED_MATRIX))
        assert isinstance(first, ContentSparsityPatternTag)
        assert first == second

    def test_tag_without_a_pattern_has_an_identity(
        self,
    ) -> None:
        """A tag without a pattern has an identity.

        `create_sparsity_pattern_tag` without an argument returns an
        `IdentitySparsityPatternTag` with a random identifier. Two such tags are not
        equal. A call with a traced `BCOO` under `jax.jit` also returns an identity tag.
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

    def test_operator_without_a_tag_gets_an_identity_tag(self) -> None:
        """An operator without a sparsity tag gets an identity tag.

        `create_sparsity_pattern_tag` returns an `IdentitySparsityPatternTag` for a
        `lineax.JacobianLinearOperator` without tags. The pattern of the operator is not
        known.
        """
        operator = create_tagged_jacobian_operator(())
        assert isinstance(
            create_sparsity_pattern_tag(operator), IdentitySparsityPatternTag
        )

    def test_existing_tag_is_returned_as_it_is(
        self,
    ) -> None:
        """An existing tag is returned unchanged.

        `create_sparsity_pattern_tag` returns the same tag for a tag and for an operator
        that has the tag. A coloring gives a `ContentSparsityPatternTag` that contains
        the coloring.
        """
        tag = create_sparsity_coloring_tag(BCOO.fromdense(BANDED_MATRIX))
        assert create_sparsity_pattern_tag(tag) is tag
        assert create_sparsity_pattern_tag(create_tagged_jacobian_operator(tag)) is tag
        coloring = create_banded_coloring()
        from_coloring = create_sparsity_pattern_tag(coloring)
        assert isinstance(from_coloring, ContentSparsityPatternTag)
        assert from_coloring.coloring is coloring


class TestUpperTriangle:
    """`select_upper_triangle` selects the upper triangle of a pattern.

    The selection is cached for each pattern.
    """

    @pytest.mark.parametrize("make", [create_bcoo_operator, create_bcsr_operator])
    @pytest.mark.parametrize(
        "dense",
        [DEFINITE_MATRIX, INDEFINITE_MATRIX, MISSING_DIAGONAL],
        ids=["definite", "indefinite", "missing_diagonal"],
    )
    def test_select_upper_triangle(
        self, make: Callable[..., SparseOperator], dense: np.ndarray
    ) -> None:
        """The upper triangle selection gathers the upper triangle.

        `select_upper_triangle` returns the row pointer, the indices and the gather
        indices for the upper triangle of the sorted CSR values. The entries are the
        upper triangle entries of the matrix and the full diagonal. A diagonal entry
        that the pattern lacks gets a zero. The test uses a definite matrix, an
        indefinite matrix and a matrix with a missing diagonal entry, in a `BCOO` and a
        `BCSR` operator.
        """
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

    def test_selection_is_an_upper_triangle_selection(
        self,
    ) -> None:
        """A selection has read-only arrays.

        `select_upper_triangle` returns an `UpperTriangleSelection`. Its row pointer and
        gather arrays are not writeable. The arrays are constants on the host, so a
        caller cannot change the cached result.
        """
        tag = create_sparsity_pattern_tag(BCOO.fromdense(BANDED_MATRIX))
        assert isinstance(tag, ContentSparsityPatternTag)
        selection = select_upper_triangle(tag)
        assert isinstance(selection, UpperTriangleSelection)
        assert not selection.indptr.flags.writeable
        assert not selection.gather.flags.writeable

    def test_select_upper_triangle_is_cached(
        self,
    ) -> None:
        """Equal tags share one selection.

        `select_upper_triangle` returns the same object for two equal tags. The
        selection is computed once for each pattern.
        """
        first = create_sparsity_pattern_tag(create_symmetric_operator(DEFINITE_MATRIX))
        second = create_sparsity_pattern_tag(create_symmetric_operator(DEFINITE_MATRIX))
        assert select_upper_triangle(first) is select_upper_triangle(second)


class TestTransposedPatterns:
    """`compare_transposed_patterns` relates a pattern to its transpose.

    The result says if the entries are aligned, reordered or not transposed.
    """

    def test_a_tag_and_its_transpose_have_aligned_entries(
        self,
    ) -> None:
        """A tag and its transpose have aligned entries.

        `compare_transposed_patterns` returns an `AlignedTranspose` for a tag and the
        transpose of the same tag.
        """
        tag = select_content_tag(create_tagged_operator(NONSYMMETRIC_MATRIX))
        assert isinstance(
            compare_transposed_patterns(tag, tag.transpose()), AlignedTranspose
        )

    def test_a_tag_is_not_its_own_transpose_pattern(
        self,
    ) -> None:
        """A nonsymmetric tag is not its own transpose.

        `compare_transposed_patterns` returns `NotTransposed` for a nonsymmetric tag and
        the same tag. It returns `NotTransposed` also when one of the two arguments is
        `None`.
        """
        tag = select_content_tag(create_tagged_operator(NONSYMMETRIC_MATRIX))
        assert isinstance(compare_transposed_patterns(tag, tag), NotTransposed)
        assert isinstance(compare_transposed_patterns(None, tag), NotTransposed)
        assert isinstance(compare_transposed_patterns(tag, None), NotTransposed)

    def test_entries_in_another_order_are_matched_by_position(
        self,
    ) -> None:
        """Entries in another order are matched by position.

        The operator stores the transpose of a nonsymmetric matrix in a `BCSR`, so its
        entries have another order than the entries of the state tag.
        `compare_transposed_patterns` returns a `ReorderedTranspose`. Its entry order
        maps each entry of the state matrix to the operator entry that holds its value.
        """
        state_tag = select_content_tag(create_tagged_operator(NONSYMMETRIC_MATRIX))
        stored = BCSR.fromdense(NONSYMMETRIC_MATRIX.T)
        operator_tag = create_sparsity_pattern_tag(stored)
        transpose = compare_transposed_patterns(state_tag, operator_tag)
        assert isinstance(transpose, ReorderedTranspose)
        values = np.asarray(stored.data)[transpose.entry_order]
        rows, columns = np.asarray(state_tag.indices).T
        np.testing.assert_allclose(
            values, np.asarray(NONSYMMETRIC_MATRIX)[rows, columns]
        )

    def test_unrelated_patterns_do_not_match(
        self,
    ) -> None:
        """Unrelated sparsity patterns do not match.

        `compare_transposed_patterns` returns `NotTransposed` for the tag of a
        nonsymmetric matrix and the tag of an upper triangular matrix.
        """
        state_tag = select_content_tag(create_tagged_operator(NONSYMMETRIC_MATRIX))
        unrelated_tag = select_content_tag(create_tagged_operator(TRIANGULAR_MATRIX))
        assert isinstance(
            compare_transposed_patterns(state_tag, unrelated_tag), NotTransposed
        )

    def test_patterns_of_other_shapes_do_not_match(self) -> None:
        """Patterns of other shapes do not match.

        `compare_transposed_patterns` returns `NotTransposed` for a square state tag and
        the tag of a wide matrix. The shape of the wide tag is not the transposed shape
        of the state tag.
        """
        state_tag = select_content_tag(create_tagged_operator(NONSYMMETRIC_MATRIX))
        operator_tag = create_sparsity_pattern_tag(BCOO.fromdense(WIDE_MATRIX))
        assert isinstance(operator_tag, ContentSparsityPatternTag)
        assert isinstance(
            compare_transposed_patterns(state_tag, operator_tag), NotTransposed
        )

    def test_repeated_entries_do_not_match(self) -> None:
        """A pattern with a repeated entry does not match.

        `compare_transposed_patterns` returns `NotTransposed` when the operator tag
        contains the entry `(0, 0)` twice. The entries cannot be matched to the entries
        of the state tag by position.
        """
        state_tag = ContentSparsityPatternTag(np.array([[0, 0], [1, 1]]), (2, 2))
        operator_tag = ContentSparsityPatternTag(np.array([[0, 0], [0, 0]]), (2, 2))
        assert isinstance(
            compare_transposed_patterns(state_tag, operator_tag), NotTransposed
        )

    def test_other_entries_do_not_match(self) -> None:
        """A pattern with other entries does not match.

        `compare_transposed_patterns` returns `NotTransposed` for two content tags of
        the same shape and the same number of entries. The state entry `(1, 1)` has no
        matching entry in the operator tag.
        """
        state_tag = ContentSparsityPatternTag(np.array([[0, 0], [1, 1]]), (2, 2))
        operator_tag = ContentSparsityPatternTag(np.array([[0, 0], [0, 1]]), (2, 2))
        assert isinstance(
            compare_transposed_patterns(state_tag, operator_tag), NotTransposed
        )

    def test_state_tag_of_another_kind_does_not_match(self) -> None:
        """A state tag of another kind does not match.

        `compare_transposed_patterns` returns `NotTransposed` when the state tag is a
        string. Only a content tag and an identity tag can describe the pattern of a
        state.
        """
        operator_tag = select_content_tag(create_tagged_operator(NONSYMMETRIC_MATRIX))
        assert isinstance(
            compare_transposed_patterns("not a tag", operator_tag), NotTransposed
        )

    def test_identity_state_tag_does_not_match_a_content_tag(self) -> None:
        """An identity state tag does not match a content tag.

        `compare_transposed_patterns` returns `NotTransposed` for an
        `IdentitySparsityPatternTag` as state tag and a `ContentSparsityPatternTag` as
        operator tag. The identity tag has no entries to compare.
        """
        operator_tag = select_content_tag(create_tagged_operator(NONSYMMETRIC_MATRIX))
        assert isinstance(
            compare_transposed_patterns(create_sparsity_pattern_tag(), operator_tag),
            NotTransposed,
        )
