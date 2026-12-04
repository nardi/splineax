"""Demonstrations for `splineax._operators._sparsity_pattern_tags`."""

from typing import cast

import asdex
import jax
import jax.numpy as jnp
import lineax as lx
import numpy as np
import pytest
from jax.experimental.sparse import BCOO

from splineax._operators._bcoo import BCOOLinearOperator
from splineax._operators._coloring import JacobianDirection
from splineax._operators._sparsity_detection import create_sparsity_coloring_tag
from splineax._operators._sparsity_pattern_tags import (
    ContentSparsityPatternTag,
    IdentitySparsityPatternTag,
    SparsityPatternTag,
    create_tag_from_coloring,
    find_sparsity_pattern_tag,
    select_sparsity_pattern_tag,
    sparse_indices_sorted,
)
from splineax._operators._sparsity_patterns import create_sparsity_pattern_tag
from splineax._operators._tagged import materialise_as_bcoo

from .conftest import (
    SQUARE_MATRIX,
    WIDE_MATRIX,
    banded_function,
    create_banded_pattern,
)


class TestContentTags:
    """A content tag stores a concrete sparsity pattern.

    Two content tags are equal if their patterns are equal.
    """

    def test_content_tag_transposes_twice_to_an_equal_tag(
        self,
    ) -> None:
        """A content tag transposes twice to an equal tag.

        The transpose of a content tag swaps its pattern. The transposed tag differs
        from the original and equals the tag of the transposed matrix. A second
        transpose returns a tag equal to the original.
        """
        tag = create_sparsity_pattern_tag(BCOO.fromdense(SQUARE_MATRIX))
        transposed = tag.transpose()
        assert transposed != tag
        assert transposed == create_sparsity_pattern_tag(
            BCOO.fromdense(SQUARE_MATRIX).T
        )
        assert transposed.transpose() == tag

    def test_sorted_tag_is_a_named_tag(
        self,
    ) -> None:
        """`sparse_indices_sorted` is a named tag.

        The tag has no content, so its name is its representation. A
        `BCOOLinearOperator` adds the tag when its matrix has sorted indices. An
        operator that receives the tag as an argument has this tag as its only tag.
        """
        assert repr(sparse_indices_sorted) == "sparse_indices_sorted"
        sorted_operator = BCOOLinearOperator(BCOO.fromdense(SQUARE_MATRIX))
        assert sparse_indices_sorted in sorted_operator.tags
        tagged_operator = BCOOLinearOperator(
            BCOO.fromdense(SQUARE_MATRIX), sparse_indices_sorted
        )
        assert tagged_operator.tags == frozenset({sparse_indices_sorted})

    def test_content_tag_selected_from_a_set_of_tags(
        self,
    ) -> None:
        """A pattern tag is selected from a set of tags.

        `select_sparsity_pattern_tag` returns the pattern tag among other tags. It
        returns `None` if the set has no pattern tag.
        """
        tag = create_sparsity_pattern_tag(create_banded_pattern(4))
        assert select_sparsity_pattern_tag(frozenset({lx.symmetric_tag, tag})) == tag
        assert select_sparsity_pattern_tag(frozenset({lx.symmetric_tag})) is None

    def test_tag_is_found_on_an_operator(
        self,
    ) -> None:
        """A pattern tag is found on an operator.

        `find_sparsity_pattern_tag` returns the pattern tag that an operator has. It
        returns `None` for an operator without a pattern tag and for an object that has
        no tags.
        """
        tag = create_sparsity_pattern_tag(create_banded_pattern(4))
        tagged = lx.TaggedLinearOperator(lx.MatrixLinearOperator(jnp.eye(4)), tag)
        assert find_sparsity_pattern_tag(tagged) == tag
        assert find_sparsity_pattern_tag(lx.MatrixLinearOperator(jnp.eye(4))) is None
        not_an_operator = cast(lx.AbstractLinearOperator, object())
        assert find_sparsity_pattern_tag(not_an_operator) is None


class TestIdentityTags:
    """An identity tag stands for a pattern without concrete indices.

    Two identity tags are equal if their identifiers are equal.
    """

    def test_identity_tag_is_equal_to_a_copy_with_the_same_identifier(
        self,
    ) -> None:
        """An identity tag is equal to a copy with the same identifier.

        An `IdentitySparsityPatternTag` compares by its identifier. Two tags with the
        same identifier are equal and have the same hash. Two tags with different
        identifiers are not equal. Two tags that have no identifier get random
        identifiers, so they are not equal.
        """
        tag = IdentitySparsityPatternTag(identifier=7)
        assert tag == IdentitySparsityPatternTag(identifier=7)
        assert hash(tag) == hash(IdentitySparsityPatternTag(identifier=7))
        assert tag != IdentitySparsityPatternTag(identifier=8)
        assert IdentitySparsityPatternTag() != IdentitySparsityPatternTag()

    def test_identity_tag_transposes_twice_to_an_equal_tag(
        self,
    ) -> None:
        """An identity tag transposes twice to an equal tag.

        An identity tag has no indices, so its transpose is a distinct tag object. Every
        transpose of the same tag is equal and has the same hash. A second transpose
        returns a tag equal to the original.
        """
        tag = create_sparsity_pattern_tag()
        transposed = tag.transpose()
        assert transposed != tag
        assert transposed == tag.transpose()
        assert hash(transposed) == hash(tag.transpose())
        assert transposed.transpose() == tag

    @pytest.mark.parametrize(
        "tag",
        [
            ContentSparsityPatternTag(np.array([[0, 0]]), (1, 1)),
            IdentitySparsityPatternTag(),
        ],
    )
    def test_both_kinds_of_tag_are_sparsity_pattern_tags(
        self, tag: SparsityPatternTag
    ) -> None:
        """Content tags and identity tags are sparsity pattern tags.

        A `ContentSparsityPatternTag` and an `IdentitySparsityPatternTag` are instances
        of `SparsityPatternTag`. A tag such as `lineax.symmetric_tag` is not.
        """
        assert isinstance(tag, SparsityPatternTag)
        assert not isinstance(lx.symmetric_tag, SparsityPatternTag)

    def test_content_tag_differs_from_identity_tag(self) -> None:
        """A content tag and an identity tag are never equal.

        A `ContentSparsityPatternTag` and an `IdentitySparsityPatternTag` compare as not
        equal in both argument orders.
        """
        content = create_sparsity_pattern_tag(BCOO.fromdense(SQUARE_MATRIX))
        identity = create_sparsity_pattern_tag()
        assert content != identity
        assert identity != content


class TestTransposes:
    """A transposed operator has the transposed tag.

    The transposed tag keeps the entry order, and a symmetric operator keeps its tag.
    """

    def test_symmetric_operator_keeps_its_tag(
        self,
    ) -> None:
        """A symmetric operator keeps its tag when it is transposed.

        A symmetric operator is its own transpose. The `transpose` method of a
        `BCOOLinearOperator` with a pattern tag and `lineax.symmetric_tag` returns the
        same object.
        """
        symmetric = SQUARE_MATRIX + SQUARE_MATRIX.T
        matrix = BCOO.fromdense(symmetric)
        tag = create_sparsity_pattern_tag(matrix)
        operator = BCOOLinearOperator(matrix, (tag, lx.symmetric_tag))
        assert operator.transpose() is operator

    def test_lineax_operators_carry_the_transposed_tag(
        self,
    ) -> None:
        """Lineax operators transpose their sparsity pattern tags.

        Lineax operators transpose their tags with `lineax.transpose_tags`. The test
        checks a `lineax.FunctionLinearOperator` and a `lineax.TaggedLinearOperator`
        that have a pattern tag. The tags of the transposed operator contain the
        transposed pattern tag.
        """
        matrix = BCOO.fromdense(WIDE_MATRIX)
        tag = create_sparsity_pattern_tag(matrix)
        operator = lx.FunctionLinearOperator(
            lambda vector: WIDE_MATRIX @ vector,
            jax.ShapeDtypeStruct((3,), jnp.float32),
            tags=tag,
        )
        assert select_sparsity_pattern_tag(operator.transpose().tags) == tag.transpose()
        tagged = lx.TaggedLinearOperator(lx.MatrixLinearOperator(WIDE_MATRIX), tag)
        assert select_sparsity_pattern_tag(tagged.transpose().tags) == tag.transpose()

    def test_transposed_tag_keeps_the_entry_order(
        self,
    ) -> None:
        """A transposed tag keeps the entry order.

        The transposed tag swaps the index columns and does not reorder the entries. The
        shape of the transposed tag is the swapped shape of the matrix.
        """
        indices = np.array([[1, 0], [0, 2], [0, 0]])
        matrix = BCOO((jnp.ones(3), jnp.asarray(indices)), shape=(2, 3))
        transposed = create_sparsity_pattern_tag(matrix).transpose()
        assert isinstance(transposed, ContentSparsityPatternTag)
        np.testing.assert_array_equal(transposed.indices, indices[:, ::-1])
        assert transposed.shape == (3, 2)


class TestColoringTags:
    """A coloring tag stores a coloring of the pattern.

    The coloring is computed when it is first needed, unless the tag already has one.
    """

    def test_tag_is_created_from_a_coloring(
        self,
    ) -> None:
        """A tag is created from a coloring.

        `create_tag_from_coloring` creates a `ContentSparsityPatternTag` that contains
        the coloring. The entries of the tag are the entries of the coloring, in the
        same order. The tag equals the tag that `create_sparsity_pattern_tag` creates
        for the same pattern.
        """
        coloring = asdex.jacobian_coloring_from_sparsity(
            create_banded_pattern(6), mode="fwd"
        )
        tag = create_tag_from_coloring(coloring)
        assert isinstance(tag, ContentSparsityPatternTag)
        assert tag.coloring is coloring
        assert tag.shape == (6, 6)
        assert tag == create_sparsity_pattern_tag(create_banded_pattern(6))

    def test_coloring_tag_equals_the_plain_tag(
        self,
    ) -> None:
        """A tag with a coloring equals the plain tag.

        A tag with a coloring is equal to the plain tag of the same pattern and has the
        same hash. The two share a factorization. The tag from
        `create_sparsity_coloring_tag` has a coloring.
        """
        pattern = create_banded_pattern(6)
        colored = create_sparsity_coloring_tag(pattern)
        plain = create_sparsity_pattern_tag(pattern)
        assert colored == plain
        assert hash(colored) == hash(plain)
        assert colored.coloring is not None

    @pytest.mark.parametrize(("jac", "mode"), [("fwd", "fwd"), ("bwd", "rev")])
    def test_lazy_coloring_follows_jac_and_is_cached(
        self, jac: JacobianDirection, mode: str
    ) -> None:
        """A plain tag creates and caches its coloring on first use.

        `get_jacobian_coloring` creates a coloring in the requested direction. The mode
        is `"fwd"` for the direction `"fwd"` and `"rev"` for the direction `"bwd"`. A
        second call with the same direction returns the same coloring object.
        """
        tag = create_sparsity_pattern_tag(create_banded_pattern(6))
        assert isinstance(tag, ContentSparsityPatternTag)
        coloring = tag.get_jacobian_coloring(jac)
        assert coloring.mode == mode
        assert tag.get_jacobian_coloring(jac) is coloring

    def test_fixed_coloring_wins_over_jac(
        self,
    ) -> None:
        """A fixed coloring takes precedence over the requested direction.

        A tag from `create_sparsity_coloring_tag` with the direction `"fwd"` has a
        coloring. `get_jacobian_coloring` returns this coloring for the direction
        `"bwd"`, and its mode stays `"fwd"`.
        """
        tag = create_sparsity_coloring_tag(create_banded_pattern(6), jac="fwd")
        assert tag.get_jacobian_coloring("bwd") is tag.coloring
        assert tag.get_jacobian_coloring("bwd").mode == "fwd"

    def test_colored_pattern_with_another_direction_is_rejected(
        self,
    ) -> None:
        """A coloring cannot be used with another direction.

        `create_sparsity_coloring_tag` raises a `ValueError` when the direction `"bwd"`
        does not match a precomputed coloring with the mode `"fwd"`. The message says
        that the two do not match.
        """
        coloring = asdex.jacobian_coloring_from_sparsity(
            create_banded_pattern(6), mode="fwd"
        )
        with pytest.raises(ValueError, match="does not match"):
            create_sparsity_coloring_tag(coloring, jac="bwd")

    def test_lazy_colorings_carry_over_to_the_transpose(
        self,
    ) -> None:
        """A cached coloring is available on the transpose.

        A coloring that a tag caches for one direction is cached for the other direction
        on the transposed tag. The transposed tag returns a coloring with the mode
        `"rev"` and the same colors for the direction `"bwd"`.
        """
        tag = create_sparsity_pattern_tag(create_banded_pattern(6))
        assert isinstance(tag, ContentSparsityPatternTag)
        forward = tag.get_jacobian_coloring("fwd")
        transposed = tag.transpose()
        reverse = transposed.get_jacobian_coloring("bwd")
        assert reverse.mode == "rev"
        np.testing.assert_array_equal(reverse.colors, forward.colors)

    def test_symmetric_cached_coloring_is_not_transposed(self) -> None:
        """A cached symmetric coloring does not carry over to the transpose.

        A `ContentSparsityPatternTag` caches a symmetric coloring for the direction
        `None`. This coloring has no transposed coloring, so the transposed tag computes
        a new coloring on first use. The new coloring is not symmetric.
        """
        pattern = create_banded_pattern(6)
        tag = create_sparsity_pattern_tag(pattern)
        assert isinstance(tag, ContentSparsityPatternTag)
        tag._colorings[None] = asdex.jacobian_coloring_from_sparsity(
            pattern, symmetric=True
        )
        transposed = tag.transpose()
        assert transposed.get_jacobian_coloring(None).symmetric is False

    def test_sorting_drops_a_symmetric_coloring(self) -> None:
        """Sorting the entries of a tag drops a symmetric coloring.

        A symmetric coloring cannot move to sorted entries. The `sort_row_major` method
        of a tag with a symmetric coloring returns a tag without a coloring.
        """
        coloring = asdex.jacobian_coloring_from_sparsity(
            create_banded_pattern(6), symmetric=True
        )
        tag = create_sparsity_coloring_tag(coloring)
        assert tag.sort_row_major().coloring is None

    def test_colored_pattern_tag_materializes_the_jacobian(
        self,
    ) -> None:
        """A tag from a coloring materializes the Jacobian.

        A tag from an `asdex.ColoredPattern` keeps that coloring. A
        `lineax.JacobianLinearOperator` with this tag materializes with
        `materialise_as_bcoo` to the dense Jacobian of `banded_function`.
        """
        coloring = asdex.jacobian_coloring_from_sparsity(
            create_banded_pattern(6), mode="fwd"
        )
        tag = create_sparsity_coloring_tag(coloring)
        point = jnp.linspace(1.0, 2.0, 6)
        operator = lx.JacobianLinearOperator(banded_function, point, tags=tag)
        expected = jax.jacfwd(lambda value: banded_function(value, None))(point)
        np.testing.assert_allclose(
            materialise_as_bcoo(operator).as_matrix(), expected, rtol=1e-6
        )
