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


def test_content_tag_transposes_twice_to_an_equal_tag() -> None:
    """Transposing a content tag swaps its pattern, and a second transpose undoes it."""
    tag = create_sparsity_pattern_tag(BCOO.fromdense(SQUARE_MATRIX))
    transposed = tag.transpose()
    assert transposed != tag
    assert transposed == create_sparsity_pattern_tag(BCOO.fromdense(SQUARE_MATRIX).T)
    assert transposed.transpose() == tag


def test_sorted_tag_is_a_named_tag() -> None:
    """`sparse_indices_sorted` is a tag that an operator can have.

    The tag has no content, so its name is its representation. A `BCOOLinearOperator`
    adds the tag when its matrix has sorted indices.
    """
    assert repr(sparse_indices_sorted) == "sparse_indices_sorted"
    sorted_operator = BCOOLinearOperator(BCOO.fromdense(SQUARE_MATRIX))
    assert sparse_indices_sorted in sorted_operator.tags
    tagged_operator = BCOOLinearOperator(
        BCOO.fromdense(SQUARE_MATRIX), sparse_indices_sorted
    )
    assert tagged_operator.tags == frozenset({sparse_indices_sorted})


def test_content_tag_selected_from_a_set_of_tags() -> None:
    """`select_sparsity_pattern_tag` returns the pattern tag among other tags.

    It returns None if the set has no pattern tag.
    """
    tag = create_sparsity_pattern_tag(create_banded_pattern(4))
    assert select_sparsity_pattern_tag(frozenset({lx.symmetric_tag, tag})) == tag
    assert select_sparsity_pattern_tag(frozenset({lx.symmetric_tag})) is None


def test_tag_is_found_on_an_operator() -> None:
    """`find_sparsity_pattern_tag` returns the pattern tag that an operator has.

    It returns None for an operator without a pattern tag, and for an object that has
    no tags.
    """
    tag = create_sparsity_pattern_tag(create_banded_pattern(4))
    tagged = lx.TaggedLinearOperator(lx.MatrixLinearOperator(jnp.eye(4)), tag)
    assert find_sparsity_pattern_tag(tagged) == tag
    assert find_sparsity_pattern_tag(lx.MatrixLinearOperator(jnp.eye(4))) is None
    not_an_operator = cast(lx.AbstractLinearOperator, object())
    assert find_sparsity_pattern_tag(not_an_operator) is None


def test_tag_is_created_from_a_coloring() -> None:
    """`create_tag_from_coloring` creates a content tag that contains the coloring.

    The entries of the tag are the entries of the coloring, in the same order.
    """
    coloring = asdex.jacobian_coloring_from_sparsity(
        create_banded_pattern(6), mode="fwd"
    )
    tag = create_tag_from_coloring(coloring)
    assert isinstance(tag, ContentSparsityPatternTag)
    assert tag.coloring is coloring
    assert tag.shape == (6, 6)
    assert tag == create_sparsity_pattern_tag(create_banded_pattern(6))


def test_identity_tag_is_equal_to_a_copy_with_the_same_identifier() -> None:
    """An `IdentitySparsityPatternTag` compares by its identifier.

    Two tags that have no identifier get random identifiers, so they are not equal.
    """
    tag = IdentitySparsityPatternTag(identifier=7)
    assert tag == IdentitySparsityPatternTag(identifier=7)
    assert hash(tag) == hash(IdentitySparsityPatternTag(identifier=7))
    assert tag != IdentitySparsityPatternTag(identifier=8)
    assert IdentitySparsityPatternTag() != IdentitySparsityPatternTag()


@pytest.mark.parametrize(
    "tag",
    [
        ContentSparsityPatternTag(np.array([[0, 0]]), (1, 1)),
        IdentitySparsityPatternTag(),
    ],
)
def test_both_kinds_of_tag_are_sparsity_pattern_tags(tag: SparsityPatternTag) -> None:
    """A `SparsityPatternTag` is a content tag or an identity tag."""
    assert isinstance(tag, SparsityPatternTag)
    assert not isinstance(lx.symmetric_tag, SparsityPatternTag)


def test_identity_tag_transposes_twice_to_an_equal_tag() -> None:
    """An identity tag has no indices, so its transpose is a distinct tag that compares
    equal to every other transpose of the same tag."""
    tag = create_sparsity_pattern_tag()
    transposed = tag.transpose()
    assert transposed != tag
    assert transposed == tag.transpose()
    assert hash(transposed) == hash(tag.transpose())
    assert transposed.transpose() == tag


def test_symmetric_operator_keeps_its_tag() -> None:
    """A symmetric operator is its own transpose, so its tag does not change."""
    symmetric = SQUARE_MATRIX + SQUARE_MATRIX.T
    matrix = BCOO.fromdense(symmetric)
    tag = create_sparsity_pattern_tag(matrix)
    operator = BCOOLinearOperator(matrix, (tag, lx.symmetric_tag))
    assert operator.transpose() is operator


def test_lineax_operators_carry_the_transposed_tag() -> None:
    """lineax's own operators transpose their tags through `lineax.transpose_tags`."""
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


def test_transposed_tag_keeps_the_entry_order() -> None:
    """The transposed tag swaps the index columns without reordering the entries."""
    indices = np.array([[1, 0], [0, 2], [0, 0]])
    matrix = BCOO((jnp.ones(3), jnp.asarray(indices)), shape=(2, 3))
    transposed = create_sparsity_pattern_tag(matrix).transpose()
    assert isinstance(transposed, ContentSparsityPatternTag)
    np.testing.assert_array_equal(transposed.indices, indices[:, ::-1])
    assert transposed.shape == (3, 2)


def test_coloring_tag_equals_the_plain_tag() -> None:
    """A tag with a coloring compares equal to the plain tag of the same pattern, so the
    two share a factorization."""
    pattern = create_banded_pattern(6)
    colored = create_sparsity_coloring_tag(pattern)
    plain = create_sparsity_pattern_tag(pattern)
    assert colored == plain
    assert hash(colored) == hash(plain)
    assert colored.coloring is not None


@pytest.mark.parametrize(("jac", "mode"), [("fwd", "fwd"), ("bwd", "rev")])
def test_lazy_coloring_follows_jac_and_is_cached(
    jac: JacobianDirection, mode: str
) -> None:
    """A plain tag colors on first use in the direction asked for, then reuses it."""
    tag = create_sparsity_pattern_tag(create_banded_pattern(6))
    assert isinstance(tag, ContentSparsityPatternTag)
    coloring = tag.get_jacobian_coloring(jac)
    assert coloring.mode == mode
    assert tag.get_jacobian_coloring(jac) is coloring


def test_fixed_coloring_wins_over_jac() -> None:
    """A coloring fixed up front is used whatever direction is asked for."""
    tag = create_sparsity_coloring_tag(create_banded_pattern(6), jac="fwd")
    assert tag.get_jacobian_coloring("bwd") is tag.coloring
    assert tag.get_jacobian_coloring("bwd").mode == "fwd"


def test_colored_pattern_with_another_direction_is_rejected() -> None:
    """A precomputed coloring cannot be relabeled with another direction."""
    coloring = asdex.jacobian_coloring_from_sparsity(
        create_banded_pattern(6), mode="fwd"
    )
    with pytest.raises(ValueError, match="does not match"):
        create_sparsity_coloring_tag(coloring, jac="bwd")


def test_lazy_colorings_carry_over_to_the_transpose() -> None:
    """A coloring cached for one direction is cached for the other on the transpose."""
    tag = create_sparsity_pattern_tag(create_banded_pattern(6))
    assert isinstance(tag, ContentSparsityPatternTag)
    forward = tag.get_jacobian_coloring("fwd")
    transposed = tag.transpose()
    reverse = transposed.get_jacobian_coloring("bwd")
    assert reverse.mode == "rev"
    np.testing.assert_array_equal(reverse.colors, forward.colors)


def test_colored_pattern_tag_materializes_the_jacobian() -> None:
    """A tag built from an `asdex.ColoredPattern` keeps that coloring, so a Jacobian
    operator with the tag materializes to the dense Jacobian of the function."""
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
