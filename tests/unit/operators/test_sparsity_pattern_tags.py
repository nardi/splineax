"""Tests for the sparsity pattern tags in
`splineax.operators._sparsity_pattern_tags`."""

from typing import cast

import asdex
import jax
import jax.numpy as jnp
import lineax as lx
import numpy as np
import pytest
from jax.experimental.sparse import BCOO

from splineax import (
    BCOOLinearOperator,
    JacobianDirection,
    create_sparsity_coloring_tag,
    create_sparsity_pattern_tag,
    materialise_as_bcoo,
    sparse_indices_sorted,
)
from splineax.operators._sparsity_pattern_tags import (
    ContentSparsityPatternTag,
    find_sparsity_pattern_tag,
    select_sparsity_pattern_tag,
)
from tests.unit.operators.conftest import (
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


def test_sorted_marker_reprs_as_its_name() -> None:
    """The repr of `sparse_indices_sorted` is its name, as for lineax tags."""
    assert repr(sparse_indices_sorted) == "sparse_indices_sorted"


def test_content_tag_differs_from_identity_tag() -> None:
    """A content tag and an identity tag never compare equal, in either order."""
    content = create_sparsity_pattern_tag(BCOO.fromdense(SQUARE_MATRIX))
    identity = create_sparsity_pattern_tag()
    assert content != identity
    assert identity != content


def test_symmetric_lazy_coloring_is_not_carried_over() -> None:
    """A cached symmetric coloring has no transposed counterpart, so the transposed tag
    colors again on first use."""
    pattern = create_banded_pattern(6)
    tag = create_sparsity_pattern_tag(pattern)
    assert isinstance(tag, ContentSparsityPatternTag)
    tag._colorings[None] = asdex.jacobian_coloring_from_sparsity(
        pattern, symmetric=True
    )
    transposed = tag.transpose()
    assert transposed.get_jacobian_coloring(None).symmetric is False


def test_sorting_drops_a_symmetric_coloring() -> None:
    """A symmetric coloring does not move to sorted entries, so the sorted tag has no
    coloring."""
    coloring = asdex.jacobian_coloring_from_sparsity(
        create_banded_pattern(6), symmetric=True
    )
    tag = create_sparsity_coloring_tag(coloring)
    assert tag.sort_row_major().coloring is None


def test_plain_object_has_no_sparsity_pattern_tag() -> None:
    """`find_sparsity_pattern_tag` returns None for an object without tags."""
    plain = cast(lx.AbstractLinearOperator, jnp.eye(2))
    assert find_sparsity_pattern_tag(plain) is None
