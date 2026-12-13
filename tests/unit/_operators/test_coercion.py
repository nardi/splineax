"""Demonstrations for `splineax._operators._coercion`."""

import equinox as eqx
import jax
import jax.numpy as jnp
import lineax as lx
import numpy as np
import pytest
from jax.experimental.sparse import BCOO, BCSR

from splineax._operators._bcoo import BCOOLinearOperator
from splineax._operators._bcsr import BCSRLinearOperator
from splineax._operators._coercion import (
    convert_to_sparse_operator,
    create_operator_from_sparsity_pattern,
    prepare_solver_state_operator,
    shares_values,
)
from splineax._operators._sparsity_detection import create_sparsity_coloring_tag
from splineax._operators._sparsity_pattern_tags import (
    ContentSparsityPatternTag,
    select_sparsity_pattern_tag,
)
from splineax._operators._sparsity_patterns import create_sparsity_pattern_tag

from ..conftest import SQUARE_POINT, square_function
from .conftest import SQUARE_MATRIX


def test_sparse_operators_are_converted_to_themselves() -> None:
    """A `BCOOLinearOperator` or `BCSRLinearOperator` is returned as it is.

    The function does not copy the matrix, because the operator is already sparse.
    """
    bcoo_operator = BCOOLinearOperator(BCOO.fromdense(SQUARE_MATRIX))
    bcsr_operator = BCSRLinearOperator(BCSR.fromdense(SQUARE_MATRIX))
    assert convert_to_sparse_operator(bcoo_operator, "Solver") is bcoo_operator
    assert convert_to_sparse_operator(bcsr_operator, "Solver") is bcsr_operator


def test_tagged_jacobian_operator_is_converted_to_bcoo() -> None:
    """A tagged `lineax.JacobianLinearOperator` is converted to a sparse operator.

    The matrix of the result is the Jacobian of the function at the point.
    """
    tag = create_sparsity_coloring_tag(square_function, SQUARE_POINT)
    operator = lx.JacobianLinearOperator(square_function, SQUARE_POINT, tags=tag)
    converted = convert_to_sparse_operator(operator, "Solver")
    assert isinstance(converted, BCOOLinearOperator)
    expected = jax.jacfwd(lambda point: square_function(point, None))(SQUARE_POINT)
    np.testing.assert_allclose(converted.as_matrix(), expected, rtol=1e-6)


def test_unsupported_operator_is_rejected_with_the_solver_name() -> None:
    """An operator that is not sparse raises a `TypeError` that names the solver.

    A `lineax.MatrixLinearOperator` is dense and has no sparsity tag.
    """
    with pytest.raises(TypeError, match="`MySolver` requires a sparse operator"):
        convert_to_sparse_operator(lx.MatrixLinearOperator(jnp.eye(2)), "MySolver")


def test_untagged_lineax_operator_is_rejected(solver) -> None:
    """`init` raises `TypeError` for a lineax operator without a sparsity tag."""
    operator = lx.JacobianLinearOperator(square_function, SQUARE_POINT)
    with pytest.raises(TypeError, match="sparsity-pattern tag"):
        solver.init(operator, {})


def test_operator_with_array_leaves_is_stored_as_it_is() -> None:
    """A sparse operator has only array leaves, so the state stores it unchanged."""
    operator = BCOOLinearOperator(BCOO.fromdense(SQUARE_MATRIX))
    assert prepare_solver_state_operator(operator) is operator


def test_tagged_jacobian_operator_is_stored_as_a_sparse_matrix() -> None:
    """A tagged `lineax.JacobianLinearOperator` is stored as a `BCOOLinearOperator`.

    The function of the operator is not an array, so the state stores the matrix.
    """
    tag = create_sparsity_coloring_tag(square_function, SQUARE_POINT)
    operator = lx.JacobianLinearOperator(square_function, SQUARE_POINT, tags=tag)
    prepared = prepare_solver_state_operator(operator)
    assert isinstance(prepared, BCOOLinearOperator)
    assert all(eqx.is_array(leaf) for leaf in jax.tree.leaves(prepared))


def test_untagged_jacobian_operator_is_stored_as_it_is() -> None:
    """An operator without a sparsity tag cannot be materialized, so it is returned.

    The caller then reports the missing tag when the solver reads the operator.
    """
    operator = lx.JacobianLinearOperator(square_function, SQUARE_POINT)
    assert prepare_solver_state_operator(operator) is operator


def test_state_holds_only_arrays(solver) -> None:
    """A state that a solver creates from a tagged operator has only array leaves.

    The function inside a `lineax.JacobianLinearOperator` is not an array, so a state
    that kept it could not be the carry of a loop.
    """
    tag = create_sparsity_coloring_tag(square_function, SQUARE_POINT)
    point = SQUARE_POINT.astype(jnp.float64)
    operator = lx.JacobianLinearOperator(square_function, point, tags=tag)
    state = solver.init(operator, {})
    assert all(eqx.is_array(leaf) for leaf in jax.tree.leaves(state))
    if hasattr(state, "release"):
        state.release()


def test_operator_and_transpose_share_values() -> None:
    """A `BCOOLinearOperator` and its transpose contain the same array of values.

    The check is an identity check on the array, so it does not compare numbers.
    """
    operator = BCOOLinearOperator(BCOO.fromdense(SQUARE_MATRIX))
    assert shares_values(operator, operator.transpose())


def test_equal_values_in_different_arrays_are_not_shared() -> None:
    """Two operators with equal values in different arrays do not share values."""
    first = BCOOLinearOperator(BCOO.fromdense(SQUARE_MATRIX))
    second = BCOOLinearOperator(BCOO.fromdense(SQUARE_MATRIX))
    assert not shares_values(first, second)


def test_operator_without_a_sparse_matrix_shares_no_values() -> None:
    """An operator that is not a sparse operator never shares values."""
    sparse = BCOOLinearOperator(BCOO.fromdense(SQUARE_MATRIX))
    dense = lx.MatrixLinearOperator(SQUARE_MATRIX)
    assert not shares_values(sparse, dense)
    assert not shares_values(dense, sparse)


def test_operator_is_created_from_a_pattern_and_values() -> None:
    """An operator that has the pattern of a tag and the given values is created.

    The operator has the tag, and its matrix has the values at the indices of the tag.
    """
    tag = create_sparsity_pattern_tag(BCOO.fromdense(SQUARE_MATRIX))
    assert isinstance(tag, ContentSparsityPatternTag)
    values = jnp.arange(1.0, tag.indices.shape[0] + 1.0)
    operator = create_operator_from_sparsity_pattern(tag, values)
    assert select_sparsity_pattern_tag(operator.tags) == tag
    dense = np.zeros(tag.shape)
    dense[tag.indices[:, 0], tag.indices[:, 1]] = np.asarray(values)
    np.testing.assert_array_equal(operator.as_matrix(), dense)


def test_created_operator_is_sorted_for_row_major_entries() -> None:
    """The matrix of a created operator is marked as sorted for row-major entries.

    A tag with entries in another order gives a matrix that is not marked as sorted.
    """
    sorted_tag = ContentSparsityPatternTag(np.array([[0, 0], [0, 1], [1, 1]]), (2, 2))
    shuffled_tag = ContentSparsityPatternTag(np.array([[1, 1], [0, 0], [0, 1]]), (2, 2))
    values = jnp.ones(3)
    assert create_operator_from_sparsity_pattern(
        sorted_tag, values
    ).matrix.indices_sorted
    assert not create_operator_from_sparsity_pattern(
        shuffled_tag, values
    ).matrix.indices_sorted
