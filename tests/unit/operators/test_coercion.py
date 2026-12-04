"""Tests for the conversion of operators to sparse operators in
`splineax.operators._coercion`."""

import equinox as eqx
import jax
import jax.numpy as jnp
import lineax as lx
import pytest
from jax.experimental.sparse import BCOO

from splineax import BCOOLinearOperator, create_sparsity_coloring_tag
from splineax.operators._coercion import (
    prepare_solver_state_operator,
    shares_values,
)
from tests.unit.conftest import SQUARE_POINT, square_function
from tests.unit.operators.conftest import SQUARE_MATRIX


def test_untagged_lineax_operator_is_rejected(solver) -> None:
    """`init` raises `TypeError` for a lineax operator without a sparsity tag."""
    operator = lx.JacobianLinearOperator(square_function, SQUARE_POINT)
    with pytest.raises(TypeError, match="sparsity-pattern tag"):
        solver.init(operator, {})


def test_state_holds_only_arrays(solver) -> None:
    """A state built from a tagged `lineax.JacobianLinearOperator` stores the sparse
    matrix it materializes to. The function inside the Jacobian operator is not an
    array, so a state that kept it could not be carried through a loop."""
    tag = create_sparsity_coloring_tag(square_function, SQUARE_POINT)
    point = SQUARE_POINT.astype(jnp.float64)
    operator = lx.JacobianLinearOperator(square_function, point, tags=tag)
    state = solver.init(operator, {})
    assert all(eqx.is_array(leaf) for leaf in jax.tree.leaves(state))
    if hasattr(state, "release"):
        state.release()


def test_untagged_operator_is_stored_as_it_is() -> None:
    """`prepare_solver_state_operator` returns an untagged Jacobian operator unchanged,
    because there is no sparsity pattern to materialize it with."""
    operator = lx.JacobianLinearOperator(square_function, SQUARE_POINT)
    assert prepare_solver_state_operator(operator) is operator


def test_dense_operator_shares_no_values() -> None:
    """`shares_values` returns False when one operator is not a sparse operator."""
    sparse = BCOOLinearOperator(BCOO.fromdense(SQUARE_MATRIX))
    dense = lx.MatrixLinearOperator(SQUARE_MATRIX)
    assert shares_values(sparse, dense) is False
