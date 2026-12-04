"""Tests for the conversion of operators to sparse operators in
`splineax.operators._coercion`."""

import equinox as eqx
import jax
import jax.numpy as jnp
import lineax as lx
import pytest

from splineax import create_sparsity_coloring_tag
from tests.unit.conftest import SQUARE_POINT, square_function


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
