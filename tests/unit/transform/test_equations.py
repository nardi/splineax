"""Tests for the state substitutions of a solve in `splineax.transform._equations`."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import lineax as lx
import pytest
from jax.experimental.sparse import BCOO
from jax.extend.core import Jaxpr, JaxprEqn

import splineax as splx
from splineax.transform._equations import (
    find_linear_solve_equation,
    find_state_substitutions,
)
from splineax.transform._jaxprs import find_nested_jaxprs
from tests.unit.solvers.jacobi_solver import JacobiSolver, JacobiState
from tests.unit.transform.conftest import (
    create_first_right_hand_side,
    create_matrix,
    create_sparse_data,
    create_sparse_indices,
)

pytestmark = pytest.mark.usefixtures("enable_x64")

# The sparsity pattern is built outside the traced function, since `BCOO.fromdense`
# needs concrete values.
_TAG = splx.create_sparsity_pattern_tag(BCOO.fromdense(create_matrix()))
_INDICES = create_sparse_indices()


def _solve_with_state(data: jax.Array, right_hand_side: jax.Array):
    """Solve with `KLU`, and return the solution value and the solver state."""
    operator = splx.BCOOLinearOperator(BCOO((data, _INDICES), shape=(3, 3)), tags=_TAG)
    solution, state = splx.linear_solve(operator, right_hand_side, splx.KLU())
    return solution.value, state


def _solve_equation_and_state() -> tuple[JaxprEqn, object]:
    """Return the `linear_solve_p` equation of a `KLU` solve, and its concrete state."""
    jaxpr = jax.make_jaxpr(lambda data, rhs: _solve_with_state(data, rhs)[0])(
        create_sparse_data(), create_first_right_hand_side()
    )
    _, state = _solve_with_state(create_sparse_data(), create_first_right_hand_side())
    solve_equation = _find_solve_equation(jaxpr.jaxpr)
    assert solve_equation is not None
    return solve_equation, state


def _find_solve_equation(jaxpr: Jaxpr) -> JaxprEqn | None:
    """Return the first `linear_solve_p` equation in a jaxpr, including nested ones."""
    for equation in jaxpr.eqns:
        solve_equation = find_linear_solve_equation(equation)
        if solve_equation is not None:
            return solve_equation
        for nested in find_nested_jaxprs(equation):
            found = _find_solve_equation(nested)
            if found is not None:
                return found
    return None


def test_same_structure_state_with_a_python_leaf_substitutes_nothing() -> None:
    """A new state with a leaf that is no runtime value gives no substitutions."""
    equation, state = _solve_equation_and_state()
    new_state = jax.tree_util.tree_map(lambda leaf: 0.0, state)
    assert find_state_substitutions(equation, new_state) == {}


def test_state_leaf_with_another_shape_substitutes_nothing() -> None:
    """A new state whose leaves differ in shape from the solve operands gives no
    substitutions."""
    equation, state = _solve_equation_and_state()
    new_state = jax.tree_util.tree_map(
        lambda leaf: jnp.zeros(leaf.shape + (2,), leaf.dtype), state
    )
    assert find_state_substitutions(equation, new_state) == {}


def test_operand_read_twice_keeps_its_value() -> None:
    """A var that the solve reads twice is not substituted."""
    equation, state = _solve_equation_and_state()
    invars = list(equation.invars)
    # The state leaf at position 3 reads the same var as the operator operand at 1.
    invars[3] = equation.invars[1]
    duplicated = equation.replace(invars=invars)
    substitutions = find_state_substitutions(duplicated, state)
    assert equation.invars[1] not in substitutions


def test_state_leaf_that_is_no_array_is_not_substituted() -> None:
    """A state leaf that is no array is static in the solve equation, so only the array
    leaves of the state get substitutions."""
    operator = lx.MatrixLinearOperator(2.0 * jnp.eye(3))
    # The diagonal of this state is a Python float, which the solve keeps static. The
    # field annotation requires an array, so the type check of the argument is off.
    state = JacobiState(2.0, lx.MatrixLinearOperator(3.0 * jnp.eye(3)))  # ty: ignore[invalid-argument-type]
    jaxpr = jax.make_jaxpr(
        lambda vector: (
            lx.linear_solve(operator, vector, JacobiSolver(), state=state).value
        )
    )(jnp.ones(3))
    equation = _find_solve_equation(jaxpr.jaxpr)
    assert equation is not None
    new_matrix = 5.0 * jnp.eye(3)
    # The new state also has a Python float as its diagonal.
    new_state = JacobiState(4.0, lx.MatrixLinearOperator(new_matrix))  # ty: ignore[invalid-argument-type]
    substitutions = find_state_substitutions(equation, new_state)
    assert len(substitutions) == 1
    assert next(iter(substitutions.values())) is new_matrix
