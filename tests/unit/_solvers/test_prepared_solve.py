"""Demonstrations for `splineax._solvers._prepared_solve`."""

from __future__ import annotations

import jax.numpy as jnp
import lineax as lx
import pytest
from jax.experimental.sparse import BCOO

import splineax as splx
import splineax._solvers._prepared_solve as _prepared_solve_module
from splineax._solvers._prepared_solve import (
    solve_factorization,
    solve_prepared_tangent,
    update_then_compute,
)
from splineax._solvers.direct import KLUState

from ..conftest import RIGHT_HAND_SIDE, SQUARE_MATRIX
from .conftest import EXPECTED_SOLUTION, create_shared_pattern_operators


def test_solve_factorization_solves_with_the_given_state(
    solver: splx.SparseLinearSolver,
) -> None:
    """`solve_factorization` solves with a given state.

    The state comes from `init`, so it has the factorization for the operator. The
    result is `lx.RESULTS.successful`, and the value matches `EXPECTED_SOLUTION`.
    """
    first, _ = create_shared_pattern_operators()
    state = solver.init(first, {})

    solution = solve_factorization(
        first, RIGHT_HAND_SIDE, solver, {}, state, throw=True
    )
    state.release()

    assert solution.result == lx.RESULTS.successful
    assert jnp.allclose(solution.value, EXPECTED_SOLUTION, atol=1e-5)


def test_solve_prepared_tangent_updates_the_state_first(
    solver: splx.SparseLinearSolver,
) -> None:
    """`solve_prepared_tangent` updates the state before it solves.

    The state has the factorization for the first operator. The function updates it for
    the second operator before it solves, so the value is the solution for the second
    operator and not for the first. The returned `Solution` has the updated state.
    """
    first, second = create_shared_pattern_operators()
    state = solver.init(first, {})

    solution = solve_prepared_tangent(second, RIGHT_HAND_SIDE, solver, {}, state)
    solution.state.release()

    new_expected = jnp.linalg.solve(2.0 * SQUARE_MATRIX, RIGHT_HAND_SIDE)
    assert jnp.allclose(solution.value, new_expected, atol=1e-5)


def test_update_then_compute_returns_the_updated_state(
    solver: splx.SparseLinearSolver,
) -> None:
    """`update_then_compute` returns the solution and the updated state.

    The solution and the result are for the new operator. The updated state solves the
    new operator again with `lineax.linear_solve`, without a new update.
    """
    first, second = create_shared_pattern_operators()
    state = solver.init(first, {})

    value, result, _, updated = update_then_compute(
        solver, state, second, RIGHT_HAND_SIDE, {}
    )
    again = lx.linear_solve(second, RIGHT_HAND_SIDE, solver=solver, state=updated).value
    updated.release()

    new_expected = jnp.linalg.solve(2.0 * SQUARE_MATRIX, RIGHT_HAND_SIDE)
    assert result == lx.RESULTS.successful
    assert jnp.allclose(value, new_expected, atol=1e-5)
    assert jnp.allclose(again, new_expected, atol=1e-5)


def test_update_and_compute_matches_update_then_solve(
    solver: splx.SparseLinearSolver,
) -> None:
    """`update_and_compute` matches an update followed by a solve.

    `update_and_compute` returns the solution for the new operator and a state that
    solves that operator again. The result is `lx.RESULTS.successful`.
    """
    first, second = create_shared_pattern_operators()
    state = solver.init(first, {})
    solution, result, _, updated = solver.update_and_compute(
        state, second, RIGHT_HAND_SIDE, {}
    )
    again = lx.linear_solve(second, RIGHT_HAND_SIDE, solver=solver, state=updated).value
    updated.release()

    new_expected = jnp.linalg.solve(2.0 * SQUARE_MATRIX, RIGHT_HAND_SIDE)
    assert result == lx.RESULTS.successful
    assert jnp.allclose(solution, new_expected, atol=1e-5)
    assert jnp.allclose(again, new_expected, atol=1e-5)


@pytest.mark.cpu_only
def test_profiled_solver_forwards_to_the_wrapped_solver(enable_x64: None) -> None:
    """A profiled solver forwards its calls to the wrapped solver.

    `_ProfiledSolver` contains a `KLU` solver. Its `init` and `conj` calls return a
    `KLUState` and its `assume_full_rank` call returns `True`. The options from `conj`
    are empty.
    """
    operator = splx.BCOOLinearOperator(BCOO.fromdense(SQUARE_MATRIX))
    profiled = _prepared_solve_module._ProfiledSolver(solver=splx.KLU())
    state = profiled.init(operator, {})
    assert isinstance(state, KLUState)
    conjugated_state, conjugated_options = profiled.conj(state, {})
    assert isinstance(conjugated_state, KLUState)
    assert conjugated_options == {}
    assert profiled.assume_full_rank() is True
    conjugated_state.release()
    state.release()
