"""Tests for `update_then_compute` in `splineax.solvers._prepared_solve`."""

from __future__ import annotations

import jax.numpy as jnp
import lineax as lx
import pytest
from jax.experimental.sparse import BCOO

import splineax as splx
from splineax import BCOOLinearOperator
from splineax.solvers._prepared_solve import _ProfiledSolver
from splineax.solvers.direct._klu import KLUState
from tests.unit.conftest import RIGHT_HAND_SIDE, SQUARE_MATRIX
from tests.unit.solvers.conftest import create_shared_pattern_operators


def test_update_and_compute_matches_update_then_solve(
    solver: splx.SparseLinearSolver,
) -> None:
    """`update_and_compute` returns the solution for the new operator and a state that
    solves that operator again."""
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
def test_profiled_solver_forwards_init_conj_and_full_rank(enable_x64: None) -> None:
    """`_ProfiledSolver` forwards `init`, `conj` and `assume_full_rank` to the wrapped
    solver."""
    operator = BCOOLinearOperator(BCOO.fromdense(SQUARE_MATRIX))
    profiled = _ProfiledSolver(solver=splx.KLU())
    state = profiled.init(operator, {})
    assert isinstance(state, KLUState)
    conjugated_state, conjugated_options = profiled.conj(state, {})
    assert isinstance(conjugated_state, KLUState)
    assert conjugated_options == {}
    assert profiled.assume_full_rank() is True
    conjugated_state.release()
    state.release()
