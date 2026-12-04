"""Tests for `HybridState` in `splineax.solvers.hybrid._state`."""

from __future__ import annotations

from jax.experimental.sparse import BCOO

from splineax import BCOOLinearOperator
from splineax.solvers._protocols import SolutionTrackingSolverState
from tests.unit.conftest import SQUARE_MATRIX
from tests.unit.solvers.jacobi_solver import create_jacobi_refinement


def test_release_skips_an_inner_state_without_tracking() -> None:
    """`release` of a state whose inner state does not track solutions does nothing."""
    operator = BCOOLinearOperator(BCOO.fromdense(SQUARE_MATRIX))
    solver = create_jacobi_refinement(tol=1e-8, max_steps=5)
    state = solver.init(operator, {})
    assert not isinstance(state.inner_state, SolutionTrackingSolverState)
    state.release()
