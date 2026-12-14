"""Demonstrations for `splineax._solvers.hybrid._state`."""

from __future__ import annotations

from typing import get_origin

import jax.numpy as jnp
import lineax as lx
import pytest

import splineax as splx
from splineax._solvers._diagnostics import SolverDiagnostics
from splineax._solvers._protocols import SolutionTrackingSolverState
from splineax._solvers.hybrid._state import (
    DirectStateT,
    HybridState,
    create_initial_hybrid_state,
)

from ...conftest import SQUARE_MATRIX
from ..conftest import create_shared_pattern_operators, has_no_diagnostics


def create_state_without_operator(
    inner_state: DirectStateT,
) -> HybridState[DirectStateT]:
    """Create a state without matrix values around `inner_state`."""
    return create_initial_hybrid_state(inner_state, splx.SymbolicAnalysisOnly())


def test_initial_state_has_a_factorization_for_the_operator() -> None:
    """An initial hybrid state is not stale.

    `create_initial_hybrid_state` creates a state that is not stale. The state has no
    reuses and does not ask for a new factorization. It stores the operator, and the
    state is not transposed.
    """
    first, _ = create_shared_pattern_operators()

    state = create_initial_hybrid_state(jnp.zeros(1), first)

    assert isinstance(state.operator, lx.AbstractLinearOperator)
    assert state.operator.in_size() == len(SQUARE_MATRIX)
    assert not bool(state.stale)
    assert int(state.reuses) == 0
    assert not bool(state.refactor_next)
    assert not state.transposed


def test_initial_state_without_an_operator_has_no_matrix_values() -> None:
    """A state without an operator has no matrix values.

    A state from `init_symbolic` has `SymbolicAnalysisOnly` as its operator. A solve
    needs an `update` with an operator first.
    """
    state = create_state_without_operator(jnp.zeros(1))

    assert isinstance(state.operator, splx.SymbolicAnalysisOnly)


@pytest.mark.cpu_only
def test_state_releases_and_tracks_the_direct_state(
    direct: splx.SparseLinearSolver,
) -> None:
    """A hybrid state forwards calls to the direct state.

    `HybridState` forwards `track`, `release` and `diagnostics` to the direct state. It
    satisfies `SolutionTrackingSolverState` if the direct state does.
    """
    first, _ = create_shared_pattern_operators()
    inner_state = direct.init(first, {})
    state = create_initial_hybrid_state(inner_state, first)

    tracked = state.track(jnp.ones(len(SQUARE_MATRIX)))
    tracked.release()

    assert isinstance(state, SolutionTrackingSolverState)
    assert isinstance(tracked, HybridState)
    assert isinstance(state.diagnostics, SolverDiagnostics)


def test_state_without_a_tracking_direct_state_does_nothing() -> None:
    """A direct state without tracking is not changed.

    A direct state that is not a `SolutionTrackingSolverState` is not changed by `track`
    and `release`. The diagnostics of such a state have no values.
    """
    inner_state = jnp.zeros(1)
    state = create_state_without_operator(inner_state)

    tracked = state.track(jnp.ones(2))
    state.release()

    assert tracked.inner_state is inner_state
    assert has_no_diagnostics(state.diagnostics)


def test_state_type_is_generic_in_the_direct_state() -> None:
    """A hybrid state is generic in the direct state.

    `HybridState` is generic in the type `DirectStateT` of the direct state. A subscript
    with `DirectStateT` has the state class as its origin.
    """
    parametrized = HybridState[DirectStateT]

    assert get_origin(parametrized) is HybridState
    assert DirectStateT.__name__ == "DirectStateT"
