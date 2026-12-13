"""Demonstrations for `splineax._solvers._protocols`."""

from __future__ import annotations

from typing import Self

import jax.numpy as jnp
from jaxtyping import Array, PyTree

from splineax._solvers._diagnostics import SolverDiagnostics
from splineax._solvers._protocols import (
    SolutionTrackingSolverState,
    SparseLinearSolver,
    StatefulSolver,
    TrackableState,
)
from splineax._solvers.direct import KLU


class TrackingOnlyState:
    """A solver state that has `track` and nothing else."""

    def track(self, solution: PyTree[Array]) -> Self:
        """Return the state, because it owns no memory."""
        del solution
        return self


class ReleasableState(TrackingOnlyState):
    """A solver state that satisfies `SolutionTrackingSolverState`."""

    def __init__(self) -> None:
        self.released = False

    @property
    def diagnostics(self) -> SolverDiagnostics:
        """The diagnostics, which contain no values."""
        return SolverDiagnostics()

    def release(self) -> None:
        """Record that the state is released."""
        self.released = True


class IdentitySolver:
    """A solver that satisfies `StatefulSolver` and solves with the identity matrix."""

    def init(self, operator: object, options: dict) -> ReleasableState:
        """Return a new state."""
        del operator, options
        return ReleasableState()

    def update(
        self, state: ReleasableState, operator: object, options: dict | None = None
    ) -> ReleasableState:
        """Return the state, because the identity matrix has no factorization."""
        del operator, options
        return state

    def update_and_compute(
        self, state: ReleasableState, operator: object, vector: Array, options: dict
    ) -> tuple[Array, None, dict, ReleasableState]:
        """Return the vector as the solution."""
        del operator, options
        return vector, None, {}, state

    def compute(
        self, state: ReleasableState, vector: Array, options: dict
    ) -> tuple[Array, None, dict]:
        """Return the vector as the solution."""
        del state, options
        return vector, None, {}

    def transpose(
        self, state: ReleasableState, options: dict
    ) -> tuple[ReleasableState, dict]:
        """Return the state and the options, because the identity matrix is symmetric."""
        return state, options

    def conj(
        self, state: ReleasableState, options: dict
    ) -> tuple[ReleasableState, dict]:
        """Return the state and the options, because the identity matrix is real."""
        return state, options

    def assume_full_rank(self) -> bool:
        """Return `True`, because the identity matrix has full rank."""
        return True


class IdentitySparseSolver(IdentitySolver):
    """A solver that satisfies `SparseLinearSolver`."""

    def init_symbolic(
        self, sparsity: object, options: dict | None = None
    ) -> ReleasableState:
        """Return a new state, because the identity matrix needs no analysis."""
        del sparsity, options
        return ReleasableState()


def test_state_with_track_is_trackable() -> None:
    """A `track` method makes a state trackable.

    A class with a `track` method satisfies `TrackableState` without a base class. A
    class without the method does not satisfy it.
    """
    assert isinstance(TrackingOnlyState(), TrackableState)
    assert not isinstance(object(), TrackableState)


def test_state_with_release_tracks_a_solution() -> None:
    """A state with `release` tracks a solution.

    A state satisfies `SolutionTrackingSolverState` if it can track and release. The
    state returns itself from `track` if it owns no memory. A state that has only
    `track` does not satisfy the protocol.
    """
    state = ReleasableState()

    tracked = state.track(jnp.ones(2))
    tracked.release()

    assert isinstance(state, SolutionTrackingSolverState)
    assert not isinstance(TrackingOnlyState(), SolutionTrackingSolverState)
    assert tracked is state
    assert state.released


def test_solver_with_the_stateful_methods_is_a_stateful_solver() -> None:
    """A class with the stateful methods is a `StatefulSolver`.

    A class that has the methods of `StatefulSolver` satisfies the protocol. The
    protocol needs no base class, so a solver for other operators can also satisfy it.
    The state from `update_and_compute` satisfies `SolutionTrackingSolverState`.
    """
    solver = IdentitySolver()

    solution, _, _, state = solver.update_and_compute(
        solver.init(object(), {}), object(), jnp.arange(3.0), {}
    )

    assert isinstance(solver, StatefulSolver)
    assert not isinstance(object(), StatefulSolver)
    assert jnp.array_equal(solution, jnp.arange(3.0))
    assert isinstance(state, SolutionTrackingSolverState)


def test_sparse_linear_solver_needs_init_symbolic() -> None:
    """A `SparseLinearSolver` needs an `init_symbolic` method.

    A `StatefulSolver` is a `SparseLinearSolver` only if it has `init_symbolic`. The
    direct solvers have the method, so they satisfy the protocol. The test checks `KLU`.
    """
    assert isinstance(IdentitySparseSolver(), SparseLinearSolver)
    assert not isinstance(IdentitySolver(), SparseLinearSolver)
    assert isinstance(KLU(), SparseLinearSolver)
