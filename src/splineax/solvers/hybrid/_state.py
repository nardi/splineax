"""The state of `HybridDirectIterative`.

The state holds the state of the direct solver and the counters of the factorization
reuse. It is separate from the solver, because the reuse decisions in
`_factorization_reuse.py` read and update it.
"""

import dataclasses
from typing import Generic, Self, TypeVar

import equinox as eqx
import jax.numpy as jnp
from jaxtyping import Array, Bool, Integer, PyTree
from lineax import (
    AbstractLinearOperator,
)

from splineax.operators._coercion import prepare_solver_state_operator
from splineax.solvers._diagnostics import SolverDiagnostics
from splineax.solvers._protocols import SolutionTrackingSolverState

DirectStateT = TypeVar("DirectStateT")
"""The state type of the direct solver."""


class HybridState(eqx.Module, Generic[DirectStateT]):
    """The state of a `HybridDirectIterative` solve.

    It wraps the state of the direct solver, together with the operator being solved and
    the bookkeeping for the reuse of a factorization. A state straight from
    `init_symbolic` has no operator and is not solvable until `update` gives it one.
    """

    inner_state: DirectStateT
    """The state of the direct solver. Its factorization may be stale."""
    operator: AbstractLinearOperator | None
    """The operator that this state represents. `None` for a symbolic-only state."""
    stale: Bool[Array, ""]
    """Whether the factorization was made for an earlier operator."""
    reuses: Integer[Array, ""]
    """How many solves in a row have used the current factorization while it was
    stale."""
    refactor_next: Bool[Array, ""]
    """Whether the next solve makes a new factorization before solving."""
    transposed: bool = eqx.field(default=False, static=True)
    """Whether this state solves the transposed system. A transposed state always has a
    current factorization, since `transpose` makes a new one where it was stale."""

    def track(self, solution: PyTree[Array]) -> Self:
        """Order a later `release` after `solution`, through the inner state.

        This does nothing for an inner state that owns no memory.
        """
        inner = self.inner_state
        tracked = (
            inner.track(solution)
            if isinstance(inner, SolutionTrackingSolverState)
            else inner
        )
        return dataclasses.replace(self, inner_state=tracked)

    def release(self) -> None:
        """Release the inner state, which owns any memory that this state holds."""
        inner = self.inner_state
        if isinstance(inner, SolutionTrackingSolverState):
            inner.release()

    @property
    def diagnostics(self) -> SolverDiagnostics:
        """The diagnostics of the inner state.

        They describe the inner factorization, which is stale while `stale` is true, so
        they belong to an earlier operator until the next refactorization.
        """
        inner = self.inner_state
        if isinstance(inner, SolutionTrackingSolverState):
            return inner.diagnostics
        return SolverDiagnostics()


def create_initial_hybrid_state(
    inner_state: DirectStateT, operator: AbstractLinearOperator | None
) -> HybridState[DirectStateT]:
    """A state whose factorization matches `operator`."""
    return HybridState(
        inner_state,
        None if operator is None else prepare_solver_state_operator(operator),
        jnp.array(False),
        jnp.array(0, dtype=jnp.int32),
        jnp.array(False),
    )
