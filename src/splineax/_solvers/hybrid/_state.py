"""Contains the solver state used by `HybridDirectIterative`.

The solver state contains the solver state that the direct solver uses and the
factorization reuse counters. It is in a separate module, because
`_factorization_reuse.py` reads and updates it, and `_solver.py` imports
`_factorization_reuse.py`.
"""

import dataclasses
from typing import Generic, Self, TypeVar, assert_never

import equinox as eqx
import jax.numpy as jnp
from jaxtyping import Array, Bool, Integer, PyTree
from lineax import (
    AbstractLinearOperator,
)

from splineax._operators import prepare_solver_state_operator
from splineax._solvers._diagnostics import SolverDiagnostics
from splineax._solvers._protocols import SolutionTrackingSolverState
from splineax._solvers.direct import SymbolicAnalysisOnly

__all__ = ["HybridState", "create_initial_hybrid_state", "DirectStateT"]

DirectStateT = TypeVar("DirectStateT")
"""The type of the solver state that the direct solver uses."""


class HybridState(eqx.Module, Generic[DirectStateT]):
    """The solver state that `HybridDirectIterative` uses.

    It contains the solver state that the direct solver uses, the current operator and
    the factorization reuse counters. A state from `init_symbolic` has
    `SymbolicAnalysisOnly` as its operator, so a solve needs an `update` with an
    operator first.
    """

    inner_state: DirectStateT
    """The solver state that the direct solver uses. Its factorization can be stale."""
    operator: SymbolicAnalysisOnly | AbstractLinearOperator
    """The current operator, or `SymbolicAnalysisOnly` if the state has no matrix
    values."""
    stale: Bool[Array, ""]
    """Whether the factorization is for an earlier operator."""
    reuses: Integer[Array, ""]
    """The number of consecutive solves that used the factorization while it was stale."""
    refactor_next: Bool[Array, ""]
    """Whether the next solve makes a new factorization before it solves."""
    transposed: bool = eqx.field(default=False, static=True)
    """Whether this state solves the transposed system. A transposed state always has a
    factorization for the current operator, because `transpose` factorizes a stale state
    again."""

    def track(self, solution: PyTree[Array]) -> Self:
        """Return the state with `inner_state` tracked onto `solution`.

        If `inner_state` is not a `SolutionTrackingSolverState`, the state is returned
        unchanged.
        """
        inner = self.inner_state
        tracked = (
            inner.track(solution)
            if isinstance(inner, SolutionTrackingSolverState)
            else inner
        )
        return dataclasses.replace(self, inner_state=tracked)

    def release(self) -> None:
        """Release `inner_state`, which contains all memory that this state uses."""
        inner = self.inner_state
        if isinstance(inner, SolutionTrackingSolverState):
            inner.release()

    @property
    def diagnostics(self) -> SolverDiagnostics:
        """The diagnostics from `inner_state`.

        They describe the factorization that `inner_state` contains. While `stale` is
        true, they are the diagnostics for an earlier operator.
        """
        inner = self.inner_state
        if isinstance(inner, SolutionTrackingSolverState):
            return inner.diagnostics
        return SolverDiagnostics()


def create_initial_hybrid_state(
    inner_state: DirectStateT,
    operator: SymbolicAnalysisOnly | AbstractLinearOperator,
) -> HybridState[DirectStateT]:
    """Return a state with `inner_state`, whose factorization is for `operator`."""
    match operator:
        case SymbolicAnalysisOnly():
            state_operator = operator
        case AbstractLinearOperator():
            state_operator = prepare_solver_state_operator(operator)
        case _:
            assert_never(operator)
    return HybridState(
        inner_state,
        state_operator,
        jnp.array(False),
        jnp.array(0, dtype=jnp.int32),
        jnp.array(False),
    )
