"""Contains `ThreadedSolverState`, the solver state that the transform threads through
the solves in a jaxpr.

`ThreadedSolverState` is mutable, because the handlers for nested jaxprs replace the
solver state while the interpreter runs. `NoSolverState` is the solver state before the
first solve.
"""

from jaxtyping import PyTree
from lineax import AbstractLinearSolver

from splineax._singleton import Singleton
from splineax._transform._equations import SolverFilter, matches_solver_filter

__all__ = ["NoSolverState", "ThreadedSolverState"]


class NoSolverState(Singleton):
    """The solver state before the first threaded solve.

    It has no leaves, like `None`, so a loop carry that contains it keeps its structure.
    """


class ThreadedSolverState:
    """The solve filter and the solver state that an interpreter threads."""

    solver_filter: SolverFilter
    """The filter that selects the solves to thread, see `SolverFilter`."""

    solver_state: NoSolverState | PyTree
    """The solver state threaded so far. Its type depends on the solver."""

    def __init__(
        self, solver_filter: SolverFilter, solver_state: NoSolverState | PyTree
    ) -> None:
        self.solver_filter = solver_filter
        self.solver_state = solver_state

    def selects_solver(self, solver: AbstractLinearSolver) -> bool:
        """Return whether the filter selects `solver`."""
        return matches_solver_filter(solver, self.solver_filter)

    def require_prior_solver_state(self, region: str) -> None:
        """Raise an error if no solver state exists for the first carry in `region`."""
        if self.solver_state == NoSolverState():
            raise NotImplementedError(
                f"`thread_solver_state` cannot thread a solver state into a `{region}` "
                "before a solve has created one. Solve once before it, or pass an "
                "initial state."
            )

    def adopt_nested_solver_state(self, nested: "ThreadedSolverState") -> None:
        """Set the solver state to the solver state that `nested` has, unless `nested`
        has no solver state."""
        if nested.solver_state != NoSolverState():
            self.solver_state = nested.solver_state
