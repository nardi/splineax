"""Solves against a solver state that already holds a factorization.

The direct solvers and `linear_solve` call `lineax.linear_solve` with a prepared state.
These functions are separate from `_linear_solve.py`, because the solver modules import
them and `_linear_solve.py` imports the solvers for its default solver.
"""

from typing import TypeVar, cast

from jaxtyping import Array, ArrayLike, PyTree
from lineax import AbstractLinearOperator, AbstractLinearSolver
from lineax import linear_solve as _lx_linear_solve
from lineax._solution import RESULTS, Solution

from splineax._typing import SolverOptions, SolveStatistics
from splineax.profiling._context import profiling_active
from splineax.solvers._protocols import StatefulSolver

SolverStateT = TypeVar("SolverStateT")
"""The state type of the solver of a solve."""


class _ProfiledSolver(AbstractLinearSolver[SolverStateT]):
    """A solver that calls the methods of another solver and has a type of its own.

    `lineax.linear_solve` caches the trace of a solve for each solver type and shape. A
    trace that `lineax` made while no profile was active has no record callbacks. The
    type of this wrapper gives the solves of a profile cache entries of their own.
    """

    solver: StatefulSolver[SolverStateT]
    """The solver that does the work."""

    def init(
        self, operator: AbstractLinearOperator, options: SolverOptions
    ) -> SolverStateT:
        """Call `init` of the wrapped solver."""
        return self.solver.init(operator, options)

    def compute(
        self, state: SolverStateT, vector: PyTree[Array], options: SolverOptions
    ) -> tuple[PyTree[Array], RESULTS, SolveStatistics]:
        """Call `compute` of the wrapped solver."""
        return self.solver.compute(state, vector, options)

    def transpose(
        self, state: SolverStateT, options: SolverOptions
    ) -> tuple[SolverStateT, SolverOptions]:
        """Call `transpose` of the wrapped solver."""
        return self.solver.transpose(state, options)

    def conj(
        self, state: SolverStateT, options: SolverOptions
    ) -> tuple[SolverStateT, SolverOptions]:
        """Call `conj` of the wrapped solver."""
        return self.solver.conj(state, options)

    def assume_full_rank(self) -> bool:
        """Call `assume_full_rank` of the wrapped solver."""
        return self.solver.assume_full_rank()


def solve_factorization(
    operator: AbstractLinearOperator,
    vector: PyTree[ArrayLike],
    solver: StatefulSolver[SolverStateT],
    options: SolverOptions,
    state: SolverStateT,
    throw: bool,
) -> Solution:
    """Solve against a prepared `state`, without tracking the solution onto it.

    `linear_solve` and its JVP rule share this body. The rule passes the same operator
    object it used for the primal solve, so `update` is an identity no-op and the
    tangent solve reuses the primal's factorization.

    While a profile is active, the solver is wrapped in `_ProfiledSolver`.
    """
    if profiling_active():
        lineax_solver = _ProfiledSolver(solver)
    else:
        # A `StatefulSolver` that `linear_solve` accepts is also a `lineax` solver. A
        # protocol cannot state this, so the type is cast.
        lineax_solver = cast(AbstractLinearSolver[SolverStateT], solver)
    return _lx_linear_solve(
        operator, vector, lineax_solver, options=options, state=state, throw=throw
    )


def solve_prepared_tangent(
    operator: AbstractLinearOperator,
    vector: PyTree[ArrayLike],
    solver: StatefulSolver[SolverStateT],
    options: SolverOptions,
    state: SolverStateT,
) -> Solution:
    """Solve for a tangent vector against the factorization in `state`.

    The solve is linear in `vector`, so it calls `lineax.linear_solve` without the
    `custom_jvp` of `linear_solve`. The returned `Solution` has the state after `update`
    and before any `track`. The solve has no error check, because the primal solve that
    it follows has been checked already.
    """
    updated_state = solver.update(state, operator, options)
    return solve_factorization(
        operator, vector, solver, options, updated_state, throw=False
    )


def update_then_compute(
    solver: StatefulSolver[SolverStateT],
    state: SolverStateT,
    operator: AbstractLinearOperator,
    vector: PyTree[ArrayLike],
    options: SolverOptions,
) -> tuple[PyTree[Array], RESULTS, SolveStatistics, SolverStateT]:
    """Update `state` for `operator`, then solve through `lineax.linear_solve`.

    This is the `update_and_compute` of a solver that has nothing to decide after the
    solve. It never raises on a failed result. The caller checks the result code.
    """
    updated_state = solver.update(state, operator, options)
    solution = solve_factorization(
        operator, vector, solver, options, updated_state, throw=False
    )
    return solution.value, solution.result, solution.stats, updated_state
