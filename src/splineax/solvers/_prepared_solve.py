"""Contains the functions that solve with a solver state that has a factorization for
the operator.

Each solve calls `lineax.linear_solve`, and not the `compute` method of the solver. The
primitive of `lineax.linear_solve` has a transpose rule, which reverse mode needs for
the tangent solve. It also has a batching rule for `jax.vmap`, and
`splineax.thread_solver_state` finds the solves by this primitive. The functions are
separate from `_linear_solve.py`, because the solver modules import them and
`_linear_solve.py` imports the solvers for its default solver.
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
"""The type of the solver state."""


class _ProfiledSolver(AbstractLinearSolver[SolverStateT]):
    """A solver that calls the methods of another solver, and is used while a profile is
    active.

    `lineax.linear_solve` is an `equinox.filter_jit` function, so it caches one trace
    for each solver type and operand shape. A trace that was made while no profile was
    active has no profile records. A solve under a profile with the same solver type
    would use that trace, and the profile would have no records of the solve.
    `_ProfiledSolver` is a different type, so a solve under a profile has a separate
    cached trace.
    """

    solver: StatefulSolver[SolverStateT]
    """The solver whose methods are called."""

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
    """Solve with `state`, which must have a factorization for `operator`.

    The solution is not tracked onto `state`. While a profile is active, the solve uses
    a `_ProfiledSolver` that contains `solver`.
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
    """Update `state` for `operator`, then solve for the tangent `vector`.

    The solve is linear in `vector`, so it calls `lineax.linear_solve` without the
    custom JVP rule of `linear_solve`. The returned `Solution` has the updated state,
    and the solution is not tracked onto it. The result code is not checked, because the
    primal solve has checked it already.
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
    """Update `state` for `operator`, then solve for `vector` with
    `lineax.linear_solve`.

    This is the `update_and_compute` of each solver that makes no decision after the
    solve. A failed solve does not raise, because the caller checks the result code.
    """
    updated_state = solver.update(state, operator, options)
    solution = solve_factorization(
        operator, vector, solver, options, updated_state, throw=False
    )
    return solution.value, solution.result, solution.stats, updated_state
