"""Contains the handlers for the `linear_solve_p` equations that the solve filter
selects.

These handlers are not in the handler table in `primitives`. They change the
`JaxprEnvironment` for the jaxpr that contains the solve, so the interpreter calls them
directly with the environment and the tangent flags for the operands.
"""

from typing import cast

import jax
from jax.extend.core import JaxprEqn
from jaxtyping import Array, PyTree
from lineax import Solution
from lineax._solution import RESULTS

from splineax._solvers import (
    SolutionTrackingSolverState,
    StatefulSolver,
    solve_factorization,
    solve_prepared_tangent,
)
from splineax._solvers import linear_solve as splineax_linear_solve
from splineax._transform._environment import JaxprEnvironment
from splineax._transform._equations import (
    JaxprArgs,
    JaxprReturn,
    SolveArguments,
    collect_runtime_values,
    find_state_substitutions,
    reconstruct_solve_arguments,
)
from splineax._transform._solver_state import NoSolverState, ThreadedSolverState
from splineax._typing import SolveStatistics

__all__ = ["thread_linear_solve", "thread_batched_linear_solve"]


class _BatchAxis:
    """The batch axis that one operand in a batched solve has, or None."""

    def __init__(self, axis: int | None) -> None:
        self.axis = axis
        """The batch axis that the operand has, or None if the operand is not batched."""


def thread_linear_solve(
    threaded_state: ThreadedSolverState,
    eqn: JaxprEqn,
    arguments: SolveArguments,
    environment: JaxprEnvironment,
    depends_on_tangent: bool = False,
    operator_depends_on_tangent: bool = False,
) -> JaxprReturn:
    """Solve with `splineax.linear_solve` and the threaded solver state, and store the
    new solver state.

    The staged solve is the same as for a call to `splineax.linear_solve` that you
    write, with the same `init` or `update`, `track`, differentiation rule and profile
    records. The variables that contained the previous solver state then get the solver
    state from this solve, see `find_state_substitutions`. Returns the solve output
    values.

    The threaded state must depend on the primal values only. A tracked state depends on
    the solution, so a solve that depends on a tangent does not store its tracked state.
    If only the vector depends on a tangent, the solve stores the state from before
    `track`, which contains the primal operator factorization. The final `release` then
    frees that factorization. If the operator depends on a tangent, the threaded state
    stays as it was before the solve.
    """
    operator, _old_state, vector, options, solver, throw = arguments
    if (
        depends_on_tangent
        and not operator_depends_on_tangent
        and threaded_state.solver_state != NoSolverState()
        and isinstance(solver, StatefulSolver)
    ):
        # A solve that depends on a tangent is linear in its vector, so it calls
        # `lineax.linear_solve` directly. Lineax transposes it with `solver.transpose`,
        # which does not differentiate the checks and selections inside an iterative
        # solver. The custom JVP rule that `splineax.linear_solve` defines would
        # differentiate them, see `solve_prepared_tangent`. The threaded solver state
        # type is not known statically, so the solver type is cast.
        solution = solve_prepared_tangent(
            operator,
            vector,
            cast(StatefulSolver[PyTree], solver),
            dict(options),
            threaded_state.solver_state,
        )
        threaded_state.solver_state = solution.state
        environment.substitute_values(find_state_substitutions(eqn, solution.state))
        return collect_runtime_values((solution.value, solution.result, solution.stats))
    state_before = threaded_state.solver_state
    match state_before:
        case NoSolverState():
            # If there is no solver state, `splineax.linear_solve` calls `init`.
            initial_state = None
        case _:
            initial_state = state_before
    solution, threaded_state.solver_state = splineax_linear_solve(
        operator,
        vector,
        solver,
        options=dict(options),
        state=initial_state,
        # A solve that depends on a tangent has no error check, because the check cannot
        # be transposed. The primal solve has checked the result already.
        throw=throw and not depends_on_tangent,
    )
    if operator_depends_on_tangent:
        threaded_state.solver_state = state_before
    elif depends_on_tangent:
        threaded_state.solver_state = solution.state
    environment.substitute_values(find_state_substitutions(eqn, solution.state))
    return collect_runtime_values((solution.value, solution.result, solution.stats))


def thread_batched_linear_solve(
    threaded_state: ThreadedSolverState,
    eqn: JaxprEqn,
    solve_eqn: JaxprEqn,
    operands: JaxprArgs,
    environment: JaxprEnvironment,
) -> JaxprReturn | None:
    """Thread the solver state through a solve that `jax.vmap` batched, if only its
    vector is batched.

    The solve uses the factorization in the threaded state, under `jax.vmap` with the
    batch axes in the equation. It binds the same batched primitive, with the threaded
    state as an operand. The state after `update` is then tracked onto the batched
    solution, outside the `jax.vmap`. Thus the state has no batch dimension.

    Returns None if there is no solver state or if the solver is not a `StatefulSolver`.
    It also returns None if the operator, the state or the options are batched. Then the
    equation runs unchanged.
    """
    operator, _old_state, vector, options, solver, throw = reconstruct_solve_arguments(
        solve_eqn, operands
    )
    if isinstance(threaded_state.solver_state, NoSolverState) or not isinstance(
        solver, StatefulSolver
    ):
        return None
    axes = reconstruct_solve_arguments(
        solve_eqn, [_BatchAxis(axis) for axis in eqn.params["__batch_axes"]]
    )

    def batch_axis(leaf: object) -> int | None:
        return leaf.axis if isinstance(leaf, _BatchAxis) else None

    for unbatched_part in (axes[0], axes[1], axes[3]):
        if any(
            batch_axis(leaf) is not None
            for leaf in jax.tree_util.tree_leaves(unbatched_part)
        ):
            return None
    vector_axes = jax.tree_util.tree_map(batch_axis, axes[2])

    # The threaded solver state type is not known statically, so the solver type is
    # cast.
    updated_state = cast(StatefulSolver[PyTree], solver).update(
        threaded_state.solver_state, operator, dict(options)
    )

    def solve_vector(
        one_vector: PyTree[Array],
    ) -> tuple[PyTree[Array], RESULTS, SolveStatistics]:
        solution = solve_factorization(
            operator, one_vector, solver, dict(options), updated_state, throw
        )
        return solution.value, solution.result, solution.stats

    value, result, stats = jax.vmap(
        solve_vector,
        in_axes=(vector_axes,),
        axis_size=eqn.params["__axis_size"],
        axis_name=eqn.params["__axis_name"],
    )(vector)
    if isinstance(updated_state, SolutionTrackingSolverState):
        solution = Solution(
            value=value, result=result, state=updated_state, stats=stats
        )
        threaded_state.solver_state = updated_state.track(solution)
    else:
        threaded_state.solver_state = updated_state
    environment.substitute_values(find_state_substitutions(solve_eqn, updated_state))
    return collect_runtime_values((value, result, stats))
