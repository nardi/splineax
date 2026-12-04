"""The handlers for the `linear_solve_p` equations that the filter selects.

These handlers are not in the handler table of `primitives`. They rewrite the
`JaxprEnvironment` of the jaxpr that contains the solve, so the interpreter calls them
directly with the environment and the tangent flags of the operands.
"""

from typing import cast

import jax
from jax.extend.core import JaxprEqn
from jaxtyping import Array, PyTree
from lineax import Solution
from lineax._solution import RESULTS

from splineax._typing import SolveStatistics
from splineax.solvers._linear_solve import linear_solve as splineax_linear_solve
from splineax.solvers._prepared_solve import solve_factorization, solve_prepared_tangent
from splineax.solvers._protocols import StatefulSolver, TrackableState
from splineax.transform._environment import JaxprEnvironment
from splineax.transform._equations import (
    JaxprValue,
    SolveArguments,
    collect_runtime_values,
    find_state_substitutions,
    reconstruct_solve_arguments,
)
from splineax.transform._solver_state import NoSolverState, ThreadedSolverState


class _BatchAxis:
    """The axis along which one operand of a batched solve is batched, or None."""

    def __init__(self, axis: int | None) -> None:
        self.axis = axis
        """The batch axis of the operand, or None if the operand is not batched."""


def thread_linear_solve(
    threaded_state: ThreadedSolverState,
    eqn: JaxprEqn,
    arguments: SolveArguments,
    environment: JaxprEnvironment,
    depends_on_tangent: bool = False,
    operator_depends_on_tangent: bool = False,
) -> list[JaxprValue]:
    """Solve through `splineax.linear_solve`, threading the state in and out.

    The solve is staged exactly as a hand-written `splineax.linear_solve` call would
    stage it, with the same `init` or `update`, `track`, differentiation rule, and
    profile order. The vars that held the old state then point at the state this solve
    used, see `find_state_substitutions`. Returns the solve's output values.

    The threaded state must depend on the primal values only. A tracked state
    depends on the solution, so a solve that depends on a tangent does not store its
    tracked state. If only the vector depends on a tangent, the solve stores the
    state from before `track`, which contains the factorization of the primal
    operator. The final `release` then frees that factorization. If the operator
    depends on a tangent, the threaded state stays as it was before the solve.
    """
    operator, _old_state, vector, options, solver, throw = arguments
    if (
        depends_on_tangent
        and not operator_depends_on_tangent
        and not isinstance(threaded_state.solver_state, NoSolverState)
        and isinstance(solver, StatefulSolver)
    ):
        # A solve of a tangent is linear in its vector, so it goes to `lineax` directly.
        # `lineax` transposes it with `solver.transpose`, which never differentiates
        # the checks and selects inside an iterative solver. Another `custom_jvp` around
        # the solve would differentiate them, see `solve_prepared_tangent`. The type of
        # the threaded solver state is not known statically, so the solver is cast.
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
            # `splineax.linear_solve` runs `init` for a missing state.
            initial_state = None
        case _:
            initial_state = state_before
    solution, threaded_state.solver_state = splineax_linear_solve(
        operator,
        vector,
        solver,
        options=dict(options),
        state=initial_state,
        # A solve of a tangent has no error check, which could not be transposed.
        # The primal solve it follows has been checked already.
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
    operands: list[JaxprValue],
    environment: JaxprEnvironment,
) -> list[JaxprValue] | None:
    """Thread the state through a solve that `jax.vmap` batched, if only its vector is.

    The solve runs against the factorization in the threaded state, under `jax.vmap`
    with the batch axes of the equation. It binds the same batched primitive, with the
    threaded state as an operand. The state after `update` is then tracked onto the
    batched solution, outside the `jax.vmap`. For this reason the state stays unbatched.

    Returns None if no state exists yet or if the solver has no stateful API. It also
    returns None if the operator, the state or the options are batched. The equation
    then runs unchanged.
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

    # The type of the threaded solver state is not known statically, so the solver is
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
    if isinstance(updated_state, TrackableState):
        solution = Solution(
            value=value, result=result, state=updated_state, stats=stats
        )
        threaded_state.solver_state = updated_state.track(solution)
    else:
        threaded_state.solver_state = updated_state
    environment.substitute_values(find_state_substitutions(solve_eqn, updated_state))
    return collect_runtime_values((value, result, stats))
