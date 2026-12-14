"""Contains `linear_solve`, which solves a linear system with a solver state and returns
the updated state.

`lineax.linear_solve` accepts a solver state, but it does not return an updated state.
`linear_solve` calls `init` or `update` before the solve and `track` after it, and
returns the state. It has a custom JVP rule, so that the tangent solve uses the
factorization that the primal solve creates.
"""

from typing import TypeVar, overload

import equinox as eqx
import jax
import jax.tree_util as jtu
from equinox.internal import ω
from jaxtyping import ArrayLike, PyTree
from lineax import (
    AbstractLinearOperator,
    AbstractLinearSolver,
    TangentLinearOperator,
    linearise,
)
from lineax import linear_solve as _lx_linear_solve
from lineax._solution import RESULTS, Solution

from splineax._solvers._auto import AutoSparseLinearSolver
from splineax._solvers._prepared_solve import solve_factorization
from splineax._solvers._protocols import SolutionTrackingSolverState, StatefulSolver
from splineax._solvers._tangents import (
    check_zero_tangent,
    create_symbolic_zero_tangents,
    has_tangent,
    instantiate_tangent,
    replace_symbolic_zeros_with_none,
)
from splineax._typing import SolverOptions

__all__ = ["linear_solve"]

_StateT = TypeVar("_StateT")
"""The type that the `linear_solve` argument `state` has."""

SolverStateT = TypeVar("SolverStateT")
"""The solver state type that a `StatefulSolver` uses."""


def _prepare_state(
    operator: AbstractLinearOperator,
    state: SolverStateT | None,
    solver: StatefulSolver[SolverStateT],
    opts: SolverOptions,
) -> SolverStateT:
    """Return a solver state for `operator`, from `init` if `state` is None and from
    `update` otherwise."""
    if state is None:
        return solver.init(operator, opts)
    return solver.update(state, operator, opts)


def _stateful_solve_impl(
    operator: AbstractLinearOperator,
    vector: PyTree[ArrayLike],
    state: SolverStateT | None,
    *,
    solver: StatefulSolver[SolverStateT],
    options: SolverOptions | None,
    throw: bool,
) -> tuple[Solution, SolverStateT]:
    """Solve with a `StatefulSolver`, and return the solution and the solver state.

    If `state` is None, the state is created with `init`. Otherwise the solve uses
    `update_and_compute`. The solution is tracked onto the returned state. This is the
    primal function in the `linear_solve` custom JVP rule.
    """
    opts = {} if options is None else options
    if state is None:
        # A state from `init` has a factorization for `operator`, so it needs no
        # `update`.
        state = solver.init(operator, opts)
        initial = solve_factorization(
            operator, vector, solver, opts, state, throw=False
        )
        value, result, stats = initial.value, initial.result, initial.stats
    else:
        value, result, stats, state = solver.update_and_compute(
            state, operator, vector, opts
        )
    if throw:
        value = result.error_if(value, result != RESULTS.successful)
    solution = Solution(value=value, result=result, state=state, stats=stats)
    # The track orders a later `release` after this solve. A state without `track`, such
    # as the state that a Lineax solver uses, has no memory to release.
    if isinstance(state, SolutionTrackingSolverState):
        state = state.track(solution)
    return solution, state


def _stateful_solve_jvp(
    primals: tuple[AbstractLinearOperator, PyTree[ArrayLike], SolverStateT | None],
    tangents: tuple[PyTree, PyTree, PyTree],
    *,
    solver: StatefulSolver[SolverStateT],
    options: SolverOptions | None,
    throw: bool,
) -> tuple[tuple[Solution, SolverStateT], tuple[Solution, PyTree]]:
    """Solve the primal system and the tangent system with one factorization.

    If `x = A^(-1) b` for a square nonsingular `A`, then the tangent is
    `x' = A^(-1) (b' - A'x)`, so both systems have the same matrix. The rule creates or
    updates the solver state once, and solves both systems with it. The solution is
    tracked onto the state after both solves.

    Both solves call `lineax.linear_solve` (see `_prepared_solve.py`). Thus a higher
    derivative uses the `lineax.linear_solve` JVP rule, and reverse mode uses its
    transpose rule. The rule does not call `compute` directly, because JAX would then
    differentiate the call to the native library, which has no differentiation rule.
    """
    operator, vector, state = primals
    t_operator, t_vector, t_state = tangents
    check_zero_tangent(t_state, "state")
    if not solver.assume_full_rank():
        raise NotImplementedError(
            "`splineax.linear_solve` cannot differentiate a solve whose solver does "
            "not assume a full-rank (square, nonsingular) operator."
        )
    opts = {} if options is None else options
    prepared = _prepare_state(operator, state, solver, opts)
    solution = solve_factorization(operator, vector, solver, opts, prepared, throw)

    # The tangent system has the right-hand side `b' - A'x`. If neither the vector nor
    # the operator has a tangent, the tangent outputs are symbolic zeros and there is no
    # tangent solve.
    has_vector_tangent = has_tangent(t_vector)
    has_operator_tangent = has_tangent(t_operator)
    if not (has_vector_tangent or has_operator_tangent):
        out_state = prepared
        if isinstance(out_state, SolutionTrackingSolverState):
            out_state = out_state.track(solution)
        return (solution, out_state), (
            create_symbolic_zero_tangents(solution),
            create_symbolic_zero_tangents(out_state),
        )

    vecs = []
    if has_vector_tangent:
        vecs.append(instantiate_tangent(vector, t_vector))
    if has_operator_tangent:
        t_operator_op = linearise(
            TangentLinearOperator(
                operator, replace_symbolic_zeros_with_none(t_operator)
            )
        )
        # The `-A'x` term, computed as in the `lineax.linear_solve` JVP rule.
        vecs.append((-(t_operator_op.mv(solution.value) ** ω)).ω)
    t_rhs = vecs[0]
    for vec in vecs[1:]:
        t_rhs = jtu.tree_map(lambda a, b: a + b, t_rhs, vec)

    # The tangent solve uses the same solver state as the primal solve, so it uses the
    # same factorization.
    t_solution = solve_factorization(operator, t_rhs, solver, opts, prepared, throw)

    # Only the primal solution is tracked onto the state. JAX requires that the primal
    # outputs that a custom JVP rule returns depend only on the primal inputs. Also, the
    # tangent solution has a batch dimension under `jax.jacfwd`, so a track that uses it
    # would add the batch dimension to the returned state.
    out_state = prepared
    if isinstance(out_state, SolutionTrackingSolverState):
        out_state = out_state.track(solution)

    # Only the solution value has a tangent. The result code, the stats and the solver
    # states do not depend differentiably on the inputs, so their tangents are symbolic
    # zeros with the same structure as the primal outputs.
    tangent_solution = Solution(
        value=t_solution.value,
        result=create_symbolic_zero_tangents(solution.result),
        stats=create_symbolic_zero_tangents(solution.stats),
        state=create_symbolic_zero_tangents(solution.state),
    )
    return (solution, out_state), (
        tangent_solution,
        create_symbolic_zero_tangents(out_state),
    )


class _StaticOutputs:
    """Contains the leaves that are not arrays in the outputs that the custom JVP solve
    returns.

    A function with a custom JVP rule can only return arrays. A solver state contains
    its operator, and a `lineax.JacobianLinearOperator` or
    `lineax.FunctionLinearOperator` has a Python function as a pytree leaf. Thus the
    custom JVP solve returns only the array leaves, and the other leaves are stored in
    this object while the solve is traced. `linear_solve` combines the two parts again.
    """

    static: PyTree
    """The outputs with the array leaves removed. It is set each time the solve is
    traced."""

    def __init__(self) -> None:
        self.static = None

    def array_part(self, outputs: PyTree) -> PyTree:
        """Store the leaves in `outputs` that are not arrays, and return the array
        leaves."""
        array_outputs, self.static = eqx.partition(outputs, eqx.is_array)
        return array_outputs


def _array_outputs_impl(
    operator: AbstractLinearOperator,
    vector: PyTree[ArrayLike],
    state: SolverStateT | None,
    *,
    solver: StatefulSolver[SolverStateT],
    options: SolverOptions | None,
    throw: bool,
    static_outputs: _StaticOutputs,
) -> PyTree:
    """Run `_stateful_solve_impl` and return the arrays in its outputs."""
    outputs = _stateful_solve_impl(
        operator, vector, state, solver=solver, options=options, throw=throw
    )
    return static_outputs.array_part(outputs)


def _array_outputs_jvp(
    primals: tuple[AbstractLinearOperator, PyTree[ArrayLike], SolverStateT | None],
    tangents: tuple[PyTree, PyTree, PyTree],
    *,
    solver: StatefulSolver[SolverStateT],
    options: SolverOptions | None,
    throw: bool,
    static_outputs: _StaticOutputs,
) -> tuple[PyTree, PyTree]:
    """Run `_stateful_solve_jvp` and return the array leaves in its primal outputs.

    The tangent outputs already have `None` where the primal outputs are not arrays.
    """
    outputs, tangent_outputs = _stateful_solve_jvp(
        primals, tangents, solver=solver, options=options, throw=throw
    )
    return static_outputs.array_part(outputs), tangent_outputs


_stateful_solve = eqx.filter_custom_jvp(_array_outputs_impl)
_stateful_solve.def_jvp(_array_outputs_jvp)


@overload
def linear_solve(
    operator: AbstractLinearOperator,
    vector: PyTree[ArrayLike],
    solver: StatefulSolver[SolverStateT],
    *,
    options: SolverOptions | None = ...,
    state: SolverStateT | None = ...,
    throw: bool = ...,
) -> tuple[Solution, SolverStateT]: ...


@overload
def linear_solve(
    operator: AbstractLinearOperator,
    vector: PyTree[ArrayLike],
    solver: AbstractLinearSolver | None = ...,
    *,
    options: SolverOptions | None = ...,
    throw: bool = ...,
) -> tuple[Solution, PyTree]: ...


@overload
def linear_solve(
    operator: AbstractLinearOperator,
    vector: PyTree[ArrayLike],
    solver: AbstractLinearSolver | None = ...,
    *,
    options: SolverOptions | None = ...,
    state: _StateT,
    throw: bool = ...,
) -> tuple[Solution, _StateT]: ...


def linear_solve(
    operator: AbstractLinearOperator,
    vector: PyTree[ArrayLike],
    solver: AbstractLinearSolver | StatefulSolver[PyTree] | None = None,
    *,
    options: SolverOptions | None = None,
    state: PyTree = None,
    throw: bool = True,
) -> tuple[Solution, PyTree]:
    """Solve `operator @ x = vector`, and return the solution and the updated solver
    state.

    `linear_solve` calls `init` or `update` on the solver to get a solver state for
    `operator`, and then solves with `lineax.linear_solve`. It tracks the solution onto
    the state, so that a later `release` is ordered after the solve. Unlike
    `lineax.linear_solve`, it returns a `(solution, state)` tuple:

    ```python
    solution, state = splineax.linear_solve(operator, vector, solver, state=state)
    ```

    If `state` is None, the state is created with `solver.init`. The default solver is
    `AutoSparseLinearSolver`, which selects a solver for the platform and the precision.
    The returned state has the same type as the `state` argument, so you can pass it to
    the next call.

    A solver that does not satisfy the `StatefulSolver` protocol, such as `lineax.LU()`,
    has no state to update. With such a solver, `linear_solve` calls
    `lineax.linear_solve` and returns the `state` argument unchanged.
    """
    if solver is None:
        solver = AutoSparseLinearSolver()
    opts = {} if options is None else options
    if not isinstance(solver, StatefulSolver):
        # The solver is not a `StatefulSolver`, so `lineax.linear_solve` solves and the
        # `state` argument is returned unchanged. Lineax reads each `state` argument as
        # a solver state, so a `state` that is None is not passed.
        match state:
            case None:
                solution = _lx_linear_solve(
                    operator, vector, solver, options=opts, throw=throw
                )
            case _:
                solution = _lx_linear_solve(
                    operator, vector, solver, options=opts, state=state, throw=throw
                )
        return solution, state
    # The arrays in a solver state can depend on the previous operator values. The
    # solution does not depend on these values, because `update` adapts the state to the
    # new operator. Thus the gradient through the state is stopped, which removes the
    # tangents on these arrays. The primal values are unchanged, so the order from
    # `track` is kept. Only the array leaves can have a gradient.
    array_state, static_state = eqx.partition(state, eqx.is_array)
    state = eqx.combine(jax.lax.stop_gradient(array_state), static_state)
    # The solve with a custom JVP rule solves the primal and the tangent system with one
    # factorization. The solver, the options and `throw` are static keyword arguments,
    # so they are not traced.
    static_outputs = _StaticOutputs()
    array_outputs = _stateful_solve(
        operator,
        vector,
        state,
        solver=solver,
        options=opts,
        throw=throw,
        static_outputs=static_outputs,
    )
    solution, out_state = eqx.combine(array_outputs, static_outputs.static)
    return solution, out_state
