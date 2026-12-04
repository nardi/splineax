"""The `linear_solve` function, which solves with a solver state and returns it.

`linear_solve` wraps `lineax.linear_solve`. It threads a solver state through the solve,
and its custom JVP rule reuses the factorization of the primal solve for the tangent
solve.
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

from splineax._typing import SolverOptions
from splineax.solvers._auto import AutoSparseLinearSolver
from splineax.solvers._prepared_solve import solve_factorization
from splineax.solvers._protocols import StatefulSolver, TrackableState
from splineax.solvers._tangents import (
    check_zero_tangent,
    create_symbolic_zero_tangents,
    has_tangent,
    instantiate_tangent,
    replace_symbolic_zeros_with_none,
)

_StateT = TypeVar("_StateT")
"""The type of the state that the caller passes to `linear_solve`."""

SolverStateT = TypeVar("SolverStateT")
"""The state type of a stateful solver."""


def _prepare_state(
    operator: AbstractLinearOperator,
    state: SolverStateT | None,
    solver: StatefulSolver[SolverStateT],
    opts: SolverOptions,
) -> SolverStateT:
    """Fold the operator into the state: `init` with no state, `update` with one."""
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
    """The solve body shared by `linear_solve` and its custom JVP rule.

    Runs `init` when there is no state, then `update_and_compute`, and tracks the
    solution, exactly as `linear_solve` does for a stateful solver.
    """
    opts = {} if options is None else options
    if state is None:
        # A state fresh from `init` matches the operator, so there is nothing to update.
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
    # Order any later `release` after this solve. A no-op for solvers whose state owns
    # nothing, such as `Spsolve`.
    if isinstance(state, TrackableState):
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
    """Tie the primal and tangent solves into one factorization, sharing the state.

    The tangent of `x = A^(-1) b` for a square nonsingular `A` is
    `x' = A^(-1) (b' - A'x)`, so both systems share the matrix and its factorization.
    Rather than letting lineax's own JVP issue the tangent solve against a stopped
    state, this rule runs the primal solve and then issues the tangent solve through
    the same body with the same operator, so the tangent solve's `update` is an identity
    no-op and it reuses the primal's factorization.

    Both solves go through the `lineax.linear_solve` primitive. This rule's own staging
    may be differentiated again, and the primitive's JVP handles that. If `compute` were
    staged directly, a higher derivative would differentiate the solve of the native
    library, which can have no differentiation rule.

    The track happens last, after both solves. The tracked state's tokens are
    entangled with the primal solution, which orders a later (re)factor after it. A
    tangent solve scheduled after the track could be overtaken by the next solve's
    refactor, re-keying the handle it reads and forcing a rebuild (the benign
    SUPERSEDED). Solving first and tracking once after both keeps the tangent solve
    inside the primal's factorization window, and its solution is a witness of the
    same track, so a later refactor waits for both solves.

    Higher derivatives need no separate rule: taking a derivative of this rule's tangent
    solve hits lineax's own JVP on the staged solves (which shares the state), and
    reverse mode transposes the staged equations through JAX's built-in `custom_jvp`
    transpose, so no custom transpose rule is required either.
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

    # Build the tangent right-hand side `b' - A'x`. With no tangent on the vector or
    # the operator, the tangent solve is skipped entirely: the tangent outputs are
    # symbolic zeros, so nothing is staged beyond the primal.
    has_vector_tangent = has_tangent(t_vector)
    has_operator_tangent = has_tangent(t_operator)
    if not (has_vector_tangent or has_operator_tangent):
        out_state = prepared
        if isinstance(out_state, TrackableState):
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
        # The `-A'x` term, conjugated the way lineax's own JVP does.
        vecs.append((-(t_operator_op.mv(solution.value) ** ω)).ω)
    t_rhs = vecs[0]
    for vec in vecs[1:]:
        t_rhs = jtu.tree_map(lambda a, b: a + b, t_rhs, vec)

    # The tangent solve: the same operator object and the same prepared state, so
    # `update` is a no-op and the factorization is shared with the primal solve.
    t_solution = solve_factorization(operator, t_rhs, solver, opts, prepared, throw)

    # Track the primal solution onto the state once, after both solves. Only the
    # primal solution can be a witness: JAX requires a custom-JVP rule's primal
    # outputs to depend only on the primal inputs, and under `jacfwd`'s vmap the
    # tangent solution is batched, so tracking it would batch the returned state.
    # The tangent solve still reads the prepared state's tokens, which the track
    # chains from, keeping it inside the primal's factorization window.
    out_state = prepared
    if isinstance(out_state, TrackableState):
        out_state = out_state.track(solution)

    # Only the solution value carries a tangent. The result code, the stats, and the
    # states are constants of the differentiation, so their tangents are symbolic zeros
    # with the primal's structure.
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
    """Holds the parts of the custom-JVP solve's outputs that are not arrays.

    A `jax.custom_jvp` may only return arrays. A solver state stores its operator,
    and a `lineax.JacobianLinearOperator` or `lineax.FunctionLinearOperator` holds a
    Python function as a pytree leaf. The solve therefore returns only the array part,
    keeps the rest here while it is traced, and `linear_solve` joins the two again.
    """

    static: PyTree
    """The non-array part of the outputs, set each time the solve is traced."""

    def __init__(self) -> None:
        self.static = None

    def array_part(self, outputs: PyTree) -> PyTree:
        """Keep the non-array part of `outputs` here and return the array part."""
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
    """Run `_stateful_solve_impl` and return the array part of its outputs."""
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
    """Run `_stateful_solve_jvp` and return the array part of its primal outputs.

    The tangent outputs already hold `None` where the primal outputs are not arrays.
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
    """Solve `operator @ x = vector`, returning the solution and an updated state.

    A wrapper over `lineax.linear_solve` for the stateful sparse API. It runs the
    solver's `init` or `update` to fold the operator into a state, solves, then tracks
    the solution against the state so a later release is ordered after it. Unlike
    `lineax.linear_solve`, it returns a `(solution, state)` tuple:

    ```python
    solution, state = splineax.linear_solve(operator, vector, solver, state=state)
    ```

    With no `state`, a fresh one is built with `solver.init`. The default solver is
    `AutoSparseLinearSolver`, which picks a backend for the platform and precision. When
    a `state` is passed, the returned state has the same type, so it can be threaded
    straight back into the next call.

    A solver that does not implement the stateful API (the `StatefulSolver` protocol),
    such as a plain dense `lineax.LU()`, has no reusable state to thread. For such a
    solver this behaves like `lineax.linear_solve`, returning the incoming `state`
    unchanged alongside the solution so the `(solution, state)` return shape stays
    stable.
    """
    if solver is None:
        solver = AutoSparseLinearSolver()
    opts = {} if options is None else options
    if not isinstance(solver, StatefulSolver):
        # The solver has no reusable state, so `lineax.linear_solve` solves, and the
        # `state` argument is returned unchanged. Lineax reads any `state` argument as a
        # state of the solver, so a missing state is not passed.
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
    # The state is a physical thread, not a differentiable quantity: a threaded state
    # carries the previous operator's values in its token arrays, but the next `update`
    # refactors from the new operator's values, so no solution genuinely depends on
    # the old ones through it. Stop its gradient here so those token tangents (and the
    # tangents of the entanglement edges) are dropped before crossing the boundary.
    # The primal pass is unchanged, so the ordering the entanglement provides holds.
    # Only array leaves can take a gradient, so leave the others, such as the function
    # of a stored `lineax.JacobianLinearOperator`, as they are.
    array_state, static_state = eqx.partition(state, eqx.is_array)
    state = eqx.combine(jax.lax.stop_gradient(array_state), static_state)
    # Route through the custom-JVP solve, whose rule ties the primal and tangent
    # solves into one factorization and threads the state between them. The solver, the
    # options, and the `throw` flag cross as static keyword arguments, so they stay
    # Python objects across the boundary rather than traced pytrees.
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
