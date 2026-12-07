"""Turn naive `lineax.linear_solve` code into stateful solving.

`thread_solver_state` wraps a function that calls `lineax.linear_solve` and threads a
solver state through its solves, so they reuse a factorization. Each threaded solve is
staged through `splineax.linear_solve`, so it behaves exactly like a hand-written call that
passes the state along, and the final state is released with the generic `release`.

A solve inside a `lax.scan` or `lax.while_loop` is threaded by carrying the state through
the loop, and the first iteration is unrolled to create the state when there is none yet.
A solve inside a `lax.cond` is threaded through the branches, and needs a state from an
earlier solve. A solve inside a `jax.checkpoint` (`remat`) is threaded too, keeping the
checkpointing. A solve inside a `custom_jvp` or `custom_vjp` function is threaded by rebuilding
the function as a custom derivative that takes and returns the state.
"""

from collections.abc import Callable
from typing import Any, Protocol, TypeVar, cast, overload

import equinox as eqx
import jax
import jax.core
from jaxtyping import PyTree

from splineax.solvers._protocols import StatefulSolver
from splineax.transform._equations import SolverFilter
from splineax.transform._solver_state import NoSolverState
from splineax.transform._staging import StagingCache

_OutputT = TypeVar("_OutputT")
"""The return type of the wrapped function."""


class _WrappedFunction(Protocol[_OutputT]):
    """The function `thread_solver_state` returns.

    It takes the wrapped function's own arguments plus a `state` keyword for an initial
    state. It returns the output paired with the final state when the state is kept, and the
    output alone otherwise. The original argument types are typed loosely, since PEP 612
    cannot carry them alongside the added `state` keyword. Without a `state`, the return
    type depends on `return_final_state`, so it is `Any`.
    """

    @overload
    def __call__(
        self, *args: Any, state: PyTree, **kwargs: Any
    ) -> tuple[_OutputT, PyTree]: ...
    @overload
    def __call__(self, *args: Any, **kwargs: Any) -> Any: ...
    def __call__(self, *args: Any, state: PyTree = ..., **kwargs: Any) -> Any: ...


def thread_solver_state(
    fn: Callable[..., _OutputT],
    *,
    filter_solver: SolverFilter = StatefulSolver,
    return_final_state: bool | None = None,
) -> _WrappedFunction[_OutputT]:
    """Thread a solver state through a function's `lineax.linear_solve` calls.

    The wrapped function takes the original arguments plus a `state` keyword for an initial
    state, defaulting to `None`, in which case `init` runs at the first solve. A function
    whose own signature already has a `state` argument cannot be wrapped, since the keyword
    is taken.

    The arguments can be pytrees with leaves of any type. A leaf that is a JAX array, a
    NumPy array or a Python scalar is a traced input of the staged jaxpr. Each other
    leaf, such as a sparsity tag, a string or a callable, is static. The staged jaxpr is
    cached for each combination of static leaves, so a new static value causes a new
    trace of `fn`.

    **Arguments:**

    - `fn`: the function to transform. It calls `lineax.linear_solve` internally.
    - `filter_solver`: which solves to thread, as a solver class matched by `isinstance` or a
        boolean predicate. The default `StatefulSolver` threads only solvers that implement
        the stateful API, so a plain dense `lineax.LU()` passes through.
    - `return_final_state`: when true the wrapped function returns `(output, final_state)`,
        when false it returns the output alone and releases the threaded state. The default is
        true when an initial `state` is passed at call time, false otherwise.
    **Returns:**

    A function taking `fn`'s arguments plus a `state` keyword for an initial state. It returns
    `fn`'s output, or the output paired with the final state when a state is kept.
    """
    staging_cache = StagingCache(fn, filter_solver)

    def stateful_function(*args: Any, state: PyTree = None, **kwargs: Any) -> Any:
        """Run `fn` with its solves threaded, caching the staged jaxpr per signature."""
        keep_state = (
            state is not None if return_final_state is None else return_final_state
        )
        initial_state = NoSolverState() if state is None else state

        # Only an array-like leaf can be an input of a jaxpr. Each other leaf is static.
        dynamic_call, static_call = eqx.partition((args, kwargs), eqx.is_array_like)
        computation = staging_cache.find_staged_computation(
            dynamic_call, static_call, initial_state, keep_state
        )
        results = jax.core.eval_jaxpr(
            computation.jaxpr,
            computation.consts,
            *jax.tree_util.tree_leaves(dynamic_call),
            *jax.tree_util.tree_leaves(initial_state),
        )
        output = jax.tree_util.tree_unflatten(
            computation.output_treedef, results[: computation.num_output_leaves]
        )
        final_state = jax.tree_util.tree_unflatten(
            computation.state_treedef, results[computation.num_output_leaves :]
        )
        # A function without a threaded solve returns no state, as `None`.
        if isinstance(final_state, NoSolverState):
            final_state = None

        if keep_state:
            return output, final_state
        if final_state is not None:
            final_state.release()
        return output

    return cast(_WrappedFunction[_OutputT], stateful_function)
