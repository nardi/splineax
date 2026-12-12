"""Contains `thread_solver_state`, the public function in the transform.

Each threaded solve calls `splineax.linear_solve`, so it has the same result as a call
that you write with the solver state. The function that `thread_solver_state` returns
either returns the final solver state or releases it, see `return_final_state`.

A solve inside a `lax.scan` or `lax.while_loop` is threaded through the loop carry. If
no solver state exists before the loop, the first iteration is unrolled to create it. A
solve inside a `lax.cond` is threaded through the branches, and needs a solver state
from an earlier solve. A `jax.checkpoint` that contains a solve is kept. A function with
a `custom_jvp` or `custom_vjp` that contains a solve is created again, so that its
derivative rules take and return the solver state.
"""

from collections.abc import Callable
from typing import Any, Protocol, TypeVar, cast, overload

import equinox as eqx
import jax
import jax.core
from jaxtyping import PyTree

from splineax._solvers import StatefulSolver
from splineax._transform._equations import SolverFilter
from splineax._transform._solver_state import NoSolverState
from splineax._transform._staging import StagingCache

__all__ = ["thread_solver_state"]

_OutputT = TypeVar("_OutputT")
"""The type that the wrapped function returns."""


class _WrappedFunction(Protocol[_OutputT]):
    """The function that `thread_solver_state` returns.

    It takes the same arguments as the wrapped function and a `state` keyword argument
    for an initial solver state. It returns the output and the final state, or the
    output alone (see `return_final_state`). The arguments are typed as `Any`, because
    PEP 612 cannot add the `state` keyword argument to a `ParamSpec`. Without a `state`,
    the return type depends on `return_final_state`, so it is `Any`.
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
    """Return a function that threads a solver state through the `lineax.linear_solve`
    calls in `fn`.

    The returned function takes the same arguments as `fn` and a `state` keyword
    argument for an initial solver state. The default `state` is `None`, and then the
    first solve calls `init`. A function that already has a `state` argument cannot be
    transformed.

    The arguments can be pytrees with leaves that have any type. A leaf that is a JAX
    array, a NumPy array or a Python scalar is a traced input to the staged jaxpr. Each
    other leaf, such as a sparsity pattern tag, a string or a callable, is static. The
    staged jaxpr is cached for each combination of static leaves, so a new static value
    causes a new trace of `fn`.

    **Arguments:**

    - `fn`: the function to transform, which calls `lineax.linear_solve`.
    - `filter_solver`: the filter that selects the solves to thread, as a solver class
        that is matched with `isinstance` or as a predicate that returns a boolean. The
        default `StatefulSolver` selects only the solvers with the stateful API, so a
        solve with `lineax.LU()` is not changed.
    - `return_final_state`: if true, the returned function returns `(output,
        final_state)`. If false, it returns the output alone and releases the threaded
        state. The default is true if a `state` is passed to the call, and false
        otherwise.

    **Returns:**

    A function that takes the same arguments as `fn` and a `state` keyword argument. It
    returns the output that `fn` returns, or the output and the final solver state if
    `return_final_state` is true.
    """
    staging_cache = StagingCache(fn, filter_solver)

    def stateful_function(*args: Any, state: PyTree = None, **kwargs: Any) -> Any:
        """Call `fn` with the solver state threaded through its solves, with the staged
        jaxpr from the cache."""
        keep_state = (
            state is not None if return_final_state is None else return_final_state
        )
        initial_state = NoSolverState() if state is None else state

        # Only an array-like leaf can be an input to a jaxpr. Each other leaf is static.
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
        # A function without a threaded solve returns the state `None`.
        if isinstance(final_state, NoSolverState):
            final_state = None

        if keep_state:
            return output, final_state
        if final_state is not None:
            final_state.release()
        return output

    return cast(_WrappedFunction[_OutputT], stateful_function)
