"""Updates and selections that run only where a traced predicate is true.

A solver decides at run time whether it refactorizes, so the decision is a traced
boolean. The functions here run a computation, or select a result, by that boolean.
`conditional_update` keeps a batched predicate a branch under `jax.vmap`, so it does not
run the update at every batch index. The module is about these conditional updates and
not about control flow in general.
"""

from collections.abc import Callable
from typing import TypeVar

import equinox as eqx
import equinox.internal as eqxi
import jax
import jax.numpy as jnp
import jax.tree_util as jtu
import numpy as np
from jaxtyping import Array, Bool, Integer, PyTree
from lineax import AbstractLinearOperator

from splineax._typing import SolverOptions
from splineax.profiling._recording import record_operation

_StateT = TypeVar("_StateT")
_TreeT = TypeVar("_TreeT")


def conditional_update(
    update: Callable[
        [_StateT, AbstractLinearOperator, SolverOptions],
        _StateT,
    ],
    state: _StateT,
    operator: AbstractLinearOperator,
    options: SolverOptions,
    refactor: Bool[Array, ""],
) -> _StateT:
    """Run `update` only where the traced `refactor` is true, and keep `state`
    elsewhere.

    The cond covers the whole `update`, so the factorization work is skipped at runtime
    when `refactor` is false. Both branches must return one pytree structure, which
    holds when `operator` shares the sparsity pattern of the operator in `state`. One
    record outside the branch carries the outcome.

    Under `vmap` the predicate is reduced with any across the batch dimension, so the
    cond stays a branch instead of becoming a select that runs `update` at every index.
    A refactor needed at one index will then refresh the state for the whole batch,
    which costs no more than that select would.
    """
    refactor = eqxi.unvmap_any(refactor)
    # Static fields, such as the shape, are not arrays. They come from the refreshed
    # state and must equal the ones in `state`, which the matching pattern guarantees.
    static_parts: list[_StateT] = []

    def refresh() -> _StateT:
        refreshed = update(state, operator, options)
        dynamic, static = eqx.partition(refreshed, eqx.is_array)
        static_parts.append(static)
        return dynamic

    def keep() -> _StateT:
        return eqx.filter(state, eqx.is_array)

    try:
        dynamic = jax.lax.cond(refactor, refresh, keep)
    except TypeError as error:
        raise ValueError(
            "A traced `refactor` requires an operator with the same sparsity pattern "
            "as the operator in the state."
        ) from error
    dynamic = record_operation(
        dynamic,
        "update",
        dynamic={"refactored": refactor},
        outputs=lambda values: {
            "outcome": "reused" if values["refactored"] else "noop",
            "reason": "Refactor requested"
            if values["refactored"]
            else "Existing factorization kept",
        },
    )
    return eqx.combine(dynamic, static_parts[0])


def select_pytree(
    predicate: Bool[Array, ""], on_true: _TreeT, on_false: _TreeT
) -> _TreeT:
    """Choose `on_true` or `on_false` leaf by leaf, where `predicate` is a traced
    boolean.

    Both pytrees must share one structure. Leaves that are not arrays are taken from
    `on_true`, since a static value cannot depend on a traced predicate.
    """

    def select_leaf(true_leaf: object, false_leaf: object) -> object:
        match true_leaf, false_leaf:
            case ((jax.Array() | np.ndarray()), (jax.Array() | np.ndarray())):
                return jnp.where(predicate, true_leaf, false_leaf)
            case _:
                return true_leaf

    return jtu.tree_map(select_leaf, on_true, on_false)


def skip_unless(
    predicate: Bool[Array, ""],
    run: Callable[[], tuple[PyTree[Array], Integer[Array, ""]]],
) -> tuple[PyTree[Array], Integer[Array, ""]]:
    """Run `run` only where `predicate` is true, and return zeros elsewhere.

    The branch that does not run returns zeros of the same structure.

    Under `vmap` the predicate is reduced with any across the batch dimension, so the
    cond stays a branch instead of becoming a select that runs `run` at every index. An
    index where the predicate is false still gets zeros, as `run_masked` replaces its
    output.
    """

    shapes = jax.eval_shape(run)
    zeros = jtu.tree_map(lambda shape: jnp.zeros(shape.shape, shape.dtype), shapes)

    def run_masked() -> tuple[PyTree[Array], Integer[Array, ""]]:
        # The predicate is batched here when it is batched outside the cond, so the
        # select below applies at each index of the batch dimension.
        return jtu.tree_map(
            lambda result, zero: jnp.where(predicate, result, zero),
            run(),
            zeros,
        )

    return jax.lax.cond(eqxi.unvmap_any(predicate), run_masked, lambda: zeros)
