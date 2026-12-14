"""Contains control flow functions that the solvers use for run-time decisions.

A solver decides at run time whether it refactorizes, so the decision is a traced
boolean. The functions in this module run a computation, or select a result, by that
boolean. Under `jax.vmap`, `jax.lax.cond` with a batched predicate runs both branches at
each batch index. `conditional_update` and `skip_unless` reduce the predicate over the
batch, so that the branch that is not taken does not run.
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

from splineax._profiling import record_operation
from splineax._typing import SolverOptions

__all__ = ["conditional_update", "select_pytree", "skip_unless"]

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
    """Return the result that `update` returns if the traced `refactor` is true, and
    `state` otherwise.

    `update` runs in a `jax.lax.cond`, so it does not run when `refactor` is false. Both
    branches must return the same pytree structure. This is the case when `operator` has
    the same sparsity pattern as the operator in `state`. The outcome is recorded in one
    profile record outside the `jax.lax.cond`.

    Under `jax.vmap`, `refactor` is reduced with a logical or over the batch dimension.
    Thus if `refactor` is true at one batch index, `update` runs for the whole batch.
    This costs no more than the `jax.lax.select` that `jax.vmap` creates from a
    `jax.lax.cond` with a batched predicate.
    """
    refactor = eqxi.unvmap_any(refactor)
    # The fields that are not arrays, such as the shape, cannot be returned by
    # `jax.lax.cond`. They are taken from the updated state. They are equal to the
    # fields that `state` has, because the sparsity patterns are equal.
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
    """Return `on_true` if the traced `predicate` is true, and `on_false` otherwise.

    The selection is made for each leaf with `jnp.where`, so both pytrees must have the
    same structure. The leaves that are not arrays are taken from `on_true`, because a
    value that is not an array cannot depend on a traced predicate.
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
    """Return the result that `run` returns if the traced `predicate` is true, and zeros
    with the same structure otherwise.

    Under `jax.vmap`, `predicate` is reduced with a logical or over the batch dimension,
    like in `conditional_update`. Thus `run` runs for the whole batch if `predicate` is
    true at one batch index. The result at each batch index where `predicate` is false
    is zeros.
    """

    shapes = jax.eval_shape(run)
    zeros = jtu.tree_map(lambda shape: jnp.zeros(shape.shape, shape.dtype), shapes)

    def run_masked() -> tuple[PyTree[Array], Integer[Array, ""]]:
        # The predicate in this branch has the same batch dimension as the predicate
        # outside the `jax.lax.cond`. Thus `jnp.where` selects the zeros at each batch
        # index where the predicate is false.
        return jtu.tree_map(
            lambda result, zero: jnp.where(predicate, result, zero),
            run(),
            zeros,
        )

    return jax.lax.cond(eqxi.unvmap_any(predicate), run_masked, lambda: zeros)
