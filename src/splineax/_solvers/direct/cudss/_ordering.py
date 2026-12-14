"""Contains the functions that order the cuDSS phases after other operations, for
profiling and `track`.

cuDSS stores a reference to the CSR structure arrays that `analyze` received. Under the
COLAMD reorderings, the refactorization reads these arrays, so they must stay the same
arrays in device memory. An eager `entangle` copies its payload to a new array. Thus the
functions in this module pass each array in a cuDSS token to `entangle`, except the CSR
structure arrays. They also keep the token without a batch dimension under `jax.vmap`.
"""

from collections.abc import Callable, Mapping
from typing import Protocol, TypeVar, runtime_checkable

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.tree_util as jtu
from jaxtyping import Array, ArrayLike, Integer, PyTree, Shaped

from splineax._profiling import ProfileFields, profiling_active, record_operation

__all__ = [
    "select_ordered_leaves",
    "record_operation_keeping_structure",
    "create_ordering_witness",
]


@runtime_checkable
class StructuredToken(Protocol):
    """A cuDSS token that contains the CSR structure arrays that `analyze` received."""

    offsets: Integer[Array, " n+1"]
    columns: Integer[Array, " nse"]


def select_ordered_leaves(tree: PyTree) -> PyTree[bool]:
    """Return the `eqx.partition` filter that selects the array leaves in `tree` for
    `entangle`.

    The filter selects each array leaf except the `offsets` and `columns` in a cuDSS
    token. If a token contained only the copies from `entangle`, JAX would free the
    original arrays, and cuDSS would read freed device memory. The operations keep their
    order, because each cuDSS phase reads the token `id`, which is passed to `entangle`.
    """

    def node_filter(node: object) -> PyTree[bool]:
        if isinstance(node, StructuredToken):
            return eqx.tree_at(
                lambda token: (token.offsets, token.columns),
                jtu.tree_map(eqx.is_array, node),
                (False, False),
            )
        return eqx.is_array(node)

    return jtu.tree_map(
        node_filter, tree, is_leaf=lambda node: isinstance(node, StructuredToken)
    )


CarrierT = TypeVar("CarrierT")
"""The pytree that `record_operation_keeping_structure` returns, in the type that the
caller passed."""


def record_operation_keeping_structure(
    carrier: CarrierT,
    operation: str,
    solver: str | None = None,
    *,
    inputs: ProfileFields | Callable[[], ProfileFields] | None = None,
    outputs: ProfileFields | Callable[[ProfileFields], ProfileFields] | None = None,
    dynamic: Mapping[str, ArrayLike] | None = None,
) -> CarrierT:
    """Call `record_operation`, but do not pass the CSR structure arrays in a cuDSS
    token to `entangle`.

    Each token in `carrier` is returned with unchanged structure arrays, so they keep
    their buffers. See `select_ordered_leaves` for the reason. The other arguments are
    passed to `record_operation` unchanged.
    """
    if not profiling_active():
        # `record_operation` returns `carrier` itself when no profile is active, and so
        # does this function.
        return carrier
    ordered, structure = eqx.partition(carrier, select_ordered_leaves(carrier))
    ordered = record_operation(
        ordered, operation, solver, inputs=inputs, outputs=outputs, dynamic=dynamic
    )
    return eqx.combine(ordered, structure)


@jax.custom_batching.custom_vmap
def create_ordering_witness(value: Shaped[Array, "..."]) -> Shaped[Array, ""]:
    """Return a scalar that depends on each element in `value`, for use as the
    `entangle` witness.

    Under `jax.vmap`, the scalar has no batch dimension and depends on each element in
    the batch. `entangle` adds a batch dimension to its payload if its witness has one.
    A token with a batched `id` is a batch of factorizations, and the cuDSS phases fail
    for it if the analysis was made for one matrix. Thus a state that is tracked onto a
    batched solution keeps a token without a batch dimension.
    """
    return jnp.sum(value)


@create_ordering_witness.def_vmap
def batch_ordering_witness(
    axis_size: int, in_batched: list[bool], value: Shaped[Array, "..."]
) -> tuple[Shaped[Array, ""], bool]:
    del axis_size, in_batched
    return jnp.sum(value), False
