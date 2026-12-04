"""The execution order of the cuDSS phases under profiling and `track`.

`entangle` orders a cuDSS phase after another operation, but an eager `entangle`
copies its payload. The functions here keep the CSR structure arrays of a token out of
`entangle`, and keep the token unbatched under `jax.vmap`.
"""

from collections.abc import Callable, Mapping
from typing import Protocol, TypeVar, runtime_checkable

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.tree_util as jtu
from jaxtyping import Array, ArrayLike, Integer, PyTree, Shaped

from splineax.profiling._context import profiling_active
from splineax.profiling._record import ProfileFields
from splineax.profiling._recording import record_operation


@runtime_checkable
class StructuredToken(Protocol):
    """A cuDSS token that holds the CSR structure arrays that `analyze` received."""

    offsets: Integer[Array, " n+1"]
    columns: Integer[Array, " nse"]


def select_ordered_leaves(tree: PyTree) -> PyTree[bool]:
    """The `eqx.partition` filter that selects the array leaves of `tree` to entangle.

    It selects every array leaf except the `offsets` and `columns` of a cuDSS token.
    Under the COLAMD reorderings, the numeric phases of cuDSS read the structure buffers
    that `analyze` received, even when a later phase receives other buffers. An eager
    `entangle` returns its payload in a new buffer. When a token holds only that copy,
    JAX frees the original buffer, and cuDSS then reads freed device memory. The order
    of the operations is kept, because every cuDSS phase takes the token `id`, which is
    still entangled.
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
    """Call `record_operation`, but do not entangle the CSR structure of a cuDSS token.

    The structure arrays of each token in `carrier` are returned unchanged, so they keep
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
    """Return a scalar that depends on every element of `value`.

    The scalar is a witness for `entangle`. Under `jax.vmap`, it stays unbatched and
    depends on every element of the batch. `entangle` batches its payload when its
    witness is batched. A token with a batched `id` is a batch of factorizations, and
    the cuDSS phases fail when the analysis was made for one matrix. This function lets
    a state that a batched solution orders keep its unbatched token.
    """
    return jnp.sum(value)


@create_ordering_witness.def_vmap
def batch_ordering_witness(
    axis_size: int, in_batched: list[bool], value: Shaped[Array, "..."]
) -> tuple[Shaped[Array, ""], bool]:
    del axis_size, in_batched
    return jnp.sum(value), False
