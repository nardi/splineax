"""Records of the operations of the direct solvers for a solve profile.

Each direct solver records its `init`, `update` and factorization steps with the same
inputs. They are collected here, so that a profile shows the same fields for each
solver.
"""

from collections.abc import Callable, Mapping
from typing import Protocol, TypeVar

from lineax import AbstractLinearOperator

from splineax.operators._sparsity_pattern_tags import (
    ContentSparsityPatternTag,
    find_sparsity_pattern_tag,
)
from splineax.operators._sparsity_patterns import (
    PatternSource,
    read_concrete_sparsity_pattern,
)
from splineax.profiling._record import ProfileFields, ProfileValue
from splineax.profiling._recording import hash_sparsity_pattern, record_operation


def collect_profile_inputs(
    pattern: PatternSource | ContentSparsityPatternTag | AbstractLinearOperator,
    tag: object | None,
    shape: tuple[int, ...] | None = None,
) -> dict[str, ProfileValue]:
    """Build the `shape`/`nse`/`sparsity_hash` inputs a solve profile records for an
    operation.

    Reads the pattern's concrete indices (None under `jit`) for `nse`, and hashes `tag`
    for `sparsity_hash`. Meant to be called lazily (only when a profile is active),
    since reading the index array is not free.
    """
    indices, index_shape = read_concrete_sparsity_pattern(pattern)
    nse = None if indices is None else int(indices.shape[0])
    return {
        "shape": shape if shape is not None else index_shape,
        "nse": nse,
        "sparsity_hash": hash_sparsity_pattern(tag),
    }


CarrierT = TypeVar("CarrierT")
"""The pytree that a record function returns, in the type that the caller passed."""


class OperationRecorder(Protocol):
    """A function that records a generic operation, such as `record_operation`.

    CuDSS passes its own function, which does not order the structure arrays of its
    token. The other direct solvers pass `record_operation`.
    """

    def __call__(
        self,
        carrier: CarrierT,
        operation: str,
        *,
        inputs: Callable[[], ProfileFields],
        outputs: Mapping[str, str] | None = None,
    ) -> CarrierT: ...


def record_init(
    carrier: CarrierT,
    operator: AbstractLinearOperator,
    record: OperationRecorder = record_operation,
) -> CarrierT:
    """Record the `init` of a direct solver for `operator`."""
    return record(
        carrier,
        "init",
        inputs=lambda: collect_profile_inputs(
            operator,
            find_sparsity_pattern_tag(operator),
            (operator.out_size(), operator.in_size()),
        ),
    )


def record_unchanged_update(
    carrier: CarrierT,
    operator: AbstractLinearOperator,
    shape: tuple[int, ...] | None,
    record: OperationRecorder = record_operation,
) -> CarrierT:
    """Record an `update` that received the operator of the state, and so does
    nothing."""
    return record(
        carrier,
        "update",
        inputs=lambda: collect_profile_inputs(
            operator, find_sparsity_pattern_tag(operator), shape
        ),
        outputs={"outcome": "noop", "reason": "Same operator"},
    )


def record_reused_update(
    carrier: CarrierT,
    operator: AbstractLinearOperator,
    tag: object | None,
    shape: tuple[int, ...] | None,
    record: OperationRecorder = record_operation,
) -> CarrierT:
    """Record an `update` that reuses the symbolic analysis of the state."""
    return record(
        carrier,
        "update",
        inputs=lambda: collect_profile_inputs(operator, tag, shape),
        outputs={"outcome": "reused", "reason": "Identical sparsity tag"},
    )


def record_rebuilt_update(
    carrier: CarrierT,
    operator: AbstractLinearOperator,
    tag: object | None,
    shape: tuple[int, ...] | None,
    reason: str,
    record: OperationRecorder = record_operation,
) -> CarrierT:
    """Record an `update` that analyzes `operator` again, for the given reason.

    The record is an `update` and not an `init`, so the profile attributes the analysis
    that follows to the update.
    """
    return record(
        carrier,
        "update",
        inputs=lambda: collect_profile_inputs(operator, tag, shape),
        outputs={"outcome": "rebuilt", "reason": reason},
    )
