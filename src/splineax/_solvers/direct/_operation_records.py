"""Contains functions that record a direct solver's `init` and `update` operations.

The functions are in a shared module, so that a solve profile shows the same fields for
each direct solver.
"""

from collections.abc import Callable, Mapping
from typing import Protocol, TypeVar

from lineax import AbstractLinearOperator

from splineax._operators import (
    ContentSparsityPatternTag,
    PatternSource,
    find_sparsity_pattern_tag,
    read_concrete_sparsity_pattern,
)
from splineax._profiling import (
    ProfileFields,
    ProfileValue,
    hash_sparsity_pattern,
    record_operation,
)

__all__ = [
    "collect_profile_inputs",
    "record_init",
    "record_unchanged_update",
    "record_reused_update",
    "record_rebuilt_update",
]


def collect_profile_inputs(
    pattern: PatternSource | ContentSparsityPatternTag | AbstractLinearOperator,
    tag: object | None,
    shape: tuple[int, ...] | None = None,
) -> dict[str, ProfileValue]:
    """Return the `shape`, `nse` and `sparsity_hash` inputs for a profile record.

    `nse` is None if the indices are traced. `sparsity_hash` is the hash that
    `hash_sparsity_pattern` returns for `tag`. Call this function only while a profile
    is active, because it reads the index array.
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
    """A function that records an operation that each solver has, such as
    `record_operation`.

    `CuDSS` passes its own function, which does not pass the CSR structure arrays in its
    token to `entangle` (see `cudss/_ordering.py`). The other direct solvers pass
    `record_operation`.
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
    """Record the `init` operation that a direct solver runs for `operator`."""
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
    """Record an `update` that returns the state unchanged, because it received the
    operator that the state has."""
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
    """Record an `update` that keeps the symbolic analysis that the state has."""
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
    """Record an `update` that analyzes `operator` again, with `reason` in the record.

    The analysis that follows is recorded under this `update`, and not as an `init`.
    """
    return record(
        carrier,
        "update",
        inputs=lambda: collect_profile_inputs(operator, tag, shape),
        outputs={"outcome": "rebuilt", "reason": reason},
    )
