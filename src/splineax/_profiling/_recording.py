"""Contains the functions that record solver operations into the active profile.

The solvers call these functions while JAX traces them. Each function adds a host
callback to the traced program only when a profile is active, so profiling costs nothing
when it is off.
"""

import contextlib
import dataclasses
import threading
from collections.abc import Callable, Iterator, Mapping
from typing import NamedTuple, TypeVar, cast

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.tree_util as jtu
import numpy as np
from entangle_jax import entangle
from jax.experimental import io_callback
from jaxtyping import Array, ArrayLike, Bool, PyTree

from splineax._profiling._context import find_active_profile, find_callback_profile
from splineax._profiling._record import ProfileFields, ProfileRecord, ProfileValue
from splineax._profiling._solve_profile import SolveProfile

__all__ = [
    "record_operation",
    "record_event",
    "EventRecord",
    "compute_scope",
    "hash_sparsity_pattern",
]

_COMPUTE_DEPTH = threading.local()
"""The `compute_scope` nesting depth on each thread."""


def hash_sparsity_pattern(tag: object | None) -> str | None:
    """Return a short hex digest that identifies a sparsity-pattern tag, or None when
    there is no tag.

    The digest is computed from the tag hash, so two operators that a solver treats as
    one pattern (equal tags) get the same digest. The digest is the same within a run,
    but it can change between runs.
    """
    if tag is None:
        return None
    return f"0x{hash(tag) & 0xFFFFF:05x}"


_CarrierT = TypeVar("_CarrierT", bound=PyTree)
"""The pytree that `record_operation` returns, in the type that the caller passed."""


@contextlib.contextmanager
def compute_scope(carrier: _CarrierT, after: PyTree = ()) -> Iterator[_CarrierT]:
    """Record the generic `compute` operation once, for the outermost of nested solvers.

    A solver that contains another solver, such as `HybridDirectIterative`, calls
    `compute` on the inner solver from its own `compute`. Only the outermost call
    records a `compute`, so one solve is one generic `compute`, and every
    solver-specific operation is nested under it. The block receives `carrier` entangled
    with the record, as `record_operation` returns it. Pass the solver state as `after`,
    so that the record fires after the state is ready.
    """
    depth = getattr(_COMPUTE_DEPTH, "depth", 0)
    if depth == 0:
        carrier = record_operation(carrier, "compute", after=after)
    _COMPUTE_DEPTH.depth = depth + 1
    try:
        yield carrier
    finally:
        _COMPUTE_DEPTH.depth = depth


@dataclasses.dataclass(eq=False)
class _RecordCallback:
    """The host callback that one `record_operation` call creates.

    The callback appends its records when it fires.

    `eq=False` keeps the identity hash, since the dict fields are unhashable.
    """

    operation: str
    """The operation name that the record has."""

    solver: str | None
    """The solver type for a solver-specific operation, or None for a generic one."""

    input_fields: dict[str, ProfileValue]
    """The input fields, known at trace time."""

    static_outputs: dict[str, ProfileValue]
    """The output fields known at trace time, used when `outputs_fn` is None."""

    outputs_fn: Callable[[ProfileFields], ProfileFields] | None
    """The function that builds the output fields from the converted runtime values, or
    None."""

    value_ndims: dict[str, int]
    """The number of dimensions that each runtime value has, without the dimensions that
    `jax.vmap` adds."""

    def __call__(
        self, token: np.ndarray, values: Mapping[str, np.ndarray]
    ) -> np.ndarray:
        """Append one record into the active profile for each batch element in the
        values.

        Under `jax.vmap` the callback receives the batched arrays and fires one time.
        The runtime values have the batch in their leading dimensions. A record without
        runtime values, or with unbatched ones, is appended one time, because the
        operation ran one time. The callback returns an array of zeros that has the same
        shape as `token`, as `jax.pure_callback` requires.
        """
        self.fire(values)
        return np.zeros(np.shape(token), dtype=np.int32)

    def fire(self, values: Mapping[str, np.ndarray]) -> None:
        """Append the records that one firing creates into the active profile, if there
        is one."""
        batch_shape = np.broadcast_shapes(
            (),
            *(
                np.shape(value)[: np.ndim(value) - self.value_ndims[key]]
                for key, value in values.items()
            ),
        )
        profile = find_callback_profile()
        if profile is not None:
            size = int(np.prod(batch_shape))
            elements = {
                key: np.broadcast_to(
                    value,
                    batch_shape
                    + np.shape(value)[np.ndim(value) - self.value_ndims[key] :],
                ).reshape(
                    (size,) + np.shape(value)[np.ndim(value) - self.value_ndims[key] :]
                )
                for key, value in values.items()
            }
            for index in range(size):
                self._append_element_record(
                    profile, {key: value[index] for key, value in elements.items()}
                )

    def _append_element_record(
        self, profile: SolveProfile, values: Mapping[str, np.ndarray]
    ) -> None:
        """Append the record that describes one batch element into `profile`.

        A `__cond__` value gates the record and is not a record field.
        """
        if "__cond__" in values and not values["__cond__"]:
            return
        merged = {
            key: _to_python(value) for key, value in values.items() if key != "__cond__"
        }
        if self.outputs_fn is not None:
            merged.update(self.outputs_fn(merged))
        else:
            merged.update(self.static_outputs)
        profile.append_record(
            ProfileRecord(
                operation=self.operation,
                solver=self.solver,
                inputs=self.input_fields,
                outputs=merged,
            )
        )


def _to_python(value: np.ndarray) -> ProfileValue:
    """Convert a runtime array that the callback receives into a Python scalar, or into
    a list if it has more than one element."""
    array = np.asarray(value)
    if array.size == 1:
        return array.reshape(()).item()
    return array.tolist()


def _input_fields(
    inputs: ProfileFields | Callable[[], ProfileFields] | None,
) -> dict[str, ProfileValue]:
    """Return the input fields that a record has, calling `inputs` if it is a function."""
    if inputs is None:
        return {}
    # A `Mapping` could itself implement `__call__`, so the type check comes first.
    if isinstance(inputs, Mapping):
        return dict(cast(ProfileFields, inputs))
    return dict(inputs())


class EventRecord(NamedTuple):
    """The fields that `record_event` writes for one record."""

    operation: str
    """The operation name that the record has."""

    solver: str | None = None
    """The solver type for a solver-specific operation, or None for a generic one."""

    inputs: ProfileFields | Callable[[], ProfileFields] | None = None
    """The input fields, or a function that returns them when a profile is active."""

    outputs: ProfileFields | None = None
    """The output fields."""


def record_event(*events: EventRecord) -> None:
    """Record operations as side effects.

    The records are written by one unordered `jax.experimental.io_callback`, in the same
    order as `events`. They are written each time the traced program runs, also when no
    result depends on the operation. Their order relative to other records is not
    defined, and under `jax.vmap` each of them is written once. Use this function when
    an operation returns no JAX arrays for `record_operation` to entangle with.
    """
    if find_active_profile() is None:
        return
    callbacks = [
        _RecordCallback(
            operation=event.operation,
            solver=event.solver,
            input_fields=_input_fields(event.inputs),
            static_outputs=dict(event.outputs or {}),
            outputs_fn=None,
            value_ndims={},
        )
        for event in events
    ]

    def fire_all() -> None:
        for callback in callbacks:
            callback.fire({})

    io_callback(fire_all, None, ordered=False)


def record_operation(
    carrier: _CarrierT,
    operation: str,
    solver: str | None = None,
    *,
    inputs: ProfileFields | Callable[[], ProfileFields] | None = None,
    outputs: ProfileFields | Callable[[ProfileFields], ProfileFields] | None = None,
    dynamic: Mapping[str, ArrayLike] | None = None,
    condition: Bool[Array, ""] | None = None,
    after: PyTree = (),
) -> _CarrierT:
    """Record one operation, and return `carrier` ordered after the record.

    The record is written by a pure `jax.pure_callback`. Its token is entangled with the
    arrays in `carrier`, so the callback fires after the operations that produce
    `carrier`. The returned `carrier` is entangled with the callback, so the operations
    that consume the returned value run after the callback. Pass the arrays that the
    operation reads to record when the operation starts. Pass the arrays that the
    operation returns to record when it ends. When XLA removes the operation, the record
    is removed as well. Only the arrays in `carrier` are entangled and the other leaves
    are returned as they are.

    `solver` is None for a generic operation, or the solver type for a solver-specific
    one. `inputs` and `outputs` are fields known at profile time. `dynamic` contains
    runtime output arrays (rcond, residual norms, step, ...) that are read on the host
    and merged into the outputs. `inputs` may be a callable, evaluated only when a
    profile is active, so a caller can defer work (like reading index arrays) that would
    otherwise cost something when profiling is off. `outputs` may also be a callable
    taking the converted dynamic values, so fields that depend on a runtime branch (like
    a `reason` chosen by a `lax.cond`) can be built on the host, keeping the callback
    outside the cond.

    The arrays in `after` order the record in the same way as the arrays in `carrier`,
    but the function does not return them. Use it for values that the record must follow
    and that the caller does not pass on.

    `condition` is an optional runtime boolean. The record is appended only if it is
    true. Thus an operation that runs only for some values, such as an iterative
    refinement step, is recorded only when it runs, and the callback is not in a
    `lax.cond`.

    Under `jax.vmap`, the callback fires one time and appends one record for each batch
    element. With no profile active this returns `carrier` before it adds a callback, so
    the traced program does not change and profiling costs nothing when it is off. Which
    profile a firing appends into is decided when it fires, by looking up the active
    profile inside the callback, so a call to an already-compiled function made outside
    any `with` block records nothing.
    """
    if find_active_profile() is None:
        return carrier
    arrays, others = eqx.partition(carrier, eqx.is_array)
    leaves = jtu.tree_leaves(arrays)
    if not leaves:
        return carrier
    witnesses = leaves + jtu.tree_leaves(eqx.filter(after, eqx.is_array))
    input_fields = _input_fields(inputs)
    # Split `outputs` into its two forms before the callback is built, so
    # `_RecordCallback` has each in a field of its own type. Checked against `Mapping`
    # rather than `callable`, since a `Mapping` could itself implement `__call__` and
    # `callable` alone would not rule that branch out.
    if outputs is None or isinstance(outputs, Mapping):
        outputs_fn = None
        static_outputs = dict(outputs or {})
    else:
        outputs_fn = outputs
        static_outputs = {}
    dynamic_values = {
        key: jnp.asarray(jax.lax.stop_gradient(value))
        for key, value in (dynamic or {}).items()
    }
    if condition is not None:
        dynamic_values["__cond__"] = jnp.asarray(jax.lax.stop_gradient(condition))
    callback = _RecordCallback(
        operation=operation,
        solver=solver,
        input_fields=input_fields,
        static_outputs=static_outputs,
        outputs_fn=outputs_fn,
        value_ndims={key: value.ndim for key, value in dynamic_values.items()},
    )
    # A witness only orders the callback and has no gradient. The callback is pure, so
    # when XLA removes the operation, the record is removed as well.
    token = entangle(jnp.zeros((), jnp.int32), *map(jax.lax.stop_gradient, witnesses))
    witness = jax.pure_callback(
        callback,
        jax.ShapeDtypeStruct((), jnp.int32),
        token,
        dynamic_values,
        vmap_method="expand_dims",
    )
    return eqx.combine(
        jtu.tree_map(lambda leaf: _entangle_unbatched(leaf, witness), arrays), others
    )


@jax.custom_batching.custom_vmap
def _entangle_unbatched(payload: Array, witness: Array) -> Array:
    """Return `payload` entangled with `witness`.

    Under `jax.vmap`, the result is batched only when `payload` is batched. A batched
    `witness` does not batch an unbatched `payload`, so an operation that has no
    batching rule, such as `klujax.analyze` on the matrix indices, still runs one time.
    """
    return entangle(payload, witness)


@_entangle_unbatched.def_vmap
def _entangle_unbatched_vmap(
    axis_size: int, in_batched: list[bool], payload: Array, witness: Array
) -> tuple[Array, bool]:
    """Entangle `payload` with the whole batched `witness` and keep its batching."""
    del axis_size
    return _entangle_unbatched(payload, witness), in_batched[0]
