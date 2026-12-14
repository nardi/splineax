"""Demonstrations for `splineax._solvers.direct.cudss._ordering`."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

import splineax as splx
from splineax import CuDSS
from splineax._solvers.direct.cudss._ordering import (
    create_ordering_witness,
    record_operation_keeping_structure,
    select_ordered_leaves,
)

from .....fake_cudss import FakeCuDSS
from ....conftest import RIGHT_HAND_SIDE
from ...conftest import create_shared_pattern_operators


def test_the_ordered_leaves_exclude_the_structure_arrays(fake_cudss: FakeCuDSS) -> None:
    """The ordered leaves exclude the structure arrays.

    `select_ordered_leaves` selects each array leaf of a token except `offsets` and
    `columns`. For the token of a state from `CuDSS.init`, the leaves `id` and `values`
    are selected and the CSR structure arrays are not. The filter keeps the structure
    arrays out of `entangle`, so they keep their buffers.
    """
    first, _ = create_shared_pattern_operators()
    state = CuDSS().init(first, {})
    state.release()
    selected = select_ordered_leaves(state.token)
    assert selected.id is True
    assert selected.values is True
    assert selected.offsets is False
    assert selected.columns is False


def test_a_record_without_a_profile_returns_the_carrier(fake_cudss: FakeCuDSS) -> None:
    """A record without a profile returns the carrier.

    Given no active profile, `record_operation_keeping_structure` returns the same token
    object that it receives. This is the behavior of `record_operation`, so the call
    costs nothing when no profile is active.
    """
    first, _ = create_shared_pattern_operators()
    state = CuDSS().init(first, {})
    state.release()
    assert record_operation_keeping_structure(state.token, "stub") is state.token


def test_a_record_keeps_the_structure_arrays(fake_cudss: FakeCuDSS) -> None:
    """A record keeps the structure arrays.

    Given an active profile, `record_operation_keeping_structure` writes one record with
    the operation `stub` and the solver `Stub`. The returned token has the same
    `offsets` and `columns` objects as the argument token.
    """
    first, _ = create_shared_pattern_operators()
    state = CuDSS().init(first, {})
    state.release()
    profile = splx.create_solve_profile()
    with profile:
        token = record_operation_keeping_structure(state.token, "stub", "Stub")
        jax.block_until_ready(token)
    assert [(record.operation, record.solver) for record in profile.records] == [
        ("stub", "Stub")
    ]
    assert token.offsets is state.token.offsets
    assert token.columns is state.token.columns


def test_an_ordering_witness_is_the_sum_of_the_values() -> None:
    """An ordering witness is the sum of the values.

    `create_ordering_witness` returns a scalar that depends on each value. For the
    values 1, 2 and 3, the scalar has the shape `()` and the value 6, which is the sum
    of the values.
    """
    witness = create_ordering_witness(jnp.array([1.0, 2.0, 3.0]))
    assert witness.shape == ()
    np.testing.assert_allclose(witness, 6.0)


def test_an_ordering_witness_has_no_batch_dimension() -> None:
    """An ordering witness has no batch dimension.

    Under `jax.vmap`, `create_ordering_witness` returns a scalar for the whole batch.
    The scalar depends on each element in the batch, so `out_axes=None` is valid. For
    the batch `[[1, 2], [3, 4]]`, the scalar is 10.
    """
    values = jnp.array([[1.0, 2.0], [3.0, 4.0]])
    witness = jax.vmap(create_ordering_witness, out_axes=None)(values)
    assert witness.shape == ()
    np.testing.assert_allclose(witness, 10.0)


def test_track_keeps_an_unbatched_state_unbatched_under_vmap(
    fake_cudss: FakeCuDSS,
) -> None:
    """`track` keeps an unbatched state unbatched under `jax.vmap`.

    A batched solution leaves the token of the tracked state unbatched. A real token
    with a batched `id` is a batch of factorizations. The next `update` of a state that
    was analyzed for one matrix would then fail in cuDSS. With `out_axes=None`,
    `jax.vmap` raises an error when the `id` is batched. The test maps `track` over two
    solutions and checks that the returned `id` equals the `id` of the state.
    """
    first, _ = create_shared_pattern_operators()
    state = CuDSS().init(first, {})
    solutions = jnp.stack([RIGHT_HAND_SIDE, 2.0 * RIGHT_HAND_SIDE])

    tracked_id = jax.vmap(
        lambda solution: state.track(solution).token.id, out_axes=None
    )(solutions)

    assert jnp.array_equal(tracked_id, state.token.id)
