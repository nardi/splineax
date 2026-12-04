"""Tests for the ordering witness in `splineax.solvers.direct.cudss._ordering`."""

from __future__ import annotations

import jax
import jax.numpy as jnp

from splineax import CuDSS
from tests.fake_cudss import FakeCuDSS
from tests.unit.conftest import RIGHT_HAND_SIDE
from tests.unit.solvers.conftest import create_shared_pattern_operators


def test_track_keeps_an_unbatched_state_unbatched_under_vmap(
    fake_cudss: FakeCuDSS,
) -> None:
    """A batched solution does not batch the token of the state that it is tracked into.

    A real token with a batched `id` is a batch of factorizations. The next `update` of
    a state that was analyzed for one matrix would then fail in cuDSS. `out_axes=None`
    makes `jax.vmap` raise an error when the `id` is batched.
    """
    first, _ = create_shared_pattern_operators()
    state = CuDSS().init(first, {})
    solutions = jnp.stack([RIGHT_HAND_SIDE, 2.0 * RIGHT_HAND_SIDE])

    tracked_id = jax.vmap(
        lambda solution: state.track(solution).token.id, out_axes=None
    )(solutions)

    assert jnp.array_equal(tracked_id, state.token.id)
