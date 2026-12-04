"""Tests for `conditional_update` in `splineax.solvers._control_flow`."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import lineax as lx

import splineax as splx
from splineax.solvers._control_flow import conditional_update
from tests.unit.conftest import RIGHT_HAND_SIDE, SQUARE_MATRIX
from tests.unit.solvers.conftest import (
    EXPECTED_SOLUTION,
    create_shared_pattern_operators,
)


def test_conditional_update_selects_the_state_at_runtime(
    solver: splx.SparseLinearSolver,
) -> None:
    """Under `jit` a traced predicate picks between the updated state and the old one,
    so one compiled function covers both outcomes."""
    first, second = create_shared_pattern_operators()
    state = solver.init(first, {})

    @jax.jit
    def solve(refactor: jax.Array) -> jax.Array:
        updated = conditional_update(solver.update, state, second, {}, refactor)
        return lx.linear_solve(
            second, RIGHT_HAND_SIDE, solver=solver, state=updated
        ).value

    refactored = solve(jnp.array(True))
    kept = solve(jnp.array(False))
    state.release()

    new_expected = jnp.linalg.solve(2.0 * SQUARE_MATRIX, RIGHT_HAND_SIDE)
    assert jnp.allclose(refactored, new_expected, atol=1e-5)
    assert jnp.allclose(kept, EXPECTED_SOLUTION, atol=1e-5)


def test_conditional_update_keeps_its_branch_under_vmap(
    solver: splx.SparseLinearSolver,
) -> None:
    """A batched predicate stays a `cond` under `vmap` instead of becoming a select.

    A select would run the update at every index of the batch dimension, even when no
    index asks for it.
    """
    first, second = create_shared_pattern_operators()
    state = solver.init(first, {})

    def update(refactor: jax.Array) -> object:
        return conditional_update(solver.update, state, second, {}, refactor)

    batched = jax.make_jaxpr(jax.vmap(update))(jnp.array([True, False]))
    state.release()

    assert "cond" in {eqn.primitive.name for eqn in batched.jaxpr.eqns}
