"""Tests for `conditional_update` in `splineax._solvers._control_flow`."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import lineax as lx
import pytest
from jax.experimental.sparse import BCOO

import splineax as splx
from splineax._solvers._control_flow import (
    conditional_update,
    select_pytree,
    skip_unless,
)

from ..conftest import RIGHT_HAND_SIDE, SQUARE_MATRIX
from .conftest import (
    EXPECTED_SOLUTION,
    create_shared_pattern_operators,
)


def test_conditional_update_selects_the_state_at_runtime(
    solver: splx.SparseLinearSolver,
) -> None:
    """`conditional_update` selects a state at run time.

    Under `jit`, a traced predicate picks the updated state or the old state. One
    compiled function covers both outcomes. With `True`, the solve matches the solution
    for the second operator. With `False`, it matches `EXPECTED_SOLUTION`.
    """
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
    """`conditional_update` stays a `cond` under `vmap`.

    A batched predicate does not turn the `cond` into a select. A select would run the
    update at every index of the batch dimension, even when no index asks for it. The
    test checks that the jaxpr of the `vmap` contains the `cond` primitive.
    """
    first, second = create_shared_pattern_operators()
    state = solver.init(first, {})

    def update(refactor: jax.Array) -> object:
        return conditional_update(solver.update, state, second, {}, refactor)

    batched = jax.make_jaxpr(jax.vmap(update))(jnp.array([True, False]))
    state.release()

    assert "cond" in {eqn.primitive.name for eqn in batched.jaxpr.eqns}


def test_conditional_update_rejects_a_new_sparsity_pattern_under_jit(
    solver: splx.SparseLinearSolver,
) -> None:
    """`conditional_update` rejects a new sparsity pattern under `jit`.

    A traced predicate selects between the old state and the updated state, so both
    states need the same sparsity pattern. The test traces `conditional_update` with an
    operator that has another pattern. The call raises a `ValueError` that mentions the
    same sparsity pattern.
    """
    first, _ = create_shared_pattern_operators()
    state = solver.init(first, {})
    other = splx.BCOOLinearOperator(BCOO.fromdense(3.0 * jnp.eye(4)))

    @jax.jit
    def solve(refactor: jax.Array) -> object:
        return conditional_update(solver.update, state, other, {}, refactor)

    with pytest.raises(ValueError, match="same sparsity pattern"):
        solve(jnp.array(True))
    state.release()


def test_select_pytree_selects_each_array_leaf(enable_x64: None) -> None:
    """`select_pytree` selects each array leaf by a predicate.

    `select_pytree` returns the leaves of one of two pytrees, chosen by a predicate.
    Both pytrees have the same structure. A leaf that is not an array comes from
    `on_true`, because a predicate cannot select a value that is not an array.
    """
    on_true = (jnp.array([1.0, 2.0]), "true")
    on_false = (jnp.array([3.0, 4.0]), "false")

    selected_true = select_pytree(jnp.array(True), on_true, on_false)
    selected_false = select_pytree(jnp.array(False), on_true, on_false)

    assert jnp.array_equal(selected_true[0], on_true[0])
    assert jnp.array_equal(selected_false[0], on_false[0])
    assert selected_false[1] == "true"


def test_skip_unless_returns_zeros_when_the_predicate_is_false(
    enable_x64: None,
) -> None:
    """`skip_unless` returns zeros when the predicate is false.

    If the predicate is true, `skip_unless` returns the result of `run`. If the
    predicate is false, the zeros have the structure of that result. The result in the
    test contains a float array and an integer.
    """
    calls: list[int] = []

    def run() -> tuple[jax.Array, jax.Array]:
        calls.append(1)
        return jnp.array([1.0, 2.0]), jnp.array(5)

    ran = skip_unless(jnp.array(True), run)
    skipped = jax.jit(lambda predicate: skip_unless(predicate, run))(jnp.array(False))

    assert jnp.array_equal(ran[0], jnp.array([1.0, 2.0]))
    assert int(ran[1]) == 5
    assert jnp.array_equal(skipped[0], jnp.zeros(2))
    assert int(skipped[1]) == 0


def test_skip_unless_masks_each_index_under_vmap(enable_x64: None) -> None:
    """`skip_unless` masks each index under `vmap`.

    The test maps the predicates `True` and `False`. The result at the index with the
    true predicate is the result of `run`. The result at the other index is zeros.
    """

    def run() -> tuple[jax.Array, jax.Array]:
        return jnp.array([1.0, 2.0]), jnp.array(5)

    values, counts = jax.vmap(lambda predicate: skip_unless(predicate, run))(
        jnp.array([True, False])
    )

    assert jnp.array_equal(values, jnp.array([[1.0, 2.0], [0.0, 0.0]]))
    assert jnp.array_equal(counts, jnp.array([5, 0]))
