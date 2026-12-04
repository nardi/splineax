"""Tests for the equation walk in `splineax.transform._interpreter`."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import lineax as lx
import pytest
from jax.experimental.sparse import BCOO

import splineax as splx
from tests.conftest import SparseSolverCase
from tests.unit.transform.conftest import (
    create_first_right_hand_side,
    create_fresh_system,
    create_loop_only_while_function,
    create_matrix,
    create_sparse_data,
)

pytestmark = pytest.mark.usefixtures("enable_x64")


@pytest.mark.cpu_only
def test_transform_leaves_a_jitted_function_unchanged() -> None:
    """Transforming a call of a jitted loop does not rewrite the loop the jit has
    cached, so calling the jitted function afterwards still gives the plain result."""
    tag = splx.create_sparsity_pattern_tag(BCOO.fromdense(create_matrix()))
    fn = create_loop_only_while_function(tag)
    jitted = jax.jit(fn)
    run = splx.thread_solver_state(lambda data, b: jitted(data, b))
    assert jnp.allclose(
        run(create_sparse_data(), create_first_right_hand_side()),
        fn(create_sparse_data(), create_first_right_hand_side()),
        atol=1e-8,
    )
    assert jnp.allclose(
        jitted(create_sparse_data(), create_first_right_hand_side()),
        fn(create_sparse_data(), create_first_right_hand_side()),
        atol=1e-8,
    )


def test_keeps_the_records_of_a_solve_that_the_filter_rejects(
    sparse_solver: SparseSolverCase,
) -> None:
    """A solve that the transform does not thread keeps the records of its `init`."""
    dense, tag = create_fresh_system(6)
    solver = sparse_solver.make_solver()
    indices = BCOO.fromdense(dense).indices

    def function(data: jax.Array, vector: jax.Array) -> jax.Array:
        operator = splx.BCOOLinearOperator(
            BCOO((data, indices), shape=dense.shape), tags=tag
        )
        return lx.linear_solve(operator, vector, solver).value

    run = splx.thread_solver_state(function, filter_solver=lambda solver: False)
    profile = splx.create_solve_profile()
    with profile:
        jax.block_until_ready(run(BCOO.fromdense(dense).data, jnp.ones(dense.shape[0])))
    operations = [record.operation for record in profile.records]
    assert operations.count("init") == 1
    assert operations.count("compute") == 1


@pytest.mark.cpu_only
def test_solve_inside_custom_linear_solve_raises() -> None:
    """A solve inside `jax.lax.custom_linear_solve` raises, since the transform cannot
    thread the state through that primitive."""
    indices = BCOO.fromdense(create_matrix()).indices
    tag = splx.create_sparsity_pattern_tag(BCOO.fromdense(create_matrix()))

    def function(data: jax.Array, right_hand_side: jax.Array) -> jax.Array:
        def solve_with_splineax(matvec, vector: jax.Array) -> jax.Array:
            operator = splx.BCOOLinearOperator(
                BCOO((data, indices), shape=(3, 3)), tags=tag
            )
            return lx.linear_solve(operator, vector, splx.KLU()).value

        return jax.lax.custom_linear_solve(
            lambda vector: create_matrix() @ vector,
            right_hand_side,
            solve=solve_with_splineax,
            transpose_solve=solve_with_splineax,
        )

    run = splx.thread_solver_state(function)
    with pytest.raises(NotImplementedError, match="custom_linear_solve"):
        run(create_sparse_data(), create_first_right_hand_side())
