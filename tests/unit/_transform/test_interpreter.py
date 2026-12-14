"""Tests for the equation walk in `splineax._transform._interpreter`."""

from __future__ import annotations

import jax
import jax.core
import jax.numpy as jnp
import lineax as lx
import pytest
from jax import make_jaxpr
from jax.experimental.sparse import BCOO

import splineax as splx
from splineax._transform import thread_solver_state
from splineax._transform._interpreter import StateThreadingInterpreter
from splineax._transform._solver_state import NoSolverState, ThreadedSolverState

from ...conftest import SparseSolverCase
from .conftest import (
    create_first_right_hand_side,
    create_fresh_system,
    create_loop_only_while_function,
    create_matrix,
    create_sparse_data,
)

pytestmark = pytest.mark.usefixtures("enable_x64")


def test_interpreter_evaluates_a_jaxpr_without_a_solve_like_eval_jaxpr() -> None:
    """The interpreter matches `jax.core.eval_jaxpr` without a solve.

    For a jaxpr without a solve, `StateThreadingInterpreter` returns the same values as
    `jax.core.eval_jaxpr`. Such a jaxpr has nothing to thread, so the solver state stays
    `NoSolverState`.
    """
    closed = make_jaxpr(lambda x: jnp.sin(x) * 2.0)(jnp.arange(3.0))
    interpreter = StateThreadingInterpreter(
        ThreadedSolverState(splx.KLU, NoSolverState())
    )
    values = interpreter.interpret(closed.jaxpr, closed.consts, [jnp.arange(3.0)])
    expected = jax.core.eval_jaxpr(closed.jaxpr, closed.consts, jnp.arange(3.0))
    assert jnp.allclose(values[0], expected[0])
    assert interpreter.threaded_state.solver_state == NoSolverState()


@pytest.mark.cpu_only
def test_interpreter_threads_the_state_of_a_selected_solve() -> None:
    """The interpreter threads the state of a selected solve.

    The solve is in the body of a `while_loop` and has no solve before it. After the
    interpretation, the solver state of the interpreter is not `NoSolverState`. The
    output matches the plain function with a tolerance of 1e-8.
    """
    tag = splx.create_sparsity_pattern_tag(BCOO.fromdense(create_matrix()))
    function = create_loop_only_while_function(tag)
    closed = make_jaxpr(function)(create_sparse_data(), create_first_right_hand_side())
    interpreter = StateThreadingInterpreter(
        ThreadedSolverState(splx.KLU, NoSolverState())
    )
    values = interpreter.interpret(
        closed.jaxpr,
        closed.consts,
        [create_sparse_data(), create_first_right_hand_side()],
    )
    assert interpreter.threaded_state.solver_state != NoSolverState()
    assert jnp.allclose(
        values[0],
        function(create_sparse_data(), create_first_right_hand_side()),
        atol=1e-8,
    )


def test_create_child_interpreter_has_a_separate_solver_state() -> None:
    """A child interpreter has its own solver state.

    The `create_child` call returns an interpreter with the filter of its parent and the
    solver state that the call receives. A change to the state of the child does not
    change the state of the parent, which stays `NoSolverState`.
    """
    parent = StateThreadingInterpreter(ThreadedSolverState(splx.KLU, NoSolverState()))
    child = parent.create_child({"value": 1})
    assert child.threaded_state.solver_filter is splx.KLU
    assert child.threaded_state.solver_state == {"value": 1}
    assert parent.threaded_state.solver_state == NoSolverState()


@pytest.mark.cpu_only
def test_transform_leaves_a_jitted_function_unchanged() -> None:
    """A transform leaves a jitted function unchanged.

    The function that `thread_solver_state` transforms calls a jitted loop. Its result
    matches the plain function. A call of the jitted function afterwards also returns
    the plain result, so the transform does not change the cached loop.
    """
    tag = splx.create_sparsity_pattern_tag(BCOO.fromdense(create_matrix()))
    fn = create_loop_only_while_function(tag)
    jitted = jax.jit(fn)
    run = thread_solver_state(lambda data, b: jitted(data, b))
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
    """A solve that the filter rejects keeps its records.

    The function `thread_solver_state` receives a `filter_solver` that always returns
    false, so the transform does not thread the solve. Under an active profile, the
    operations `init` and `compute` each appear once.
    """
    dense, tag = create_fresh_system(6)
    solver = sparse_solver.make_solver()
    indices = BCOO.fromdense(dense).indices

    def function(data: jax.Array, vector: jax.Array) -> jax.Array:
        operator = splx.BCOOLinearOperator(
            BCOO((data, indices), shape=dense.shape), tags=tag
        )
        return lx.linear_solve(operator, vector, solver).value

    run = thread_solver_state(function, filter_solver=lambda solver: False)
    profile = splx.create_solve_profile()
    with profile:
        jax.block_until_ready(run(BCOO.fromdense(dense).data, jnp.ones(dense.shape[0])))
    operations = [record.operation for record in profile.records]
    assert operations.count("init") == 1
    assert operations.count("compute") == 1


@pytest.mark.cpu_only
def test_solve_inside_custom_linear_solve_raises() -> None:
    """A solve inside a custom linear solve raises an error.

    A function calls `jax.lax.custom_linear_solve` with a `KLU` solve inside its solve
    function. The transform cannot thread the solver state through that primitive.
    Calling the function from `thread_solver_state` raises a `NotImplementedError` that
    names `custom_linear_solve`.
    """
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

    run = thread_solver_state(function)
    with pytest.raises(NotImplementedError, match="custom_linear_solve"):
        run(create_sparse_data(), create_first_right_hand_side())
