"""Tests for the cache of staged computations in `splineax._transform._staging`."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import lineax as lx
import pytest
from jax.experimental.sparse import BCOO

import splineax as splx
from splineax._transform import thread_solver_state
from splineax._transform._solver_state import NoSolverState
from splineax._transform._staging import StagingCache

from ...conftest import SparseSolverCase
from .conftest import (
    create_first_right_hand_side,
    create_matrix,
    create_second_right_hand_side,
    create_sparse_data,
    create_sparse_indices,
    create_two_solve_function,
)

pytestmark = pytest.mark.usefixtures("enable_x64")


def _static_argument_fn():
    """A function with its tag, solver and two other static values as arguments."""
    indices = create_sparse_indices()
    traces: list[bool] = []

    def function(data, b, tag, solver, label, postprocess):
        traces.append(True)
        operator = splx.BCOOLinearOperator(
            BCOO((data, indices), shape=(3, 3)), tags=tag
        )
        solution = lx.linear_solve(operator, b, solver).value
        return postprocess["function"](solution) if label == "apply" else solution

    return function, traces


class _UnhashableSetting:
    """A static leaf that is not hashable and is equal to each other instance."""

    __hash__ = None

    def __eq__(self, other: object) -> bool:
        return isinstance(other, _UnhashableSetting)


@pytest.mark.cpu_only
def test_staging_cache_returns_the_staged_computation_of_a_signature() -> None:
    """A staging cache returns the staged computation of a signature.

    A `StagingCache` stages a call signature once and returns the stored result. Two
    `find_staged_computation` calls with one signature return the same object, and the
    cache holds one entry. The staged computation has one output leaf. A solve creates
    the final solver state, so the structure of this state has leaves.
    """
    tag = splx.create_sparsity_pattern_tag(BCOO.fromdense(create_matrix()))
    indices = create_sparse_indices()

    def function(data: jax.Array, b: jax.Array) -> jax.Array:
        operator = splx.BCOOLinearOperator(
            BCOO((data, indices), shape=(3, 3)), tags=tag
        )
        return lx.linear_solve(operator, b, splx.KLU()).value

    cache = StagingCache(function, splx.KLU)
    dynamic_call = ((create_sparse_data(), create_first_right_hand_side()), {})
    static_call = ((None, None), {})
    first = cache.find_staged_computation(
        dynamic_call, static_call, NoSolverState(), True
    )
    second = cache.find_staged_computation(
        dynamic_call, static_call, NoSolverState(), True
    )
    assert first is second
    assert len(cache.staged_by_signature) == 1
    assert first.num_output_leaves == 1
    assert first.state_treedef.num_leaves > 0


@pytest.mark.cpu_only
def test_caches_the_staged_jaxpr_per_signature() -> None:
    """A staged jaxpr is cached for each signature.

    Calls with one signature stage the function once, also if the values of the
    arguments differ. A call with arrays of the dtype `float32` is a new signature, so
    it stages the function again. The function is staged two times in total.
    """
    tag = splx.create_sparsity_pattern_tag(BCOO.fromdense(create_matrix()))
    indices = create_sparse_indices()
    traces: list[bool] = []

    def fn(data, b):
        traces.append(True)
        operator = splx.BCOOLinearOperator(
            BCOO((data, indices), shape=(3, 3)), tags=tag
        )
        return lx.linear_solve(operator, b, splx.KLU()).value

    run = thread_solver_state(fn)
    run(create_sparse_data(), create_first_right_hand_side())
    run(create_sparse_data(), create_second_right_hand_side())
    after_same = len(traces)
    # A different dtype is a new signature, so it stages once more.
    run(
        create_sparse_data().astype(jnp.float32),
        create_first_right_hand_side().astype(jnp.float32),
    )
    assert after_same == 1, "same signature staged the function more than once"
    assert len(traces) == 2, "a new signature did not stage exactly once"


def test_accepts_static_argument_leaves(sparse_solver: SparseSolverCase) -> None:
    """Static argument leaves are valid arguments.

    A tag, a solver, a string and a callable are valid arguments of a function that
    `thread_solver_state` transforms. The output matches the plain function, also when a
    `jax.jit` function calls the transformed function with these arguments.
    """
    tag = splx.create_sparsity_pattern_tag(BCOO.fromdense(create_matrix()))
    function, _ = _static_argument_fn()
    run = thread_solver_state(function)
    static_arguments = (
        tag,
        sparse_solver.make_solver(),
        "apply",
        {"function": jnp.sin},
    )
    expected = function(
        create_sparse_data(), create_first_right_hand_side(), *static_arguments
    )
    assert jnp.allclose(
        run(create_sparse_data(), create_first_right_hand_side(), *static_arguments),
        expected,
        atol=1e-8,
    )
    jitted = jax.jit(lambda data, b: run(data, b, *static_arguments))
    assert jnp.allclose(
        jitted(create_sparse_data(), create_first_right_hand_side()),
        expected,
        atol=1e-8,
    )


def test_caches_the_staged_jaxpr_per_static_argument(
    sparse_solver: SparseSolverCase,
) -> None:
    """A staged jaxpr is cached for each static argument.

    Equal static leaves share a staged jaxpr. A new static value stages again. A new
    string stages the function a second time, and the output matches the dense solution.
    A new callable stages the function a third time.
    """
    tag = splx.create_sparsity_pattern_tag(BCOO.fromdense(create_matrix()))
    function, traces = _static_argument_fn()
    run = thread_solver_state(function)
    solver = sparse_solver.make_solver()
    run(
        create_sparse_data(),
        create_first_right_hand_side(),
        tag,
        solver,
        "apply",
        {"function": jnp.sin},
    )
    run(
        create_sparse_data(),
        create_second_right_hand_side(),
        tag,
        solver,
        "apply",
        {"function": jnp.sin},
    )
    assert len(traces) == 1, "equal static leaves staged the function more than once"
    plain = run(
        create_sparse_data(),
        create_first_right_hand_side(),
        tag,
        solver,
        "skip",
        {"function": jnp.sin},
    )
    assert len(traces) == 2, "a new string did not stage exactly once"
    assert jnp.allclose(
        plain,
        jnp.linalg.solve(create_matrix(), create_first_right_hand_side()),
        atol=1e-8,
    )
    run(
        create_sparse_data(),
        create_first_right_hand_side(),
        tag,
        solver,
        "apply",
        {"function": jnp.cos},
    )
    assert len(traces) == 3, "a new callable did not stage exactly once"


def test_caches_an_unhashable_static_leaf_by_identity(
    sparse_solver: SparseSolverCase,
) -> None:
    """A staged jaxpr for an unhashable leaf is cached by identity.

    A static leaf that is not hashable shares a staged jaxpr only with itself. Two calls
    with one instance stage the function once. A call with another instance stages the
    function again, although the two instances are equal.
    """
    tag = splx.create_sparsity_pattern_tag(BCOO.fromdense(create_matrix()))
    function, traces = _static_argument_fn()
    run = thread_solver_state(function)
    solver = sparse_solver.make_solver()
    setting = _UnhashableSetting()
    run(
        create_sparse_data(),
        create_first_right_hand_side(),
        tag,
        solver,
        "skip",
        {"function": setting},
    )
    run(
        create_sparse_data(),
        create_second_right_hand_side(),
        tag,
        solver,
        "skip",
        {"function": setting},
    )
    assert len(traces) == 1, "one unhashable leaf staged the function more than once"
    run(
        create_sparse_data(),
        create_first_right_hand_side(),
        tag,
        solver,
        "skip",
        {"function": _UnhashableSetting()},
    )
    assert len(traces) == 2, "another unhashable leaf did not stage exactly once"


def test_stages_again_when_a_profile_becomes_active(
    sparse_solver: SparseSolverCase,
) -> None:
    """A profile that becomes active causes the function to stage again.

    A jaxpr that was staged without a profile is not used while a profile records. After
    a call without a profile, a call under an active profile stages again, and the
    profile has one `init` record.
    """
    tag = splx.create_sparsity_pattern_tag(BCOO.fromdense(create_matrix()))
    run = thread_solver_state(
        create_two_solve_function(tag, sparse_solver.make_solver())
    )
    run(
        create_sparse_data(),
        create_first_right_hand_side(),
        create_second_right_hand_side(),
    )
    profile = splx.create_solve_profile()
    with profile:
        jax.block_until_ready(
            run(
                create_sparse_data(),
                create_first_right_hand_side(),
                create_second_right_hand_side(),
            )
        )
    assert [record.operation for record in profile.records].count("init") == 1
