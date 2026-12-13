"""Tests for the solve filter and the prior state checks in
`splineax._transform._solver_state`."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import lineax as lx
import numpy as np
import pytest
from jax.experimental.sparse import BCOO

import splineax as splx
from splineax._transform import thread_solver_state
from splineax._transform._solver_state import NoSolverState, ThreadedSolverState

from .conftest import (
    DENSE_MATRIX,
    create_first_right_hand_side,
    create_matrix,
    create_second_right_hand_side,
    create_sparse_data,
    create_sparse_indices,
    create_two_solve_function,
)

pytestmark = pytest.mark.usefixtures("enable_x64")


def test_no_solver_state_is_a_leafless_singleton() -> None:
    """The state before the first solve is one shared instance without leaves.

    A loop carry that contains `NoSolverState` keeps its structure, because the
    instance has no leaves.
    """
    assert NoSolverState() is NoSolverState()
    assert jax.tree_util.tree_leaves(NoSolverState()) == []


def test_threaded_solver_state_selects_the_solvers_that_match_its_filter() -> None:
    """A `ThreadedSolverState` selects a solver if its filter matches the solver.

    A solver class in the filter is matched with `isinstance`.
    """
    threaded_state = ThreadedSolverState(splx.KLU, NoSolverState())
    assert threaded_state.selects_solver(splx.KLU())
    assert not threaded_state.selects_solver(lx.LU())


def test_require_prior_solver_state_raises_before_the_first_solve() -> None:
    """A region that needs a prior solver state raises an error if none exists.

    After a solve has created a state, the same check passes.
    """
    threaded_state = ThreadedSolverState(splx.KLU, NoSolverState())
    with pytest.raises(NotImplementedError, match="`cond`"):
        threaded_state.require_prior_solver_state("cond")
    threaded_state.solver_state = {"factorization": jnp.ones(2)}
    threaded_state.require_prior_solver_state("cond")


def test_adopt_nested_solver_state_keeps_the_state_if_the_nested_state_is_empty() -> (
    None
):
    """A nested solver state replaces the state, unless the nested state is empty.

    A nested body that contains no solve returns `NoSolverState`, and the state that
    exists before the body stays.
    """
    parent = ThreadedSolverState(splx.KLU, NoSolverState())
    parent.adopt_nested_solver_state(ThreadedSolverState(splx.KLU, {"value": 1}))
    assert parent.solver_state == {"value": 1}
    parent.adopt_nested_solver_state(ThreadedSolverState(splx.KLU, NoSolverState()))
    assert parent.solver_state == {"value": 1}


@pytest.mark.cpu_only
def test_cond_without_prior_state_raises() -> None:
    """Threading into a `cond` needs a state already, so a first solve inside a branch
    with no prior state raises a clear error."""
    indices = create_sparse_indices()

    def fn(data, b, flag):
        operator = splx.BCOOLinearOperator(BCOO((data, indices), shape=(3, 3)))
        return jax.lax.cond(
            flag > 0,
            lambda: lx.linear_solve(operator, b, splx.KLU()).value,
            lambda: b,
        )

    with pytest.raises(NotImplementedError, match="cond"):
        thread_solver_state(fn)(
            create_sparse_data(), create_first_right_hand_side(), jnp.array(1.0)
        )


@pytest.mark.cpu_only
def test_filter_solver_skips_a_dense_solve() -> None:
    """The default filter threads only stateful solvers, so a dense `lineax.LU()` passes
    through, and a predicate filter works too."""

    def mixed(matrix, b):
        return lx.linear_solve(lx.MatrixLinearOperator(matrix), b, lx.LU()).value

    got = thread_solver_state(mixed)(DENSE_MATRIX, create_first_right_hand_side())
    assert jnp.allclose(
        got,
        np.linalg.solve(
            np.asarray(DENSE_MATRIX), np.asarray(create_first_right_hand_side())
        ),
        atol=1e-8,
    )

    tag = splx.create_sparsity_pattern_tag(BCOO.fromdense(create_matrix()))
    predicate = thread_solver_state(
        create_two_solve_function(tag),
        filter_solver=lambda solver: isinstance(solver, splx.KLU),
    )
    out = predicate(
        create_sparse_data(),
        create_first_right_hand_side(),
        create_second_right_hand_side(),
    )
    assert jnp.allclose(
        out[0],
        create_two_solve_function(tag)(
            create_sparse_data(),
            create_first_right_hand_side(),
            create_second_right_hand_side(),
        )[0],
        atol=1e-8,
    )
