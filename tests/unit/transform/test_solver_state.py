"""Tests for the solve filter and the prior state checks in
`splineax.transform._solver_state`."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import lineax as lx
import numpy as np
import pytest
from jax.experimental.sparse import BCOO

import splineax as splx
from splineax.transform._solver_state import (
    NoSolverState,
    ThreadedSolverState,
)
from tests.unit.transform.conftest import (
    DENSE_MATRIX,
    create_first_right_hand_side,
    create_matrix,
    create_second_right_hand_side,
    create_sparse_data,
    create_sparse_indices,
    create_two_solve_function,
)

pytestmark = pytest.mark.usefixtures("enable_x64")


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
        splx.thread_solver_state(fn)(
            create_sparse_data(), create_first_right_hand_side(), jnp.array(1.0)
        )


@pytest.mark.cpu_only
def test_filter_solver_skips_a_dense_solve() -> None:
    """The default filter threads only stateful solvers, so a dense `lineax.LU()` passes
    through, and a predicate filter works too."""

    def mixed(matrix, b):
        return lx.linear_solve(lx.MatrixLinearOperator(matrix), b, lx.LU()).value

    got = splx.thread_solver_state(mixed)(DENSE_MATRIX, create_first_right_hand_side())
    assert jnp.allclose(
        got,
        np.linalg.solve(
            np.asarray(DENSE_MATRIX), np.asarray(create_first_right_hand_side())
        ),
        atol=1e-8,
    )

    tag = splx.create_sparsity_pattern_tag(BCOO.fromdense(create_matrix()))
    predicate = splx.thread_solver_state(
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


def test_adopting_a_body_without_a_state_keeps_the_current_state() -> None:
    """A nested body that created no solver state leaves the current state in place."""
    existing_state = jnp.ones(2)
    threaded = ThreadedSolverState(lambda solver: True, existing_state)
    nested = ThreadedSolverState(lambda solver: True, NoSolverState())
    threaded.adopt_nested_solver_state(nested)
    assert threaded.solver_state is existing_state
