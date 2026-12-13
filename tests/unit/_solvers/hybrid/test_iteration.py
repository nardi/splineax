"""Demonstrations for `splineax._solvers.hybrid._iteration`."""

from __future__ import annotations

import jax.numpy as jnp
import pytest

import splineax as splx
from splineax import GMRESOptions
from splineax._solvers.hybrid._iteration import iterate_with_factorization

from ..conftest import (
    REFINEMENT_TOLERANCE,
    compute_dense_relative_residual,
    create_float64_right_hand_side,
    create_perturbed_operators,
)


@pytest.mark.cpu_only
def test_exact_factorization_needs_no_iterative_step(
    direct: splx.SparseLinearSolver,
) -> None:
    """An exact factorization needs no iterative step.

    A solve with the factorization for the operator reaches the threshold. The initial
    guess is already within the threshold, so no iterative pass runs and
    `iterate_with_factorization` returns zero steps.
    """
    operators, matrices = create_perturbed_operators([0.0])
    inner_state = direct.init(operators[0], {})

    solution, steps = iterate_with_factorization(
        direct,
        GMRESOptions().build(1e-10, 20),
        operators[0],
        jnp.asarray(create_float64_right_hand_side()),
        inner_state,
        {},
        jnp.array(1e-8),
        max_restarts=2,
        needs_positive_semidefinite=False,
    )
    inner_state.release()

    assert int(steps) == 0
    assert compute_dense_relative_residual(matrices[0], solution) <= 1e-8


@pytest.mark.cpu_only
def test_stale_factorization_is_the_preconditioner(
    direct: splx.SparseLinearSolver,
) -> None:
    """A stale factorization preconditions the iteration.

    A factorization for an earlier operator is a preconditioner for the iteration. The
    iteration corrects the initial guess, so it needs at least one step. The solution
    then has a residual within `REFINEMENT_TOLERANCE`.
    """
    operators, matrices = create_perturbed_operators([0.0, 0.05])
    inner_state = direct.init(operators[0], {})

    solution, steps = iterate_with_factorization(
        direct,
        GMRESOptions().build(1e-12, 50),
        operators[1],
        jnp.asarray(create_float64_right_hand_side()),
        inner_state,
        {},
        jnp.array(1e-10),
        max_restarts=2,
        needs_positive_semidefinite=False,
    )
    inner_state.release()

    assert int(steps) > 0
    assert compute_dense_relative_residual(matrices[1], solution) <= (
        REFINEMENT_TOLERANCE
    )
