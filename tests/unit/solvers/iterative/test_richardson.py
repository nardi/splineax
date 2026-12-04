"""Tests for Richardson iteration in `splineax.solvers.iterative._richardson`."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import lineax as lx
import numpy as np
import pytest
from jax.experimental.sparse import BCOO

import splineax as splx
from splineax import (
    IterativeRefinement,
)
from tests.unit.conftest import (
    RIGHT_HAND_SIDE,
    SQUARE_MATRIX,
    list_operations,
    select_records,
)
from tests.unit.solvers.conftest import create_float64_right_hand_side
from tests.unit.solvers.jacobi_solver import create_jacobi_refinement


def test_iterative_refinement_records_steps(enable_x64: None) -> None:
    """Iterative refinement records one `refine_start`, one `refine_step` per correction
    with an increasing step and a non-increasing residual, and a converged
    `refine_result`, all as `IterativeRefinement.*` operations nested under a single
    `compute`."""
    # A solve records only if a profile is active when JAX traces it. Another test can
    # trace the same solve without a profile, so the compiled solve is removed first.
    jax.clear_caches()
    operator = splx.BCOOLinearOperator(BCOO.fromdense(SQUARE_MATRIX))
    solver = create_jacobi_refinement(tol=1e-8, max_steps=50)
    profile = splx.create_solve_profile()
    with profile:
        solution = lx.linear_solve(operator, RIGHT_HAND_SIDE, solver=solver).value
    assert jnp.allclose(
        solution,
        jnp.linalg.solve(np.asarray(SQUARE_MATRIX), np.asarray(RIGHT_HAND_SIDE)),
        atol=1e-6,
    )
    ops = list_operations(profile)
    assert ops.count("refine_start") == 1
    assert ops.count("refine_result") == 1
    assert ops.count("compute") == 1
    steps = select_records(profile, "refine_step", "Richardson")
    assert len(steps) >= 2
    assert [record.outputs["step"] for record in steps] == list(
        range(1, len(steps) + 1)
    )
    norms: list[float] = []
    for record in steps:
        norm = record.outputs["residual_norm"]
        assert isinstance(norm, float)
        norms.append(norm)
    assert all(later <= earlier for earlier, later in zip(norms, norms[1:]))
    result = select_records(profile, "refine_result")[0]
    assert result.outputs["converged"] is True


@pytest.mark.cpu_only
def test_refinement_needing_no_correction_records_nothing(enable_x64: None) -> None:
    """A refinement whose initial solve already meets the tolerance records no
    `IterativeRefinement` operations at all, so the profile looks as if refinement
    was not used."""
    operator = splx.BCOOLinearOperator(BCOO.fromdense(SQUARE_MATRIX))
    solver = IterativeRefinement(splx.KLU(), tol=1e-2, max_steps=5)
    profile = splx.create_solve_profile()
    with profile:
        solution, state = splx.linear_solve(operator, RIGHT_HAND_SIDE, solver)
        state.release()
    assert solution.result == lx.RESULTS.successful
    # Only the plain `KLU` operations ran: no refine_start, refine_step, or
    # refine_result.
    assert not any(record.operation.startswith("refine") for record in profile.records)
    assert list_operations(profile).count("compute") == 1


def test_refinement_exhausting_steps_still_records(enable_x64: None) -> None:
    """A refinement that exhausts `max_steps` without converging still records its
    `refine_start`, every `refine_step`, and a `refine_result` with
    `converged=False`."""
    solver = create_jacobi_refinement(tol=1e-14, max_steps=3)
    operator = splx.BCOOLinearOperator(BCOO.fromdense(SQUARE_MATRIX))
    profile = splx.create_solve_profile()
    with profile:
        solution, state = splx.linear_solve(
            operator, RIGHT_HAND_SIDE, solver, throw=False
        )
    assert solution.result == lx.RESULTS.max_steps_reached
    assert jnp.isnan(solution.value).all()
    ops = list_operations(profile)
    assert ops.count("refine_start") == 1
    assert ops.count("refine_result") == 1
    steps = select_records(profile, "refine_step", "Richardson")
    assert [record.outputs["step"] for record in steps] == [1, 2, 3]
    assert select_records(profile, "refine_result")[0].outputs["converged"] is False


def test_richardson_solves_with_a_preconditioner(enable_x64: None) -> None:
    """`Richardson` is a lineax solver that takes the preconditioner as an option."""
    matrix = jnp.asarray(SQUARE_MATRIX, dtype=jnp.float64)
    operator = lx.MatrixLinearOperator(matrix)
    approximate_inverse = lx.MatrixLinearOperator(
        jnp.linalg.inv(matrix * 1.05 + 0.01 * jnp.eye(4))
    )

    solution = lx.linear_solve(
        operator,
        jnp.asarray(create_float64_right_hand_side()),
        splx.Richardson(rtol=1e-10, max_steps=50),
        options={"preconditioner": approximate_inverse},
    )

    assert solution.stats["num_steps"] > 0
    assert jnp.allclose(
        solution.value,
        jnp.linalg.solve(matrix, create_float64_right_hand_side()),
        atol=1e-8,
    )


def test_richardson_transpose_transposes_the_operator(enable_x64: None) -> None:
    """`transpose` of a Richardson state has the transposed operator and no options
    without a preconditioner."""
    matrix = jnp.asarray(SQUARE_MATRIX, dtype=jnp.float64)
    solver = splx.Richardson(rtol=1e-10, max_steps=50)
    state = solver.init(lx.MatrixLinearOperator(matrix), {})
    transposed_state, transposed_options = solver.transpose(state, {})
    assert transposed_options == {}
    assert jnp.allclose(transposed_state.operator.as_matrix(), matrix.T)


def test_richardson_transpose_transposes_the_preconditioner(enable_x64: None) -> None:
    """`transpose` of a Richardson state transposes the preconditioner option."""
    matrix = jnp.asarray(SQUARE_MATRIX, dtype=jnp.float64)
    preconditioner = jnp.asarray(create_float64_right_hand_side())
    approximate_inverse = (
        jnp.eye(4, dtype=jnp.float64) * 2.0
        + jnp.outer(preconditioner, preconditioner) * 0.1
    )
    solver = splx.Richardson(rtol=1e-10, max_steps=50)
    state = solver.init(lx.MatrixLinearOperator(matrix), {})
    options = {"preconditioner": lx.MatrixLinearOperator(approximate_inverse)}
    _, transposed_options = solver.transpose(state, options)
    assert jnp.allclose(
        transposed_options["preconditioner"].as_matrix(), approximate_inverse.T
    )


def test_richardson_conj_conjugates_the_operator_and_preconditioner(
    enable_x64: None,
) -> None:
    """`conj` of a Richardson state conjugates the operator and the preconditioner."""
    matrix = jnp.asarray(SQUARE_MATRIX, dtype=jnp.float64) * (1.0 + 2.0j)
    approximate_inverse = jnp.eye(4, dtype=jnp.complex128) * (1.0 - 1.0j)
    solver = splx.Richardson(rtol=1e-10, max_steps=50)
    state = solver.init(lx.MatrixLinearOperator(matrix), {})
    options = {"preconditioner": lx.MatrixLinearOperator(approximate_inverse)}
    conjugated_state, conjugated_options = solver.conj(state, options)
    assert jnp.allclose(conjugated_state.operator.as_matrix(), jnp.conj(matrix))
    assert jnp.allclose(
        conjugated_options["preconditioner"].as_matrix(), jnp.conj(approximate_inverse)
    )


def test_richardson_conj_without_a_preconditioner_returns_no_options(
    enable_x64: None,
) -> None:
    """`conj` of a Richardson state has the conjugated operator and no options without a
    preconditioner."""
    matrix = jnp.asarray(SQUARE_MATRIX, dtype=jnp.float64) * (1.0 + 2.0j)
    solver = splx.Richardson(rtol=1e-10, max_steps=50)
    state = solver.init(lx.MatrixLinearOperator(matrix), {})
    conjugated_state, conjugated_options = solver.conj(state, {})
    assert conjugated_options == {}
    assert jnp.allclose(conjugated_state.operator.as_matrix(), jnp.conj(matrix))


def test_richardson_assumes_a_full_rank_operator() -> None:
    """`Richardson` assumes that its operator has full rank."""
    assert splx.Richardson(rtol=1e-10, max_steps=50).assume_full_rank() is True
