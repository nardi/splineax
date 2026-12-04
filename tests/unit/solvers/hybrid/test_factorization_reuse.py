"""Tests for the factorization reuse decisions in
`splineax.solvers.hybrid._factorization_reuse`."""

from __future__ import annotations

from typing import cast

import jax.numpy as jnp
import lineax as lx
import numpy as np
import pytest
from jax.experimental.sparse import BCOO

import splineax as splx
from splineax import (
    BCOOLinearOperator,
    FactorizationReuseOptions,
    HybridDirectIterative,
    RichardsonOptions,
)
from splineax.solvers.hybrid._factorization_reuse import select_reuse_options
from tests.unit.conftest import SQUARE_MATRIX
from tests.unit.solvers.conftest import (
    REFINEMENT_TOLERANCE,
    compute_dense_relative_residual,
    create_perturbed_operators,
    solve_sequence,
)


@pytest.mark.cpu_only
def test_small_change_keeps_the_factorization(direct: splx.SparseLinearSolver) -> None:
    """A matrix close to the factored one is solved with the old factorization."""
    operators, matrices = create_perturbed_operators([0.0, 1e-3])
    solver = HybridDirectIterative(direct, RichardsonOptions(max_steps_stale=8))

    _, reused = solve_sequence(solver, operators)

    assert reused.result == lx.RESULTS.successful
    assert not reused.stats["refactored"]
    assert reused.stats["reused"]
    assert (
        compute_dense_relative_residual(matrices[1], reused.value)
        <= REFINEMENT_TOLERANCE
    )


@pytest.mark.cpu_only
def test_large_change_makes_a_new_factorization(
    direct: splx.SparseLinearSolver,
) -> None:
    """When the old factorization is too far off, the solve factors the new matrix."""
    operators, matrices = create_perturbed_operators([0.0, 0.9])
    solver = HybridDirectIterative(direct, RichardsonOptions(max_steps_stale=2))

    _, fallback = solve_sequence(solver, operators)

    assert fallback.result == lx.RESULTS.successful
    assert fallback.stats["refactored"]
    assert not fallback.stats["reused"]
    assert (
        compute_dense_relative_residual(matrices[1], fallback.value)
        <= REFINEMENT_TOLERANCE
    )


@pytest.mark.cpu_only
def test_reuse_off_always_makes_a_new_factorization(
    direct: splx.SparseLinearSolver,
) -> None:
    """With `reuse_direct=False` every new operator is factored before the solve."""
    operators, matrices = create_perturbed_operators([0.0, 1e-3])
    solver = HybridDirectIterative(direct, reuse_direct=False)

    _, factored = solve_sequence(solver, operators)

    assert factored.stats["refactored"]
    assert (
        compute_dense_relative_residual(matrices[1], factored.value)
        <= REFINEMENT_TOLERANCE
    )


@pytest.mark.cpu_only
def test_max_reuses_forces_a_new_factorization(direct: splx.SparseLinearSolver) -> None:
    """After `max_reuses` solves with an old factorization, the next one factorizes."""
    operators, _ = create_perturbed_operators([0.0, 1e-3, 1e-3, 1e-3], seed=1)
    solver = HybridDirectIterative(
        direct,
        RichardsonOptions(max_steps_stale=8),
        reuse_direct=FactorizationReuseOptions(max_reuses=2),
    )

    solutions = solve_sequence(solver, operators)

    refactored = [bool(solution.stats["refactored"]) for solution in solutions[1:]]
    assert refactored == [False, False, True]


@pytest.mark.cpu_only
def test_slow_solve_makes_a_new_factorization_next(
    direct: splx.SparseLinearSolver,
) -> None:
    """A solve that uses most of its steps schedules a factorization for the next."""
    operators, _ = create_perturbed_operators([0.0, 0.05, 0.05], seed=2)
    solver = HybridDirectIterative(
        direct,
        RichardsonOptions(max_steps_stale=30),
        reuse_direct=FactorizationReuseOptions(refactor_next_step_fraction=0.01),
    )

    _, first, second = solve_sequence(solver, operators)

    assert first.stats["reused"]
    assert second.stats["refactored"]


@pytest.mark.cpu_only
def test_pattern_change_rebuilds(direct: splx.SparseLinearSolver) -> None:
    """An operator with a different sparsity pattern is analyzed and factored again."""
    base_matrix = np.asarray(SQUARE_MATRIX, dtype=np.float64)
    first = BCOOLinearOperator(BCOO.fromdense(jnp.asarray(base_matrix)))
    other_matrix = base_matrix + np.diag([1.0, 1.0, 1.0], k=-1)
    second = BCOOLinearOperator(BCOO.fromdense(other_matrix))
    solver = HybridDirectIterative(direct)

    _, solution = solve_sequence(solver, [first, second])

    assert solution.stats["refactored"]
    assert (
        compute_dense_relative_residual(other_matrix, solution.value)
        <= REFINEMENT_TOLERANCE
    )


@pytest.mark.cpu_only
def test_profile_records_the_reuse_attempt_and_the_refactor(
    direct: splx.SparseLinearSolver,
) -> None:
    """The solve profile shows the attempt with the old factorization, and whether the
    update that followed made a new one."""
    operators, _ = create_perturbed_operators([0.0, 1e-3, 0.9], seed=7)
    solver = HybridDirectIterative(
        direct,
        RichardsonOptions(max_steps_stale=8),
        reuse_direct=FactorizationReuseOptions(refactor_next_step_fraction=None),
    )

    profile = splx.create_solve_profile()
    with profile:
        solve_sequence(solver, operators)

    attempts = [
        record for record in profile.records if record.operation == "reuse_attempt"
    ]
    updates = [
        record
        for record in profile.records
        if record.operation == "update" and "refactored" in record.outputs
    ]
    assert [record.outputs["accepted"] for record in attempts] == [True, False]
    assert [record.outputs["refactored"] for record in updates][-2:] == [False, True]


def test_select_reuse_options_rejects_a_non_boolean_value() -> None:
    """`select_reuse_options` raises `TypeError` for a `reuse_direct` that is neither a
    boolean nor `FactorizationReuseOptions`."""
    with pytest.raises(TypeError, match="reuse_direct"):
        select_reuse_options(cast(bool, 1))
