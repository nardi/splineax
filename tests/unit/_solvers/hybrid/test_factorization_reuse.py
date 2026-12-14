"""Demonstrations for `splineax._solvers.hybrid._factorization_reuse`."""

from __future__ import annotations

import dataclasses

import jax.numpy as jnp
import lineax as lx
import numpy as np
import pytest
from jax.experimental.sparse import BCOO

import splineax as splx
from splineax import (
    BCOOLinearOperator,
    HybridDirectIterative,
    RichardsonOptions,
)
from splineax._solvers.hybrid._factorization_reuse import (
    FactorizationReuseDisabled,
    FactorizationReuseOptions,
    is_factorization_reusable,
    select_reuse_options,
    should_try_stale_factorization,
    update_reuse_counters,
)
from splineax._solvers.hybrid._state import HybridState, create_initial_hybrid_state

from ...conftest import SQUARE_MATRIX
from ..conftest import (
    REFINEMENT_TOLERANCE,
    compute_dense_relative_residual,
    create_perturbed_operators,
    solve_sequence,
)


def create_state(
    *, stale: bool, reuses: int, refactor_next: bool = False
) -> HybridState[jnp.ndarray]:
    """Create a state without a direct solver, with the given reuse counters."""
    return dataclasses.replace(
        create_initial_hybrid_state(jnp.zeros(1), splx.SymbolicAnalysisOnly()),
        stale=jnp.array(stale),
        reuses=jnp.array(reuses, dtype=jnp.int32),
        refactor_next=jnp.array(refactor_next),
    )


class TestReuseChecks:
    """The reuse options decide if a factorization is reusable.

    A factorization is reusable only if reuse is enabled and the sparsity pattern is
    equal.
    """

    def test_reuse_setting_follows_the_argument(
        self,
    ) -> None:
        """A reuse argument selects the reuse setting.

        `select_reuse_options` converts a boolean to a reuse setting. `True` selects the
        default `FactorizationReuseOptions`, and `False` selects
        `FactorizationReuseDisabled`. An options object is returned unchanged.
        """
        options = FactorizationReuseOptions(max_reuses=3)

        assert select_reuse_options(True) == FactorizationReuseOptions()
        assert select_reuse_options(False) == FactorizationReuseDisabled()
        assert select_reuse_options(options) is options
        assert FactorizationReuseDisabled() is FactorizationReuseDisabled()
        assert options.refactor_next_step_fraction == 0.5

    def test_reuse_setting_rejects_another_type(
        self,
    ) -> None:
        """A reuse argument of an unknown type is rejected.

        `select_reuse_options` raises a `TypeError` for an unknown argument type.
        """
        with pytest.raises(TypeError, match="`reuse_direct` must be"):
            select_reuse_options("yes")  # ty: ignore[invalid-argument-type]

    def test_factorization_is_reusable_for_the_same_pattern(
        self,
    ) -> None:
        """A factorization is reusable for the same sparsity pattern.

        A factorization is reusable if reuse is enabled and the patterns are equal. A
        disabled reuse setting or a state without a previous operator is not reusable.
        """
        operators, _ = create_perturbed_operators([0.0, 1e-3])
        reuse = FactorizationReuseOptions()

        assert is_factorization_reusable(reuse, operators[0], operators[1])
        assert not is_factorization_reusable(
            FactorizationReuseDisabled(), operators[0], operators[1]
        )
        assert not is_factorization_reusable(
            reuse, splx.SymbolicAnalysisOnly(), operators[1]
        )

    def test_factorization_is_not_reusable_for_another_pattern(
        self,
    ) -> None:
        """A factorization is not reusable for another pattern.

        A factorization is not reusable if the sparsity pattern changed.
        """
        operators, _ = create_perturbed_operators([0.0])
        other_matrix = np.asarray(SQUARE_MATRIX, dtype=np.float64) + np.diag(
            [1.0, 1.0, 1.0], k=-1
        )
        other = BCOOLinearOperator(BCOO.fromdense(other_matrix))

        assert not is_factorization_reusable(
            FactorizationReuseOptions(), operators[0], other
        )


class TestReuseCounters:
    """The reuse counters limit the use of a stale factorization.

    The counters count the solves with a stale factorization and the slow solves.
    """

    def test_stale_factorization_is_tried_until_the_limit(
        self,
    ) -> None:
        """A stale factorization is tried until the reuse limit.

        `should_try_stale_factorization` is true only for a stale state below the limit.
        A state with `refactor_next` or without a stale factorization is not tried.
        """
        options = FactorizationReuseOptions(max_reuses=2)

        assert should_try_stale_factorization(
            create_state(stale=True, reuses=1), options
        )
        assert not should_try_stale_factorization(
            create_state(stale=True, reuses=2), options
        )
        assert not should_try_stale_factorization(
            create_state(stale=True, reuses=0, refactor_next=True), options
        )
        assert not should_try_stale_factorization(
            create_state(stale=False, reuses=0), options
        )
        assert should_try_stale_factorization(
            create_state(stale=True, reuses=50), FactorizationReuseOptions()
        )

    def test_counters_count_the_solves_with_a_stale_factorization(
        self,
    ) -> None:
        """Reuse counters count solves with a stale factorization.

        `update_reuse_counters` adds one reuse for each solve with a stale
        factorization. A new factorization sets the counter to zero and clears `stale`.
        """
        options = FactorizationReuseOptions(refactor_next_step_fraction=None)
        state = create_state(stale=True, reuses=1)
        inner_state = jnp.ones(1)

        reused = update_reuse_counters(
            state,
            inner_state,
            jnp.array(False),
            jnp.array(True),
            jnp.array(5),
            options,
            10,
        )
        refactored = update_reuse_counters(
            state,
            inner_state,
            jnp.array(True),
            jnp.array(False),
            jnp.array(5),
            options,
            10,
        )

        assert int(reused.reuses) == 2
        assert bool(reused.stale)
        assert not bool(reused.refactor_next)
        assert jnp.array_equal(reused.inner_state, inner_state)
        assert int(refactored.reuses) == 0
        assert not bool(refactored.stale)

    def test_slow_solve_sets_the_next_factorization(
        self,
    ) -> None:
        """A slow solve schedules a new factorization.

        A solve that uses more than `refactor_next_step_fraction` of the steps sets
        `refactor_next`. A solve that uses exactly that fraction does not.
        """
        options = FactorizationReuseOptions(refactor_next_step_fraction=0.5)
        state = create_state(stale=True, reuses=0)

        def update_after(steps: int) -> HybridState[jnp.ndarray]:
            return update_reuse_counters(
                state,
                jnp.zeros(1),
                jnp.array(False),
                jnp.array(True),
                jnp.array(steps),
                options,
                10,
            )

        assert bool(update_after(6).refactor_next)
        assert not bool(update_after(5).refactor_next)


class TestReuseDecisions:
    """`HybridDirectIterative` reuses or replaces its factorization.

    The size of the change, the reuse limits and the speed of the solve decide.
    """

    @pytest.mark.cpu_only
    def test_small_change_keeps_the_factorization(
        self, direct: splx.SparseLinearSolver
    ) -> None:
        """A small change keeps the old factorization.

        A matrix close to the factored one is solved with the old factorization. The
        solve succeeds, reports `reused` and does not report `refactored`.
        """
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
        self,
        direct: splx.SparseLinearSolver,
    ) -> None:
        """A large change makes a new factorization.

        When the old factorization is too far off, the solve factors the new matrix. The
        solve succeeds, reports `refactored` and does not report `reused`.
        """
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
        self,
        direct: splx.SparseLinearSolver,
    ) -> None:
        """Disabled reuse always makes a new factorization.

        With `reuse_direct=False`, every new operator is factored before the solve.
        """
        operators, matrices = create_perturbed_operators([0.0, 1e-3])
        solver = HybridDirectIterative(direct, reuse_direct=False)

        _, factored = solve_sequence(solver, operators)

        assert factored.stats["refactored"]
        assert (
            compute_dense_relative_residual(matrices[1], factored.value)
            <= REFINEMENT_TOLERANCE
        )

    @pytest.mark.cpu_only
    def test_max_reuses_forces_a_new_factorization(
        self, direct: splx.SparseLinearSolver
    ) -> None:
        """The reuse limit forces a new factorization.

        After `max_reuses` solves with an old factorization, the next solve factorizes.
        With `max_reuses=2`, the three solves after the first one report `refactored` as
        false, false and true.
        """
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
        self,
        direct: splx.SparseLinearSolver,
    ) -> None:
        """A slow solve schedules the next factorization.

        A solve that uses most of its steps schedules a factorization for the next
        solve. With a `refactor_next_step_fraction` of 0.01, the second solve reuses the
        factorization and the third solve refactors.
        """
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
    def test_pattern_change_rebuilds(self, direct: splx.SparseLinearSolver) -> None:
        """A pattern change rebuilds the factorization.

        An operator with a different sparsity pattern is analyzed and factored again.
        The solve reports `refactored` and its residual is within
        `REFINEMENT_TOLERANCE`.
        """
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
        self,
        direct: splx.SparseLinearSolver,
    ) -> None:
        """The solve profile records reuse attempts and refactors.

        The profile contains a `reuse_attempt` record for each attempt with the old
        factorization. Its output `accepted` is true for the first attempt and false for
        the second. The `update` records show whether the update made a new
        factorization. The last two show false and then true.
        """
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
        assert [record.outputs["refactored"] for record in updates][-2:] == [
            False,
            True,
        ]
