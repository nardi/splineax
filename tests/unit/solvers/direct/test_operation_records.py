"""Tests for the generic operation records in
`splineax.solvers.direct._operation_records`."""

from __future__ import annotations

import jax
import pytest
from jax.experimental.sparse import BCOO
from jaxtyping import Array

import splineax as splx
from tests.unit.conftest import (
    RIGHT_HAND_SIDE,
    SQUARE_MATRIX,
    list_operations,
    select_records,
)


@pytest.mark.cpu_only
def test_update_reuses_analysis_on_shared_pattern(enable_x64: None) -> None:
    """`update` on a shared tag from `create_sparsity_pattern_tag` records a `reused`
    outcome and a `KLU.refactor` carrying a finite `rcond`, rather than a fresh
    analyze."""
    sparsity = BCOO.fromdense(SQUARE_MATRIX)
    tag = splx.create_sparsity_pattern_tag(sparsity)
    first = splx.BCOOLinearOperator(sparsity, tags=tag)
    second = splx.BCOOLinearOperator(BCOO.fromdense(2.0 * SQUARE_MATRIX), tags=tag)
    profile = splx.create_solve_profile()
    with profile:
        _, state = splx.linear_solve(first, RIGHT_HAND_SIDE, splx.KLU())
        _, state = splx.linear_solve(second, RIGHT_HAND_SIDE, splx.KLU(), state=state)
        state.release()
    updates = select_records(profile, "update")
    assert [update.outputs["outcome"] for update in updates] == ["reused"]
    refactors = select_records(profile, "refactor", "KLU")
    assert len(refactors) == 1
    assert refactors[0].outputs["reused"] is True
    rcond = refactors[0].outputs["rcond"]
    assert isinstance(rcond, float) and rcond > 0.0
    reason = refactors[0].outputs["reason"]
    assert isinstance(reason, str) and "stable" in reason
    # The refactor reports the rebuild reason of the numeric handle it refreshed.
    assert refactors[0].outputs["rebuild"] == "none"
    # Reusing the analysis means no second analyze was recorded.
    assert list_operations(profile).count("analyze") == 1


@pytest.mark.parametrize("solver_name", ["Spsolve", "Pardiso"])
def test_init_symbolic_is_recorded_when_no_result_uses_it(solver_name: str) -> None:
    """The record of `init_symbolic` of `Spsolve` and `Pardiso` is a side effect. It is
    written each time the compiled function runs, also when no result uses the state."""
    if solver_name == "Pardiso":
        pytest.importorskip("pardiso_mkl_jax")
    solver = getattr(splx, solver_name)()
    sparsity = BCOO.fromdense(SQUARE_MATRIX)

    @jax.jit
    def run(vector: Array) -> Array:
        solver.init_symbolic(sparsity)
        return 2.0 * vector

    profile = splx.create_solve_profile()
    with profile:
        run(RIGHT_HAND_SIDE)
        run(RIGHT_HAND_SIDE)
    assert list_operations(profile) == ["init_symbolic", "init_symbolic"]


@pytest.mark.cpu_only
def test_symbolic_state_records_factor_reason(enable_x64: None) -> None:
    """A first `update` on a symbolic-only state factors (there is no numeric to
    refactor), and the profile says so."""
    sparsity = BCOO.fromdense(SQUARE_MATRIX)
    tag = splx.create_sparsity_pattern_tag(sparsity)
    operator = splx.BCOOLinearOperator(sparsity, tags=tag)
    solver = splx.KLU()
    profile = splx.create_solve_profile()
    with profile:
        state = solver.init_symbolic(sparsity)
        state = solver.update(state, operator)
        state.release()
    factors = select_records(profile, "factor", "KLU")
    assert len(factors) == 1
    assert factors[0].outputs["reason"] == "No prior factorization"


@pytest.mark.cpu_only
def test_update_rebuilds_on_changed_pattern(enable_x64: None) -> None:
    """`update` with a different sparsity pattern records a `rebuilt` outcome and
    re-analyzes, so a lost reuse is explicit in the log."""
    first = splx.BCOOLinearOperator(BCOO.fromdense(SQUARE_MATRIX))
    # A different sparsity pattern (reversed rows), so the tags cannot match.
    second = splx.BCOOLinearOperator(BCOO.fromdense(SQUARE_MATRIX[::-1]))
    profile = splx.create_solve_profile()
    with profile:
        _, state = splx.linear_solve(first, RIGHT_HAND_SIDE, splx.KLU())
        _, state = splx.linear_solve(second, RIGHT_HAND_SIDE, splx.KLU(), state=state)
        state.release()
    updates = select_records(profile, "update")
    assert [update.outputs["outcome"] for update in updates] == ["rebuilt"]
    # The rebuild is motivated: neither operator carries a sparsity tag to match on.
    reason = updates[0].outputs["reason"]
    assert isinstance(reason, str) and "tag" in reason
    # A rebuild re-analyzes, so there are two analyze operations and still one sequence.
    assert list_operations(profile).count("analyze") == 2
    assert len(profile.sequences) == 1
