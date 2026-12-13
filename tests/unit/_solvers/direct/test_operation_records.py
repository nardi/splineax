"""Tests for the generic operation records in
`splineax._solvers.direct._operation_records`."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import pytest
from jax.experimental.sparse import BCOO
from jaxtyping import Array

import splineax as splx
from splineax._profiling import hash_sparsity_pattern
from splineax._solvers.direct._operation_records import (
    collect_profile_inputs,
    record_init,
    record_rebuilt_update,
    record_reused_update,
    record_unchanged_update,
)

from ...conftest import (
    RIGHT_HAND_SIDE,
    SQUARE_MATRIX,
    list_operations,
    select_records,
)


def create_tagged_operator() -> tuple[splx.BCOOLinearOperator, object]:
    """Create an operator with a sparsity pattern tag, and return it with its tag."""
    sparsity = BCOO.fromdense(SQUARE_MATRIX)
    tag = splx.create_sparsity_pattern_tag(sparsity)
    return splx.BCOOLinearOperator(sparsity, tags=tag), tag


def test_collect_profile_inputs_reads_the_pattern() -> None:
    """Profile inputs describe the sparsity pattern.

    `collect_profile_inputs` returns the shape, the entry count and the hash. The shape
    comes from the operator, and the hash comes from the tag.
    """
    operator, tag = create_tagged_operator()
    inputs = collect_profile_inputs(operator, tag)
    assert inputs["shape"] == SQUARE_MATRIX.shape
    assert inputs["nse"] == int(jnp.count_nonzero(SQUARE_MATRIX))
    assert inputs["sparsity_hash"] == hash_sparsity_pattern(tag)


def test_collect_profile_inputs_prefers_the_given_shape() -> None:
    """A given shape replaces the pattern shape.

    A `shape` argument replaces the shape that the pattern has. This is the case when
    the caller knows the shape of a transposed operator.
    """
    operator, tag = create_tagged_operator()
    inputs = collect_profile_inputs(operator, tag, (7, 5))
    assert inputs["shape"] == (7, 5)


def test_record_init_writes_an_init_record() -> None:
    """An `init` record contains the operator inputs.

    `record_init` writes an `init` record with the inputs of the operator. The record
    has no outputs, because the outcome of an `init` is always the same.
    """
    operator, tag = create_tagged_operator()
    profile = splx.create_solve_profile()
    with profile:
        carrier = record_init(jnp.zeros(1), operator)
        carrier.block_until_ready()
    (record,) = select_records(profile, "init")
    assert record.inputs["shape"] == SQUARE_MATRIX.shape
    assert record.inputs["sparsity_hash"] == hash_sparsity_pattern(tag)
    assert record.outputs == {}


def test_record_reused_update_writes_a_reused_outcome() -> None:
    """A reused update appears in the profile.

    `record_reused_update` writes an `update` record with the outcome `reused`. The
    record names the identical sparsity tag as the reason.
    """
    operator, tag = create_tagged_operator()
    profile = splx.create_solve_profile()
    with profile:
        carrier = record_reused_update(jnp.zeros(1), operator, tag, None)
        carrier.block_until_ready()
    (record,) = select_records(profile, "update")
    assert record.outputs == {"outcome": "reused", "reason": "Identical sparsity tag"}
    assert record.inputs["sparsity_hash"] == hash_sparsity_pattern(tag)


def test_record_unchanged_update_writes_a_noop_outcome() -> None:
    """An unchanged update appears in the profile.

    `record_unchanged_update` writes an `update` record with the outcome `noop`. The
    record applies when the state already has the operator that the update received.
    """
    operator, _ = create_tagged_operator()
    profile = splx.create_solve_profile()
    with profile:
        carrier = record_unchanged_update(jnp.zeros(1), operator, None)
        carrier.block_until_ready()
    (record,) = select_records(profile, "update")
    assert record.outputs == {"outcome": "noop", "reason": "Same operator"}


def test_record_rebuilt_update_writes_the_given_reason() -> None:
    """A rebuilt update records the given reason.

    `record_rebuilt_update` writes an `update` record with the outcome `rebuilt`. The
    `reason` argument is the reason in the record.
    """
    operator, tag = create_tagged_operator()
    profile = splx.create_solve_profile()
    with profile:
        carrier = record_rebuilt_update(
            jnp.zeros(1), operator, tag, None, "The pattern changed."
        )
        carrier.block_until_ready()
    (record,) = select_records(profile, "update")
    assert record.outputs == {"outcome": "rebuilt", "reason": "The pattern changed."}


@pytest.mark.cpu_only
def test_update_reuses_analysis_on_shared_pattern(enable_x64: None) -> None:
    """A shared sparsity tag reuses the analysis.

    An `update` on a shared tag records a `reused` outcome. The shared tag comes from
    `create_sparsity_pattern_tag`. The record is a `refactor` of `KLU` that has a
    positive `rcond`, rather than a fresh `analyze`. The profile contains exactly one
    `analyze` operation.
    """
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
    """A symbolic initialization appears in the profile.

    `init_symbolic` in `Spsolve` and `Pardiso` records a side effect. The record is
    written each time the compiled function runs, also when no result uses the state.
    """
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
    """A first update on a symbolic state records a reason.

    A first `update` on a symbolic-only state records a factor reason. No numeric
    factorization exists to refactor, so the update factors. The profile records this
    with the reason "No prior factorization".
    """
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
    """A changed sparsity pattern rebuilds the state.

    An `update` with a different sparsity pattern records a `rebuilt` outcome. It
    analyzes again, so a lost reuse is explicit in the log. The reason contains "tag",
    because neither operator has a sparsity tag. The profile has two `analyze`
    operations in one sequence.
    """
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
