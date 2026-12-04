"""Tests for the `CuDSS` solver in `splineax.solvers.direct.cudss._solver`.

Most tests use the fake `spineax.cudss` module from `tests.fake_cudss`, so they run on
CPU. The tests with the `cudss_gpu` marker need a CUDA device and the real module."""

from __future__ import annotations

import contextlib
import warnings
from types import ModuleType
from typing import Any, cast

import equinox as eqx
import jax
import jax.numpy as jnp
import lineax as lx
import numpy as np
import pytest
from jax.experimental.sparse import BCOO, BCSR
from jaxtyping import Array

import splineax as splx
import splineax.solvers.direct.cudss._binding as _binding_module
import splineax.solvers.direct.cudss._solver as _solver_module
from splineax import (
    BCOOLinearOperator,
    BCSRLinearOperator,
    CuDSS,
)
from splineax.solvers import CuDSSReordering
from splineax.solvers.direct._symbolic_analysis import SymbolicAnalysisOnly
from splineax.solvers.direct.cudss._state import CuDSSState
from tests.fake_cudss import FakeCuDSS
from tests.unit.conftest import (
    COMPLEX_MATRIX,
    RIGHT_HAND_SIDE,
    SQUARE_MATRIX,
    OperatorFactory,
    list_operations,
    select_records,
)
from tests.unit.solvers.conftest import create_shared_pattern_operators


def _dense_from_token(state: CuDSSState) -> jax.Array:
    """Reconstruct the dense matrix from a state's factorized token's CSR arrays."""
    token = state.token
    return BCSR(
        (token.values, token.columns, token.offsets), shape=state.shape
    ).todense()


def _expected(dense: jax.Array, b: jax.Array = RIGHT_HAND_SIDE) -> jax.Array:
    """Return the dense NumPy solution for `dense` and `b`."""
    return jnp.linalg.solve(np.asarray(dense), np.asarray(b))


def _profiled_update(
    reordering: CuDSSReordering, second_dense: jax.Array
) -> tuple[splx.SolveProfile, jax.Array]:
    """Update a state built on `SQUARE_MATRIX` to `second_dense`, which shares its
    sparsity tag, and solve, all under a solve profile. Returns the profile and the
    solution."""
    tag = splx.create_sparsity_pattern_tag(BCOO.fromdense(SQUARE_MATRIX))
    first = BCOOLinearOperator(BCOO.fromdense(SQUARE_MATRIX), tags=tag)
    second = BCOOLinearOperator(BCOO.fromdense(second_dense), tags=tag)
    solver = CuDSS(reordering=reordering)
    profile = splx.create_solve_profile()
    with profile:
        state = solver.init(first, {})
        state = solver.update(state, second)
        solution = solver.compute(state, RIGHT_HAND_SIDE, {})[0]
        state.release()
    return profile, solution


def _cudss_records(profile: splx.SolveProfile, operation: str) -> list[Any]:
    """The profile's `CuDSS.<operation>` records."""
    return [
        record
        for record in profile.records
        if record.solver == "CuDSS" and record.operation == operation
    ]


def _structure_pointers(token: Any) -> tuple[int, int]:
    """The device addresses of the CSR structure arrays of `token`."""
    return (
        token.offsets.unsafe_buffer_pointer(),
        token.columns.unsafe_buffer_pointer(),
    )


@pytest.mark.cudss_gpu
def test_cudss_nests_native_operations_in_order(make_operator: OperatorFactory) -> None:
    """`CuDSS`'s analyze, factorize, and solve are recorded as `CuDSS.*` operations, in
    that order, and an eager `release` really frees the cache entry."""
    operator = make_operator(SQUARE_MATRIX)
    profile = splx.create_solve_profile()
    with profile:
        _, state = splx.linear_solve(operator, RIGHT_HAND_SIDE, splx.CuDSS())
        state.release()
    ops = list_operations(profile)
    assert ops.index("analyze") < ops.index("factorize") < ops.index("solve")
    assert select_records(profile, "analyze")[0].solver == "CuDSS"
    releases = select_records(profile, "release", "CuDSS")
    assert len(releases) == 1
    # Outside `jit` the release runs, so it carries no "skipped" note.
    assert "note" not in releases[0].outputs


@pytest.mark.cudss_gpu
def test_cudss_update_reuses_or_rebuilds_the_analysis() -> None:
    """`update` on a shared sparsity tag keeps the analysis and only factorizes again,
    while `update` with a different pattern records a rebuild and analyzes again."""
    sparsity = BCOO.fromdense(SQUARE_MATRIX)
    tag = splx.create_sparsity_pattern_tag(sparsity)
    first = splx.BCOOLinearOperator(sparsity, tags=tag)
    second = splx.BCOOLinearOperator(BCOO.fromdense(2.0 * SQUARE_MATRIX), tags=tag)
    # A different sparsity pattern (reversed rows), so the tags cannot match.
    reversed_rows = BCOO.fromdense(SQUARE_MATRIX[::-1])
    third = splx.BCOOLinearOperator(
        reversed_rows, tags=splx.create_sparsity_pattern_tag(reversed_rows)
    )
    solver = splx.CuDSS()
    profile = splx.create_solve_profile()
    with profile:
        _, state = splx.linear_solve(first, RIGHT_HAND_SIDE, solver)
        _, state = splx.linear_solve(second, RIGHT_HAND_SIDE, solver, state=state)
        _, state = splx.linear_solve(third, RIGHT_HAND_SIDE, solver, state=state)
        state.release()
    updates = select_records(profile, "update")
    assert [update.outputs["outcome"] for update in updates] == ["reused", "rebuilt"]
    assert updates[1].outputs["reason"] == "Different sparsity tag"
    # One analyze for the first two operators, and a second for the changed pattern.
    assert len(select_records(profile, "analyze", "CuDSS")) == 2
    factorizations = select_records(profile, "factorize", "CuDSS")
    assert len(factorizations) == 3
    assert factorizations[1].outputs["reason"] == "Reused analysis"


@pytest.mark.cudss_gpu
def test_cudss_records_under_jit() -> None:
    """Profiling a jitted `CuDSS` solve records every operation in program order, and
    the `release` traced inside `jit` is recorded as skipped.

    The `release` records are events without an order relative to the other records. The
    `track` record is in the profile because the function returns the state.
    """
    sparsity = BCOO.fromdense(SQUARE_MATRIX)
    indices, shape = sparsity.indices, sparsity.shape

    @eqx.filter_jit
    def run(data: Array) -> tuple[Array, Array]:
        operator = splx.BCOOLinearOperator(
            BCOO((data, indices), shape=shape, indices_sorted=True)
        )
        solution, state = splx.linear_solve(operator, RIGHT_HAND_SIDE, splx.CuDSS())
        state.release()
        return solution.value, state.token.id

    profile = splx.create_solve_profile()
    with profile:
        solution, _ = run(sparsity.data)
    expected = jnp.linalg.solve(np.asarray(SQUARE_MATRIX), np.asarray(RIGHT_HAND_SIDE))
    assert jnp.allclose(solution, expected, atol=1e-4)
    ops = list_operations(profile)
    assert (
        ops.index("init")
        < ops.index("analyze")
        < ops.index("factorize")
        < ops.index("solve")
        < ops.index("track")
    )
    releases = select_records(profile, "release", "CuDSS")
    assert [release.outputs.get("note") for release in releases] == [
        "skipped under jit"
    ]


def test_cudss_unavailable_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    """`CuDSS()` raises `ImportError` with the `splineax[cudss]` install hint if the
    optional dependency is not available."""
    monkeypatch.setattr(_binding_module, "is_cudss_available", lambda: False)
    with pytest.raises(ImportError, match="splineax\\[cudss\\]"):
        CuDSS()


def test_init_converts_operator_to_csr(
    make_operator: OperatorFactory, fake_cudss: FakeCuDSS
) -> None:
    """`CuDSS.init` reads the operator into the CSR arrays its factorized token carries,
    matching the dense reference, for both `BCOO`- and `BCSR`-backed operators."""
    operator = make_operator(SQUARE_MATRIX)
    state = CuDSS().init(operator, {})
    assert isinstance(state, CuDSSState)
    assert jnp.allclose(_dense_from_token(state), SQUARE_MATRIX)


def test_init_handles_unsorted_bcsr(fake_cudss: FakeCuDSS) -> None:
    """`CuDSS.init` sorts a `BCSR` operator that is not marked as sorted, emits a
    `PerformanceWarning`, and factors the correct matrix."""
    bcoo = BCOO.fromdense(SQUARE_MATRIX)
    # Reverse the (already coalesced) index order to get an unsorted BCSR.
    unsorted_bcsr = BCSR.from_bcoo(
        BCOO((bcoo.data[::-1], bcoo.indices[::-1]), shape=bcoo.shape)
    )
    operator = BCSRLinearOperator(unsorted_bcsr)
    with pytest.warns(splx.PerformanceWarning, match="CuDSS"):
        state = CuDSS().init(operator, {})
    assert jnp.allclose(_dense_from_token(state), SQUARE_MATRIX)


def test_init_warns_for_an_unsorted_bcoo(fake_cudss: FakeCuDSS) -> None:
    """`CuDSS.init` emits a `PerformanceWarning` for a `BCOO` operator whose indices are
    not sorted, and factors the correct matrix."""
    bcoo = BCOO.fromdense(SQUARE_MATRIX)
    unsorted_bcoo = BCOO((bcoo.data[::-1], bcoo.indices[::-1]), shape=bcoo.shape)
    with pytest.warns(splx.PerformanceWarning, match="CuDSS"):
        state = CuDSS().init(BCOOLinearOperator(unsorted_bcoo), {})
    assert jnp.allclose(_dense_from_token(state), SQUARE_MATRIX)


def test_init_keeps_a_bcsr_tagged_as_sorted(fake_cudss: FakeCuDSS) -> None:
    """`CuDSS.init` uses the arrays of a `BCSR` operator with the
    `sparse_indices_sorted` tag as they are, without a sort or a warning."""
    sorted_bcsr = BCSR.fromdense(SQUARE_MATRIX)
    # The flag is off, so only the tag marks the matrix as sorted.
    matrix = BCSR(
        (sorted_bcsr.data, sorted_bcsr.indices, sorted_bcsr.indptr),
        shape=sorted_bcsr.shape,
    )
    operator = BCSRLinearOperator(matrix, splx.sparse_indices_sorted)
    with warnings.catch_warnings():
        warnings.simplefilter("error", splx.PerformanceWarning)
        state = CuDSS().init(operator, {})
    assert jnp.array_equal(state.token.columns, sorted_bcsr.indices)
    assert jnp.allclose(_dense_from_token(state), SQUARE_MATRIX)


def test_init_materializes_tagged_jacobian(fake_cudss: FakeCuDSS) -> None:
    """A tagged `lineax.JacobianLinearOperator` is materialized into the same CSR
    pattern as the equivalent `BCOOLinearOperator`."""

    def fn(x, args):
        del args
        return x * 2.0

    tag = splx.create_sparsity_pattern_tag(BCOO.fromdense(jnp.eye(4)))
    operator = lx.JacobianLinearOperator(fn, jnp.arange(4.0), tags=tag)
    state = CuDSS().init(operator, {})
    assert jnp.allclose(_dense_from_token(state), 2.0 * jnp.eye(4))


def test_init_rejects_non_square(fake_cudss: FakeCuDSS) -> None:
    """`init` raises `ValueError` for an operator that is not square."""
    wide = jnp.ones((2, 3))
    operator = BCOOLinearOperator(BCOO.fromdense(wide))
    with pytest.raises(ValueError, match="square"):
        CuDSS().init(operator, {})


def test_init_rejects_unsupported_operator(fake_cudss: FakeCuDSS) -> None:
    """`init` raises `TypeError` for a `MatrixLinearOperator`."""
    operator = lx.MatrixLinearOperator(SQUARE_MATRIX)
    with pytest.raises(TypeError, match="CuDSS"):
        CuDSS().init(operator, {})


def test_init_analyzes_and_factorizes_once(
    make_operator: OperatorFactory, fake_cudss: FakeCuDSS
) -> None:
    """`init` analyzes and factorizes once. Then `compute` only solves, and `release`
    frees the token."""
    operator = make_operator(SQUARE_MATRIX)
    solver = CuDSS()
    state = solver.init(operator, {})
    first = solver.compute(state, RIGHT_HAND_SIDE, {})[0]
    second = solver.compute(state, 2.0 * RIGHT_HAND_SIDE, {})[0]
    state.release()

    assert jnp.allclose(first, _expected(SQUARE_MATRIX))
    assert jnp.allclose(second, _expected(SQUARE_MATRIX, 2.0 * RIGHT_HAND_SIDE))
    assert len(fake_cudss.analyze_calls) == 1
    assert len(fake_cudss.factorize_calls) == 1
    assert len(fake_cudss.solve_calls) == 2
    assert len(fake_cudss.release_calls) == 1
    assert fake_cudss.registry_size() == 0


def test_compute_rejects_symbolic_only_state(
    fake_cudss: FakeCuDSS,
) -> None:
    """A state straight from `init_symbolic` is not solvable: `compute` must raise until
    `update` folds in an operator."""
    state = CuDSS().init_symbolic(BCOO.fromdense(SQUARE_MATRIX))
    with pytest.raises(ValueError, match="symbolic-only"):
        CuDSS().compute(state, RIGHT_HAND_SIDE, {})


def test_update_same_operator_is_a_no_op(
    make_operator: OperatorFactory, fake_cudss: FakeCuDSS
) -> None:
    """`update` with the same operator object returns the state unchanged, running no
    further analyze or factorize."""
    operator = make_operator(SQUARE_MATRIX)
    solver = CuDSS()
    state = solver.init(operator, {})
    updated = solver.update(state, operator)
    assert updated is state
    assert len(fake_cudss.analyze_calls) == 1
    assert len(fake_cudss.factorize_calls) == 1


def test_update_with_a_transposed_pattern_analyzes_again(
    fake_cudss: FakeCuDSS,
) -> None:
    """cuDSS has no transposed solve, so a factorization of `A` cannot serve an operator
    with the transposed pattern. `update` analyzes the new operator again."""
    solver = CuDSS()
    sparsity = BCOO.fromdense(SQUARE_MATRIX)
    first = BCOOLinearOperator(
        sparsity, tags=splx.create_sparsity_pattern_tag(sparsity)
    )
    state = solver.init(first, {})
    updated = solver.update(state, first.transpose())
    solution = solver.compute(updated, RIGHT_HAND_SIDE, {})[0]
    assert len(fake_cudss.analyze_calls) == 2
    assert jnp.allclose(
        solution,
        jnp.linalg.solve(np.asarray(SQUARE_MATRIX).T, np.asarray(RIGHT_HAND_SIDE)),
    )


def test_update_reuses_analysis_across_shared_pattern(
    fake_cudss: FakeCuDSS,
) -> None:
    """Two operators sharing a tag from `create_sparsity_pattern_tag` let `update` reuse
    the analysis: one analyze, a fresh factorize per operator, and correct solves for
    both.

    This is the threading the stateful API buys on cuDSS: `factorize` renames the
    token's registry entry rather than dropping the analysis, so no re-analysis is
    needed."""
    solver = CuDSS()
    sparsity = BCOO.fromdense(SQUARE_MATRIX)
    tag = splx.create_sparsity_pattern_tag(sparsity)
    first = BCOOLinearOperator(sparsity, tags=tag)
    second_matrix = 2.0 * SQUARE_MATRIX
    second = BCOOLinearOperator(BCOO.fromdense(second_matrix), tags=tag)

    state = solver.init(first, {})
    first_solution = solver.compute(state, RIGHT_HAND_SIDE, {})[0]
    state = solver.update(state, second)
    second_solution = solver.compute(state, RIGHT_HAND_SIDE, {})[0]
    state.release()

    assert jnp.allclose(first_solution, _expected(SQUARE_MATRIX))
    assert jnp.allclose(second_solution, _expected(second_matrix))
    assert len(fake_cudss.analyze_calls) == 1, (
        "the analysis must run exactly once, reused by both operators"
    )
    assert len(fake_cudss.factorize_calls) == 2


def test_update_new_pattern_reanalyzes(
    make_operator: OperatorFactory, fake_cudss: FakeCuDSS
) -> None:
    """`update` with an operator that shares no tag re-analyzes from scratch."""
    solver = CuDSS()
    state = solver.init(make_operator(SQUARE_MATRIX), {})
    other = make_operator(SQUARE_MATRIX + SQUARE_MATRIX.T)
    state = solver.update(state, other)
    assert len(fake_cudss.analyze_calls) == 2
    solution = solver.compute(state, RIGHT_HAND_SIDE, {})[0]
    state.release()
    assert jnp.allclose(solution, _expected(SQUARE_MATRIX + SQUARE_MATRIX.T))


def test_init_symbolic_then_update_reuses_analysis(
    make_operator: OperatorFactory, fake_cudss: FakeCuDSS
) -> None:
    """`init_symbolic` analyzes once. A later `update` with an operator of the same
    pattern factorizes without a new analysis."""
    solver = CuDSS()
    sparsity = BCOO.fromdense(SQUARE_MATRIX)
    tag = splx.create_sparsity_pattern_tag(sparsity)
    operator = BCOOLinearOperator(sparsity, tags=tag)

    state = solver.init_symbolic(sparsity)
    state = solver.update(state, operator)
    solution = solver.compute(state, RIGHT_HAND_SIDE, {})[0]
    state.release()

    assert jnp.allclose(solution, _expected(SQUARE_MATRIX))
    assert len(fake_cudss.analyze_calls) == 1
    assert len(fake_cudss.factorize_calls) == 1


def test_update_factorizes_under_the_default_reordering(
    fake_cudss: FakeCuDSS,
) -> None:
    """cuDSS only refactorizes under the COLAMD reorderings, so under the default one
    `update` factorizes again, keeping the analysis."""
    profile, solution = _profiled_update(CuDSSReordering.DEFAULT, 2.0 * SQUARE_MATRIX)
    assert not fake_cudss.refactorize_calls
    assert len(fake_cudss.analyze_calls) == 1
    factorizations = _cudss_records(profile, "factorize")
    assert [record.outputs.get("reason") for record in factorizations] == [
        None,
        "Reused analysis",
    ]
    assert jnp.allclose(solution, _expected(2.0 * SQUARE_MATRIX))


@pytest.mark.parametrize(
    "reordering", [CuDSSReordering.COLAMD, CuDSSReordering.BTF_COLAMD]
)
def test_update_refactorizes_under_colamd(
    fake_cudss: FakeCuDSS, reordering: CuDSSReordering
) -> None:
    """Under the COLAMD reorderings `update` refactorizes with the previous pivots, and
    keeps the result when those pivots stay well scaled for the new values."""
    profile, solution = _profiled_update(reordering, 2.0 * SQUARE_MATRIX)
    assert len(fake_cudss.refactorize_calls) == 1
    (refactorization,) = _cudss_records(profile, "refactorize")
    assert refactorization.outputs["reused"] is True
    assert refactorization.outputs["rcond"] > 1e-8
    assert "stable" in refactorization.outputs["reason"]
    assert jnp.allclose(solution, _expected(2.0 * SQUARE_MATRIX))


@pytest.mark.parametrize(
    "reordering", [CuDSSReordering.COLAMD, CuDSSReordering.BTF_COLAMD]
)
def test_update_falls_back_when_reused_pivots_go_bad(
    fake_cudss: FakeCuDSS, reordering: CuDSSReordering
) -> None:
    """When the new values leave the reused pivots badly scaled, `update` factorizes
    fresh instead. The second matrix shrinks the diagonal entry the first factorization
    pivoted on, the same case `KLU`'s fallback test uses."""
    second_dense = SQUARE_MATRIX.at[0, 0].set(1e-9)
    profile, solution = _profiled_update(reordering, second_dense)
    (refactorization,) = _cudss_records(profile, "refactorize")
    assert refactorization.outputs["reused"] is False
    assert refactorization.outputs["rcond"] <= 1e-8
    assert "unstable" in refactorization.outputs["reason"]
    assert jnp.allclose(solution, _expected(second_dense))


def test_linear_solve_threads_a_tracked_state(fake_cudss: FakeCuDSS) -> None:
    """`splineax.linear_solve` tracks the state after each solve, and the tracked state
    still reuses the analysis for an operator sharing the pattern."""
    first, second = create_shared_pattern_operators()
    solver = CuDSS()

    solution, state = splx.linear_solve(first, RIGHT_HAND_SIDE, solver)
    assert isinstance(state, CuDSSState)
    solution_second, state = splx.linear_solve(
        second, RIGHT_HAND_SIDE, solver, state=state
    )
    state.release()

    assert jnp.allclose(solution.value, _expected(SQUARE_MATRIX))
    assert jnp.allclose(solution_second.value, _expected(2.0 * SQUARE_MATRIX))
    assert len(fake_cudss.analyze_calls) == 1
    assert len(fake_cudss.factorize_calls) == 2


def test_release_under_jit_is_recorded_as_skipped(
    make_operator: OperatorFactory, fake_cudss: FakeCuDSS
) -> None:
    """A traced `release` is skipped, and a profile records that it was skipped, even
    though no result of the function depends on the record."""
    state = CuDSS().init(make_operator(SQUARE_MATRIX), {})
    profile = splx.create_solve_profile()
    with profile:
        eqx.filter_jit(lambda traced_state: traced_state.release())(state)
    releases = [record for record in profile.records if record.operation == "release"]
    assert [(record.solver, record.outputs.get("note")) for record in releases] == [
        (None, None),
        ("CuDSS", "skipped under jit"),
    ]
    state.release()


def test_profile_records_cudss_operations(fake_cudss: FakeCuDSS) -> None:
    """A solve profile records the analyze, the factorize per operator, the solves, and
    the release, with the `update` marked as reusing the analysis."""
    first, second = create_shared_pattern_operators()
    solver = CuDSS()

    profile = splx.create_solve_profile()
    with profile:
        _, state = splx.linear_solve(first, RIGHT_HAND_SIDE, solver)
        _, state = splx.linear_solve(second, RIGHT_HAND_SIDE, solver, state=state)
        state.release()

    operations = [
        record.operation for record in profile.records if record.solver == "CuDSS"
    ]
    assert operations == [
        "analyze",
        "factorize",
        "solve",
        "factorize",
        "solve",
        "release",
    ]
    update = next(record for record in profile.records if record.operation == "update")
    assert update.outputs["outcome"] == "reused"


@pytest.mark.parametrize("use_profile", [False, True])
@pytest.mark.parametrize(
    "reordering", [CuDSSReordering.DEFAULT, CuDSSReordering.COLAMD]
)
def test_token_keeps_the_analyzed_structure_buffers(
    fake_cudss: FakeCuDSS,
    monkeypatch: pytest.MonkeyPatch,
    reordering: CuDSSReordering,
    use_profile: bool,
) -> None:
    """Every state keeps the `offsets` and `columns` buffers that `analyze` received.

    Under the COLAMD reorderings, cuDSS reads these buffers again in the numeric phases.
    A copy in a new buffer lets the original buffer be freed while cuDSS still reads it.
    """
    analyzed_tokens = []
    analyze = fake_cudss.analyze

    def recording_analyze(*args: Any, **kwargs: Any) -> Any:
        token = analyze(*args, **kwargs)
        analyzed_tokens.append(token)
        return token

    monkeypatch.setattr(fake_cudss, "analyze", recording_analyze)
    first, second = create_shared_pattern_operators()
    solver = CuDSS(reordering=reordering)
    profile = splx.create_solve_profile()

    with profile if use_profile else contextlib.nullcontext():
        initial_state = solver.init(first, {})
        updated_state = solver.update(initial_state, second, {})
        _, tracked_state = splx.linear_solve(
            second, RIGHT_HAND_SIDE, solver, state=updated_state
        )
        tracked_state.release()

    (analyzed_token,) = analyzed_tokens
    expected = _structure_pointers(analyzed_token)
    for state in (initial_state, updated_state, tracked_state):
        assert _structure_pointers(state.token) == expected


def test_transpose_symmetric_reuses_factorization(fake_cudss: FakeCuDSS) -> None:
    """For a symmetric matrix, `transpose` reuses the token unchanged: no extra
    analyze/factorize calls."""
    symmetric_matrix = SQUARE_MATRIX + SQUARE_MATRIX.T
    operator = BCOOLinearOperator(BCOO.fromdense(symmetric_matrix), lx.symmetric_tag)
    solver = CuDSS()

    state = solver.init(operator, {})
    analyze_before = len(fake_cudss.analyze_calls)
    factorize_before = len(fake_cudss.factorize_calls)
    transposed_state, _ = solver.transpose(state, {})
    assert transposed_state.token is state.token
    solution = solver.compute(transposed_state, RIGHT_HAND_SIDE, {})[0]
    state.release()

    assert len(fake_cudss.analyze_calls) == analyze_before
    assert len(fake_cudss.factorize_calls) == factorize_before
    assert jnp.allclose(solution, _expected(symmetric_matrix.T))


def test_transpose_general_refactorizes(fake_cudss: FakeCuDSS) -> None:
    """For a general (untagged) matrix, `transpose` builds and factorizes a genuinely
    transposed token: cuDSS has no native transpose solve."""
    operator = BCOOLinearOperator(BCOO.fromdense(SQUARE_MATRIX))
    solver = CuDSS()

    state = solver.init(operator, {})
    analyze_before = len(fake_cudss.analyze_calls)
    transposed_state, _ = solver.transpose(state, {})
    assert transposed_state.token is not state.token
    solution = solver.compute(transposed_state, RIGHT_HAND_SIDE, {})[0]
    state.release()
    transposed_state.release()

    assert len(fake_cudss.analyze_calls) == analyze_before + 1
    assert jnp.allclose(solution, _expected(SQUARE_MATRIX.T))


def test_conj_real_is_noop(fake_cudss: FakeCuDSS) -> None:
    """`conj` returns the same state for a real operator."""
    operator = BCOOLinearOperator(BCOO.fromdense(SQUARE_MATRIX))
    solver = CuDSS()
    state = solver.init(operator, {})
    conj_state, _ = solver.conj(state, {})
    assert conj_state is state


def test_conj_complex_refactorizes(fake_cudss: FakeCuDSS) -> None:
    """For a complex matrix, `conj` reuses the pivots via `refactorize` (same
    magnitudes, so the existing pivoting stays valid) and solves correctly."""
    operator = BCOOLinearOperator(BCOO.fromdense(COMPLEX_MATRIX))
    solver = CuDSS()
    b = jnp.array([1.0 + 1.0j, 2.0 + 0.0j, 3.0 - 1.0j, 2.0j])

    state = solver.init(operator, {})
    conj_state, _ = solver.conj(state, {})
    assert conj_state.token is not state.token
    solution = solver.compute(conj_state, b, {})[0]
    state.release()

    assert fake_cudss.refactorize_calls, "conj on a complex state should refactorize"
    assert jnp.allclose(solution, _expected(jnp.asarray(COMPLEX_MATRIX).conj(), b))


@pytest.mark.cudss_gpu
def test_gpu_state_reuses_factorization_without_rebuilds(
    make_operator: OperatorFactory,
) -> None:
    """The reuse claim that holds, checked against cuDSS's own counter: one `factorize`,
    many right-hand sides, zero rebuilds. `solve` does not consume its token's id (only
    the numeric phases do), so the factorization stays resident for every solve."""
    from spineax import cudss as spineax_cudss

    solver = CuDSS()
    operator = make_operator(SQUARE_MATRIX)
    rebuilds_before = spineax_cudss.rebuild_count()

    state = solver.init(operator, {})
    for scale in [1.0, 2.0, 0.5, 3.0]:
        b = scale * RIGHT_HAND_SIDE
        solution = solver.compute(state, b, {})[0]
        expected = jnp.linalg.solve(np.asarray(SQUARE_MATRIX), np.asarray(b))
        assert jnp.allclose(solution, expected, atol=1e-5)
    state.release()

    assert spineax_cudss.rebuild_count() == rebuilds_before, (
        "solving repeatedly against one factorized token must not rebuild it"
    )


@pytest.mark.cudss_gpu
def test_gpu_threading_a_state_avoids_rebuilds(
    make_operator: OperatorFactory,
) -> None:
    """Threading the state through `update` for several matrices sharing one pattern
    costs no rebuilds at all.

    A numeric phase renames its registry entry (`BatchTokenRegistry::rekey` in spineax's
    solver.cpp) rather than destroying it, so the analysis survives and only the old id
    stops resolving. This is the premise the whole stateful reuse API rests on for
    cuDSS, so it is worth pinning down on real hardware.
    """
    from spineax import cudss as spineax_cudss

    solver = CuDSS()
    sparsity = BCOO.fromdense(SQUARE_MATRIX)
    tag = splx.create_sparsity_pattern_tag(sparsity)
    scales = [2.0, 0.5, 3.0, 1.5]
    rebuilds_before = spineax_cudss.rebuild_count()

    state = solver.init(BCOOLinearOperator(sparsity, tags=tag), {})
    solution = solver.compute(state, RIGHT_HAND_SIDE, {})[0]
    assert jnp.allclose(solution, _expected(SQUARE_MATRIX), atol=1e-5)
    for scale in scales:
        operator = BCOOLinearOperator(BCOO.fromdense(scale * SQUARE_MATRIX), tags=tag)
        state = solver.update(state, operator)
        solution = solver.compute(state, RIGHT_HAND_SIDE, {})[0]
        assert jnp.allclose(solution, _expected(scale * SQUARE_MATRIX), atol=1e-5)
    state.release()

    rebuilds = spineax_cudss.rebuild_count() - rebuilds_before
    assert rebuilds == 0, (
        f"threading the state should never rebuild the analysis, got {rebuilds}"
    )


@pytest.mark.cudss_gpu
def test_gpu_linear_solve_from_symbolic_state_keeps_one_registry_entry() -> None:
    """The reuse example from the GPU notebook. A state from `init_symbolic`, threaded
    through `splineax.linear_solve` for several matrices sharing one pattern, never
    rebuilds and holds a single registry entry, which `release` then retires.

    Unlike the test above, this goes through `splineax.linear_solve`, so every solve
    also runs `track`, and the state starts from an analysis with no values."""
    from spineax import cudss as spineax_cudss

    solver = CuDSS()
    sparsity = BCOO.fromdense(SQUARE_MATRIX)
    tag = splx.create_sparsity_pattern_tag(sparsity)
    registry_before = spineax_cudss.registry_size()
    rebuilds_before = spineax_cudss.rebuild_count()

    state = solver.init_symbolic(sparsity)
    for scale in [1.0, 2.0, 0.5, 3.0, 1.5]:
        operator = BCOOLinearOperator(BCOO.fromdense(scale * SQUARE_MATRIX), tags=tag)
        solution, state = splx.linear_solve(
            operator, RIGHT_HAND_SIDE, solver, state=state
        )
        assert jnp.allclose(solution.value, _expected(scale * SQUARE_MATRIX), atol=1e-5)
    registry_while_live = spineax_cudss.registry_size()
    state.release()

    assert registry_while_live == registry_before + 1, (
        "one analysis renamed through every factorize should be one registry entry"
    )
    assert spineax_cudss.registry_size() == registry_before, (
        "releasing the state should retire its token"
    )
    rebuilds = spineax_cudss.rebuild_count() - rebuilds_before
    assert rebuilds == 0, f"the analysis was evicted and rebuilt {rebuilds} times"


@pytest.mark.cudss_gpu
@pytest.mark.parametrize(
    "reordering", [CuDSSReordering.COLAMD, CuDSSReordering.BTF_COLAMD]
)
def test_gpu_colamd_update_refactorizes_and_falls_back(
    reordering: CuDSSReordering,
) -> None:
    """Under the COLAMD reorderings, real cuDSS refactorizes when the reused pivots stay
    well scaled, and factorizes fresh when new values shrink the entry the first
    factorization pivoted on. Every solve stays correct and nothing is rebuilt."""
    from spineax import cudss as spineax_cudss

    rebuilds_before = spineax_cudss.rebuild_count()
    profile, stable_solution = _profiled_update(reordering, 2.0 * SQUARE_MATRIX)
    (refactorization,) = _cudss_records(profile, "refactorize")
    assert refactorization.outputs["reused"] is True
    assert jnp.allclose(stable_solution, _expected(2.0 * SQUARE_MATRIX), atol=1e-5)

    shrunk_pivot = SQUARE_MATRIX.at[0, 0].set(1e-9)
    profile, fallback_solution = _profiled_update(reordering, shrunk_pivot)
    (refactorization,) = _cudss_records(profile, "refactorize")
    assert refactorization.outputs["reused"] is False
    assert jnp.allclose(fallback_solution, _expected(shrunk_pivot), atol=1e-5)

    rebuilds = spineax_cudss.rebuild_count() - rebuilds_before
    assert rebuilds == 0, f"a factorization was evicted and rebuilt {rebuilds} times"


@pytest.mark.cudss_gpu
@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64, jnp.complex128])
def test_gpu_solves_in_every_supported_dtype(
    make_operator: OperatorFactory, dtype, enable_x64: None
) -> None:
    """cuDSS supports f32/f64/complex directly, with no upcasting, unlike `Pardiso`.

    Needs `enable_x64`, without which JAX silently truncates the 64-bit cases back to
    32-bit and the test would pass while proving nothing.
    """
    matrix = SQUARE_MATRIX.astype(dtype)
    b = RIGHT_HAND_SIDE.astype(dtype)
    operator = make_operator(matrix)
    solver = CuDSS()

    state = solver.init(operator, {})
    solution = solver.compute(state, b, {})[0]
    state.release()

    assert solution.dtype == dtype
    expected = jnp.linalg.solve(np.asarray(matrix), np.asarray(b))
    assert jnp.allclose(solution, expected, atol=1e-4)


@pytest.mark.cudss_gpu
def test_gpu_general_transpose_solves_correctly(make_operator: OperatorFactory) -> None:
    """On a GPU, a transposed state solves the transposed system."""
    operator = make_operator(SQUARE_MATRIX)
    solver = CuDSS()
    expected = jnp.linalg.solve(
        np.asarray(SQUARE_MATRIX).T, np.asarray(RIGHT_HAND_SIDE)
    )

    state = solver.init(operator, {})
    transposed_state, _ = solver.transpose(state, {})
    solution = solver.compute(transposed_state, RIGHT_HAND_SIDE, {})[0]
    state.release()
    transposed_state.release()

    assert jnp.allclose(solution, expected, atol=1e-5)


@pytest.mark.cudss_gpu
def test_gpu_gradients_match_dense_reference(make_operator: OperatorFactory) -> None:
    """On a GPU, the gradient of a solve with respect to the matrix values matches a
    dense solve.
    """
    dense = np.asarray(SQUARE_MATRIX)
    b = np.asarray(RIGHT_HAND_SIDE)

    def solve_with_cudss(values):
        operator = make_operator(SQUARE_MATRIX.at[SQUARE_MATRIX != 0].set(values))
        return lx.linear_solve(operator, RIGHT_HAND_SIDE, solver=CuDSS()).value.sum()

    def solve_dense(values):
        matrix = jnp.asarray(dense).at[jnp.asarray(dense) != 0].set(values)
        return jnp.linalg.solve(matrix, jnp.asarray(b)).sum()

    nonzero_values = SQUARE_MATRIX[SQUARE_MATRIX != 0]
    grad_cudss = jax.grad(solve_with_cudss)(nonzero_values)
    grad_dense = jax.grad(solve_dense)(nonzero_values)
    assert jnp.allclose(grad_cudss, grad_dense, atol=1e-4)


def test_transpose_of_a_symbolic_state_analyzes_without_factorizing(
    fake_cudss: FakeCuDSS,
) -> None:
    """`transpose` of a symbolic-only state analyzes the transposed general matrix and
    does not factorize it, since the state holds no values."""
    operator = BCOOLinearOperator(BCOO.fromdense(SQUARE_MATRIX))
    solver = CuDSS()
    state = solver.init_symbolic(operator, {})
    analyze_before = len(fake_cudss.analyze_calls)
    transposed_state, _ = solver.transpose(state, {})
    state.release()
    transposed_state.release()
    assert isinstance(transposed_state.factorization, SymbolicAnalysisOnly)
    assert len(fake_cudss.analyze_calls) == analyze_before + 1
    assert not fake_cudss.factorize_calls


def test_assume_full_rank_is_true(fake_cudss: FakeCuDSS) -> None:
    """`assume_full_rank` returns `True` for `CuDSS`."""
    assert CuDSS().assume_full_rank() is True


def test_conjugate_solve_conjugates_the_right_hand_side_and_the_solution(
    fake_cudss: FakeCuDSS,
) -> None:
    """With `conjugate_solve`, `_cudss_solve` solves `conj(A) conj(x) = conj(b)`, which
    is the transposed solve for a Hermitian matrix type."""
    operator = BCOOLinearOperator(BCOO.fromdense(COMPLEX_MATRIX))
    state = CuDSS().init(operator, {})
    vector = jnp.array([1.0 + 1.0j, 2.0 + 0.0j, 3.0 - 1.0j, 2.0j])
    # `FakeCuDSS` has the functions of the `spineax.cudss` module that the solve calls.
    cudss = cast(ModuleType, fake_cudss)
    solution = _solver_module._cudss_solve(cudss, state.token, vector, None, True)
    state.release()
    expected = jnp.conj(jnp.linalg.solve(COMPLEX_MATRIX, jnp.conj(vector)))
    assert jnp.allclose(solution, expected, atol=1e-5)
