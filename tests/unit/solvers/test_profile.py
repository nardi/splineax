"""Tests for `splineax.SolveProfile`, the opt-in debugging log of solver operations.

A `SolveProfile` (created with `create_solve_profile`, entered with `with`) records the generic
stateful-API operations (`init`, `update`, `compute`, `track`, `release`) and the
solver-specific operations nested under them (`KLU.analyze`, `KLU.refactor`, ...), grouped
into state-sequences. These tests check that the right operations are recorded in order, that
reuse and rebuild are distinguished, that iterative refinement records its steps, that tracing
adds nothing outside any `with` block, that solves stay in program order under `jit`, `vmap`,
and both autodiff modes, that independent profiles stay independent, and that
`profile_solves` profiles a jitted function correctly across repeated calls. They lean on the
`solver`/`make_operator`/`enable_x64` fixtures from [conftest.py](conftest.py).
"""

from __future__ import annotations

import itertools
import threading
from collections.abc import Callable
from typing import Any, cast

import equinox as eqx
import jax
import jax.numpy as jnp
import lineax as lx
import numpy as np
import pytest
from jax.experimental.sparse import BCOO
from jaxtyping import Array, PyTree
from lineax import AbstractLinearOperator
from lineax._solution import RESULTS

import splineax as splx
from splineax import HybridDirectIterative, IterativeRefinement, ProfileRecord
from splineax.operators._sparsity_patterns import SparsityPatternLike
from splineax.profiling._context import find_active_profile
from splineax.profiling._recording import record_operation
from splineax.solvers._protocols import SparseLinearSolver

from ...conftest import SparseSolverCase
from .conftest import RIGHT_HAND_SIDE, SQUARE_MATRIX, OperatorFactory


def _ops(profile: splx.SolveProfile) -> list[str]:
    return [record.operation for record in profile.records]


class _NoFilter:
    """Sentinel distinguishing "no `solver` filter given" from the meaningful `solver=None`."""


_NO_FILTER = _NoFilter()


def _by_op(
    profile: splx.SolveProfile,
    operation: str,
    solver: str | None | _NoFilter = _NO_FILTER,
) -> list[ProfileRecord]:
    records = [r for r in profile.records if r.operation == operation]
    if not isinstance(solver, _NoFilter):
        records = [r for r in records if r.solver == solver]
    return records


def test_no_active_profile_outside_context() -> None:
    """With no `SolveProfile` entered there is no active profile, so nothing is ever recorded."""
    assert find_active_profile() is None
    with splx.create_solve_profile():
        assert find_active_profile() is not None
    assert find_active_profile() is None


def _compile_probe_under(profile: splx.SolveProfile) -> Callable[[Array], Array]:
    """Compile a function that records one `probe` operation each time it runs.

    The function is traced while `profile` is entered, which is what puts the record into the
    traced program. The returned function can then be run on any thread, at any time.
    """

    def probe(value: Array) -> Array:
        return record_operation(value, "probe") + 1.0

    with profile:
        return jax.jit(probe).lower(jnp.zeros(())).compile()


def _run_on_another_thread(compiled: Callable[[Array], Array]) -> None:
    """Run `compiled` to completion on a new thread, which has no profile entered."""
    worker = threading.Thread(
        target=lambda: jax.block_until_ready(compiled(jnp.zeros(())))
    )
    worker.start()
    worker.join()


def test_callback_on_another_thread_reaches_the_open_profile() -> None:
    """A callback that fires on a thread with no profile entered still lands in the profile
    that is open elsewhere. XLA runs larger programs on threads of its own, so this is the
    normal case for them, not an edge case."""
    profile = splx.create_solve_profile()
    compiled = _compile_probe_under(profile)
    with profile:
        _run_on_another_thread(compiled)
    assert [record.operation for record in profile.records] == ["probe"]


def test_callback_after_the_profile_closes_records_nothing() -> None:
    """Once the `with` block is over no profile is open, so a callback that fires later on any
    thread is dropped instead of reaching the closed profile."""
    profile = splx.create_solve_profile()
    compiled = _compile_probe_under(profile)
    _run_on_another_thread(compiled)
    assert profile.records == []


def test_callback_prefers_the_profile_of_its_own_thread() -> None:
    """With a profile open on another thread too, a callback that fires on a thread that has its
    own profile entered appends into that one."""
    outer = splx.create_solve_profile()
    inner = splx.create_solve_profile()
    compiled = _compile_probe_under(inner)
    with outer:
        with inner:
            jax.block_until_ready(compiled(jnp.zeros(())))
    assert outer.records == []
    assert [record.operation for record in inner.records] == ["probe"]


def test_empty_block_records_nothing() -> None:
    """A profile with no solves in it collects no records and renders as empty."""
    profile = splx.create_solve_profile()
    with profile:
        pass
    assert profile.records == []
    assert profile.sequences == []
    assert "empty" in profile.render(color=False)


def test_records_generic_operations(
    make_operator: OperatorFactory, solver: lx.AbstractLinearSolver
) -> None:
    """A solve inside the context opens with a generic `init`, runs a `compute`, and lands in
    a single state-sequence, for every backend."""
    operator = make_operator(SQUARE_MATRIX)
    profile = splx.create_solve_profile()
    with profile:
        _, state = splx.linear_solve(operator, RIGHT_HAND_SIDE, solver)
        state.release()
    ops = _ops(profile)
    assert ops[0] == "init"
    assert "compute" in ops
    assert len(profile.sequences) == 1
    # A generic `init` carries no solver. The work under it does.
    assert _by_op(profile, "init")[0].solver is None
    assert any(record.solver is not None for record in profile.records)


@pytest.mark.cpu_only
def test_klu_nests_native_operations_in_order(
    make_operator: OperatorFactory, enable_x64: None
) -> None:
    """`KLU`'s analyze, factor, and triangular solve are recorded as `KLU.*` operations, in
    that order."""
    operator = make_operator(SQUARE_MATRIX)
    profile = splx.create_solve_profile()
    with profile:
        _, state = splx.linear_solve(operator, RIGHT_HAND_SIDE, splx.KLU())
        state.release()
    ops = _ops(profile)
    assert ops.index("analyze") < ops.index("factor") < ops.index("solve_with_numeric")
    assert _by_op(profile, "analyze")[0].solver == "KLU"
    # The solve reports the rebuild reason: the resident factorization was a cache hit.
    solves = _by_op(profile, "solve_with_numeric", "KLU")
    assert solves[0].outputs["rebuild"] == "none"
    # The native free operations nest under `release`.
    assert _by_op(profile, "free_numeric", "KLU") and _by_op(
        profile, "free_symbolic", "KLU"
    )


@pytest.mark.cpu_only
def test_update_reuses_analysis_on_shared_pattern(enable_x64: None) -> None:
    """`update` on a shared tag from `create_sparsity_pattern_tag` records a `reused` outcome and a
    `KLU.refactor` carrying a finite `rcond`, rather than a fresh analyze."""
    sparsity = BCOO.fromdense(SQUARE_MATRIX)
    tag = splx.create_sparsity_pattern_tag(sparsity)
    first = splx.BCOOLinearOperator(sparsity, tags=tag)
    second = splx.BCOOLinearOperator(BCOO.fromdense(2.0 * SQUARE_MATRIX), tags=tag)
    profile = splx.create_solve_profile()
    with profile:
        _, state = splx.linear_solve(first, RIGHT_HAND_SIDE, splx.KLU())
        _, state = splx.linear_solve(second, RIGHT_HAND_SIDE, splx.KLU(), state=state)
        state.release()
    updates = _by_op(profile, "update")
    assert [update.outputs["outcome"] for update in updates] == ["reused"]
    refactors = _by_op(profile, "refactor", "KLU")
    assert len(refactors) == 1
    assert refactors[0].outputs["reused"] is True
    rcond = refactors[0].outputs["rcond"]
    assert isinstance(rcond, float) and rcond > 0.0
    reason = refactors[0].outputs["reason"]
    assert isinstance(reason, str) and "stable" in reason
    # The refactor reports the rebuild reason of the numeric handle it refreshed.
    assert refactors[0].outputs["rebuild"] == "none"
    # Reusing the analysis means no second analyze was recorded.
    assert _ops(profile).count("analyze") == 1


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
    assert _ops(profile) == ["init_symbolic", "init_symbolic"]


@pytest.mark.cpu_only
def test_symbolic_state_records_factor_reason(enable_x64: None) -> None:
    """A first `update` on a symbolic-only state factors (there is no numeric to refactor),
    and the profile says so."""
    sparsity = BCOO.fromdense(SQUARE_MATRIX)
    tag = splx.create_sparsity_pattern_tag(sparsity)
    operator = splx.BCOOLinearOperator(sparsity, tags=tag)
    solver = splx.KLU()
    profile = splx.create_solve_profile()
    with profile:
        state = solver.init_symbolic(sparsity)
        state = solver.update(state, operator)
        state.release()
    factors = _by_op(profile, "factor", "KLU")
    assert len(factors) == 1
    assert factors[0].outputs["reason"] == "No prior factorization"


@pytest.mark.cpu_only
def test_update_rebuilds_on_changed_pattern(enable_x64: None) -> None:
    """`update` with a different sparsity pattern records a `rebuilt` outcome and re-analyzes,
    so a lost reuse is explicit in the log."""
    first = splx.BCOOLinearOperator(BCOO.fromdense(SQUARE_MATRIX))
    # A different sparsity pattern (reversed rows), so the tags cannot match.
    second = splx.BCOOLinearOperator(BCOO.fromdense(SQUARE_MATRIX[::-1]))
    profile = splx.create_solve_profile()
    with profile:
        _, state = splx.linear_solve(first, RIGHT_HAND_SIDE, splx.KLU())
        _, state = splx.linear_solve(second, RIGHT_HAND_SIDE, splx.KLU(), state=state)
        state.release()
    updates = _by_op(profile, "update")
    assert [update.outputs["outcome"] for update in updates] == ["rebuilt"]
    # The rebuild is motivated: neither operator carries a sparsity tag to match on.
    reason = updates[0].outputs["reason"]
    assert isinstance(reason, str) and "tag" in reason
    # A rebuild re-analyzes, so there are two analyze operations and still one sequence.
    assert _ops(profile).count("analyze") == 2
    assert len(profile.sequences) == 1


@pytest.mark.cudss_gpu
def test_cudss_nests_native_operations_in_order(make_operator: OperatorFactory) -> None:
    """`CuDSS`'s analyze, factorize, and solve are recorded as `CuDSS.*` operations, in
    that order, and an eager `release` really frees the cache entry."""
    operator = make_operator(SQUARE_MATRIX)
    profile = splx.create_solve_profile()
    with profile:
        _, state = splx.linear_solve(operator, RIGHT_HAND_SIDE, splx.CuDSS())
        state.release()
    ops = _ops(profile)
    assert ops.index("analyze") < ops.index("factorize") < ops.index("solve")
    assert _by_op(profile, "analyze")[0].solver == "CuDSS"
    releases = _by_op(profile, "release", "CuDSS")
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
    updates = _by_op(profile, "update")
    assert [update.outputs["outcome"] for update in updates] == ["reused", "rebuilt"]
    assert updates[1].outputs["reason"] == "Different sparsity tag"
    # One analyze for the first two operators, and a second for the changed pattern.
    assert len(_by_op(profile, "analyze", "CuDSS")) == 2
    factorizations = _by_op(profile, "factorize", "CuDSS")
    assert len(factorizations) == 3
    assert factorizations[1].outputs["reason"] == "Reused analysis"


@pytest.mark.cudss_gpu
def test_cudss_records_under_jit() -> None:
    """Profiling a jitted `CuDSS` solve records every operation in program order, and the
    `release` traced inside `jit` is recorded as skipped.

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
    ops = _ops(profile)
    assert (
        ops.index("init")
        < ops.index("analyze")
        < ops.index("factorize")
        < ops.index("solve")
        < ops.index("track")
    )
    releases = _by_op(profile, "release", "CuDSS")
    assert [release.outputs.get("note") for release in releases] == [
        "skipped under jit"
    ]


@pytest.mark.cpu_only
def test_two_lineages_are_separate_sequences(enable_x64: None) -> None:
    """Two independent `init` ... `release` lineages in one block are two sequences."""
    operator = splx.BCOOLinearOperator(BCOO.fromdense(SQUARE_MATRIX))
    profile = splx.create_solve_profile()
    with profile:
        _, first = splx.linear_solve(operator, RIGHT_HAND_SIDE, splx.KLU())
        first.release()
        _, second = splx.linear_solve(operator, RIGHT_HAND_SIDE, splx.KLU())
        second.release()
    assert len(profile.sequences) == 2
    assert all(sequence[0].operation == "init" for sequence in profile.sequences)


@pytest.mark.cpu_only
def test_independent_profiles_do_not_cross_talk(enable_x64: None) -> None:
    """Entering a second profile after the first has exited only ever adds to the second."""
    operator = splx.BCOOLinearOperator(BCOO.fromdense(SQUARE_MATRIX))

    profile1 = splx.create_solve_profile()
    with profile1:
        _, state = splx.linear_solve(operator, RIGHT_HAND_SIDE, splx.KLU())
        state.release()
    first_count = len(profile1.records)
    assert first_count > 0

    profile2 = splx.create_solve_profile()
    with profile2:
        _, state = splx.linear_solve(operator, RIGHT_HAND_SIDE, splx.KLU())
        state.release()
    assert len(profile1.records) == first_count
    assert len(profile2.records) > 0


@pytest.mark.cpu_only
def test_reentering_same_profile_accumulates(enable_x64: None) -> None:
    """Entering the same `SolveProfile` object a second time adds further records to it."""
    operator = splx.BCOOLinearOperator(BCOO.fromdense(SQUARE_MATRIX))
    profile = splx.create_solve_profile()
    with profile:
        _, state = splx.linear_solve(operator, RIGHT_HAND_SIDE, splx.KLU())
        state.release()
    first_count = len(profile.records)
    with profile:
        _, state = splx.linear_solve(operator, RIGHT_HAND_SIDE, splx.KLU())
        state.release()
    assert len(profile.records) > first_count


@pytest.mark.cpu_only
def test_call_outside_block_after_entering_records_nothing_further(
    enable_x64: None,
) -> None:
    """A call to an already-compiled jitted function, made after the profile that compiled it
    has exited, records nothing further. The callback baked into that compiled executable
    looks up the active profile fresh each time it fires, so it sees none active and no-ops,
    rather than keep appending into a profile whose `with` block has already closed."""
    sparsity = BCOO.fromdense(SQUARE_MATRIX)
    indices, shape = sparsity.indices, sparsity.shape

    @eqx.filter_jit
    def run(data: Array) -> int:
        operator = splx.BCOOLinearOperator(
            BCOO((data, indices), shape=shape, indices_sorted=True)
        )
        _, state = splx.linear_solve(operator, RIGHT_HAND_SIDE, splx.KLU())
        state.release()
        return state.shape[0]

    profile = splx.create_solve_profile()
    with profile:
        run(sparsity.data)
    first_count = len(profile.records)
    assert first_count > 0

    # Same shape, so this is a cache hit against the executable built above, and it runs
    # outside any profile.
    run(sparsity.data)
    assert len(profile.records) == first_count


class _JacobiState(eqx.Module):
    """State of `_JacobiSolver`: the operator's diagonal and the operator itself."""

    diagonal: Array
    operator: AbstractLinearOperator

    def release(self) -> None:
        """No-op, since a Jacobi state owns nothing to free."""


class _JacobiSolver(lx.AbstractLinearSolver[_JacobiState]):
    """A weak stateful solver (one Jacobi sweep, `x = b / diag(A)`), only for these tests.

    Wrapped in `IterativeRefinement` the correction loop becomes a Jacobi iteration that
    needs several steps to converge, so the profile records more than one `refine_step`.
    """

    def init(
        self, operator: AbstractLinearOperator, options: dict[str, Any] = {}
    ) -> _JacobiState:
        del options
        return _JacobiState(jnp.diag(operator.as_matrix()), operator)

    def update(
        self,
        state: _JacobiState,
        operator: AbstractLinearOperator,
        options: dict[str, Any] = {},
    ) -> _JacobiState:
        return self.init(operator, options)

    def compute(
        self, state: _JacobiState, vector: PyTree[Array], options: dict[str, Any]
    ) -> tuple[PyTree[Array], RESULTS, dict[str, Any]]:
        del options
        return vector / state.diagonal, RESULTS.successful, {}

    def transpose(
        self, state: _JacobiState, options: dict[str, Any]
    ) -> tuple[_JacobiState, dict[str, Any]]:
        del options
        transposed = state.operator.transpose()
        return _JacobiState(jnp.diag(transposed.as_matrix()), transposed), {}

    def conj(
        self, state: _JacobiState, options: dict[str, Any]
    ) -> tuple[_JacobiState, dict[str, Any]]:
        del options
        return state, {}

    def assume_full_rank(self) -> bool:
        return True

    def init_symbolic(
        self, sparsity: SparsityPatternLike, options: dict[str, Any] = {}
    ) -> _JacobiState:
        """Not supported: a dense Jacobi sweep has no sparsity pattern to analyze."""
        raise NotImplementedError(
            "_JacobiSolver has no symbolic phase; it only satisfies "
            "`SparseLinearSolver` so `IterativeRefinement` can wrap it in these tests."
        )


def _jacobi_refinement(tol: float, max_steps: int) -> HybridDirectIterative:
    # The stand-in implements only `AbstractLinearSolver`, so the sparse protocol check
    # rejects it. At runtime `IterativeRefinement` calls only the shared solver methods.
    return IterativeRefinement(
        cast(SparseLinearSolver[Any], _JacobiSolver()), tol=tol, max_steps=max_steps
    )


def test_iterative_refinement_records_steps(enable_x64: None) -> None:
    """Iterative refinement records one `refine_start`, one `refine_step` per correction with
    an increasing step and a non-increasing residual, and a converged `refine_result`, all as
    `IterativeRefinement.*` operations nested under a single `compute`."""
    operator = splx.BCOOLinearOperator(BCOO.fromdense(SQUARE_MATRIX))
    solver = _jacobi_refinement(tol=1e-8, max_steps=50)
    profile = splx.create_solve_profile()
    with profile:
        solution = lx.linear_solve(operator, RIGHT_HAND_SIDE, solver=solver).value
    assert jnp.allclose(
        solution,
        jnp.linalg.solve(np.asarray(SQUARE_MATRIX), np.asarray(RIGHT_HAND_SIDE)),
        atol=1e-6,
    )
    ops = _ops(profile)
    assert ops.count("refine_start") == 1
    assert ops.count("refine_result") == 1
    assert ops.count("compute") == 1
    steps = _by_op(profile, "refine_step", "Richardson")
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
    result = _by_op(profile, "refine_result")[0]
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
    # Only the plain `KLU` operations ran: no refine_start, refine_step, or refine_result.
    assert not any(record.operation.startswith("refine") for record in profile.records)
    assert _ops(profile).count("compute") == 1


def test_refinement_exhausting_steps_still_records(enable_x64: None) -> None:
    """A refinement that exhausts `max_steps` without converging still records its
    `refine_start`, every `refine_step`, and a `refine_result` with
    `converged=False`."""
    solver = _jacobi_refinement(tol=1e-14, max_steps=3)
    operator = splx.BCOOLinearOperator(BCOO.fromdense(SQUARE_MATRIX))
    profile = splx.create_solve_profile()
    with profile:
        solution, state = splx.linear_solve(
            operator, RIGHT_HAND_SIDE, solver, throw=False
        )
    assert solution.result == lx.RESULTS.max_steps_reached
    assert jnp.isnan(solution.value).all()
    ops = _ops(profile)
    assert ops.count("refine_start") == 1
    assert ops.count("refine_result") == 1
    steps = _by_op(profile, "refine_step", "Richardson")
    assert [record.outputs["step"] for record in steps] == [1, 2, 3]
    assert _by_op(profile, "refine_result")[0].outputs["converged"] is False


@pytest.mark.cpu_only
def test_profile_of_vmap_and_grad_plain_solve(enable_x64: None) -> None:
    """A plain solve under `jax.vmap`, `jax.grad`, `jax.jacfwd`, and `jax.jacrev` runs
    and records its operations, so the callbacks compose with batching and both
    autodiff modes."""
    sparsity = BCOO.fromdense(SQUARE_MATRIX)
    indices, shape = sparsity.indices, sparsity.shape

    def solve(data: Array, rhs: Array) -> Array:
        operator = splx.BCOOLinearOperator(
            BCOO((data, indices), shape=shape, indices_sorted=True)
        )
        solution, state = splx.linear_solve(operator, rhs, splx.KLU())
        return solution.value

    data = sparsity.data
    batched = jnp.stack([RIGHT_HAND_SIDE, 2 * RIGHT_HAND_SIDE])
    for name, fn in (
        ("vmap", jax.vmap(solve, in_axes=(None, 0))),
        ("grad", jax.grad(lambda d, b: solve(d, b).sum())),
        ("jacfwd", jax.jacfwd(solve)),
        ("jacrev", jax.jacrev(solve)),
    ):
        profile = splx.create_solve_profile()
        with profile:
            if name == "vmap":
                fn(data, batched)
            else:
                fn(data, RIGHT_HAND_SIDE)
        assert len(profile.records) > 0, f"{name} recorded nothing"


@pytest.mark.cpu_only
def test_records_under_jit(enable_x64: None) -> None:
    """Profiling works through `jax.jit`: every expected operation is recorded, and the
    operations that depend on each other are in the order of their dependencies."""
    sparsity = BCOO.fromdense(SQUARE_MATRIX)
    indices, shape = sparsity.indices, sparsity.shape

    @eqx.filter_jit
    def run(data: Array) -> int:
        operator = splx.BCOOLinearOperator(
            BCOO((data, indices), shape=shape, indices_sorted=True)
        )
        _, state = splx.linear_solve(operator, RIGHT_HAND_SIDE, splx.KLU())
        state.release()
        return state.shape[0]

    profile = splx.create_solve_profile()
    with profile:
        run(sparsity.data)
    ops = _ops(profile)
    for expected in (
        "init",
        "analyze",
        "factor",
        "solve_with_numeric",
        "track",
        "release",
    ):
        assert expected in ops
    # Each operation depends on the previous one, so the order is fixed under `jit`.
    assert (
        ops.index("init")
        < ops.index("analyze")
        < ops.index("factor")
        < ops.index("solve_with_numeric")
        < ops.index("release")
    )


def _make_chained_solves(sparsity: BCOO) -> Callable[[Array, Array], Array]:
    """Build a function that solves twice through one threaded state, then releases it.

    Both operators carry `sparsity`'s indices and one shared tag, so the second solve runs
    an `update` against the state the first solve returned.
    """
    tag = splx.create_sparsity_pattern_tag(sparsity)

    def operator_of(values: Array) -> splx.BCOOLinearOperator:
        return splx.BCOOLinearOperator(
            BCOO(
                (values, sparsity.indices),
                shape=sparsity.shape,
                indices_sorted=True,
            ),
            tags=tag,
        )

    def chained_solves(data: Array, rhs: Array) -> Array:
        first, state = splx.linear_solve(operator_of(data), rhs, splx.KLU())
        second, state = splx.linear_solve(
            operator_of(2.0 * data), first.value, splx.KLU(), state=state
        )
        state.release()
        return second.value.sum()

    return chained_solves


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    ("transform", "batch_rhs", "expected_ops", "fixed_order"),
    [
        (
            eqx.filter_jit,
            False,
            ["init", "compute", "track", "update", "compute", "track", "release"],
            True,
        ),
        (
            lambda fn: eqx.filter_jit(jax.vmap(fn, in_axes=(None, 0))),
            True,
            ["init", "compute", "track", "update", "compute", "track", "release"],
            True,
        ),
        # The tangent solves do not depend on the `track` of the primal solves, so their
        # place in the log is not defined.
        (
            lambda fn: eqx.filter_jit(jax.jacfwd(fn, argnums=1)),
            False,
            [
                "init",
                "compute",
                "compute",
                "track",
                "update",
                "compute",
                "compute",
                "track",
                "release",
            ],
            False,
        ),
        # The backward solves depend on nothing after the forward pass, so their place
        # in the log is not defined either.
        (
            lambda fn: eqx.filter_jit(jax.grad(fn, argnums=1)),
            False,
            [
                "init",
                "compute",
                "track",
                "update",
                "compute",
                "track",
                "release",
                "compute",
                "compute",
            ],
            False,
        ),
    ],
    ids=["jit", "vmap", "jacfwd", "grad"],
)
def test_generic_operations_in_program_order_under_transforms(
    enable_x64: None,
    transform: Callable[[Callable[[Array, Array], Array]], Callable[..., Any]],
    batch_rhs: bool,
    expected_ops: list[str],
    fixed_order: bool,
) -> None:
    """Under `jit`, `vmap`, `jacfwd`, and `grad`, the log has the generic operations of two
    chained solves. The primal operations are in the order of their dependencies. The
    derivative solves have no dependency on later operations, so the test compares only
    the operations of those logs."""
    sparsity = BCOO.fromdense(SQUARE_MATRIX)
    chained_solves = _make_chained_solves(sparsity)
    rhs = (
        jnp.stack([RIGHT_HAND_SIDE, 2.0 * RIGHT_HAND_SIDE])
        if batch_rhs
        else RIGHT_HAND_SIDE
    )
    profile = splx.create_solve_profile()
    with profile:
        jax.block_until_ready(transform(chained_solves)(sparsity.data, rhs))
    generic_ops = [
        record.operation for record in profile.records if record.solver is None
    ]
    if fixed_order:
        assert generic_ops == expected_ops
    else:
        assert sorted(generic_ops) == sorted(expected_ops)


@pytest.mark.cpu_only
def test_stateful_transform_profiles_one_sequence_in_program_order(
    enable_x64: None,
) -> None:
    """A jitted `thread_solver_state` of two naive `lineax.linear_solve` calls records
    one sequence in program order. The `init` that `lineax` runs itself has no record.
    The transform uses the threaded state instead of the state of this `init`, so the
    `init` is removed."""
    sparsity = BCOO.fromdense(SQUARE_MATRIX)
    tag = splx.create_sparsity_pattern_tag(sparsity)
    first = splx.BCOOLinearOperator(sparsity, tags=tag)
    second = splx.BCOOLinearOperator(BCOO.fromdense(2.0 * SQUARE_MATRIX), tags=tag)

    @eqx.filter_jit
    @splx.thread_solver_state
    def solve_two(
        first: splx.BCOOLinearOperator, second: splx.BCOOLinearOperator
    ) -> tuple[lx.Solution, lx.Solution]:
        # The full `Solution`s are returned, so their `state` fields stay live.
        return (
            lx.linear_solve(first, RIGHT_HAND_SIDE, splx.KLU()),
            lx.linear_solve(second, RIGHT_HAND_SIDE, splx.KLU()),
        )

    profile = splx.create_solve_profile()
    with profile:
        jax.block_until_ready(solve_two(first, second))
    generic_ops = [
        record.operation for record in profile.records if record.solver is None
    ]
    assert generic_ops == [
        "init",
        "compute",
        "track",
        "update",
        "compute",
        "track",
        "release",
    ]
    assert len(profile.sequences) == 1
    assert _ops(profile).count("analyze") == 1


def _loop_of_solves(
    loop: str, solver: lx.AbstractLinearSolver
) -> Callable[[Array, Array], Array]:
    """Return a function that solves one time, then three times in a `scan` or a `while`.

    The `loop` is `"scan"`, `"while"` or `"unrolled"`, which is a Python loop.

    Each solve in the loop has new matrix values, so each iteration refactors.
    """
    sparsity = BCOO.fromdense(SQUARE_MATRIX)
    tag = splx.create_sparsity_pattern_tag(sparsity)
    values = jnp.asarray(sparsity.data, dtype=jnp.float64)

    def solve(scale: Array, vector: Array) -> Array:
        operator = splx.BCOOLinearOperator(
            BCOO((scale * values, sparsity.indices), shape=sparsity.shape),
            tags=tag,
        )
        return lx.linear_solve(operator, vector, solver).value

    def scan_of_solves(scale: Array, vector: Array) -> Array:
        start = solve(scale, vector)
        scales = scale * jnp.arange(2.0, 5.0)
        final, _ = jax.lax.scan(
            lambda carry, step_scale: (solve(step_scale, carry), None), start, scales
        )
        return final

    def while_of_solves(scale: Array, vector: Array) -> Array:
        def body(carry: tuple[Array, Array]) -> tuple[Array, Array]:
            count, value = carry
            return count + 1, solve(scale * (count + 2.0), value)

        _, final = jax.lax.while_loop(
            lambda carry: carry[0] < 3, body, (jnp.asarray(0), solve(scale, vector))
        )
        return final

    def unrolled_solves(scale: Array, vector: Array) -> Array:
        value = solve(scale, vector)
        for step_scale in scale * jnp.arange(2.0, 5.0):
            value = solve(step_scale, value)
        return value

    return {
        "scan": scan_of_solves,
        "while": while_of_solves,
        "unrolled": unrolled_solves,
    }[loop]


def _operations_in_order(
    run: Callable[[Array, Array], Array], vector: Array
) -> list[tuple[str | None, str]]:
    """Run `run` under a profile and return its operations, adjacent repeats as one.

    A record with a batched value fires one time for each batch element, so adjacent
    records of one operation count as one.
    """
    profile = splx.create_solve_profile()
    with profile:
        jax.block_until_ready(jax.jit(run)(jnp.asarray(1.0), vector))
    return [
        key
        for key, _ in itertools.groupby(
            (record.solver, record.operation) for record in profile.records
        )
    ]


def _without_unordered_records(
    operations: list[tuple[str | None, str]],
) -> list[tuple[str | None, str]]:
    """Return `operations` without the records of `CuDSS` that have no fixed position.

    Under `jit`, `CuDSS` records `release` as an event, and an event has no order relative
    to the other records. Nothing reads the state that the last `track` returns, so
    dead code elimination removes that `track` from a Python loop and keeps it in a
    `scan` or a `while`.
    """
    kept = [key for key in operations if key[1] != "release"]
    if kept and kept[-1] == (None, "track"):
        kept.pop()
    return kept


@pytest.mark.parametrize("loop", ["scan", "while"])
@pytest.mark.parametrize("batched", [False, True])
def test_stateful_transform_sorts_loop_records_by_iteration(
    enable_x64: None, sparse_solver: SparseSolverCase, loop: str, batched: bool
) -> None:
    """The records of a threaded loop are in the order of the same solves in a Python loop.

    The state that each iteration passes on makes the records of an iteration depend on
    the records of the previous iteration, also under `vmap`.
    """
    if batched and sparse_solver.solver_name == "Pardiso":
        pytest.skip("The `factor` call of `pardiso_mkl_jax` has no batching rule.")
    vector = jnp.asarray(RIGHT_HAND_SIDE, dtype=jnp.float64)
    runs = {
        name: splx.thread_solver_state(
            _loop_of_solves(name, sparse_solver.make_solver())
        )
        for name in (loop, "unrolled")
    }
    if batched:
        runs = {name: jax.vmap(run, in_axes=(None, 0)) for name, run in runs.items()}
        vector = jnp.stack([vector, 2.0 * vector])
    operations = _operations_in_order(runs[loop], vector)
    reference = _operations_in_order(runs["unrolled"], vector)
    if sparse_solver.solver_name == "CuDSS":
        operations = _without_unordered_records(operations)
        reference = _without_unordered_records(reference)
    assert operations == reference
    # The reference has the operations of four solves, so a loop that is not sorted by
    # iteration would differ from it.
    assert [operation for _, operation in operations].count("compute") == 4


def test_stateful_transform_sorts_an_unrolled_iteration_first(
    enable_x64: None, sparse_solver: SparseSolverCase
) -> None:
    """A loop without a prior state has its first iteration unrolled, and the records of
    that iteration come before the records of the other iterations."""
    sparsity = BCOO.fromdense(SQUARE_MATRIX)
    tag = splx.create_sparsity_pattern_tag(sparsity)
    values = jnp.asarray(sparsity.data, dtype=jnp.float64)
    vector = jnp.asarray(RIGHT_HAND_SIDE, dtype=jnp.float64)
    solver = sparse_solver.make_solver()

    @splx.thread_solver_state
    def scan_of_solves(scale: Array) -> Array:
        def step(carry: Array, step_scale: Array) -> tuple[Array, None]:
            operator = splx.BCOOLinearOperator(
                BCOO((step_scale * values, sparsity.indices), shape=sparsity.shape),
                tags=tag,
            )
            return lx.linear_solve(operator, carry, solver).value, None

        final, _ = jax.lax.scan(step, vector, scale * jnp.arange(1.0, 4.0))
        return final

    profile = splx.create_solve_profile()
    with profile:
        jax.block_until_ready(jax.jit(scan_of_solves)(jnp.asarray(1.0)))
    generic_operations = [
        record.operation for record in profile.records if record.solver is None
    ]
    expected_operations = [
        "init",
        "compute",
        "track",
        *["update", "compute", "track"] * 2,
    ]
    if sparse_solver.solver_name == "CuDSS":
        # `CuDSS` records `release` under `jit` as an event, which has no fixed position.
        generic_operations = [
            operation for operation in generic_operations if operation != "release"
        ]
    else:
        expected_operations.append("release")
    assert generic_operations == expected_operations


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    ("transform", "batch_rhs"),
    [
        (eqx.filter_jit, False),
        (lambda fn: eqx.filter_jit(jax.vmap(fn, in_axes=(None, 0))), True),
        (lambda fn: eqx.filter_jit(jax.jacfwd(fn, argnums=1)), False),
        (lambda fn: eqx.filter_jit(jax.grad(fn, argnums=1)), False),
    ],
    ids=["jit", "vmap", "jacfwd", "grad"],
)
def test_stateful_transform_profile_matches_hand_written_solves(
    enable_x64: None,
    transform: Callable[[Callable[[Array, Array], Array]], Callable[..., Any]],
    batch_rhs: bool,
) -> None:
    """A `thread_solver_state` of naive `lineax.linear_solve` calls records the same
    operations, in the same order, as the same solves written by hand with
    `splineax.linear_solve`, under `jit`, `vmap`, `jacfwd`, and `grad`."""
    sparsity = BCOO.fromdense(SQUARE_MATRIX)
    tag = splx.create_sparsity_pattern_tag(sparsity)

    def operator_of(values: Array) -> splx.BCOOLinearOperator:
        return splx.BCOOLinearOperator(
            BCOO(
                (values, sparsity.indices),
                shape=sparsity.shape,
                indices_sorted=True,
            ),
            tags=tag,
        )

    def naive_solves(data: Array, rhs: Array) -> Array:
        first = lx.linear_solve(operator_of(data), rhs, splx.KLU())
        second = lx.linear_solve(operator_of(2.0 * data), first.value, splx.KLU())
        return second.value.sum()

    rhs = (
        jnp.stack([RIGHT_HAND_SIDE, 2.0 * RIGHT_HAND_SIDE])
        if batch_rhs
        else RIGHT_HAND_SIDE
    )
    profiles = []
    for fn in (
        _make_chained_solves(sparsity),
        splx.thread_solver_state(naive_solves),
    ):
        profile = splx.create_solve_profile()
        with profile:
            jax.block_until_ready(transform(fn)(sparsity.data, rhs))
        profiles.append(profile)
    hand_written, transformed = profiles

    def operations(profile: splx.SolveProfile) -> list[tuple[str | None, str]]:
        return [(record.solver, record.operation) for record in profile.records]

    assert operations(transformed) == operations(hand_written)


@pytest.mark.cpu_only
def test_function_compiled_outside_context_records_nothing(enable_x64: None) -> None:
    """Tracing is applied at profile time, so a function compiled before the block emits
    nothing when later called inside it (a documented limitation)."""
    sparsity = BCOO.fromdense(SQUARE_MATRIX)
    indices, shape = sparsity.indices, sparsity.shape

    @eqx.filter_jit
    def run(data: Array) -> int:
        operator = splx.BCOOLinearOperator(
            BCOO((data, indices), shape=shape, indices_sorted=True)
        )
        _, state = splx.linear_solve(operator, RIGHT_HAND_SIDE, splx.KLU())
        state.release()
        return state.shape[0]

    # Compile (and run) once outside any profile, so the cached computation has no callbacks.
    run(sparsity.data)
    profile = splx.create_solve_profile()
    with profile:
        run(sparsity.data)
    assert profile.records == []


def _make_jitted_solve(indices: Array, shape: tuple[int, ...]) -> Callable[..., int]:
    @eqx.filter_jit
    def solve(data: Array) -> int:
        operator = splx.BCOOLinearOperator(
            BCOO((data, indices), shape=shape, indices_sorted=True)
        )
        _, state = splx.linear_solve(operator, RIGHT_HAND_SIDE, splx.KLU())
        state.release()
        return state.shape[0]

    return solve


def _make_solve(
    indices: Array, shape: tuple[int, ...], *, enabled: bool = True
) -> Callable[..., tuple[int, splx.SolveProfile | None]]:
    return splx.profile_solves(enabled=enabled)(_make_jitted_solve(indices, shape))


@pytest.mark.cpu_only
def test_profile_solves_returns_result_and_profile(enable_x64: None) -> None:
    """A default call returns `(result, profile)`, with the profile populated as usual."""
    sparsity = BCOO.fromdense(SQUARE_MATRIX)
    solve = _make_solve(sparsity.indices, sparsity.shape)
    result, profile = solve(sparsity.data)
    assert result == SQUARE_MATRIX.shape[0]
    assert isinstance(profile, splx.SolveProfile)
    assert "init" in _ops(profile)


@pytest.mark.cpu_only
def test_profile_solves_enabled_false_skips_profiling(enable_x64: None) -> None:
    """A function decorated with `enabled=False` returns `(result, None)` and profiles
    nothing."""
    sparsity = BCOO.fromdense(SQUARE_MATRIX)
    solve = _make_solve(sparsity.indices, sparsity.shape, enabled=False)
    result, profile = solve(sparsity.data)
    assert result == SQUARE_MATRIX.shape[0]
    assert profile is None


@pytest.mark.cpu_only
def test_profile_solves_profiles_repeated_calls(enable_x64: None) -> None:
    """Calling a `profile_solves`-wrapped jitted function twice with the same input shape
    profiles both calls, not just the first. The first call compiles the function while its
    own profile is active, so the compiled executable carries profiling hooks. The second call,
    a cache hit, then correctly records into its own fresh profile rather than the first
    call's now-exited one."""
    sparsity = BCOO.fromdense(SQUARE_MATRIX)
    solve = _make_solve(sparsity.indices, sparsity.shape)

    _, profile1 = solve(sparsity.data)
    _, profile2 = solve(sparsity.data)

    assert profile1 is not None
    assert profile2 is not None
    assert profile1 is not profile2
    assert len(profile1.records) > 0
    assert len(profile2.records) > 0
    assert profile1.records is not profile2.records


@pytest.mark.cpu_only
def test_profile_solves_bare_decorator(enable_x64: None) -> None:
    """The bare `@profile_solves` form profiles like `@profile_solves()`."""
    sparsity = BCOO.fromdense(SQUARE_MATRIX)
    solve = splx.profile_solves(_make_jitted_solve(sparsity.indices, sparsity.shape))
    result, profile = solve(sparsity.data)
    assert result == SQUARE_MATRIX.shape[0]
    assert isinstance(profile, splx.SolveProfile)
    assert "init" in _ops(profile)


@pytest.mark.cpu_only
def test_profile_solves_first_call_disabled_forfeits_profiling(
    enable_x64: None,
) -> None:
    """If the very first call for a shape goes through a wrapper with `enabled=False`,
    that shape's compiled executable never gets profiling hooks. A later call for the same
    shape through an enabled wrapper around the same jitted function then returns an empty
    profile. This is the one sharp edge `profile_solves` cannot remove, inherent to JAX
    compiling once per shape: always let the first call for a shape go through with
    profiling enabled if you might ever want to profile it."""
    sparsity = BCOO.fromdense(SQUARE_MATRIX)
    jitted = _make_jitted_solve(sparsity.indices, sparsity.shape)
    disabled = splx.profile_solves(enabled=False)(jitted)
    enabled = splx.profile_solves(jitted)

    # First call for this shape, so no profiling hooks are ever compiled into it.
    disabled(sparsity.data)
    # Same shape and same jitted function, so this is a cache hit against the executable
    # built above.
    _, profile = enabled(sparsity.data)
    assert profile is not None
    assert profile.records == []
