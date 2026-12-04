"""Tests for the `Pardiso` solver in `splineax.solvers.direct._pardiso`.

The tests that factorize a matrix are skipped when the optional `pardiso-mkl-jax`
dependency is not installed."""

from __future__ import annotations

from contextlib import contextmanager
from typing import Any, Generator

import jax
import jax.numpy as jnp
import lineax as lx
import numpy as np
import pytest
from jax.experimental.sparse import BCOO, BCSR
from pardiso_mkl_jax import _ffi, primitive

import splineax as splx
import splineax.solvers.direct._pardiso as _pardiso_module
from splineax import KLU, BCOOLinearOperator, Pardiso
from splineax.solvers.direct._pardiso import (
    PardisoNumericFactorization,
    PardisoState,
)
from splineax.solvers.direct._symbolic_analysis import SymbolicAnalysisOnly
from tests.unit.conftest import (
    DEFINITE_MATRIX,
    INDEFINITE_MATRIX,
    RIGHT_HAND_SIDE,
    SQUARE_MATRIX,
    ZERO_DIAGONAL_MATRIX,
    ZERO_DIAGONAL_RIGHT_HAND_SIDE,
    OperatorFactory,
    create_bcoo_operator,
    create_bcsr_operator,
    create_symmetric_operator,
)
from tests.unit.solvers.conftest import (
    SINGULAR_MATRIX,
    create_diagnostics_right_hand_side,
    has_no_diagnostics,
    read_count,
)

pytest.importorskip("pardiso_mkl_jax")


def _token(state: PardisoState) -> Any:
    """Return the factorization token of a solvable `state`."""
    assert isinstance(state.factorization, PardisoNumericFactorization)
    return state.factorization.token


@contextmanager
def _spy(name: str) -> Generator[list[bool], None, None]:
    """Intercept a `pardiso_mkl_jax.primitive` function and record every call.

    `_pardiso.py` looks these up on the `primitive` module at call time, so patching the
    attribute intercepts every call. A `list[bool]` keeps the log truthful under jit.
    """
    call_log: list[bool] = []
    original = getattr(primitive, name)

    def spy(*args, **kwargs):
        call_log.append(True)
        return original(*args, **kwargs)

    setattr(primitive, name, spy)
    try:
        yield call_log
    finally:
        setattr(primitive, name, original)


@pytest.mark.parametrize("make", [create_bcoo_operator, create_bcsr_operator])
@pytest.mark.cpu_only
def test_symmetric_pardiso_matches_nonsymmetric(make, pardiso: Pardiso) -> None:
    """Factoring the upper triangle solves the same system as the full matrix."""
    tagged = create_symmetric_operator(INDEFINITE_MATRIX, make)
    plain = make(jnp.asarray(INDEFINITE_MATRIX))
    rhs = create_diagnostics_right_hand_side(INDEFINITE_MATRIX)
    symmetric, symmetric_state = splx.linear_solve(tagged, rhs, pardiso)
    nonsymmetric, nonsymmetric_state = splx.linear_solve(plain, rhs, pardiso)
    symmetric_state.release()
    nonsymmetric_state.release()
    assert symmetric_state.symmetric
    assert not nonsymmetric_state.symmetric
    assert has_no_diagnostics(nonsymmetric_state.diagnostics)
    np.testing.assert_allclose(symmetric.value, nonsymmetric.value, atol=1e-10)


@pytest.mark.cpu_only
def test_pardiso_flags_a_singular_matrix(pardiso: Pardiso) -> None:
    """A singular matrix is not positive definite and has a perturbed pivot."""
    operator = create_symmetric_operator(SINGULAR_MATRIX)
    state = pardiso.init(operator, {})
    state.release()
    diagnostics = state.diagnostics
    assert not bool(diagnostics.positive_definite)
    assert read_count(diagnostics.perturbed_pivots) > 0


@pytest.mark.cpu_only
def test_pardiso_psd_tag_still_reports_counts(pardiso: Pardiso) -> None:
    """A positive semidefinite tag factors as indefinite, which reports the counts."""
    tags = frozenset({lx.symmetric_tag, lx.positive_semidefinite_tag})
    state = pardiso.init(create_symmetric_operator(DEFINITE_MATRIX, tags=tags), {})
    state.release()
    assert state.symmetric
    assert read_count(state.diagnostics.positive) == len(DEFINITE_MATRIX)


@pytest.mark.cpu_only
def test_pardiso_without_a_sparsity_tag_is_nonsymmetric(pardiso: Pardiso) -> None:
    """A symmetric tag with traced indices solves, but reports no diagnostics."""
    rhs = create_diagnostics_right_hand_side(DEFINITE_MATRIX)

    @jax.jit
    def solve(dense: jax.Array):
        operator = splx.BCOOLinearOperator(
            BCOO.fromdense(dense, nse=int(np.count_nonzero(DEFINITE_MATRIX))),
            {lx.symmetric_tag},
        )
        solution, state = splx.linear_solve(operator, rhs, pardiso)
        state.release()
        return solution.value, solution.stats["diagnostics"]

    value, diagnostics = solve(jnp.asarray(DEFINITE_MATRIX))
    np.testing.assert_allclose(
        value, np.linalg.solve(DEFINITE_MATRIX, np.asarray(rhs)), atol=1e-10
    )
    assert has_no_diagnostics(diagnostics)


@pytest.mark.cpu_only
def test_pardiso_nonsymmetric_with_a_tag_only_for_the_pattern(pardiso: Pardiso) -> None:
    """An operator without the symmetric tag keeps the nonsymmetric factorization."""
    operator = create_symmetric_operator(DEFINITE_MATRIX, tags=frozenset())
    state = pardiso.init(operator, {})
    state.release()
    assert not state.symmetric
    assert has_no_diagnostics(state.diagnostics)


@pytest.mark.cpu_only
def test_symmetric_pardiso_is_differentiable(pardiso: Pardiso) -> None:
    """Diagnostics in the stats do not get in the way of a gradient, which matches the
    gradient of a dense solve."""
    sparsity = BCOO.fromdense(jnp.asarray(DEFINITE_MATRIX))
    pattern = splx.create_sparsity_pattern_tag(sparsity)
    rhs = create_diagnostics_right_hand_side(DEFINITE_MATRIX)

    def sparse_loss(scale: jax.Array) -> jax.Array:
        matrix = BCOO(
            (sparsity.data * scale, sparsity.indices),
            shape=sparsity.shape,
            indices_sorted=True,
        )
        operator = splx.BCOOLinearOperator(matrix, tags={lx.symmetric_tag, pattern})
        return lx.linear_solve(operator, rhs, pardiso).value.sum()

    def dense_loss(scale: jax.Array) -> jax.Array:
        return jnp.linalg.solve(scale * jnp.asarray(DEFINITE_MATRIX), rhs).sum()

    np.testing.assert_allclose(
        jax.jit(jax.grad(sparse_loss))(1.5), jax.grad(dense_loss)(1.5), rtol=1e-8
    )


@pytest.mark.usefixtures("enable_x64")
@pytest.mark.cpu_only
def test_pardiso_unavailable_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    """`Pardiso()` raises `ImportError` when `pardiso_mkl_jax` is not installed.

    Monkeypatches `is_pardiso_available`, so this runs regardless of whether the real
    (optional) dependency is installed here.
    """
    monkeypatch.setattr(_pardiso_module, "is_pardiso_available", lambda: False)
    with pytest.raises(ImportError, match="pardiso-mkl-jax"):
        Pardiso()


@pytest.mark.usefixtures("enable_x64")
@pytest.mark.cpu_only
def test_init_factors_then_solves_stateful(make_operator: OperatorFactory) -> None:
    """`init` analyzes and factorizes once, then `compute` reuses the factorization
    through `solve_stateful`."""
    operator = make_operator(SQUARE_MATRIX)
    solver = Pardiso()
    with (
        _spy("analyze") as analyze_calls,
        _spy("factor") as factor_calls,
        _spy("solve_stateful") as solve_calls,
    ):
        state = solver.init(operator, {})
        solver.compute(state, RIGHT_HAND_SIDE, {})
    assert len(analyze_calls) == 1
    assert len(factor_calls) == 1
    assert len(solve_calls) == 1


@pytest.mark.usefixtures("enable_x64")
@pytest.mark.cpu_only
def test_update_same_pattern_reuses_analysis() -> None:
    """`update` on an operator sharing the sparsity tag refactors while reusing the
    analysis, so `analyze` runs once, `factor` runs per matrix, and the native
    analysis count stays at one."""
    tag = splx.create_sparsity_pattern_tag(BCOO.fromdense(SQUARE_MATRIX))
    first = BCOOLinearOperator(BCOO.fromdense(SQUARE_MATRIX), tags=tag)
    second_matrix = 2.0 * SQUARE_MATRIX
    second = BCOOLinearOperator(BCOO.fromdense(second_matrix), tags=tag)
    solver = Pardiso()
    with _spy("analyze") as analyze_calls:
        state = solver.init(first, {})
        updated = solver.update(state, second)
    assert len(analyze_calls) == 1, "update re-ran the analysis for a matching pattern"
    # The native analysis count stays at one, so the well-conditioned refactor reused
    # the analysis rather than falling back to a reanalyze.
    assert _ffi.analysis_count(_token(updated).id) == 1
    solution = lx.linear_solve(
        second, RIGHT_HAND_SIDE, solver=solver, state=updated
    ).value
    updated.release()
    expected = jnp.linalg.solve(np.asarray(second_matrix), np.asarray(RIGHT_HAND_SIDE))
    assert jnp.allclose(solution, expected, atol=1e-5)


@pytest.mark.usefixtures("enable_x64")
@pytest.mark.cpu_only
def test_init_symbolic_defers_analysis() -> None:
    """Under Pardiso's default weighted matching, `init_symbolic` defers analysis: it
    carries no token, and the first `update` runs analyze and factor."""
    solver = Pardiso()
    state = solver.init_symbolic(BCOO.fromdense(SQUARE_MATRIX))
    assert isinstance(state.factorization, SymbolicAnalysisOnly)
    operator = BCOOLinearOperator(BCOO.fromdense(SQUARE_MATRIX))
    with _spy("analyze") as analyze_calls, _spy("factor") as factor_calls:
        updated = solver.update(state, operator)
    assert len(analyze_calls) == 1
    assert len(factor_calls) == 1
    assert isinstance(updated.factorization, PardisoNumericFactorization)


@pytest.mark.usefixtures("enable_x64")
@pytest.mark.cpu_only
def test_transpose_reuses_factorization() -> None:
    """`transpose` reuses the same token and solves A^T through `solve_stateful`, with
    no extra analyze or factor."""
    operator = BCOOLinearOperator(BCOO.fromdense(SQUARE_MATRIX))
    solver = Pardiso()
    expected = jnp.linalg.solve(
        np.asarray(SQUARE_MATRIX).T, np.asarray(RIGHT_HAND_SIDE)
    )
    state = solver.init(operator, {})
    with _spy("analyze") as analyze_calls, _spy("factor") as factor_calls:
        transposed, _ = solver.transpose(state, {})
        assert _token(transposed) is _token(state)
        solution = solver.compute(transposed, RIGHT_HAND_SIDE, {})[0]
    assert not analyze_calls, "transpose re-analyzed the pattern"
    assert not factor_calls, "transpose re-factored the matrix"
    assert jnp.allclose(solution, expected, atol=1e-5)


@pytest.mark.usefixtures("enable_x64")
@pytest.mark.cpu_only
def test_update_with_the_transposed_operator_needs_no_factorization() -> None:
    """An operator built on the state's own values, such as its transpose, is solved
    through the factorization the state holds, with no analyze or factor."""
    tag = splx.create_sparsity_pattern_tag(BCOO.fromdense(SQUARE_MATRIX))
    operator = BCOOLinearOperator(BCOO.fromdense(SQUARE_MATRIX), tags=tag)
    solver = Pardiso()
    state = solver.init(operator, {})
    with _spy("analyze") as analyze_calls, _spy("factor") as factor_calls:
        updated = solver.update(state, operator.transpose())
        solution = solver.compute(updated, RIGHT_HAND_SIDE, {})[0]
    assert updated.transposed
    assert _token(updated) is _token(state)
    assert not analyze_calls
    assert not factor_calls
    expected = jnp.linalg.solve(
        np.asarray(SQUARE_MATRIX).T, np.asarray(RIGHT_HAND_SIDE)
    )
    assert jnp.allclose(solution, expected, atol=1e-5)


@pytest.mark.usefixtures("enable_x64")
@pytest.mark.cpu_only
def test_update_with_a_transposed_pattern_refactors_the_analysis() -> None:
    """New values on the transposed pattern are factorized against the analysis the
    state holds, so the native analysis count stays at one."""
    tag = splx.create_sparsity_pattern_tag(BCOO.fromdense(SQUARE_MATRIX))
    first = BCOOLinearOperator(BCOO.fromdense(SQUARE_MATRIX), tags=tag)
    other_matrix = 1.5 * SQUARE_MATRIX
    second = BCOOLinearOperator(BCOO.fromdense(other_matrix), tags=tag)
    solver = Pardiso()
    with _spy("analyze") as analyze_calls:
        state = solver.init(first, {})
        updated = solver.update(state, second.transpose())
    solution = solver.compute(updated, RIGHT_HAND_SIDE, {})[0]
    assert updated.transposed
    assert len(analyze_calls) == 1
    assert _ffi.analysis_count(_token(updated).id) == 1
    expected = jnp.linalg.solve(np.asarray(other_matrix).T, np.asarray(RIGHT_HAND_SIDE))
    assert jnp.allclose(solution, expected, atol=1e-5)
    updated.release()


@pytest.mark.usefixtures("enable_x64")
@pytest.mark.cpu_only
def test_update_with_a_transpose_in_its_own_entry_order() -> None:
    """A transpose stored as a `BCSR` holds the state's entries in another order. The
    values are gathered into the state's order, and the analysis is reused."""
    tag = splx.create_sparsity_pattern_tag(BCOO.fromdense(SQUARE_MATRIX))
    first = BCOOLinearOperator(BCOO.fromdense(SQUARE_MATRIX), tags=tag)
    other_matrix = 1.5 * SQUARE_MATRIX
    stored = BCSR.fromdense(other_matrix.T)
    operator = splx.BCSRLinearOperator(
        stored, tags=splx.create_sparsity_pattern_tag(stored)
    )
    solver = Pardiso()
    with _spy("analyze") as analyze_calls:
        state = solver.init(first, {})
        updated = solver.update(state, operator)
    solution = solver.compute(updated, RIGHT_HAND_SIDE, {})[0]
    assert updated.transposed
    assert len(analyze_calls) == 1
    expected = jnp.linalg.solve(np.asarray(other_matrix).T, np.asarray(RIGHT_HAND_SIDE))
    assert jnp.allclose(solution, expected, atol=1e-5)
    updated.release()


@pytest.mark.usefixtures("enable_x64")
@pytest.mark.cpu_only
def test_symbolic_state_updates_with_a_transposed_operator() -> None:
    """A state from `init_symbolic` defers its analysis, so the first update with a
    transposed operator analyzes once and the state solves the transposed system."""
    solver = Pardiso()
    state = solver.init_symbolic(BCOO.fromdense(SQUARE_MATRIX))
    pattern = BCOO.fromdense(SQUARE_MATRIX)
    operator = BCOOLinearOperator(
        pattern, tags=splx.create_sparsity_pattern_tag(pattern)
    )
    with _spy("analyze") as analyze_calls:
        updated = solver.update(state, operator.transpose())
    solution = solver.compute(updated, RIGHT_HAND_SIDE, {})[0]
    assert updated.transposed
    assert len(analyze_calls) == 1
    expected = jnp.linalg.solve(
        np.asarray(SQUARE_MATRIX).T, np.asarray(RIGHT_HAND_SIDE)
    )
    assert jnp.allclose(solution, expected, atol=1e-5)
    updated.release()


@pytest.mark.usefixtures("enable_x64")
@pytest.mark.cpu_only
def test_conj_real_is_a_no_op() -> None:
    """`Pardiso` is real-only, so `conj` returns the state unchanged."""
    operator = BCOOLinearOperator(BCOO.fromdense(SQUARE_MATRIX))
    solver = Pardiso()
    state = solver.init(operator, {})
    conjugated, _ = solver.conj(state, {})
    assert conjugated is state


@pytest.mark.usefixtures("enable_x64")
@pytest.mark.cpu_only
def test_release_frees_the_handle() -> None:
    """`release` calls `primitive.release` once, freeing the native factorization."""
    operator = BCOOLinearOperator(BCOO.fromdense(SQUARE_MATRIX))
    solver = Pardiso()
    with _spy("release") as release_calls:
        state = solver.init(operator, {})
        state.release()
    assert len(release_calls) == 1


@pytest.mark.usefixtures("enable_x64")
@pytest.mark.cpu_only
def test_zero_diagonal_matrix_solves_accurately() -> None:
    """A matrix with zeros on its diagonal must solve to a small residual.

    A regression test for pardiso-mkl-jax's `iparm` defaults, exercised from the
    splineax side. Pardiso needs weighted matching to factor a matrix like this stably.
    Without it, it perturbs the tiny pivots on the zero diagonal and returns a solution
    whose residual is many orders of magnitude too large, while still reporting success,
    so the residual is the only thing that catches it. Both the direct `init` path and
    the deferred `init_symbolic` then `update` path are covered.
    """
    matrix = jnp.asarray(ZERO_DIAGONAL_MATRIX)
    vector = jnp.asarray(ZERO_DIAGONAL_RIGHT_HAND_SIDE)
    operator = BCOOLinearOperator(BCOO.fromdense(matrix))
    solver = Pardiso()

    def residual(solution: jnp.ndarray) -> float:
        return float(jnp.abs(matrix @ solution - vector).max())

    # KLU first, as an independent check that the system itself is well posed.
    assert residual(lx.linear_solve(operator, vector, solver=KLU()).value) < 1e-10

    direct, state = splx.linear_solve(operator, vector, solver)
    state.release()
    assert residual(direct.value) < 1e-10, "init path perturbed its pivots"

    symbolic_state = solver.update(solver.init_symbolic(operator), operator)
    symbolic = lx.linear_solve(
        operator, vector, solver=solver, state=symbolic_state
    ).value
    symbolic_state.release()
    assert residual(symbolic) < 1e-10, "deferred symbolic path perturbed its pivots"


@pytest.mark.usefixtures("enable_x64")
@pytest.mark.cpu_only
def test_update_reuse_stays_accurate_on_matching_sensitive_values() -> None:
    """Reusing the analysis for values that break the previous weighted matching must
    still solve accurately, because `update` reanalyzes when the reused factorization
    perturbs its pivots. The zero-diagonal matrix needs weighted matching, so scrambling
    its values makes the first analysis a poor fit for the second."""
    matrix = jnp.asarray(ZERO_DIAGONAL_MATRIX)
    vector = jnp.asarray(ZERO_DIAGONAL_RIGHT_HAND_SIDE)
    indices = BCOO.fromdense(matrix).indices
    data = BCOO.fromdense(matrix).data
    scrambled = data * jnp.asarray(
        np.random.default_rng(2).uniform(-3.0, 3.0, size=data.shape)
    )
    tag = splx.create_sparsity_pattern_tag(BCOO((data, indices), shape=matrix.shape))
    first = BCOOLinearOperator(
        BCOO((data, indices), shape=matrix.shape, indices_sorted=True), tags=tag
    )
    second_bcoo = BCOO((scrambled, indices), shape=matrix.shape, indices_sorted=True)
    second = BCOOLinearOperator(second_bcoo, tags=tag)

    solver = Pardiso()
    state = solver.init(first, {})
    state = solver.update(state, second)
    solution = lx.linear_solve(second, vector, solver=solver, state=state).value
    state.release()

    residual = float(jnp.abs(second_bcoo.todense() @ solution - vector).max())
    assert residual < 1e-8


@pytest.mark.usefixtures("enable_x64")
@pytest.mark.cpu_only
def test_track_symbolic_state_returns_it_unchanged() -> None:
    """`track` returns a symbolic-only state as it is, since no native handle depends on
    the solution."""
    state = Pardiso().init_symbolic(BCOO.fromdense(SQUARE_MATRIX))
    assert state.track(RIGHT_HAND_SIDE) is state


@pytest.mark.usefixtures("enable_x64")
@pytest.mark.cpu_only
def test_release_symbolic_state_calls_no_native_release() -> None:
    """`release` of a symbolic-only state calls no `primitive.release`, since no native
    handle exists."""
    state = Pardiso().init_symbolic(BCOO.fromdense(SQUARE_MATRIX))
    with _spy("release") as release_calls:
        state.release()
    assert not release_calls


@pytest.mark.usefixtures("enable_x64")
@pytest.mark.cpu_only
def test_transpose_symbolic_state_keeps_the_analysis() -> None:
    """`transpose` of a symbolic-only state sets `transposed` and keeps the deferred
    analysis."""
    solver = Pardiso()
    state = solver.init_symbolic(BCOO.fromdense(SQUARE_MATRIX))
    transposed, _ = solver.transpose(state, {})
    assert transposed.transposed
    assert isinstance(transposed.factorization, SymbolicAnalysisOnly)


@pytest.mark.usefixtures("enable_x64")
@pytest.mark.cpu_only
def test_transposes_cheaply_is_true() -> None:
    """`transposes_cheaply` is `True`, since `Pardiso` solves the transpose with the same
    factorization."""
    solver = Pardiso()
    state = solver.init_symbolic(BCOO.fromdense(SQUARE_MATRIX))
    assert solver.transposes_cheaply(state)


def test_select_factored_triangle_factors_the_full_matrix_for_a_non_square_tag() -> (
    None
):
    """`_select_factored_triangle` picks the full matrix for a non-square pattern tag."""
    operator = BCOOLinearOperator(BCOO.fromdense(jnp.eye(4)), lx.symmetric_tag)
    wide_tag = splx.create_sparsity_pattern_tag(BCOO.fromdense(jnp.ones((3, 4))))
    # The wide tag stores 12 entries, so the entry count check passes.
    selected = _pardiso_module._select_factored_triangle(operator, wide_tag, 12)
    assert isinstance(selected, _pardiso_module._FullMatrix)
