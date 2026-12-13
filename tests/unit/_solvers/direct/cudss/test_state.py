"""Demonstrations for `splineax._solvers.direct.cudss._state`."""

from __future__ import annotations

from types import ModuleType
from typing import cast

import jax
import jax.numpy as jnp
import lineax as lx
import numpy as np
import pytest
from jax.experimental.sparse import BCOO

import splineax as splx
from splineax import (
    CuDSS,
    SolverDiagnostics,
)
from splineax._solvers.direct.cudss._options import CuDSSMatrixType
from splineax._solvers.direct.cudss._state import (
    CuDSSNumericFactorization,
    CuDSSState,
    read_diagnostics,
)

from .....fake_cudss import FakeCuDSS
from ....conftest import (
    DEFINITE_MATRIX,
    INDEFINITE_MATRIX,
    RIGHT_HAND_SIDE,
    create_bcoo_operator,
    create_symmetric_operator,
    create_tridiagonal_matrix,
)
from ...conftest import (
    SINGULAR_MATRIX,
    compute_inertia,
    create_diagnostics_right_hand_side,
    create_shared_pattern_operators,
    has_no_diagnostics,
    read_count,
)
from .conftest import create_cudss_state


def test_a_state_has_a_numeric_factorization(fake_cudss: FakeCuDSS) -> None:
    """`CuDSS.init` returns a `CuDSSState` that has a `CuDSSNumericFactorization`.

    The factorization contains the operator that cuDSS factorized.
    """
    operator = create_bcoo_operator(jnp.asarray(DEFINITE_MATRIX))
    state = CuDSS().init(operator, {})
    state.release()
    assert isinstance(state, CuDSSState)
    assert isinstance(state.factorization, CuDSSNumericFactorization)
    assert state.factorization.operator.in_size() == len(DEFINITE_MATRIX)


def test_read_diagnostics_reports_the_inertia(fake_cudss: FakeCuDSS) -> None:
    """`read_diagnostics` returns the inertia of a symmetric factorization.

    The matrix type `1` is LDL^T, so the counts are the numbers of eigenvalues.
    """
    state = create_cudss_state(INDEFINITE_MATRIX)
    state.release()
    cudss = cast(ModuleType, fake_cudss)
    diagnostics = read_diagnostics(cudss, state.token, 1)
    positive, negative = compute_inertia(INDEFINITE_MATRIX)
    assert read_count(diagnostics.positive) == positive
    assert read_count(diagnostics.negative) == negative
    assert not bool(diagnostics.positive_definite)


def test_read_diagnostics_is_empty_for_other_matrix_types(
    fake_cudss: FakeCuDSS,
) -> None:
    """`read_diagnostics` returns empty diagnostics for the matrix types except `1`.

    Cholesky and LU report no counts, so each field is `None`.
    """
    state = create_cudss_state(DEFINITE_MATRIX)
    state.release()
    cudss = cast(ModuleType, fake_cudss)
    assert has_no_diagnostics(read_diagnostics(cudss, state.token, 3))
    assert has_no_diagnostics(read_diagnostics(cudss, state.token, 0))


@pytest.mark.parametrize(
    "dense", [DEFINITE_MATRIX, INDEFINITE_MATRIX], ids=["definite", "indefinite"]
)
def test_cudss_symmetric_reports_the_inertia(
    dense: np.ndarray, fake_cudss: FakeCuDSS
) -> None:
    """A symmetric matrix is factored as LDL^T, and the state and the stats of a solve
    both carry its inertia."""
    solver = CuDSS(diagnostics=True)
    state = solver.init(create_symmetric_operator(dense), {})
    _, _, stats = solver.compute(state, create_diagnostics_right_hand_side(dense), {})
    state.release()
    positive, negative = compute_inertia(dense)
    for diagnostics in (state.diagnostics, stats["diagnostics"]):
        assert read_count(diagnostics.positive) == positive
        assert read_count(diagnostics.negative) == negative
        assert read_count(diagnostics.perturbed_pivots) == 0
        assert bool(diagnostics.positive_definite) == (negative == 0)


def test_cudss_flags_a_singular_symmetric_matrix(fake_cudss: FakeCuDSS) -> None:
    """A zero eigenvalue is a perturbed pivot counted as positive, so the matrix is not
    definite."""
    state = create_cudss_state(SINGULAR_MATRIX)
    state.release()
    assert not bool(state.diagnostics.positive_definite)
    assert read_count(state.diagnostics.perturbed_pivots) == 1
    assert read_count(state.diagnostics.positive) == len(SINGULAR_MATRIX)


def test_cudss_forced_cholesky_reports_nothing(fake_cudss: FakeCuDSS) -> None:
    """Cholesky reports no usable diagnostics, even when they were asked for."""
    solver = CuDSS(diagnostics=True, matrix_type=CuDSSMatrixType.POSITIVE_DEFINITE)
    state = solver.init(create_symmetric_operator(DEFINITE_MATRIX), {})
    state.release()
    assert has_no_diagnostics(state.diagnostics)


def test_cudss_general_matrix_reports_nothing(fake_cudss: FakeCuDSS) -> None:
    """Without a symmetric tag the matrix is factored as LU, which reports nothing."""
    state = CuDSS(diagnostics=True).init(
        create_bcoo_operator(jnp.asarray(DEFINITE_MATRIX)), {}
    )
    state.release()
    assert has_no_diagnostics(state.diagnostics)


def test_cudss_refactor_updates_the_counts(fake_cudss: FakeCuDSS) -> None:
    """A new operator on the same pattern replaces the counts, and `track` and a
    transpose keep them."""
    solver = CuDSS(diagnostics=True)
    state = solver.init(create_symmetric_operator(DEFINITE_MATRIX), {})
    other = create_tridiagonal_matrix([2.0, -3.0, 1.0, 4.0, -1.0])
    state = solver.update(state, create_symmetric_operator(other), {})
    positive, negative = compute_inertia(other)
    assert read_count(state.diagnostics.positive) == positive
    assert read_count(state.diagnostics.negative) == negative
    tracked = state.track(jnp.zeros(1))
    transposed, _ = solver.transpose(state, {})
    state.release()
    assert tracked.diagnostics is state.diagnostics
    assert transposed.diagnostics is state.diagnostics


def test_cudss_reports_nothing_unless_asked(fake_cudss: FakeCuDSS) -> None:
    """The diagnostics are off by default, so a symmetric state skips the query and
    holds empty ones, and the solve returns them in the stats."""
    solver = CuDSS()
    state = solver.init(create_symmetric_operator(INDEFINITE_MATRIX), {})
    _, _, stats = solver.compute(
        state, create_diagnostics_right_hand_side(INDEFINITE_MATRIX), {}
    )
    state = solver.update(state, create_symmetric_operator(DEFINITE_MATRIX), {})
    state.release()
    assert has_no_diagnostics(state.diagnostics)
    assert has_no_diagnostics(stats["diagnostics"])


def test_cudss_symbolic_state_reports_nothing(fake_cudss: FakeCuDSS) -> None:
    """A state from `init_symbolic` has no factorization to report."""
    sparsity = BCOO.fromdense(jnp.asarray(DEFINITE_MATRIX))
    state = CuDSS(diagnostics=True).init_symbolic(sparsity)
    state.release()
    assert has_no_diagnostics(state.diagnostics)


@pytest.mark.cudss_gpu
@pytest.mark.parametrize(
    ("dense", "definite"),
    [(DEFINITE_MATRIX, True), (INDEFINITE_MATRIX, False), (SINGULAR_MATRIX, False)],
    ids=["definite", "indefinite", "singular"],
)
def test_gpu_psd_tag_reports_the_inertia(
    dense: np.ndarray, definite: bool, enable_x64: None
) -> None:
    """On real cuDSS a positive semidefinite tag is factored as LDL^T under diagnostics.
    The counts match the eigenvalues, except that a zero eigenvalue is counted as a
    perturbed pivot and as positive."""
    tags = frozenset({lx.symmetric_tag, lx.positive_semidefinite_tag})
    state = CuDSS(diagnostics=True).init(
        create_symmetric_operator(dense, tags=tags), {}
    )
    state.release()
    diagnostics = state.diagnostics
    assert bool(diagnostics.positive_definite) == definite
    eigenvalues = np.linalg.eigvalsh(dense)
    zero = int((np.abs(eigenvalues) < 1e-9).sum())
    assert read_count(diagnostics.perturbed_pivots) == zero
    assert read_count(diagnostics.positive) == int((eigenvalues > 1e-9).sum()) + zero
    assert read_count(diagnostics.negative) == int((eigenvalues < -1e-9).sum())


@pytest.mark.cudss_gpu
def test_gpu_vmap_over_values_reports_the_whole_batch(enable_x64: None) -> None:
    """Batching the matrix values makes cuDSS factor one block-diagonal matrix, so each
    element reports the counts of the whole batch and definiteness of the whole
    batch."""
    pattern = BCOO.fromdense(jnp.asarray(INDEFINITE_MATRIX))
    on_diagonal = pattern.indices[:, 0] == pattern.indices[:, 1]
    tag = splx.create_sparsity_pattern_tag(pattern)
    solver = CuDSS(diagnostics=True)
    shifts = np.array([0.0, 2.0, 4.0, 6.0])

    def solve(shift: jax.Array) -> tuple[jax.Array, SolverDiagnostics]:
        matrix = BCOO(
            (pattern.data + shift * on_diagonal, pattern.indices),
            shape=pattern.shape,
            indices_sorted=True,
        )
        operator = splx.BCOOLinearOperator(matrix, tags={lx.symmetric_tag, tag})
        solution = lx.linear_solve(
            operator, create_diagnostics_right_hand_side(INDEFINITE_MATRIX), solver
        )
        return solution.value, solution.stats["diagnostics"]

    values, diagnostics = jax.vmap(solve)(jnp.asarray(shifts))
    counts = [
        compute_inertia(INDEFINITE_MATRIX + shift * np.eye(len(INDEFINITE_MATRIX)))
        for shift in shifts
    ]
    assert np.asarray(diagnostics.positive).tolist() == [sum(c[0] for c in counts)] * 4
    assert np.asarray(diagnostics.negative).tolist() == [sum(c[1] for c in counts)] * 4
    assert not np.asarray(diagnostics.positive_definite).any()
    for shift, value in zip(shifts, values, strict=True):
        dense = INDEFINITE_MATRIX + shift * np.eye(len(INDEFINITE_MATRIX))
        np.testing.assert_allclose(
            dense @ np.asarray(value),
            create_diagnostics_right_hand_side(INDEFINITE_MATRIX),
            atol=1e-10,
        )


@pytest.mark.cudss_gpu
def test_gpu_singular_matrix_has_perturbed_pivots(enable_x64: None) -> None:
    """A singular matrix gives a perturbed pivot and is not reported as definite, which
    pins down what `npivots` counts."""
    state = CuDSS(diagnostics=True).init(create_symmetric_operator(SINGULAR_MATRIX), {})
    state.release()
    assert read_count(state.diagnostics.perturbed_pivots) > 0
    assert not bool(state.diagnostics.positive_definite)


def test_track_entangles_token_with_solution(fake_cudss: FakeCuDSS) -> None:
    """`track` makes the token depend on the solution, so a later `factorize` that
    renames the registry entry is ordered after the solve under jit."""
    first, _ = create_shared_pattern_operators()
    state = CuDSS().init(first, {})

    def tracked_id(solution: jax.Array) -> jax.Array:
        return state.track(solution).token.id

    jaxpr = jax.make_jaxpr(tracked_id)(RIGHT_HAND_SIDE)
    assert "entangle" in str(jaxpr)
    state.release()
