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


class TestState:
    """A `CuDSSState` holds the factorization.

    The state contains the numeric factorization and connects it to each solution.
    """

    def test_a_state_has_a_numeric_factorization(self, fake_cudss: FakeCuDSS) -> None:
        """A state has a numeric factorization.

        `CuDSS.init` returns a `CuDSSState` that has a `CuDSSNumericFactorization`. The
        factorization contains the operator that cuDSS factorized, and the size of this
        operator equals the size of the matrix.
        """
        operator = create_bcoo_operator(jnp.asarray(DEFINITE_MATRIX))
        state = CuDSS().init(operator, {})
        state.release()
        assert isinstance(state, CuDSSState)
        assert isinstance(state.factorization, CuDSSNumericFactorization)
        assert state.factorization.operator.in_size() == len(DEFINITE_MATRIX)

    def test_track_entangles_token_with_solution(self, fake_cudss: FakeCuDSS) -> None:
        """`track` makes the token depend on the solution.

        The jaxpr of a function that calls `track` contains `entangle`. A later
        `factorize` that renames the registry entry is therefore ordered after the solve
        under jit.
        """
        first, _ = create_shared_pattern_operators()
        state = CuDSS().init(first, {})

        def tracked_id(solution: jax.Array) -> jax.Array:
            return state.track(solution).token.id

        jaxpr = jax.make_jaxpr(tracked_id)(RIGHT_HAND_SIDE)
        assert "entangle" in str(jaxpr)
        state.release()


class TestReadDiagnostics:
    """`read_diagnostics` reads the inertia of a factorization.

    Cholesky and LU factorizations report no counts.
    """

    def test_read_diagnostics_reports_the_inertia(self, fake_cudss: FakeCuDSS) -> None:
        """`read_diagnostics` reports the inertia of a symmetric factorization.

        The matrix type 1 is LDL^T, so the counts are the numbers of eigenvalues. For an
        indefinite matrix, `read_diagnostics` returns the `positive` and `negative`
        counts that equal the numbers of positive and negative eigenvalues. The
        `positive_definite` flag is false.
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
        self,
        fake_cudss: FakeCuDSS,
    ) -> None:
        """`read_diagnostics` is empty for the other matrix types.

        For the matrix types 3 and 0, `read_diagnostics` returns diagnostics without
        counts. Cholesky and LU report no counts, so each field is `None`.
        """
        state = create_cudss_state(DEFINITE_MATRIX)
        state.release()
        cudss = cast(ModuleType, fake_cudss)
        assert has_no_diagnostics(read_diagnostics(cudss, state.token, 3))
        assert has_no_diagnostics(read_diagnostics(cudss, state.token, 0))


class TestSolverDiagnostics:
    """`CuDSS` reports diagnostics when they are requested.

    The matrix type and the state decide which values are reported.
    """

    def test_cudss_reports_nothing_unless_asked(self, fake_cudss: FakeCuDSS) -> None:
        """A symmetric state reports nothing unless diagnostics are requested.

        The diagnostics are off by default. The state skips the query and contains empty
        diagnostics, also after an `update`. The solve returns empty diagnostics in the
        stats.
        """
        solver = CuDSS()
        state = solver.init(create_symmetric_operator(INDEFINITE_MATRIX), {})
        _, _, stats = solver.compute(
            state, create_diagnostics_right_hand_side(INDEFINITE_MATRIX), {}
        )
        state = solver.update(state, create_symmetric_operator(DEFINITE_MATRIX), {})
        state.release()
        assert has_no_diagnostics(state.diagnostics)
        assert has_no_diagnostics(stats["diagnostics"])

    @pytest.mark.parametrize(
        "dense", [DEFINITE_MATRIX, INDEFINITE_MATRIX], ids=["definite", "indefinite"]
    )
    def test_cudss_symmetric_reports_the_inertia(
        self, dense: np.ndarray, fake_cudss: FakeCuDSS
    ) -> None:
        """A symmetric matrix reports its inertia.

        With `diagnostics=True`, a symmetric matrix is factored as LDL^T. The state and
        the stats of a solve both carry the inertia. The `positive` and `negative`
        counts equal the numbers of positive and negative eigenvalues. The
        `perturbed_pivots` count is 0. The `positive_definite` flag is true if no
        eigenvalue is negative.
        """
        solver = CuDSS(diagnostics=True)
        state = solver.init(create_symmetric_operator(dense), {})
        _, _, stats = solver.compute(
            state, create_diagnostics_right_hand_side(dense), {}
        )
        state.release()
        positive, negative = compute_inertia(dense)
        for diagnostics in (state.diagnostics, stats["diagnostics"]):
            assert read_count(diagnostics.positive) == positive
            assert read_count(diagnostics.negative) == negative
            assert read_count(diagnostics.perturbed_pivots) == 0
            assert bool(diagnostics.positive_definite) == (negative == 0)

    def test_cudss_flags_a_singular_symmetric_matrix(
        self, fake_cudss: FakeCuDSS
    ) -> None:
        """A singular symmetric matrix is flagged as not definite.

        A zero eigenvalue is a perturbed pivot counted as positive, so the matrix is not
        definite. The state has one perturbed pivot, a `positive` count that equals the
        size of the matrix, and a `positive_definite` flag that is false.
        """
        state = create_cudss_state(SINGULAR_MATRIX)
        state.release()
        assert not bool(state.diagnostics.positive_definite)
        assert read_count(state.diagnostics.perturbed_pivots) == 1
        assert read_count(state.diagnostics.positive) == len(SINGULAR_MATRIX)

    def test_cudss_forced_cholesky_reports_nothing(self, fake_cudss: FakeCuDSS) -> None:
        """A forced Cholesky type reports no diagnostics.

        Cholesky reports no usable diagnostics, even when they are requested. Given
        `diagnostics=True` and the matrix type `CuDSSMatrixType.POSITIVE_DEFINITE`, the
        state has no diagnostics.
        """
        solver = CuDSS(diagnostics=True, matrix_type=CuDSSMatrixType.POSITIVE_DEFINITE)
        state = solver.init(create_symmetric_operator(DEFINITE_MATRIX), {})
        state.release()
        assert has_no_diagnostics(state.diagnostics)

    def test_cudss_general_matrix_reports_nothing(self, fake_cudss: FakeCuDSS) -> None:
        """A general matrix reports no diagnostics.

        Without a symmetric tag, the matrix is factored as LU, which reports nothing.
        Given `diagnostics=True` and an operator without tags, the state has no
        diagnostics.
        """
        state = CuDSS(diagnostics=True).init(
            create_bcoo_operator(jnp.asarray(DEFINITE_MATRIX)), {}
        )
        state.release()
        assert has_no_diagnostics(state.diagnostics)

    def test_cudss_refactor_updates_the_counts(self, fake_cudss: FakeCuDSS) -> None:
        """An update replaces the counts of the diagnostics.

        An `update` with a new operator on the same pattern replaces the counts, so they
        equal the inertia of the new matrix. `track` and a transpose keep the counts.
        The tracked state and the transposed state have the same `diagnostics` object as
        the updated state.
        """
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

    def test_cudss_symbolic_state_reports_nothing(self, fake_cudss: FakeCuDSS) -> None:
        """A symbolic state reports no diagnostics.

        A state from `init_symbolic` has no factorization to report. Given
        `diagnostics=True`, the state has no diagnostics.
        """
        sparsity = BCOO.fromdense(jnp.asarray(DEFINITE_MATRIX))
        state = CuDSS(diagnostics=True).init_symbolic(sparsity)
        state.release()
        assert has_no_diagnostics(state.diagnostics)


class TestOnGpu:
    """`CuDSS` reports diagnostics on a real GPU.

    These tests need a CUDA device and the native cuDSS library.
    """

    @pytest.mark.cudss_gpu
    @pytest.mark.parametrize(
        ("dense", "definite"),
        [(DEFINITE_MATRIX, True), (INDEFINITE_MATRIX, False), (SINGULAR_MATRIX, False)],
        ids=["definite", "indefinite", "singular"],
    )
    def test_gpu_psd_tag_reports_the_inertia(
        self, dense: np.ndarray, definite: bool, enable_x64: None
    ) -> None:
        """On real cuDSS, a positive semidefinite tag selects LDL^T.

        Given `diagnostics=True`, the counts match the eigenvalues. A zero eigenvalue is
        counted as a perturbed pivot and as positive. The `positive_definite` flag is
        true only for the definite matrix.
        """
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
        assert (
            read_count(diagnostics.positive) == int((eigenvalues > 1e-9).sum()) + zero
        )
        assert read_count(diagnostics.negative) == int((eigenvalues < -1e-9).sum())

    @pytest.mark.cudss_gpu
    def test_gpu_vmap_over_values_reports_the_whole_batch(
        self, enable_x64: None
    ) -> None:
        """`jax.vmap` over the values reports the whole batch.

        When `jax.vmap` batches the values, cuDSS factors one block-diagonal matrix.
        Each element reports the counts and the definiteness of the whole batch. The
        counts equal the sums of the counts of the single matrices, and no element is
        definite. Each solution solves the system of its own matrix.
        """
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
        assert (
            np.asarray(diagnostics.positive).tolist() == [sum(c[0] for c in counts)] * 4
        )
        assert (
            np.asarray(diagnostics.negative).tolist() == [sum(c[1] for c in counts)] * 4
        )
        assert not np.asarray(diagnostics.positive_definite).any()
        for shift, value in zip(shifts, values, strict=True):
            dense = INDEFINITE_MATRIX + shift * np.eye(len(INDEFINITE_MATRIX))
            np.testing.assert_allclose(
                dense @ np.asarray(value),
                create_diagnostics_right_hand_side(INDEFINITE_MATRIX),
                atol=1e-10,
            )

    @pytest.mark.cudss_gpu
    def test_gpu_singular_matrix_has_perturbed_pivots(self, enable_x64: None) -> None:
        """A singular matrix has perturbed pivots.

        A singular matrix has a perturbed pivot and is not reported as definite. The
        test records what `npivots` counts.
        """
        state = CuDSS(diagnostics=True).init(
            create_symmetric_operator(SINGULAR_MATRIX), {}
        )
        state.release()
        assert read_count(state.diagnostics.perturbed_pivots) > 0
        assert not bool(state.diagnostics.positive_definite)
