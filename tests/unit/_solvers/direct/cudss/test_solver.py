"""Tests for the `CuDSS` solver in `splineax._solvers.direct.cudss._solver`.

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
import splineax._solvers.direct.cudss._solver as _solver_module
from splineax import (
    BCOOLinearOperator,
    BCSRLinearOperator,
)
from splineax._solvers.direct._symbolic_analysis import SymbolicAnalysisOnly
from splineax._solvers.direct.cudss._options import CuDSSReordering
from splineax._solvers.direct.cudss._solver import CuDSS
from splineax._solvers.direct.cudss._state import CuDSSState

from .....fake_cudss import FakeCuDSS
from ....conftest import (
    COMPLEX_MATRIX,
    RIGHT_HAND_SIDE,
    SQUARE_MATRIX,
    OperatorFactory,
    list_operations,
    select_records,
)
from ...conftest import create_shared_pattern_operators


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


class TestInit:
    """`CuDSS.init` creates a factored state.

    The operator is converted to CSR, analyzed and factorized once. Operators that
    `CuDSS` cannot factor are rejected.
    """

    def test_cudss_unavailable_raises(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """`CuDSS` raises if cuDSS is not available.

        `CuDSS()` raises `ImportError` with the install hint `splineax[cudss]` if the
        optional dependency is not available. The test patches `is_cudss_available` to
        return `False`.
        """
        monkeypatch.setattr(
            "splineax._solvers.direct.cudss._binding.is_cudss_available", lambda: False
        )
        with pytest.raises(ImportError, match="splineax\\[cudss\\]"):
            CuDSS()

    def test_init_converts_operator_to_csr(
        self, make_operator: OperatorFactory, fake_cudss: FakeCuDSS
    ) -> None:
        """`CuDSS.init` converts an operator to CSR arrays.

        `CuDSS.init` reads the operator into CSR arrays. The token of the state contains
        the arrays, which equal the dense reference. The test runs for `BCOO` and `BCSR`
        operators.
        """
        operator = make_operator(SQUARE_MATRIX)
        state = CuDSS().init(operator, {})
        assert isinstance(state, CuDSSState)
        assert jnp.allclose(_dense_from_token(state), SQUARE_MATRIX)

    def test_init_handles_unsorted_bcsr(self, fake_cudss: FakeCuDSS) -> None:
        """`CuDSS.init` sorts an unsorted `BCSR` operator.

        `CuDSS.init` sorts a `BCSR` operator that is not marked as sorted. It emits a
        `PerformanceWarning` that matches `CuDSS`. The token contains the matrix of the
        operator.
        """
        bcoo = BCOO.fromdense(SQUARE_MATRIX)
        # Reverse the (already coalesced) index order to get an unsorted BCSR.
        unsorted_bcsr = BCSR.from_bcoo(
            BCOO((bcoo.data[::-1], bcoo.indices[::-1]), shape=bcoo.shape)
        )
        operator = BCSRLinearOperator(unsorted_bcsr)
        with pytest.warns(splx.PerformanceWarning, match="CuDSS"):
            state = CuDSS().init(operator, {})
        assert jnp.allclose(_dense_from_token(state), SQUARE_MATRIX)

    def test_init_warns_for_an_unsorted_bcoo(self, fake_cudss: FakeCuDSS) -> None:
        """`CuDSS.init` warns for an unsorted `BCOO` operator.

        `CuDSS.init` emits a `PerformanceWarning` that matches `CuDSS` for a `BCOO`
        operator with unsorted indices. The token contains the matrix of the operator.
        """
        bcoo = BCOO.fromdense(SQUARE_MATRIX)
        unsorted_bcoo = BCOO((bcoo.data[::-1], bcoo.indices[::-1]), shape=bcoo.shape)
        with pytest.warns(splx.PerformanceWarning, match="CuDSS"):
            state = CuDSS().init(BCOOLinearOperator(unsorted_bcoo), {})
        assert jnp.allclose(_dense_from_token(state), SQUARE_MATRIX)

    def test_init_keeps_a_bcsr_tagged_as_sorted(self, fake_cudss: FakeCuDSS) -> None:
        """`CuDSS.init` keeps a `BCSR` operator tagged as sorted.

        `CuDSS.init` uses the arrays of a sorted `BCSR` operator as they are. The
        operator has the `sparse_indices_sorted` tag, and the matrix does not set its
        own sorted flag, so only the tag marks it as sorted. No sort or warning happens.
        The `columns` of the token equal the `indices` of the matrix.
        """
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

    def test_init_materializes_tagged_jacobian(self, fake_cudss: FakeCuDSS) -> None:
        """`CuDSS.init` materializes a tagged Jacobian operator.

        The operator is a `lx.JacobianLinearOperator` with a sparsity pattern tag. For a
        function that doubles its input, the token contains the matrix with the value 2
        on the diagonal.
        """

        def fn(x, args):
            del args
            return x * 2.0

        tag = splx.create_sparsity_pattern_tag(BCOO.fromdense(jnp.eye(4)))
        operator = lx.JacobianLinearOperator(fn, jnp.arange(4.0), tags=tag)
        state = CuDSS().init(operator, {})
        assert jnp.allclose(_dense_from_token(state), 2.0 * jnp.eye(4))

    def test_init_rejects_non_square(self, fake_cudss: FakeCuDSS) -> None:
        """`init` rejects an operator that is not square.

        `init` raises `ValueError` with a message that matches `square` for an operator
        with the shape 2 by 3.
        """
        wide = jnp.ones((2, 3))
        operator = BCOOLinearOperator(BCOO.fromdense(wide))
        with pytest.raises(ValueError, match="square"):
            CuDSS().init(operator, {})

    def test_init_rejects_unsupported_operator(self, fake_cudss: FakeCuDSS) -> None:
        """`init` rejects an unsupported operator type.

        `init` raises `TypeError` with a message that matches `CuDSS` for an
        `lx.MatrixLinearOperator`.
        """
        operator = lx.MatrixLinearOperator(SQUARE_MATRIX)
        with pytest.raises(TypeError, match="CuDSS"):
            CuDSS().init(operator, {})

    def test_init_analyzes_and_factorizes_once(
        self, make_operator: OperatorFactory, fake_cudss: FakeCuDSS
    ) -> None:
        """`init` analyzes and factorizes once.

        Then `compute` only solves, and `release` frees the token. For two right-hand
        sides, the fake records one analyze, one factorize, two solves and one release.
        Both solutions equal the dense reference. The registry is empty after the
        release.
        """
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
        self,
        fake_cudss: FakeCuDSS,
    ) -> None:
        """`compute` rejects a symbolic-only state.

        `compute` raises `ValueError` with a message that matches `symbolic-only` for a
        state straight from `init_symbolic`. Such a state is not solvable until `update`
        adds an operator.
        """
        state = CuDSS().init_symbolic(BCOO.fromdense(SQUARE_MATRIX))
        with pytest.raises(ValueError, match="symbolic-only"):
            CuDSS().compute(state, RIGHT_HAND_SIDE, {})


class TestUpdate:
    """`CuDSS.update` reuses the analysis where it can.

    An update keeps the analysis for an operator with the same sparsity pattern. The
    reordering decides between a new factorization and a refactorization.
    """

    def test_update_same_operator_is_a_no_op(
        self, make_operator: OperatorFactory, fake_cudss: FakeCuDSS
    ) -> None:
        """`update` with the same operator is a no-op.

        `update` with the same operator returns the same state object. It runs no
        further analyze or factorize, so the fake records one analyze and one factorize.
        """
        operator = make_operator(SQUARE_MATRIX)
        solver = CuDSS()
        state = solver.init(operator, {})
        updated = solver.update(state, operator)
        assert updated is state
        assert len(fake_cudss.analyze_calls) == 1
        assert len(fake_cudss.factorize_calls) == 1

    def test_update_reuses_analysis_across_shared_pattern(
        self,
        fake_cudss: FakeCuDSS,
    ) -> None:
        """Operators that share a tag reuse the analysis.

        Two operators share the tag from `create_sparsity_pattern_tag`. The fake records
        one analyze and one factorize per operator, and each solution equals the dense
        reference. `factorize` renames the registry entry of the token and does not drop
        the analysis, so no new analysis is needed. This is the reuse that the stateful
        API provides on cuDSS.
        """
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
        self, make_operator: OperatorFactory, fake_cudss: FakeCuDSS
    ) -> None:
        """`update` with a new pattern analyzes again.

        `update` with an operator that shares no tag analyzes from scratch. The fake
        records two analyze calls, and the solution equals the dense solution for the
        new matrix.
        """
        solver = CuDSS()
        state = solver.init(make_operator(SQUARE_MATRIX), {})
        other = make_operator(SQUARE_MATRIX + SQUARE_MATRIX.T)
        state = solver.update(state, other)
        assert len(fake_cudss.analyze_calls) == 2
        solution = solver.compute(state, RIGHT_HAND_SIDE, {})[0]
        state.release()
        assert jnp.allclose(solution, _expected(SQUARE_MATRIX + SQUARE_MATRIX.T))

    def test_update_with_a_transposed_pattern_analyzes_again(
        self,
        fake_cudss: FakeCuDSS,
    ) -> None:
        """`update` analyzes again for a transposed pattern.

        `update` analyzes again for an operator with the transposed pattern. The fake
        records two analyze calls. cuDSS has no transposed solve, so a factorization of
        a matrix cannot serve an operator with the transposed pattern. The solution
        equals the dense solution for the transposed matrix.
        """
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

    def test_init_symbolic_then_update_reuses_analysis(
        self, make_operator: OperatorFactory, fake_cudss: FakeCuDSS
    ) -> None:
        """`init_symbolic` analyzes once and `update` reuses the analysis.

        `init_symbolic` analyzes once. A later `update` with an operator of the same
        pattern factorizes without a new analysis. The fake records one analyze and one
        factorize, and the solution equals the dense reference.
        """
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
        self,
        fake_cudss: FakeCuDSS,
    ) -> None:
        """`update` factorizes again under the default reordering.

        cuDSS only refactorizes under the COLAMD reorderings. Under
        `CuDSSReordering.DEFAULT`, the fake records no refactorize call and one analyze
        call, so `update` keeps the analysis. The profile has two `factorize` records,
        and the second has the reason `Reused analysis`. The solution equals the dense
        solution.
        """
        profile, solution = _profiled_update(
            CuDSSReordering.DEFAULT, 2.0 * SQUARE_MATRIX
        )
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
        self, fake_cudss: FakeCuDSS, reordering: CuDSSReordering
    ) -> None:
        """`update` refactorizes under COLAMD.

        Under `CuDSSReordering.COLAMD` and `CuDSSReordering.BTF_COLAMD`, `update`
        refactorizes with the previous pivots. The result is kept when those pivots stay
        well scaled for the new values. The `refactorize` record has `reused` true, an
        `rcond` above 1e-8 and a reason that contains `stable`. The solution equals the
        dense solution.
        """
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
        self, fake_cudss: FakeCuDSS, reordering: CuDSSReordering
    ) -> None:
        """`update` factorizes fresh when the reused pivots degrade.

        The second matrix shrinks the diagonal entry that the first factorization
        pivoted on. The `refactorize` record has `reused` false, an `rcond` of at most
        1e-8 and a reason that contains `unstable`. The case matches the one in the
        fallback test of `KLU`. The solution equals the dense solution.
        """
        second_dense = SQUARE_MATRIX.at[0, 0].set(1e-9)
        profile, solution = _profiled_update(reordering, second_dense)
        (refactorization,) = _cudss_records(profile, "refactorize")
        assert refactorization.outputs["reused"] is False
        assert refactorization.outputs["rcond"] <= 1e-8
        assert "unstable" in refactorization.outputs["reason"]
        assert jnp.allclose(solution, _expected(second_dense))

    def test_linear_solve_threads_a_tracked_state(self, fake_cudss: FakeCuDSS) -> None:
        """`linear_solve` tracks the state after each solve.

        `splineax.linear_solve` tracks the state after each solve. The tracked state
        still reuses the analysis for an operator that shares the pattern. For two such
        operators, the fake records one analyze and two factorize calls, and each
        solution equals the dense reference.
        """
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

    @pytest.mark.parametrize("use_profile", [False, True])
    @pytest.mark.parametrize(
        "reordering", [CuDSSReordering.DEFAULT, CuDSSReordering.COLAMD]
    )
    def test_token_keeps_the_analyzed_structure_buffers(
        self,
        fake_cudss: FakeCuDSS,
        monkeypatch: pytest.MonkeyPatch,
        reordering: CuDSSReordering,
        use_profile: bool,
    ) -> None:
        """Every state keeps the analyzed structure buffers.

        Every state keeps the `offsets` and `columns` buffers that `analyze` received.
        Under the COLAMD reorderings, cuDSS reads these buffers again in the numeric
        phases. A copy in a new buffer lets the original buffer be freed while cuDSS
        still reads it. The test compares the device addresses in the initial, updated
        and tracked states with those of the analyzed token. It runs with and without a
        profile and under the default and COLAMD reorderings.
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


class TestTransposeAndConjugate:
    """Transposed and conjugated states solve the matching system.

    A symmetric or real operator keeps the factorization. Other operators are factorized
    again.
    """

    def test_transpose_symmetric_reuses_factorization(
        self, fake_cudss: FakeCuDSS
    ) -> None:
        """A symmetric `transpose` reuses the factorization.

        For a symmetric matrix, `transpose` returns a state with the same token and
        makes no extra analyze or factorize call. The solution of the transposed state
        equals the dense solution.
        """
        symmetric_matrix = SQUARE_MATRIX + SQUARE_MATRIX.T
        operator = BCOOLinearOperator(
            BCOO.fromdense(symmetric_matrix), lx.symmetric_tag
        )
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

    def test_transpose_general_refactorizes(self, fake_cudss: FakeCuDSS) -> None:
        """A general `transpose` factorizes again.

        `transpose` refactorizes an untagged matrix into a transposed token. cuDSS has
        no native transpose solve, so the token is built and factorized again. The fake
        records one more analyze call. The solution equals the dense solution for the
        transposed matrix.
        """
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

    def test_conj_real_is_noop(self, fake_cudss: FakeCuDSS) -> None:
        """`conj` is a no-op for a real operator.

        `conj` returns the same state object for a state of a real operator.
        """
        operator = BCOOLinearOperator(BCOO.fromdense(SQUARE_MATRIX))
        solver = CuDSS()
        state = solver.init(operator, {})
        conj_state, _ = solver.conj(state, {})
        assert conj_state is state

    def test_conj_complex_refactorizes(self, fake_cudss: FakeCuDSS) -> None:
        """`conj` refactorizes a complex matrix.

        `conj` reuses the pivots of a complex matrix through `refactorize`. The
        magnitudes stay the same, so the existing pivoting stays valid. The returned
        state has a new token, the fake records a refactorize call, and the solution
        equals the dense solution for the conjugate matrix.
        """
        operator = BCOOLinearOperator(BCOO.fromdense(COMPLEX_MATRIX))
        solver = CuDSS()
        b = jnp.array([1.0 + 1.0j, 2.0 + 0.0j, 3.0 - 1.0j, 2.0j])

        state = solver.init(operator, {})
        conj_state, _ = solver.conj(state, {})
        assert conj_state.token is not state.token
        solution = solver.compute(conj_state, b, {})[0]
        state.release()

        assert fake_cudss.refactorize_calls, (
            "conj on a complex state should refactorize"
        )
        assert jnp.allclose(solution, _expected(jnp.asarray(COMPLEX_MATRIX).conj(), b))

    def test_transpose_of_a_symbolic_state_analyzes_without_factorizing(
        self,
        fake_cudss: FakeCuDSS,
    ) -> None:
        """A transposed symbolic state is analyzed and not factorized.

        `transpose` on a state from `init_symbolic` analyzes the transposed general
        matrix once. It does not factorize the matrix, because the state has no values.
        The new state has the `SymbolicAnalysisOnly` factorization.
        """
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

    def test_conjugate_solve_conjugates_the_right_hand_side_and_the_solution(
        self,
        fake_cudss: FakeCuDSS,
    ) -> None:
        """A conjugate solve conjugates the right-hand side and the solution.

        `_cudss_solve` with `conjugate_solve` set conjugates the right-hand side before
        the solve and the solution after the solve. The result equals the conjugate of
        the dense solution for the conjugated right-hand side. This is the transposed
        solve for a Hermitian matrix.
        """
        operator = BCOOLinearOperator(BCOO.fromdense(COMPLEX_MATRIX))
        state = CuDSS().init(operator, {})
        vector = jnp.array([1.0 + 1.0j, 2.0 + 0.0j, 3.0 - 1.0j, 2.0j])
        # `FakeCuDSS` has the functions of the `spineax.cudss` module that the solve
        # calls.
        cudss = cast(ModuleType, fake_cudss)
        solution = _solver_module._cudss_solve(cudss, state.token, vector, None, True)
        state.release()
        expected = jnp.conj(jnp.linalg.solve(COMPLEX_MATRIX, jnp.conj(vector)))
        assert jnp.allclose(solution, expected, atol=1e-5)


class TestRankAssumption:
    """`CuDSS` assumes that an operator has full rank.

    The method `assume_full_rank` reports this assumption.
    """

    def test_assume_full_rank_is_true(self, fake_cudss: FakeCuDSS) -> None:
        """`CuDSS` assumes full rank.

        `assume_full_rank` returns `True` for `CuDSS`.
        """
        assert CuDSS().assume_full_rank() is True


class TestProfileRecords:
    """`CuDSS` records its operations in a profile.

    The records name the native operations of `CuDSS` and show when an analysis is
    reused.
    """

    @pytest.mark.cudss_gpu
    def test_cudss_nests_native_operations_in_order(
        self, make_operator: OperatorFactory
    ) -> None:
        """`CuDSS` operations appear in the profile in order.

        `CuDSS` records `analyze`, `factorize` and `solve` as `CuDSS.*` operations, in
        this order. The `analyze` record has the solver `CuDSS`. An eager `release`
        records one `release` operation without a `note` output, which shows that the
        call ran and did not skip.
        """
        operator = make_operator(SQUARE_MATRIX)
        profile = splx.create_solve_profile()
        with profile:
            _, state = splx.linear_solve(operator, RIGHT_HAND_SIDE, CuDSS())
            state.release()
        ops = list_operations(profile)
        assert ops.index("analyze") < ops.index("factorize") < ops.index("solve")
        assert select_records(profile, "analyze")[0].solver == "CuDSS"
        releases = select_records(profile, "release", "CuDSS")
        assert len(releases) == 1
        # Outside `jit` the release runs, so it carries no "skipped" note.
        assert "note" not in releases[0].outputs

    @pytest.mark.cudss_gpu
    def test_cudss_update_reuses_or_rebuilds_the_analysis(
        self,
    ) -> None:
        """An `update` reuses or rebuilds the analysis.

        An `update` on a shared sparsity tag keeps the analysis and only factorizes
        again. An `update` with a different pattern records a rebuild and analyzes
        again. The `update` records have the outcomes `reused` and `rebuilt`, and the
        second has the reason `Different sparsity tag`. The profile has two `analyze`
        records and three `factorize` records. The second `factorize` has the reason
        `Reused analysis`.
        """
        sparsity = BCOO.fromdense(SQUARE_MATRIX)
        tag = splx.create_sparsity_pattern_tag(sparsity)
        first = splx.BCOOLinearOperator(sparsity, tags=tag)
        second = splx.BCOOLinearOperator(BCOO.fromdense(2.0 * SQUARE_MATRIX), tags=tag)
        # A different sparsity pattern (reversed rows), so the tags cannot match.
        reversed_rows = BCOO.fromdense(SQUARE_MATRIX[::-1])
        third = splx.BCOOLinearOperator(
            reversed_rows, tags=splx.create_sparsity_pattern_tag(reversed_rows)
        )
        solver = CuDSS()
        profile = splx.create_solve_profile()
        with profile:
            _, state = splx.linear_solve(first, RIGHT_HAND_SIDE, solver)
            _, state = splx.linear_solve(second, RIGHT_HAND_SIDE, solver, state=state)
            _, state = splx.linear_solve(third, RIGHT_HAND_SIDE, solver, state=state)
            state.release()
        updates = select_records(profile, "update")
        assert [update.outputs["outcome"] for update in updates] == [
            "reused",
            "rebuilt",
        ]
        assert updates[1].outputs["reason"] == "Different sparsity tag"
        # One analyze for the first two operators, and a second for the changed pattern.
        assert len(select_records(profile, "analyze", "CuDSS")) == 2
        factorizations = select_records(profile, "factorize", "CuDSS")
        assert len(factorizations) == 3
        assert factorizations[1].outputs["reason"] == "Reused analysis"

    @pytest.mark.cudss_gpu
    def test_cudss_records_under_jit(
        self,
    ) -> None:
        """A jitted solve records every operation in program order.

        A profiled and jitted `CuDSS` solve records `init`, `analyze`, `factorize`,
        `solve` and `track`, in this order. The `release` traced inside `jit` is
        recorded as skipped. The `release` records are events without an order relative
        to the other records. The `track` record is in the profile because the function
        returns the state. The solution equals the dense solution.
        """
        sparsity = BCOO.fromdense(SQUARE_MATRIX)
        indices, shape = sparsity.indices, sparsity.shape

        @eqx.filter_jit
        def run(data: Array) -> tuple[Array, Array]:
            operator = splx.BCOOLinearOperator(
                BCOO((data, indices), shape=shape, indices_sorted=True)
            )
            solution, state = splx.linear_solve(operator, RIGHT_HAND_SIDE, CuDSS())
            state.release()
            return solution.value, state.token.id

        profile = splx.create_solve_profile()
        with profile:
            solution, _ = run(sparsity.data)
        expected = jnp.linalg.solve(
            np.asarray(SQUARE_MATRIX), np.asarray(RIGHT_HAND_SIDE)
        )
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

    def test_release_under_jit_is_recorded_as_skipped(
        self, make_operator: OperatorFactory, fake_cudss: FakeCuDSS
    ) -> None:
        """A traced `release` is recorded as skipped.

        The profile keeps this record, even though no result of the function depends on
        it. The profile has two `release` records. The first has no solver and no note.
        The second has the solver `CuDSS` and the note `skipped under jit`.
        """
        state = CuDSS().init(make_operator(SQUARE_MATRIX), {})
        profile = splx.create_solve_profile()
        with profile:
            eqx.filter_jit(lambda traced_state: traced_state.release())(state)
        releases = [
            record for record in profile.records if record.operation == "release"
        ]
        assert [(record.solver, record.outputs.get("note")) for record in releases] == [
            (None, None),
            ("CuDSS", "skipped under jit"),
        ]
        state.release()

    def test_profile_records_cudss_operations(self, fake_cudss: FakeCuDSS) -> None:
        """A solve profile records the `CuDSS` operations.

        A solve profile records the analyze, factorize, solve and release operations.
        For two solves with a shared pattern, the `CuDSS` records are `analyze`,
        `factorize`, `solve`, `factorize`, `solve` and `release`, in this order. The
        factorize runs once per operator. The `update` record has the outcome `reused`,
        which marks the reuse of the analysis.
        """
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
        update = next(
            record for record in profile.records if record.operation == "update"
        )
        assert update.outputs["outcome"] == "reused"


class TestOnGpu:
    """`CuDSS` solves on a real GPU.

    These tests need a CUDA device and the native cuDSS library.
    """

    @pytest.mark.cudss_gpu
    def test_gpu_state_reuses_factorization_without_rebuilds(
        self,
        make_operator: OperatorFactory,
    ) -> None:
        """One factorization serves many right-hand sides without rebuilds.

        One `factorize` serves four right-hand sides. The rebuild counter of cuDSS has
        the same value before and after the solves. `solve` does not consume the id of
        its token. Only the numeric phases do, so the factorization stays resident for
        every solve. Each solution equals the dense solution.
        """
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
        self,
        make_operator: OperatorFactory,
    ) -> None:
        """A state that `update` threads through solves causes no rebuild.

        The test threads the state through `update` for four matrices that share one
        pattern, on a real GPU. The rebuild counter does not change, and each solution
        equals the dense reference.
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
            operator = BCOOLinearOperator(
                BCOO.fromdense(scale * SQUARE_MATRIX), tags=tag
            )
            state = solver.update(state, operator)
            solution = solver.compute(state, RIGHT_HAND_SIDE, {})[0]
            assert jnp.allclose(solution, _expected(scale * SQUARE_MATRIX), atol=1e-5)
        state.release()

        rebuilds = spineax_cudss.rebuild_count() - rebuilds_before
        assert rebuilds == 0, (
            f"threading the state should never rebuild the analysis, got {rebuilds}"
        )

    @pytest.mark.cudss_gpu
    def test_gpu_linear_solve_from_symbolic_state_keeps_one_registry_entry(
        self,
    ) -> None:
        """A symbolic state keeps one registry entry in `linear_solve`.

        This is the reuse example from the GPU notebook. A state from `init_symbolic`
        passes through `splineax.linear_solve` for five matrices that share one pattern,
        and the registry gains one entry. `release` then retires the entry, and the
        rebuild counter does not change. Unlike
        `test_gpu_threading_a_state_avoids_rebuilds`, every solve also runs `track`. The
        state starts from an analysis with no values.
        """
        from spineax import cudss as spineax_cudss

        solver = CuDSS()
        sparsity = BCOO.fromdense(SQUARE_MATRIX)
        tag = splx.create_sparsity_pattern_tag(sparsity)
        registry_before = spineax_cudss.registry_size()
        rebuilds_before = spineax_cudss.rebuild_count()

        state = solver.init_symbolic(sparsity)
        for scale in [1.0, 2.0, 0.5, 3.0, 1.5]:
            operator = BCOOLinearOperator(
                BCOO.fromdense(scale * SQUARE_MATRIX), tags=tag
            )
            solution, state = splx.linear_solve(
                operator, RIGHT_HAND_SIDE, solver, state=state
            )
            assert jnp.allclose(
                solution.value, _expected(scale * SQUARE_MATRIX), atol=1e-5
            )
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
        self,
        reordering: CuDSSReordering,
    ) -> None:
        """Under COLAMD, real cuDSS refactorizes or factorizes fresh.

        It refactorizes when the reused pivots stay well scaled. It factorizes fresh
        when new values shrink the entry that the first factorization pivoted on. Every
        solution equals the dense reference, and the rebuild counter does not change.
        """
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
        assert rebuilds == 0, (
            f"a factorization was evicted and rebuilt {rebuilds} times"
        )

    @pytest.mark.cudss_gpu
    @pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64, jnp.complex128])
    def test_gpu_solves_in_every_supported_dtype(
        self, make_operator: OperatorFactory, dtype, enable_x64: None
    ) -> None:
        """`CuDSS` solves in every supported dtype.

        cuDSS supports float32, float64 and complex128 directly, with no upcasting,
        unlike `Pardiso`. The solution has the dtype of the input. The test needs the
        `enable_x64` fixture. Without it, JAX truncates the 64-bit cases to 32 bits and
        the test would pass without a check.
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
    def test_gpu_general_transpose_solves_correctly(
        self, make_operator: OperatorFactory
    ) -> None:
        """A transposed state solves the transposed system.

        On a GPU, `transpose` of a state for a general matrix returns a state. A solve
        with the returned state equals the dense solution of the transposed system.
        """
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
    def test_gpu_gradients_match_dense_reference(
        self, make_operator: OperatorFactory
    ) -> None:
        """Gradients match a dense reference.

        On a GPU, the gradient of the sum of the solution equals the gradient of a dense
        solve. The gradient is taken with respect to the nonzero matrix values. The
        tolerance is 1e-4.
        """
        dense = np.asarray(SQUARE_MATRIX)
        b = np.asarray(RIGHT_HAND_SIDE)

        def solve_with_cudss(values):
            operator = make_operator(SQUARE_MATRIX.at[SQUARE_MATRIX != 0].set(values))
            return lx.linear_solve(
                operator, RIGHT_HAND_SIDE, solver=CuDSS()
            ).value.sum()

        def solve_dense(values):
            matrix = jnp.asarray(dense).at[jnp.asarray(dense) != 0].set(values)
            return jnp.linalg.solve(matrix, jnp.asarray(b)).sum()

        nonzero_values = SQUARE_MATRIX[SQUARE_MATRIX != 0]
        grad_cudss = jax.grad(solve_with_cudss)(nonzero_values)
        grad_dense = jax.grad(solve_dense)(nonzero_values)
        assert jnp.allclose(grad_cudss, grad_dense, atol=1e-4)
