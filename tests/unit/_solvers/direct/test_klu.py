"""Tests for the `KLU` solver in `splineax._solvers.direct._klu`."""

from __future__ import annotations

import dataclasses
from contextlib import contextmanager
from typing import Generator

import jax
import jax.numpy as jnp
import lineax as lx
import numpy as np
import pytest
from jax.experimental.sparse import BCOO, BCSR

import splineax as splx
from splineax import (
    BCOOLinearOperator,
    create_sparsity_coloring_tag,
)
from splineax._solvers.direct._klu import KLU, KLUNumericFactorization, KLUState
from splineax._solvers.direct._symbolic_analysis import SymbolicAnalysisOnly

from ...conftest import (
    COMPLEX_MATRIX,
    JACOBIAN_RIGHT_HAND_SIDE,
    RIGHT_HAND_SIDE,
    SQUARE_MATRIX,
    SQUARE_POINT,
    OperatorFactory,
    list_operations,
    select_records,
    solve_jacobian_densely,
    square_function,
)


@contextmanager
def _spy(function_name: str) -> Generator[list[bool], None, None]:
    """Record every call to a named function on the `klujax` module.

    `KLU` reaches its klujax functions through `import_klujax()` (the module) at call
    time, so replacing a module attribute intercepts both eager and profiled paths. A
    `list[bool]` keeps the log truthful under jit, where each trace-time call appends
    one entry.
    """
    import klujax as klu

    call_log: list[bool] = []
    original = getattr(klu, function_name)

    def spy_function(*args, **kwargs):
        call_log.append(True)
        return original(*args, **kwargs)

    setattr(klu, function_name, spy_function)
    try:
        yield call_log
    finally:
        setattr(klu, function_name, original)


def _numeric_factorization(state: KLUState) -> KLUNumericFactorization:
    """Return the numeric factorization of a solvable `state`."""
    assert isinstance(state.factorization, KLUNumericFactorization)
    return state.factorization


def _square_jacobian_function(x: jax.Array, args: object) -> jax.Array:
    """A square nonlinear map with an invertible banded Jacobian."""
    del args
    return 3.0 * x + x**2 + 0.5 * jnp.roll(x, 1) * x


def _transposed_solution(matrix: jax.Array) -> jax.Array:
    """The solution of `matrix^T x = RIGHT_HAND_SIDE`, computed densely."""
    return jnp.linalg.solve(np.asarray(matrix).T, np.asarray(RIGHT_HAND_SIDE))


class TestStateLifecycle:
    """A `KLU` state is created, solved and released.

    The state stores the symbolic and the numeric factorization, and `release` frees
    both.
    """

    @pytest.mark.cpu_only
    def test_klu_nests_native_operations_in_order(
        self, make_operator: OperatorFactory, enable_x64: None
    ) -> None:
        """`KLU` operations appear in the profile in the correct form.

        A solve with `KLU` records the operations `analyze`, `factor` and
        `solve_with_numeric` with the solver `KLU`, in this order. The
        `solve_with_numeric` record has the rebuild reason `none`. The native operations
        `free_numeric` and `free_symbolic` nest under `release`.
        """
        operator = make_operator(SQUARE_MATRIX)
        profile = splx.create_solve_profile()
        with profile:
            _, state = splx.linear_solve(operator, RIGHT_HAND_SIDE, KLU())
            state.release()
        ops = list_operations(profile)
        assert (
            ops.index("analyze") < ops.index("factor") < ops.index("solve_with_numeric")
        )
        assert select_records(profile, "analyze")[0].solver == "KLU"
        # The solve reports the rebuild reason: the resident factorization was a cache
        # hit.
        solves = select_records(profile, "solve_with_numeric", "KLU")
        assert solves[0].outputs["rebuild"] == "none"
        # The native free operations nest under `release`.
        assert select_records(profile, "free_numeric", "KLU") and select_records(
            profile, "free_symbolic", "KLU"
        )

    @pytest.mark.usefixtures("enable_x64")
    @pytest.mark.cpu_only
    def test_init_computes_with_solve_with_numeric(
        self,
        make_operator: OperatorFactory,
    ) -> None:
        """`KLU` solves with the numeric factorization from `init`.

        `init` factorizes eagerly, and `compute` reuses the factorization. `compute`
        reuses it through the status-reporting `solve_with_numeric_with_status`, rather
        than the one-shot `solve`.
        """
        operator = make_operator(SQUARE_MATRIX)
        solver = KLU()
        with (
            _spy("solve_with_numeric_with_status") as numeric_calls,
            _spy("solve") as solve_calls,
        ):
            state = solver.init(operator, {})
            solver.compute(state, RIGHT_HAND_SIDE, {})
        assert numeric_calls, "compute did not reuse the numeric factorization"
        assert not solve_calls, "compute used the one-shot klujax.solve"

    @pytest.mark.usefixtures("enable_x64")
    @pytest.mark.cpu_only
    def test_init_symbolic_defers_numeric(
        self,
    ) -> None:
        """A symbolic initialization defers the factorization.

        `init_symbolic` analyzes only. The state carries a symbolic token and no numeric
        one until `update` folds in an operator.
        """
        solver = KLU()
        state = solver.init_symbolic(BCOO.fromdense(SQUARE_MATRIX))
        assert state.factorization == SymbolicAnalysisOnly()
        operator = BCOOLinearOperator(BCOO.fromdense(SQUARE_MATRIX))
        updated = solver.update(state, operator)
        assert isinstance(updated.factorization, KLUNumericFactorization)

    @pytest.mark.usefixtures("enable_x64")
    @pytest.mark.cpu_only
    def test_conj_real_is_a_no_op(
        self,
    ) -> None:
        """A conjugate of a real matrix keeps the state.

        For a real matrix, `conj` returns the same state unchanged.
        """
        operator = BCOOLinearOperator(BCOO.fromdense(SQUARE_MATRIX))
        solver = KLU()
        state = solver.init(operator, {})
        conjugated, _ = solver.conj(state, {})
        assert conjugated is state

    @pytest.mark.usefixtures("enable_x64")
    @pytest.mark.cpu_only
    def test_conj_complex_reuses_symbol_creates_new_numeric(
        self,
    ) -> None:
        """A conjugate of a complex matrix keeps the symbolic token.

        For a complex matrix, `conj` reuses the symbolic token. The sparsity stays the
        same. `conj` builds a fresh numeric token for the conjugate matrix, with
        conjugated values.
        """
        operator = BCOOLinearOperator(BCOO.fromdense(COMPLEX_MATRIX))
        solver = KLU()
        state = solver.init(operator, {})
        conjugated, _ = solver.conj(state, {})
        assert isinstance(conjugated, KLUState)
        assert conjugated.symbol is state.symbol, (
            "conj did not reuse the symbolic token"
        )
        conjugated_factorization = _numeric_factorization(conjugated)
        factorization = _numeric_factorization(state)
        assert conjugated_factorization.numeric is not factorization.numeric, (
            "conj reused the old numeric token"
        )
        assert jnp.allclose(
            conjugated_factorization.coo[2], factorization.coo[2].conj()
        )

    @pytest.mark.usefixtures("enable_x64")
    @pytest.mark.cpu_only
    def test_release_frees_both_handles(
        self,
    ) -> None:
        """A release frees both native handles.

        `release` frees the symbolic and the numeric cache slot once each.
        """
        operator = BCOOLinearOperator(BCOO.fromdense(SQUARE_MATRIX))
        solver = KLU()
        with (
            _spy("free_symbolic") as symbolic_frees,
            _spy("free_numeric") as numeric_frees,
        ):
            state = solver.init(operator, {})
            state.release()
        assert len(symbolic_frees) == 1
        assert len(numeric_frees) == 1

    @pytest.mark.usefixtures("enable_x64")
    @pytest.mark.cpu_only
    def test_track_keeps_every_field(self) -> None:
        """`track` keeps the fields of the state.

        `track` changes only the tokens. The diagnostics and the COO arrays of the
        numeric factorization are the same objects after the call.
        """
        operator = BCOOLinearOperator(BCOO.fromdense(SQUARE_MATRIX))
        state = KLU().init(operator, {})
        diagnostics = splx.SolverDiagnostics(positive_definite=jnp.array(True))
        state = dataclasses.replace(state, diagnostics=diagnostics)
        tracked = state.track(RIGHT_HAND_SIDE)
        assert tracked.diagnostics is diagnostics
        assert _numeric_factorization(tracked).coo is _numeric_factorization(state).coo
        state.release()

    @pytest.mark.usefixtures("enable_x64")
    @pytest.mark.cpu_only
    def test_track_symbolic_state_keeps_the_analysis(self) -> None:
        """A tracked symbolic state keeps its analysis.

        `track` on a state from `init_symbolic` keeps the `SymbolicAnalysisOnly`
        factorization.
        """
        state = KLU().init_symbolic(BCOO.fromdense(SQUARE_MATRIX))
        tracked = state.track(RIGHT_HAND_SIDE)
        assert isinstance(tracked.factorization, SymbolicAnalysisOnly)

    @pytest.mark.usefixtures("enable_x64")
    @pytest.mark.cpu_only
    def test_release_symbolic_state_frees_only_the_symbol(self) -> None:
        """A released symbolic state frees only the analysis.

        `release` on a state from `init_symbolic` calls `free_symbolic` once. It does
        not call `free_numeric`, because the state has no numeric factorization.
        """
        state = KLU().init_symbolic(BCOO.fromdense(SQUARE_MATRIX))
        with (
            _spy("free_numeric") as numeric_calls,
            _spy("free_symbolic") as symbolic_calls,
        ):
            state.release()
        assert not numeric_calls
        assert len(symbolic_calls) == 1

    @pytest.mark.usefixtures("enable_x64")
    @pytest.mark.cpu_only
    def test_conj_symbolic_state_is_a_no_op(self) -> None:
        """A conjugate keeps a symbolic state.

        `conj` on a state from `init_symbolic` returns the same state. The state has no
        matrix values to conjugate.
        """
        solver = KLU()
        state = solver.init_symbolic(BCOO.fromdense(SQUARE_MATRIX))
        conjugated, _ = solver.conj(state, {})
        assert conjugated is state


class TestReuseOnUpdate:
    """`KLU.update` reuses the symbolic analysis.

    An operator with the same sparsity pattern is refactorized with the existing
    analysis.
    """

    @pytest.mark.usefixtures("enable_x64")
    @pytest.mark.cpu_only
    def test_update_same_pattern_reuses_symbol_and_refactors(
        self,
    ) -> None:
        """An update with a shared sparsity tag refactors.

        `update` on a shared sparsity tag reuses the symbolic token. The previous
        numeric factorization is reused as well, so `analyze` runs once. The pivot-
        reusing `refactor_with_status` runs instead of a fresh analysis.
        """
        tag = splx.create_sparsity_pattern_tag(BCOO.fromdense(SQUARE_MATRIX))
        first = BCOOLinearOperator(BCOO.fromdense(SQUARE_MATRIX), tags=tag)
        second = BCOOLinearOperator(BCOO.fromdense(2.0 * SQUARE_MATRIX), tags=tag)
        solver = KLU()
        with (
            _spy("analyze") as analyze_calls,
            _spy("refactor_with_status") as refactor_calls,
        ):
            state = solver.init(first, {})
            updated = solver.update(state, second)
        assert updated.symbol is state.symbol, "update did not reuse the symbolic token"
        assert len(analyze_calls) == 1, "update re-analyzed a matching pattern"
        assert refactor_calls, "update did not attempt a pivot-reusing refactor"

    @pytest.mark.usefixtures("enable_x64")
    @pytest.mark.cpu_only
    def test_update_across_jacobian_points_reuses_analysis(
        self,
    ) -> None:
        """Jacobian operators with a shared tag reuse the analysis.

        Jacobian operators that share a tag reuse the analysis. The reuse holds across
        evaluation points. A `BCOO` materialized from such an operator reuses the
        analysis too, so `analyze` runs once.
        """
        point = jnp.linspace(0.5, 1.5, 5)
        tag = splx.create_sparsity_coloring_tag(_square_jacobian_function, point)
        first = lx.JacobianLinearOperator(_square_jacobian_function, point, tags=tag)
        second = lx.JacobianLinearOperator(
            _square_jacobian_function, point + 0.3, tags=tag
        )
        solver = KLU()
        with _spy("analyze") as analyze_calls:
            state = solver.init(first, {})
            across_points = solver.update(state, second)
            across_materialized = solver.update(state, splx.materialise_as_bcoo(second))
        assert across_points.symbol is state.symbol, "update re-analyzed another point"
        assert across_materialized.symbol is state.symbol, (
            "update re-analyzed a materialized operator"
        )
        assert len(analyze_calls) == 1, (
            "the shared Jacobian pattern was analyzed more than once"
        )

    @pytest.mark.cpu_only
    def test_klu_reuses_the_analysis_across_points(
        self, enable_x64: None, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Operators with a shared tag reuse one analysis.

        Operators that share a tag reuse one symbolic analysis. Three Jacobian operators
        at different points give solutions that match the dense solution. `analyze` runs
        once.
        """
        import klujax

        tag = create_sparsity_coloring_tag(square_function, SQUARE_POINT)
        analyze_calls: list[bool] = []
        original_analyze = klujax.analyze

        def spy_analyze(*args, **kwargs):
            analyze_calls.append(True)
            return original_analyze(*args, **kwargs)

        monkeypatch.setattr(klujax, "analyze", spy_analyze)
        state = None
        for shift in (0.0, 0.25, 0.5):
            point = SQUARE_POINT.astype(jnp.float64) + shift
            operator = lx.JacobianLinearOperator(square_function, point, tags=tag)
            solution, state = splx.linear_solve(
                operator,
                JACOBIAN_RIGHT_HAND_SIDE.astype(jnp.float64),
                KLU(),
                state=state,
            )
            np.testing.assert_allclose(
                solution.value, solve_jacobian_densely(point), atol=1e-6
            )
        assert len(analyze_calls) == 1

    @pytest.mark.usefixtures("enable_x64")
    @pytest.mark.cpu_only
    def test_update_falls_back_when_reused_pivots_go_bad(
        self,
    ) -> None:
        """An unstable refactorization falls back to a new factorization.

        A guarded refactor falls back to a fresh factor when reused pivots go bad. The
        solve stays accurate. The second matrix zeros out a diagonal entry that the
        first factorization pivoted on, which a plain in-place refactor would handle
        poorly.
        """
        first_dense = SQUARE_MATRIX
        second_dense = SQUARE_MATRIX.at[0, 0].set(1e-9)
        tag = splx.create_sparsity_pattern_tag(BCOO.fromdense(first_dense))
        first = BCOOLinearOperator(BCOO.fromdense(first_dense), tags=tag)
        second = BCOOLinearOperator(BCOO.fromdense(second_dense), tags=tag)
        solver = KLU()
        state = solver.init(first, {})
        state = solver.update(state, second)
        solution = lx.linear_solve(
            second, RIGHT_HAND_SIDE, solver=solver, state=state
        ).value
        state.release()
        expected = jnp.linalg.solve(
            np.asarray(second_dense), np.asarray(RIGHT_HAND_SIDE)
        )
        assert jnp.allclose(solution, expected, atol=1e-6)


class TestTransposedOperators:
    """A `KLU` state follows a transposed operator.

    A transpose reuses the factorization, and an update with a transposed operator keeps
    the analysis.
    """

    @pytest.mark.usefixtures("enable_x64")
    @pytest.mark.cpu_only
    def test_transpose_reuses_factorization_via_tsolve(
        self,
    ) -> None:
        """A transposed state reuses the factorization.

        `transpose` reuses the same tokens and solves the transposed matrix through
        `tsolve_with_numeric_with_status`. The symbolic token and the numeric token of
        the transposed state are the tokens of the original state. `analyze` runs once.
        """
        operator = BCOOLinearOperator(BCOO.fromdense(SQUARE_MATRIX))
        solver = KLU()
        expected = jnp.linalg.solve(
            np.asarray(SQUARE_MATRIX).T, np.asarray(RIGHT_HAND_SIDE)
        )
        with (
            _spy("tsolve_with_numeric_with_status") as tsolve_calls,
            _spy("analyze") as analyze_calls,
        ):
            state = solver.init(operator, {})
            transposed, _ = solver.transpose(state, {})
            assert transposed.symbol is state.symbol
            assert (
                _numeric_factorization(transposed).numeric
                is _numeric_factorization(state).numeric
            )
            solution = solver.compute(transposed, RIGHT_HAND_SIDE, {})[0]
        assert tsolve_calls, "transpose did not use tsolve_with_numeric_with_status"
        assert len(analyze_calls) == 1, "transpose re-analyzed the pattern"
        assert jnp.allclose(solution, expected, atol=1e-5)

    @pytest.mark.usefixtures("enable_x64")
    @pytest.mark.cpu_only
    def test_update_with_the_transposed_operator_needs_no_factorization(
        self,
    ) -> None:
        """A transposed operator needs no new factorization.

        An operator built on the values of the state uses the held factorization. Its
        transpose is one example. The solve goes through `tsolve` with the factorization
        that the state holds. `analyze` and `factor` run once each, and
        `refactor_with_status` does not run.
        """
        operator = BCOOLinearOperator(
            BCOO.fromdense(SQUARE_MATRIX),
            tags=splx.create_sparsity_pattern_tag(BCOO.fromdense(SQUARE_MATRIX)),
        )
        solver = KLU()
        with (
            _spy("analyze") as analyze_calls,
            _spy("factor") as factor_calls,
            _spy("refactor_with_status") as refactor_calls,
            _spy("tsolve_with_numeric_with_status") as tsolve_calls,
        ):
            state = solver.init(operator, {})
            solution, _ = splx.linear_solve(
                operator.transpose(), RIGHT_HAND_SIDE, solver, state=state
            )
        assert len(analyze_calls) == 1
        assert len(factor_calls) == 1
        assert not refactor_calls
        assert tsolve_calls
        assert jnp.allclose(
            solution.value, _transposed_solution(SQUARE_MATRIX), atol=1e-5
        )

    @pytest.mark.usefixtures("enable_x64")
    @pytest.mark.cpu_only
    def test_update_with_a_transposed_pattern_refactors_the_analysis(
        self,
    ) -> None:
        """New values on a transposed pattern trigger a refactorization.

        New values on the transposed pattern reuse the symbolic analysis. The pivot
        order is reused too, so only a refactorization runs. `analyze` runs once, and
        the updated state is transposed.
        """
        tag = splx.create_sparsity_pattern_tag(BCOO.fromdense(SQUARE_MATRIX))
        first = BCOOLinearOperator(BCOO.fromdense(SQUARE_MATRIX), tags=tag)
        other_matrix = 1.5 * SQUARE_MATRIX
        second = BCOOLinearOperator(BCOO.fromdense(other_matrix), tags=tag)
        solver = KLU()
        with (
            _spy("analyze") as analyze_calls,
            _spy("refactor_with_status") as refactor_calls,
        ):
            state = solver.init(first, {})
            solution, updated = splx.linear_solve(
                second.transpose(), RIGHT_HAND_SIDE, solver, state=state
            )
        assert updated.transposed
        assert len(analyze_calls) == 1
        assert refactor_calls
        assert jnp.allclose(
            solution.value, _transposed_solution(other_matrix), atol=1e-5
        )

    @pytest.mark.usefixtures("enable_x64")
    @pytest.mark.cpu_only
    def test_state_follows_an_operator_between_a_pattern_and_its_transpose(
        self,
    ) -> None:
        """A state alternates between a pattern and its transpose.

        A state follows the transposed pattern and the original one. A state that is
        already transposed accepts the transposed pattern again. Each solve matches the
        dense solution, and one analysis serves all of them. The orientations of the
        state are `False`, `True`, `True` and `False`.
        """
        tag = splx.create_sparsity_pattern_tag(BCOO.fromdense(SQUARE_MATRIX))
        solver = KLU()
        scales = (1.0, 1.5, 2.0, 0.75)
        operators = [
            BCOOLinearOperator(BCOO.fromdense(scale * SQUARE_MATRIX), tags=tag)
            for scale in scales
        ]
        with _spy("analyze") as analyze_calls:
            state = solver.init(operators[0], {})
            orientations = []
            for index, operator in enumerate(operators):
                uses_transpose = index % 4 in (1, 2)
                solved_operator = operator.transpose() if uses_transpose else operator
                solution, state = splx.linear_solve(
                    solved_operator, RIGHT_HAND_SIDE, solver, state=state
                )
                expected = jnp.linalg.solve(
                    np.asarray(solved_operator.as_matrix()), np.asarray(RIGHT_HAND_SIDE)
                )
                assert jnp.allclose(solution.value, expected, atol=1e-5)
                orientations.append(state.transposed)
        assert orientations == [False, True, True, False]
        assert len(analyze_calls) == 1

    @pytest.mark.usefixtures("enable_x64")
    @pytest.mark.cpu_only
    def test_symbolic_state_updates_with_a_transposed_operator(
        self,
    ) -> None:
        """A symbolic state accepts a transposed operator.

        A state that holds only an analysis factorizes the transposed operator once. No
        `analyze` call runs, and the updated state is transposed.
        """
        solver = KLU()
        state = solver.init_symbolic(BCOO.fromdense(SQUARE_MATRIX))
        operator = BCOOLinearOperator(
            BCOO.fromdense(SQUARE_MATRIX),
            tags=splx.create_sparsity_pattern_tag(BCOO.fromdense(SQUARE_MATRIX)),
        )
        with _spy("analyze") as analyze_calls, _spy("factor") as factor_calls:
            solution, updated = splx.linear_solve(
                operator.transpose(), RIGHT_HAND_SIDE, solver, state=state
            )
        assert not analyze_calls
        assert len(factor_calls) == 1
        assert updated.transposed
        assert jnp.allclose(
            solution.value, _transposed_solution(SQUARE_MATRIX), atol=1e-5
        )

    @pytest.mark.usefixtures("enable_x64")
    @pytest.mark.cpu_only
    def test_transposed_update_composes_with_jit_and_grad(
        self,
    ) -> None:
        """A transposed update works under `jax.jit` and `jax.grad`.

        The transposed update traces under `jit`. The gradient with respect to the
        values matches the dense one.
        """
        pattern = BCOO.fromdense(SQUARE_MATRIX)
        tag = splx.create_sparsity_pattern_tag(pattern)
        solver = KLU()

        def loss(values: jax.Array) -> jax.Array:
            operator = BCOOLinearOperator(
                BCOO((values, pattern.indices), shape=pattern.shape), tags=tag
            )
            state = solver.init(operator, {})
            solution, _ = splx.linear_solve(
                operator.transpose(), RIGHT_HAND_SIDE, solver, state=state
            )
            return jnp.sum(solution.value**2)

        def dense_loss(values: jax.Array) -> jax.Array:
            matrix = BCOO((values, pattern.indices), shape=pattern.shape).todense()
            return jnp.sum(jnp.linalg.solve(matrix.T, RIGHT_HAND_SIDE) ** 2)

        values = pattern.data
        assert jnp.allclose(jax.jit(loss)(values), dense_loss(values), atol=1e-8)
        assert jnp.allclose(
            jax.jit(jax.grad(loss))(values), jax.grad(dense_loss)(values), atol=1e-6
        )

    @pytest.mark.usefixtures("enable_x64")
    @pytest.mark.cpu_only
    @pytest.mark.parametrize("storage", ["bcsr", "bcoo_from_dense"])
    def test_transposed_operator_with_its_own_entry_order_reuses_the_analysis(
        self,
        storage: str,
    ) -> None:
        """A transpose in another entry order reuses the analysis.

        A `BCSR` or a freshly built `BCOO` transpose holds the entries of the state in
        another order. The values are gathered into the order of the state. `analyze`
        runs once, and the updated state is transposed.
        """
        tag = splx.create_sparsity_pattern_tag(BCOO.fromdense(SQUARE_MATRIX))
        first = BCOOLinearOperator(BCOO.fromdense(SQUARE_MATRIX), tags=tag)
        other_matrix = 1.5 * SQUARE_MATRIX
        transposed_matrix = other_matrix.T
        if storage == "bcsr":
            stored = BCSR.fromdense(transposed_matrix)
            operator = splx.BCSRLinearOperator(
                stored, tags=splx.create_sparsity_pattern_tag(stored)
            )
        else:
            stored = BCOO.fromdense(transposed_matrix)
            operator = BCOOLinearOperator(
                stored, tags=splx.create_sparsity_pattern_tag(stored)
            )
        solver = KLU()
        with _spy("analyze") as analyze_calls:
            state = solver.init(first, {})
            solution, updated = splx.linear_solve(
                operator, RIGHT_HAND_SIDE, solver, state=state
            )
        assert updated.transposed
        assert len(analyze_calls) == 1
        assert jnp.allclose(
            solution.value, _transposed_solution(other_matrix), atol=1e-5
        )

    @pytest.mark.usefixtures("enable_x64")
    @pytest.mark.cpu_only
    def test_transpose_symbolic_state_keeps_the_analysis(self) -> None:
        """A transposed symbolic state keeps its analysis.

        `transpose` on a state from `init_symbolic` sets `transposed` and keeps the
        `SymbolicAnalysisOnly` factorization.
        """
        solver = KLU()
        state = solver.init_symbolic(BCOO.fromdense(SQUARE_MATRIX))
        transposed, _ = solver.transpose(state, {})
        assert transposed.transposed
        assert isinstance(transposed.factorization, SymbolicAnalysisOnly)

    @pytest.mark.usefixtures("enable_x64")
    @pytest.mark.cpu_only
    def test_transposes_cheaply_is_true(self) -> None:
        """`KLU` reports a cheap transpose.

        `transposes_cheaply` returns `True` for a state from `init_symbolic`. A
        transpose of a `KLU` state reuses the factorization.
        """
        solver = KLU()
        state = solver.init_symbolic(BCOO.fromdense(SQUARE_MATRIX))
        assert solver.transposes_cheaply(state)
