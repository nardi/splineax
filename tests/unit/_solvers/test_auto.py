"""Tests for `AutoSparseLinearSolver` dispatch and the sparse-solver Protocol.

`AutoSparseLinearSolver` selects `Pardiso` on CPU when x64 is enabled and the optional
`pardiso-mkl-jax` dependency is installed. Otherwise it selects `KLU` on CPU when x64 is
enabled. Both are double precision only. On a CUDA GPU, it selects `CuDSS` if the
optional cuDSS dependency is installed, and `Spsolve` otherwise. It exposes the same
stateful API as `Pardiso`, `KLU` and `CuDSS`, so it can replace them. This module tests
the dispatch and the Protocol conformance. The tests in `test_linear_solve.py` cover the
solves.

The dispatch tests monkeypatch the availability checks in `splineax._solvers._auto`
rather than relying on what is installed, so every branch is exercised
deterministically.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import lineax as lx
import numpy as np
import pytest
from jax.experimental.sparse import BCOO

import splineax as splx
import splineax._devices as _devices_module
import splineax._solvers._auto as _auto_module
from splineax import (
    KLU,
    CuDSS,
    HybridDirectIterative,
    IterativeRefinementSettings,
    Pardiso,
    Spsolve,
)
from splineax._devices import is_cuda_backend_available
from splineax._solvers import SparseLinearSolver
from splineax._solvers._auto import AutoDispatch, AutoSparseLinearSolver
from splineax._solvers.direct import KLUState, is_cudss_available, is_pardiso_available
from splineax._solvers.hybrid import HybridState

from ..conftest import (
    COMPLEX_MATRIX,
    COMPLEX_RIGHT_HAND_SIDE,
    INDEFINITE_MATRIX,
    RIGHT_HAND_SIDE,
    SQUARE_MATRIX,
    OperatorFactory,
    create_symmetric_operator,
)
from .conftest import (
    compute_inertia,
    create_diagnostics_right_hand_side,
    read_count,
)


@pytest.fixture
def pardiso_installed(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make `Pardiso` look installed to both the places that ask.

    `_auto.py`'s copy gates the dispatch branch, and `_pardiso.py`'s gates
    `Pardiso.__init__`. Patching only the first leaves `_chosen_solver` picking
    `Pardiso` and then failing to construct it, so these dispatch tests are only
    environment-independent (the point of monkeypatching at all) with both.
    """
    monkeypatch.setattr(_auto_module, "is_pardiso_available", lambda: True)
    monkeypatch.setattr(
        "splineax._solvers.direct._pardiso.is_pardiso_available", lambda: True
    )


class TestSolve:
    """`AutoSparseLinearSolver` solves like the solver it selects.

    The selected solver gives the dense solution and supports the stateful API.
    """

    def test_auto_solve_matches_numpy(
        self, make_operator: OperatorFactory, enable_x64: None
    ) -> None:
        """`AutoSparseLinearSolver` solutions match a dense reference.

        A solve with `AutoSparseLinearSolver` returns a solution within an absolute
        tolerance of `1e-5` of the dense solution from `jnp.linalg.solve`.
        """
        operator = make_operator(SQUARE_MATRIX)
        solution = lx.linear_solve(
            operator, RIGHT_HAND_SIDE, solver=AutoSparseLinearSolver()
        ).value
        expected = jnp.linalg.solve(
            np.asarray(SQUARE_MATRIX), np.asarray(RIGHT_HAND_SIDE)
        )
        assert jnp.allclose(solution, expected, atol=1e-5)

    def test_auto_stateful_api_solves_and_releases(
        self, make_operator: OperatorFactory, enable_x64: None
    ) -> None:
        """`AutoSparseLinearSolver` supports the whole stateful API.

        The stateful API covers `init_symbolic`, `update`, `release`, and the tuple that
        `splineax.linear_solve` returns. The solution from `splineax.linear_solve`
        matches the dense solution. A state from `init_symbolic` and `update` also gives
        the dense solution.
        """
        operator = make_operator(SQUARE_MATRIX)
        solver = AutoSparseLinearSolver()
        expected = jnp.linalg.solve(
            np.asarray(SQUARE_MATRIX), np.asarray(RIGHT_HAND_SIDE)
        )

        solution, state = splx.linear_solve(operator, RIGHT_HAND_SIDE, solver)
        assert jnp.allclose(solution.value, expected, atol=1e-5)
        state.release()

        symbolic_state = solver.update(
            solver.init_symbolic(BCOO.fromdense(SQUARE_MATRIX)), operator
        )
        reused = lx.linear_solve(
            operator, RIGHT_HAND_SIDE, solver=solver, state=symbolic_state
        ).value
        symbolic_state.release()
        assert jnp.allclose(reused, expected, atol=1e-5)

    def test_solvers_satisfy_sparse_linear_solver_protocol(
        self,
    ) -> None:
        """All solvers satisfy the `SparseLinearSolver` protocol.

        The check uses `isinstance`, so the protocol applies structurally and the
        solvers need no base class. The test covers `KLU`, `Spsolve`,
        `AutoSparseLinearSolver` and `HybridDirectIterative`. It also covers `Pardiso`
        and `CuDSS` if each is available.
        """
        assert isinstance(KLU(), SparseLinearSolver)
        assert isinstance(Spsolve(), SparseLinearSolver)
        assert isinstance(AutoSparseLinearSolver(), SparseLinearSolver)
        assert isinstance(HybridDirectIterative(KLU()), SparseLinearSolver)
        if is_pardiso_available():
            assert isinstance(Pardiso(), SparseLinearSolver)
        if is_cudss_available():
            assert isinstance(CuDSS(), SparseLinearSolver)


class TestConjugate:
    """`AutoSparseLinearSolver` conjugates a state.

    The conjugated state belongs to the selected solver and solves with the conjugate of
    the operator.
    """

    @pytest.mark.cpu_only
    @pytest.mark.parametrize("iterative", [False, True])
    def test_auto_conj_solves_with_the_conjugated_operator(
        self, iterative: bool, enable_x64: None
    ) -> None:
        """A conjugated state solves with the conjugate operator.

        `conj` of `AutoSparseLinearSolver` returns a state and options for the operator
        `conj(A)`. The test runs with `iterative` set to `False` and to `True`. The
        solution from `compute` matches the dense solution of `conj(A)` with an absolute
        tolerance of `1e-5`.
        """
        complex_matrix = COMPLEX_MATRIX.astype(jnp.complex128)
        right_hand_side = COMPLEX_RIGHT_HAND_SIDE.astype(jnp.complex128)
        operator = splx.BCOOLinearOperator(BCOO.fromdense(complex_matrix))
        solver = AutoSparseLinearSolver(iterative=iterative)
        state = solver.init(operator, {})
        conjugated_state, conjugated_options = solver.conj(state, {})
        solution = solver.compute(
            conjugated_state, right_hand_side, conjugated_options
        )[0]
        conjugated_state.release()
        state.release()
        expected = np.linalg.solve(
            np.conj(np.asarray(complex_matrix)), np.asarray(right_hand_side)
        )
        assert jnp.allclose(solution, expected, atol=1e-5)


class TestCpuDispatch:
    """`AutoDispatch` selects a CPU solver from the installed packages.

    `Pardiso` is the first choice, then `KLU`, then `Spsolve`.
    """

    @pytest.mark.cpu_only
    def test_dispatch_prefers_pardiso_on_cpu_with_x64(
        self, make_operator: OperatorFactory, pardiso_installed: None
    ) -> None:
        """`AutoDispatch` selects `Pardiso` on CPU with x64.

        Without a platform override, `AutoDispatch` selects `Pardiso` on CPU when x64 is
        enabled. The dispatch needs `pardiso-mkl-jax` to be installed, which the
        `pardiso_installed` fixture simulates.
        """
        operator = make_operator(SQUARE_MATRIX)
        with jax.enable_x64(True):
            assert isinstance(AutoDispatch().select_solver(operator), Pardiso)

    @pytest.mark.cpu_only
    def test_dispatch_falls_back_to_klu_when_pardiso_unavailable(
        self, make_operator: OperatorFactory, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """`AutoDispatch` selects `KLU` when `Pardiso` is unavailable.

        The test patches `is_pardiso_available` to return `False`, which simulates a
        missing `pardiso-mkl-jax`. On CPU with x64 enabled, `AutoDispatch` then selects
        `KLU`.
        """
        monkeypatch.setattr(_auto_module, "is_pardiso_available", lambda: False)
        operator = make_operator(SQUARE_MATRIX)
        with jax.enable_x64(True):
            assert isinstance(AutoDispatch().select_solver(operator), KLU)

    @pytest.mark.cpu_only
    def test_dispatch_falls_back_to_spsolve_on_cpu_without_x64(
        self, make_operator: OperatorFactory, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """`AutoDispatch` selects `Spsolve` on CPU without x64.

        `Pardiso` and `KLU` are double precision only. When x64 is disabled,
        `AutoDispatch` therefore selects `Spsolve` on CPU, even if
        `is_pardiso_available` returns `True`.
        """
        monkeypatch.setattr(_auto_module, "is_pardiso_available", lambda: True)
        operator = make_operator(SQUARE_MATRIX)
        with jax.enable_x64(False):
            assert isinstance(AutoDispatch().select_solver(operator), Spsolve)

    @pytest.mark.cpu_only
    def test_auto_falls_back_to_klu_for_complex_when_pardiso_chosen(
        self, make_operator: OperatorFactory, pardiso_installed: None
    ) -> None:
        """`AutoSparseLinearSolver` uses `KLU` for a complex operator.

        `pardiso_mkl_jax` does not support complex matrices. If `AutoDispatch` selects
        `Pardiso` for a complex operator, `init` returns a `KLUState` instead. The state
        after `update` is also a `KLUState`, so every later call on that state uses
        `KLU`. Both solves match the dense solution. The test sets `iterative=False`, so
        that the state is the state of the direct solver.
        """
        with jax.enable_x64(True):
            # Built inside the block: `.astype(jnp.complex128)` outside it would
            # truncate to complex64, since x64 is not enabled yet at that point.
            complex_matrix = SQUARE_MATRIX.astype(jnp.complex128) * (1 + 1j)
            right_hand_side = RIGHT_HAND_SIDE.astype(jnp.complex128)
            operator = make_operator(complex_matrix)
            expected = jnp.linalg.solve(
                np.asarray(complex_matrix), np.asarray(right_hand_side)
            )

            # Disable refinement so the state is the chosen direct solver's own, which
            # this test inspects to confirm the complex fallback landed on `KLU`.
            solver = AutoSparseLinearSolver(iterative=False)
            assert isinstance(AutoDispatch().select_solver(operator), Pardiso)

            state = solver.init(operator, {})
            assert isinstance(state, KLUState)
            solution = lx.linear_solve(
                operator, right_hand_side, solver=solver, state=state
            ).value
            assert jnp.allclose(solution, expected, atol=1e-5)

            updated = solver.update(state, operator)
            assert isinstance(updated, KLUState)
            reused = lx.linear_solve(
                operator, right_hand_side, solver=solver, state=updated
            ).value
            updated.release()
            assert jnp.allclose(reused, expected, atol=1e-5)

    def test_dispatch_platform_override(
        self, make_operator: OperatorFactory, pardiso_installed: None
    ) -> None:
        """An explicit platform selects the matching direct solver.

        `AutoDispatch` with `platform="cpu"` selects `Pardiso` with x64 and `Spsolve`
        without x64. With `platform="gpu"`, it selects `CuDSS` on a machine that can run
        it and `Spsolve` elsewhere. The `"gpu"` branch does not depend on x64. The
        expected GPU solver comes from the two predicates that `_chosen_solver` checks.
        No solve runs, so neither a GPU nor a CPU backend is required.
        """
        operator = make_operator(SQUARE_MATRIX)
        gpu_expected = (
            CuDSS if is_cudss_available() and is_cuda_backend_available() else Spsolve
        )
        with jax.enable_x64(True):
            assert isinstance(
                AutoDispatch(platform="cpu").select_solver(operator), Pardiso
            )
            assert isinstance(
                AutoDispatch(platform="gpu").select_solver(operator), gpu_expected
            )
        with jax.enable_x64(False):
            assert isinstance(
                AutoDispatch(platform="cpu").select_solver(operator), Spsolve
            )
            assert isinstance(
                AutoDispatch(platform="gpu").select_solver(operator), gpu_expected
            )

    @pytest.mark.cpu_only
    def test_dispatch_cpu_unaffected_by_cudss_availability(
        self,
        make_operator: OperatorFactory,
        monkeypatch: pytest.MonkeyPatch,
        pardiso_installed: None,
    ) -> None:
        """The CPU dispatch ignores the availability of `CuDSS`.

        `Pardiso` stays the choice on CPU with x64 enabled, whatever cuDSS and the CUDA
        backend report.
        """
        monkeypatch.setattr(_auto_module, "is_cudss_available", lambda: True)
        monkeypatch.setattr(_devices_module, "is_cuda_backend_available", lambda: True)
        operator = make_operator(SQUARE_MATRIX)
        with jax.enable_x64(True):
            assert isinstance(AutoDispatch().select_solver(operator), Pardiso)


class TestGpuDispatch:
    """`AutoDispatch` selects `CuDSS` on a CUDA device.

    Without `CuDSS` or without a CUDA device, the dispatch selects `Spsolve`.
    """

    def test_dispatch_prefers_cudss_on_gpu(
        self, make_operator: OperatorFactory, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """`AutoDispatch` selects `CuDSS` on the GPU platform.

        With `platform="gpu"` and cuDSS available, `AutoDispatch` selects `CuDSS` with
        x64 disabled. This case needs no x64, unlike `Pardiso` and `KLU`. The test
        patches the availability check that gates the dispatch branch and the check that
        `CuDSS.__init__` calls in the cuDSS binding. cuDSS is not installed on a CPU
        test machine, so both patches are required for the construction to succeed.
        """
        monkeypatch.setattr(_auto_module, "is_cudss_available", lambda: True)
        monkeypatch.setattr(_devices_module, "is_cuda_backend_available", lambda: True)
        monkeypatch.setattr(
            "splineax._solvers.direct.cudss._binding.is_cudss_available", lambda: True
        )
        operator = make_operator(SQUARE_MATRIX)
        with jax.enable_x64(False):
            assert isinstance(
                AutoDispatch(platform="gpu").select_solver(operator), CuDSS
            )

    def test_dispatch_falls_back_to_spsolve_when_cudss_unavailable(
        self, make_operator: OperatorFactory, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """`AutoDispatch` selects `Spsolve` on a GPU without cuDSS.

        A CUDA device is visible, but the optional cuDSS dependency is not installed.
        With `platform="gpu"`, `AutoDispatch` then selects `Spsolve`.
        """
        monkeypatch.setattr(_auto_module, "is_cudss_available", lambda: False)
        monkeypatch.setattr(_devices_module, "is_cuda_backend_available", lambda: True)
        operator = make_operator(SQUARE_MATRIX)
        assert isinstance(AutoDispatch(platform="gpu").select_solver(operator), Spsolve)

    def test_dispatch_falls_back_to_spsolve_on_rocm(
        self, make_operator: OperatorFactory, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """`AutoDispatch` selects `Spsolve` on ROCm.

        A ROCm GPU also reports the platform `"gpu"`, but it has no CUDA device.
        `spineax` registers its FFI targets only on the CUDA platform. Hence
        `AutoDispatch` selects `Spsolve` and not `CuDSS`, even when cuDSS is installed.
        """
        monkeypatch.setattr(_auto_module, "is_cudss_available", lambda: True)
        monkeypatch.setattr(_devices_module, "is_cuda_backend_available", lambda: False)
        operator = make_operator(SQUARE_MATRIX)
        assert isinstance(AutoDispatch(platform="gpu").select_solver(operator), Spsolve)


class TestRefinement:
    """`AutoSparseLinearSolver` adds iterative refinement.

    The refinement is on by default, and the settings go to the selected solver.
    """

    def test_auto_applies_iterative_refinement_by_default(
        self, make_operator: OperatorFactory, enable_x64: None
    ) -> None:
        """`AutoSparseLinearSolver` applies iterative refinement by default.

        The state from `init` is then a `HybridState`. With `iterative=False`, `init`
        returns the state of the chosen solver, which is not a `HybridState`.
        """
        operator = make_operator(SQUARE_MATRIX)

        refined = AutoSparseLinearSolver().init(operator, {})
        assert isinstance(refined, HybridState)

        plain = AutoSparseLinearSolver(iterative=False).init(operator, {})
        assert not isinstance(plain, HybridState)

    def test_auto_refinement_settings_are_forwarded(
        self, make_operator: OperatorFactory, enable_x64: None
    ) -> None:
        """`AutoSparseLinearSolver` passes refinement settings to the solver.

        An `IterativeRefinementSettings` with `tol=1e-8` and `max_steps=3` reaches the
        `HybridDirectIterative` that `select_solver` returns. Its `tol` is `1e-8`, and
        the `max_steps` of its `iterative` solver is 3. The solve with these settings
        matches the dense solution with an absolute tolerance of `1e-6`.
        """
        operator = make_operator(SQUARE_MATRIX)
        settings = IterativeRefinementSettings(tol=1e-8, max_steps=3)
        solver = AutoSparseLinearSolver(iterative=settings)
        wrapper = solver.select_solver(operator)
        assert isinstance(wrapper, HybridDirectIterative)
        assert wrapper.tol == 1e-8
        assert wrapper.iterative.max_steps == 3

        expected = jnp.linalg.solve(
            np.asarray(SQUARE_MATRIX), np.asarray(RIGHT_HAND_SIDE)
        )
        solution = lx.linear_solve(operator, RIGHT_HAND_SIDE, solver=solver).value
        assert jnp.allclose(solution, expected, atol=1e-6)

    def test_select_solver_returns_exact_solver_with_refinement(
        self, make_operator: OperatorFactory, pardiso_installed: None
    ) -> None:
        """`select_solver` returns the solver that runs.

        By default, `AutoSparseLinearSolver.select_solver` returns a
        `HybridDirectIterative` that contains the chosen direct solver as an
        `AutoDispatch`. With `iterative=False`, it returns the `AutoDispatch` itself.
        """
        operator = make_operator(SQUARE_MATRIX)
        with jax.enable_x64(True):
            refined = AutoSparseLinearSolver().select_solver(operator)
            assert isinstance(refined, HybridDirectIterative)
            assert isinstance(refined.direct, AutoDispatch)

            plain = AutoSparseLinearSolver(iterative=False).select_solver(operator)
            assert isinstance(plain, AutoDispatch)


class TestDiagnostics:
    """`AutoSparseLinearSolver` passes on the diagnostics.

    The diagnostics of the selected solver are in the result.
    """

    @pytest.mark.cpu_only
    def test_auto_passes_the_inner_diagnostics(self, pardiso: Pardiso) -> None:
        """`AutoSparseLinearSolver` reports the diagnostics of the chosen solver.

        A solve with `AutoSparseLinearSolver` on an indefinite symmetric matrix returns
        the inertia of that matrix. The `positive` and `negative` counts in the stats
        equal the counts that `compute_inertia` returns.
        """
        solution, state = splx.linear_solve(
            create_symmetric_operator(INDEFINITE_MATRIX),
            create_diagnostics_right_hand_side(INDEFINITE_MATRIX),
            AutoSparseLinearSolver(),
        )
        state.release()
        positive, negative = compute_inertia(INDEFINITE_MATRIX)
        assert read_count(solution.stats["diagnostics"].positive) == positive
        assert read_count(solution.stats["diagnostics"].negative) == negative

    @pytest.mark.parametrize("diagnostics", [False, True])
    def test_auto_passes_diagnostics_to_cudss(
        self,
        make_operator: OperatorFactory,
        monkeypatch: pytest.MonkeyPatch,
        diagnostics: bool,
    ) -> None:
        """`AutoSparseLinearSolver` passes `diagnostics` to `CuDSS`.

        The test runs with `diagnostics` set to `False` and to `True`, and it patches
        the availability checks so that the `"gpu"` platform selects `CuDSS`. With
        `iterative=False`, the selected `CuDSS` has the same `diagnostics` value. By
        default, the `HybridDirectIterative` solver contains an `AutoDispatch` that has
        this value.
        """
        monkeypatch.setattr(_auto_module, "is_cudss_available", lambda: True)
        monkeypatch.setattr(_devices_module, "is_cuda_backend_available", lambda: True)
        monkeypatch.setattr(
            "splineax._solvers.direct.cudss._binding.is_cudss_available", lambda: True
        )
        operator = make_operator(SQUARE_MATRIX)
        plain = AutoSparseLinearSolver(
            platform="gpu", iterative=False, diagnostics=diagnostics
        ).select_solver(operator)
        assert isinstance(plain, AutoDispatch)
        selected = plain.select_solver(operator)
        assert isinstance(selected, CuDSS)
        assert selected.diagnostics is diagnostics

        refined = AutoSparseLinearSolver(platform="gpu", diagnostics=diagnostics)
        hybrid = refined.select_solver(operator)
        assert isinstance(hybrid, HybridDirectIterative)
        assert isinstance(hybrid.direct, AutoDispatch)
        assert hybrid.direct.diagnostics is diagnostics
