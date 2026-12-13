"""Demonstrations for `splineax._solvers.hybrid._settings`.

Some tests wrap a weak Jacobi solver, so that the refinement needs more than one
step."""

from __future__ import annotations

import jax
import jax.extend.core
import jax.numpy as jnp
import lineax as lx
import numpy as np
import pytest
from jax.experimental.sparse import BCOO
from jaxtyping import Array
from lineax import AbstractLinearOperator
from lineax._solution import RESULTS

import splineax as splx
from splineax import (
    KLU,
    GMRESOptions,
    Pardiso,
    RichardsonOptions,
    Spsolve,
)
from splineax._solvers.hybrid._settings import (
    HybridSettings,
    IterativeRefinement,
    IterativeRefinementSettings,
    create_hybrid_from_settings,
)
from splineax._solvers.hybrid._state import HybridState

from ...conftest import (
    INDEFINITE_MATRIX,
    RIGHT_HAND_SIDE,
    SQUARE_MATRIX,
    OperatorFactory,
    create_symmetric_operator,
)
from ..conftest import (
    compute_inertia,
    create_diagnostics_right_hand_side,
    read_count,
)
from ..jacobi_solver import create_jacobi_refinement

_EXPECTED = jnp.linalg.solve(np.asarray(SQUARE_MATRIX), np.asarray(RIGHT_HAND_SIDE))


def _relative_residual(
    operator: AbstractLinearOperator, solution: Array, vector: Array
) -> Array:
    """Return the relative residual of `solution` for `operator` and `vector`."""
    return jnp.linalg.norm(vector - operator.mv(solution)) / jnp.linalg.norm(vector)


class TestIterativeRefinement:
    """`IterativeRefinement` refines the solution of a direct solver.

    The refinement steps reduce the residual until it is below the tolerance.
    """

    @pytest.mark.cpu_only
    def test_wraps_direct_solver_matches_numpy(
        self, make_operator: OperatorFactory, enable_x64: None
    ) -> None:
        """Refinement of a direct solve matches NumPy.

        The solution of `IterativeRefinement` around `KLU` matches `numpy.linalg.solve`
        to an absolute tolerance of 1e-8.
        """
        operator = make_operator(SQUARE_MATRIX)
        solver = IterativeRefinement(KLU())
        solution = lx.linear_solve(operator, RIGHT_HAND_SIDE, solver=solver).value
        assert jnp.allclose(solution, _EXPECTED, atol=1e-8)

    @pytest.mark.cpu_only
    def test_result_successful_and_residual_within_tol(
        self, make_operator: OperatorFactory, enable_x64: None
    ) -> None:
        """A converged refinement meets its tolerance.

        A converged refinement reports `successful` and leaves a residual within `tol`.
        The test runs in float64, so the tolerance is above the machine-precision floor
        and is the binding stop condition.
        """
        operator = make_operator(SQUARE_MATRIX.astype(jnp.float64))
        right_hand_side = RIGHT_HAND_SIDE.astype(jnp.float64)
        tol = 1e-10
        solver = IterativeRefinement(KLU(), tol=tol)
        solution = lx.linear_solve(operator, right_hand_side, solver=solver)
        assert solution.result == RESULTS.successful
        assert _relative_residual(operator, solution.value, right_hand_side) <= tol

    def test_refinement_converges_a_weak_solver(
        self, make_operator: OperatorFactory, enable_x64: None
    ) -> None:
        """Refinement converges a weak solver.

        The Jacobi sweep alone does not solve `SQUARE_MATRIX`. Enough refinement steps
        drive it to the true solution, so the loop does real work across steps.
        """
        operator = make_operator(SQUARE_MATRIX.astype(jnp.float64))
        right_hand_side = RIGHT_HAND_SIDE.astype(jnp.float64)
        expected = jnp.linalg.solve(
            np.asarray(SQUARE_MATRIX, dtype=np.float64), np.asarray(right_hand_side)
        )
        solver = create_jacobi_refinement(tol=1e-10, max_steps=200)
        solution = lx.linear_solve(operator, right_hand_side, solver=solver)
        assert solution.result == RESULTS.successful
        assert jnp.allclose(solution.value, expected, atol=1e-8)

    def test_returns_nan_when_max_steps_exhausted(
        self, make_operator: OperatorFactory, enable_x64: None
    ) -> None:
        """Refinement returns NaN when it runs out of steps.

        Refinement returns NaN with `max_steps_reached` when the step cap is hit. With
        too few steps to converge, the result is NaN and not a wrong answer reported as
        success.
        """
        operator = make_operator(SQUARE_MATRIX)
        solver = create_jacobi_refinement(tol=1e-12, max_steps=1)
        solution = lx.linear_solve(
            operator, RIGHT_HAND_SIDE, solver=solver, throw=False
        )
        assert solution.result == RESULTS.max_steps_reached
        assert jnp.all(jnp.isnan(solution.value))

    def test_tighter_tol_reduces_the_residual(
        self, make_operator: OperatorFactory, enable_x64: None
    ) -> None:
        """A tighter tolerance reduces the residual.

        A tighter tolerance runs more Jacobi corrections and leaves a smaller residual.
        Each step corrects the solution, and `tol` controls where the refinement stops.
        """
        operator = make_operator(SQUARE_MATRIX)
        coarse = create_jacobi_refinement(tol=1e-2, max_steps=50)
        fine = create_jacobi_refinement(tol=1e-8, max_steps=50)
        coarse_solution = lx.linear_solve(
            operator, RIGHT_HAND_SIDE, solver=coarse
        ).value
        fine_solution = lx.linear_solve(operator, RIGHT_HAND_SIDE, solver=fine).value
        coarse_residual = _relative_residual(operator, coarse_solution, RIGHT_HAND_SIDE)
        fine_residual = _relative_residual(operator, fine_solution, RIGHT_HAND_SIDE)
        assert fine_residual < coarse_residual

    @pytest.mark.cpu_only
    def test_refinement_fixes_a_stale_factorization(
        self, make_operator: OperatorFactory, enable_x64: None
    ) -> None:
        """Refinement converges from a stale factorization.

        A factorization of a nearby matrix is a poor solver on its own. The test
        factorizes a base matrix, perturbs its values a little and solves the perturbed
        system against the stale factorization without refactoring. The stale
        factorization alone leaves a residual above 1e-3. Refinement uses the same
        factorization as the correction step and reaches the true solution.
        """
        base_matrix = SQUARE_MATRIX.astype(jnp.float64)
        right_hand_side = RIGHT_HAND_SIDE.astype(jnp.float64)

        # Scale the nonzero values by a few percent. Multiplying keeps the zeros zero,
        # so the perturbed matrix shares the base's sparsity pattern.
        rng = np.random.default_rng(0)
        perturbation = 1.0 + 0.05 * rng.uniform(-1.0, 1.0, size=base_matrix.shape)
        perturbed_matrix = base_matrix * jnp.asarray(perturbation)
        base_operator = make_operator(base_matrix)
        perturbed_operator = make_operator(perturbed_matrix)
        expected = jnp.linalg.solve(
            np.asarray(perturbed_matrix), np.asarray(right_hand_side)
        )

        klu = KLU()
        solver = IterativeRefinement(klu, tol=1e-10, max_steps=50)
        # Factorize the base matrix, then pair that factorization with the perturbed
        # operator, so the stored factorization is stale relative to the system actually
        # solved.
        base_state = solver.init(base_operator, {})
        stale_state = HybridState(
            base_state.inner_state,
            perturbed_operator,
            base_state.stale,
            base_state.reuses,
            base_state.refactor_next,
        )

        # The stale factorization alone solves the base system, so its residual against
        # the perturbed operator is large.
        stale_solution, _, _ = klu.compute(base_state.inner_state, right_hand_side, {})
        stale_residual = _relative_residual(
            perturbed_operator, stale_solution, right_hand_side
        )
        assert stale_residual > 1e-3

        # Refinement uses the same stale factorization as its correction step and
        # converges.
        refined_solution, result, _ = solver.compute(stale_state, right_hand_side, {})
        base_state.release()
        assert result == RESULTS.successful
        assert (
            _relative_residual(perturbed_operator, refined_solution, right_hand_side)
            <= 1e-9
        )
        assert jnp.allclose(refined_solution, expected, atol=1e-8)

    def test_wraps_spsolve_without_x64(self, make_operator: OperatorFactory) -> None:
        """Refinement around Spsolve converges without x64.

        The wrapped `Spsolve` runs in single precision. The machine-precision floor
        keeps a healthy float32 solve from failing.
        """
        operator = make_operator(SQUARE_MATRIX)
        solver = IterativeRefinement(Spsolve())
        solution = lx.linear_solve(operator, RIGHT_HAND_SIDE, solver=solver)
        assert solution.result == RESULTS.successful
        assert jnp.allclose(solution.value, _EXPECTED, atol=1e-4)

    @pytest.mark.cpu_only
    def test_refinement_passes_the_inner_diagnostics(self, pardiso: Pardiso) -> None:
        """Refinement reports the diagnostics of the wrapped solver.

        A refined solve reports the diagnostics of the wrapped solver, in its state and
        in its stats. The inertia counts match those of an indefinite matrix.
        """
        solver = IterativeRefinement(pardiso)
        solution, state = splx.linear_solve(
            create_symmetric_operator(INDEFINITE_MATRIX),
            create_diagnostics_right_hand_side(INDEFINITE_MATRIX),
            solver,
        )
        state.release()
        positive, negative = compute_inertia(INDEFINITE_MATRIX)
        for diagnostics in (state.diagnostics, solution.stats["diagnostics"]):
            assert read_count(diagnostics.positive) == positive
            assert read_count(diagnostics.negative) == negative


class TestStateAndTransforms:
    """An `IterativeRefinement` state works like a direct solver state.

    The state can be updated and transposed, and a solve works under `jax.jit` and
    `jax.grad`.
    """

    @pytest.mark.cpu_only
    def test_stateful_linear_solve_returns_tuple(
        self, make_operator: OperatorFactory, enable_x64: None
    ) -> None:
        """A stateful solve returns a solution and a state.

        `splineax.linear_solve` calls the init, track and release of the wrapper and
        returns a `(solution, state)` tuple. The state is a `HybridState`. A solve that
        takes the returned state reuses the inner factorization.
        """
        operator = make_operator(SQUARE_MATRIX)
        solver = IterativeRefinement(KLU())
        solution, state = splx.linear_solve(operator, RIGHT_HAND_SIDE, solver)
        assert isinstance(state, HybridState)
        solution, state = splx.linear_solve(
            operator, RIGHT_HAND_SIDE, solver, state=state
        )
        state.release()
        assert jnp.allclose(solution.value, _EXPECTED, atol=1e-8)

    @pytest.mark.cpu_only
    def test_update_no_op_returns_same_state(
        self, make_operator: OperatorFactory, enable_x64: None
    ) -> None:
        """An update with the same operator returns the same state.

        An `update` with the same operator returns the same state object. The wrapper
        does nothing here, like the inner solver, so repeated updates cost nothing.
        """
        operator = make_operator(SQUARE_MATRIX)
        solver = IterativeRefinement(KLU())
        state = solver.init(operator, {})
        again = solver.update(state, operator)
        assert again is state
        state.release()

    @pytest.mark.cpu_only
    def test_transpose_solves_transposed_system(
        self, make_operator: OperatorFactory, enable_x64: None
    ) -> None:
        """A transposed state solves the transposed system.

        Transposing the state solves `A^T x = b`. The refinement forms its residual
        against `A^T` rather than `A`.
        """
        operator = make_operator(SQUARE_MATRIX)
        solver = IterativeRefinement(KLU())
        expected = jnp.linalg.solve(
            np.asarray(SQUARE_MATRIX).T, np.asarray(RIGHT_HAND_SIDE)
        )
        state = solver.init(operator, {})
        transposed, _ = solver.transpose(state, {})
        solution = np.asarray(solver.compute(transposed, RIGHT_HAND_SIDE, {})[0])
        state.release()
        assert jnp.allclose(solution, expected, atol=1e-8)

    @pytest.mark.cpu_only
    def test_symbolic_state_cannot_solve(
        self, make_operator: OperatorFactory, enable_x64: None
    ) -> None:
        """A symbolic state cannot solve.

        `compute` raises a `ValueError` for a state from `init_symbolic`, because that
        state has no operator and `compute` cannot form a residual. After `update` adds
        an operator, the state solves and matches the dense solution.
        """
        operator = make_operator(SQUARE_MATRIX)
        solver = IterativeRefinement(KLU())

        symbolic = solver.init_symbolic(BCOO.fromdense(SQUARE_MATRIX))
        with pytest.raises(ValueError, match="symbolic-only"):
            solver.compute(symbolic, RIGHT_HAND_SIDE, {})
        updated = solver.update(symbolic, operator)
        solution = lx.linear_solve(
            operator, RIGHT_HAND_SIDE, solver=solver, state=updated
        ).value
        updated.release()
        assert jnp.allclose(solution, _EXPECTED, atol=1e-8)

    @pytest.mark.cpu_only
    def test_solve_under_jit(
        self, make_operator: OperatorFactory, enable_x64: None
    ) -> None:
        """A refined solve works under jit.

        A refined solve wrapped in `jax.jit` matches the dense solution. The refinement
        loop is traceable.
        """
        operator = make_operator(SQUARE_MATRIX)
        solver = IterativeRefinement(KLU())

        @jax.jit
        def solve(b: Array) -> Array:
            return lx.linear_solve(operator, b, solver=solver).value

        assert jnp.allclose(solve(RIGHT_HAND_SIDE), _EXPECTED, atol=1e-8)

    @pytest.mark.cpu_only
    def test_differentiable_wrt_vector(
        self, make_operator: OperatorFactory, enable_x64: None
    ) -> None:
        """A refined solve is differentiable.

        Forward and reverse mode derivatives of a refined solve equal `A^-1`. The
        derivatives are taken with respect to the right-hand side, and they match the
        wrapped solver. The reverse path exercises `transpose`.
        """
        operator = make_operator(SQUARE_MATRIX)
        solver = IterativeRefinement(KLU())

        def solve(b: Array) -> Array:
            return lx.linear_solve(operator, b, solver=solver).value

        expected_jacobian = jnp.linalg.inv(SQUARE_MATRIX)
        assert jnp.allclose(
            jax.jacfwd(solve)(RIGHT_HAND_SIDE), expected_jacobian, atol=1e-8
        )
        assert jnp.allclose(
            jax.jacrev(solve)(RIGHT_HAND_SIDE), expected_jacobian, atol=1e-8
        )


class TestSettings:
    """Settings objects create the refinement solvers.

    `HybridSettings` and `IterativeRefinementSettings` have default values and create a
    solver.
    """

    def test_settings_have_default_values(
        self,
    ) -> None:
        """Settings objects have default values.

        `IterativeRefinementSettings` and `HybridSettings` have the default tolerance
        1e-10. The default iterative solver of `HybridSettings` is `GMRESOptions`, and
        it tries the previous factorization.
        """
        refinement_settings = IterativeRefinementSettings()
        hybrid_settings = HybridSettings()

        assert refinement_settings.tol == 1e-10
        assert refinement_settings.max_steps == 10
        assert hybrid_settings.tol == 1e-10
        assert hybrid_settings.iterative == GMRESOptions()
        assert hybrid_settings.reuse_direct is True

    def test_hybrid_settings_create_a_hybrid_solver(
        self,
    ) -> None:
        """Hybrid settings create a hybrid solver.

        `create_hybrid_from_settings` combines `HybridSettings` with a direct solver.
        The solver contains the direct solver and the iterative options, the reuse
        setting and the tolerance of the settings.
        """
        direct = KLU()
        settings = HybridSettings(
            iterative=RichardsonOptions(max_steps=4), reuse_direct=False, tol=1e-6
        )

        solver = create_hybrid_from_settings(direct, settings)

        assert solver.direct is direct
        assert solver.iterative == RichardsonOptions(max_steps=4)
        assert solver.reuse_direct is False
        assert solver.tol == 1e-6

    def test_refinement_settings_create_an_iterative_refinement(
        self,
    ) -> None:
        """Refinement settings create an iterative refinement.

        `create_hybrid_from_settings` combines refinement settings with a solver. The
        result is equal to the solver that `IterativeRefinement` returns for the same
        arguments.
        """
        direct = KLU()
        settings = IterativeRefinementSettings(tol=1e-6, max_steps=4)

        solver = create_hybrid_from_settings(direct, settings)

        assert solver == IterativeRefinement(direct, tol=1e-6, max_steps=4)
        assert solver.iterative == RichardsonOptions(max_steps=4)
        assert solver.reuse_direct is False
