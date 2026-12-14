"""Tests for `HybridDirectIterative` in `splineax._solvers.hybrid._solver`."""

from __future__ import annotations

import jax
import jax.extend.core
import jax.numpy as jnp
import lineax as lx
import numpy as np
import pytest
from jax.experimental.sparse import BCOO

import splineax as splx
from splineax import (
    KLU,
    BCOOLinearOperator,
    BiCGStabOptions,
    CGOptions,
    GMRESOptions,
    Pardiso,
    RichardsonOptions,
)
from splineax._solvers.hybrid._solver import HybridDirectIterative

from ...conftest import (
    COMPLEX_MATRIX,
    DEFINITE_MATRIX,
    RIGHT_HAND_SIDE,
    SQUARE_MATRIX,
    create_symmetric_operator,
    create_tridiagonal_matrix,
)
from ..conftest import (
    REFINEMENT_TOLERANCE,
    compute_dense_relative_residual,
    compute_inertia,
    create_diagnostics_right_hand_side,
    create_float64_right_hand_side,
    create_perturbed_operators,
    read_count,
    solve_sequence,
)


def _count_conds(jaxpr: jax.extend.core.Jaxpr) -> int:
    """Count the `cond` equations in a jaxpr, including those in nested jaxprs."""
    total = 0
    for equation in jaxpr.eqns:
        total += equation.primitive.name == "cond"
        for value in equation.params.values():
            for item in value if isinstance(value, (list, tuple)) else [value]:
                inner = getattr(item, "jaxpr", item)
                if hasattr(inner, "eqns"):
                    total += _count_conds(inner)
    return total


def _symmetric_operators(
    scales: list[float],
) -> tuple[list[BCOOLinearOperator], list[np.ndarray]]:
    """Symmetric positive definite operators with one pattern and perturbed values."""
    base = np.asarray(SQUARE_MATRIX, dtype=np.float64)
    symmetric = base @ base.T + 10.0 * np.eye(4)
    sparsity = BCOO.fromdense(symmetric)
    tag = splx.create_sparsity_pattern_tag(sparsity)
    random_state = np.random.default_rng(6)
    operators, matrices = [], []
    for scale in scales:
        noise = 1.0 + scale * random_state.uniform(-1.0, 1.0, size=symmetric.shape)
        matrix = symmetric * (noise + noise.T) / 2.0
        operators.append(
            BCOOLinearOperator(
                BCOO.fromdense(matrix),
                tags=frozenset({tag, lx.positive_semidefinite_tag}),
            )
        )
        matrices.append(matrix)
    return operators, matrices


class TestConvergence:
    """`HybridDirectIterative` converges with a stale factorization.

    The stale factorization preconditions the iterative solver until the tolerance is
    met.
    """

    @pytest.mark.cpu_only
    def test_gmres_converges_on_a_stale_factorization(
        self,
        direct: splx.SparseLinearSolver,
    ) -> None:
        """GMRES converges with a stale factorization.

        GMRES reaches the tolerance with the old factorization after a larger change.
        The solve succeeds and reports `reused`.
        """
        operators, matrices = create_perturbed_operators([0.0, 0.1])
        solver = HybridDirectIterative(direct, GMRESOptions(max_steps_stale=20))

        _, reused = solve_sequence(solver, operators)

        assert reused.result == lx.RESULTS.successful
        assert reused.stats["reused"]
        assert (
            compute_dense_relative_residual(matrices[1], reused.value)
            <= REFINEMENT_TOLERANCE
        )

    @pytest.mark.parametrize("scale", [1e-4, 1e-2, 0.3, 1.0])
    @pytest.mark.parametrize(
        "iterative",
        [RichardsonOptions(), GMRESOptions(), BiCGStabOptions()],
        ids=["richardson", "gmres", "bicgstab"],
    )
    @pytest.mark.cpu_only
    def test_solution_meets_the_tolerance_for_any_change(
        self,
        direct: splx.SparseLinearSolver,
        scale: float,
        iterative: RichardsonOptions | GMRESOptions | BiCGStabOptions,
    ) -> None:
        """A successful solve meets the tolerance for any change.

        Whatever the size of the change, a successful solve is within the tolerance. The
        test runs Richardson, GMRES and BiCGStab with changes of 1e-4, 1e-2, 0.3 and
        1.0.
        """
        operators, matrices = create_perturbed_operators([0.0, scale], seed=3)
        solver = HybridDirectIterative(direct, iterative)

        _, solution = solve_sequence(solver, operators)

        assert solution.result == lx.RESULTS.successful
        assert (
            compute_dense_relative_residual(matrices[1], solution.value)
            <= REFINEMENT_TOLERANCE
        )

    @pytest.mark.cpu_only
    def test_hybrid_reports_the_stale_factorization(self, pardiso: Pardiso) -> None:
        """A stale solve reports the old diagnostics.

        While a nearby operator is solved with the old factorization, the diagnostics
        come from that factorization. A refactorization replaces them. The test checks
        the inertia counts of the diagnostics in both cases.
        """
        solver = HybridDirectIterative(
            pardiso, splx.RichardsonOptions(max_steps_stale=8)
        )
        first = create_symmetric_operator(DEFINITE_MATRIX)
        nearby = create_symmetric_operator(
            DEFINITE_MATRIX + 1e-3 * np.eye(len(DEFINITE_MATRIX))
        )
        _, state = splx.linear_solve(
            first, create_diagnostics_right_hand_side(DEFINITE_MATRIX), solver
        )
        solution, state = splx.linear_solve(
            nearby,
            create_diagnostics_right_hand_side(DEFINITE_MATRIX),
            solver,
            state=state,
        )
        state.release()
        assert solution.stats["reused"]
        assert bool(solution.stats["diagnostics"].positive_definite)
        assert read_count(solution.stats["diagnostics"].positive) == len(
            DEFINITE_MATRIX
        )

        far = create_tridiagonal_matrix([-2.0, 5.0, 6.0, 7.0, 8.0])
        state = solver.init(first, {})
        solution, _, stats, state = solver.update_and_compute(
            state,
            create_symmetric_operator(far),
            create_diagnostics_right_hand_side(far),
            {},
        )
        state.release()
        positive, negative = compute_inertia(far)
        assert read_count(stats["diagnostics"].positive) == positive
        assert read_count(stats["diagnostics"].negative) == negative

    @pytest.mark.cpu_only
    def test_nonfinite_vector_gives_the_nonfinite_input_result(
        self,
        direct: splx.SparseLinearSolver,
    ) -> None:
        """A non-finite right-hand side gives a non-finite input result.

        A right-hand side with a NaN is reported as `nonfinite_input`, not as a failed
        iteration.
        """
        operators, _ = create_perturbed_operators([0.0])
        solver = HybridDirectIterative(direct)
        vector = create_float64_right_hand_side().copy()
        vector[1] = np.nan

        solution, state = splx.linear_solve(operators[0], vector, solver, throw=False)
        state.release()

        assert solution.result == lx.RESULTS.nonfinite_input

    @pytest.mark.cpu_only
    def test_update_and_compute_keeps_the_factorization_of_the_same_operator(
        self, enable_x64: None
    ) -> None:
        """A solve with the operator of the state needs no new factorization.

        `update_and_compute` with the operator that the state already has solves without
        a new factorization. The result is successful, the stats report `refactored` as
        false, and the solution matches the dense solution with an absolute tolerance of
        `1e-5`.
        """
        operator = BCOOLinearOperator(BCOO.fromdense(SQUARE_MATRIX))
        solver = HybridDirectIterative(KLU())
        state = solver.init(operator, {})
        solution, result, stats, new_state = solver.update_and_compute(
            state, operator, RIGHT_HAND_SIDE, {}
        )
        expected = jnp.linalg.solve(
            np.asarray(SQUARE_MATRIX), np.asarray(RIGHT_HAND_SIDE)
        )
        assert result == lx.RESULTS.successful
        assert not bool(stats["refactored"])
        assert jnp.allclose(solution, expected, atol=1e-5)
        new_state.release()


class TestTransforms:
    """`HybridDirectIterative` works under JAX transforms.

    The state is threaded through `jax.lax.scan`, and solves have derivatives and
    batches.
    """

    @pytest.mark.cpu_only
    def test_state_threads_through_scan(self, direct: splx.SparseLinearSolver) -> None:
        """A state passes through a scan.

        A state carried through `lax.scan` keeps one structure across solves. Each solve
        in the scan and the first solve have a residual within `REFINEMENT_TOLERANCE`.
        """
        operators, matrices = create_perturbed_operators(
            [0.0, 1e-3, 1e-3, 1e-3], seed=5
        )
        solver = HybridDirectIterative(direct, RichardsonOptions(max_steps_stale=8))
        tag = operators[0].tags
        all_values = jnp.stack([operator.matrix.data for operator in operators])
        indices = operators[0].matrix.indices
        shape = operators[0].matrix.shape

        def make_operator(values: jax.Array) -> BCOOLinearOperator:
            return BCOOLinearOperator(BCOO((values, indices), shape=shape), tags=tag)

        first_solution, state = splx.linear_solve(
            make_operator(all_values[0]), create_float64_right_hand_side(), solver
        )

        def step(carry, values):
            solution, new_state = splx.linear_solve(
                make_operator(values),
                create_float64_right_hand_side(),
                solver,
                state=carry,
            )
            return new_state, solution.value

        state, solutions = jax.jit(lambda s: jax.lax.scan(step, s, all_values[1:]))(
            state
        )
        state.release()

        for matrix, solution in zip(matrices[1:], solutions):
            assert (
                compute_dense_relative_residual(matrix, solution)
                <= REFINEMENT_TOLERANCE
            )
        assert (
            compute_dense_relative_residual(matrices[0], first_solution.value)
            <= REFINEMENT_TOLERANCE
        )

    @pytest.mark.cpu_only
    def test_gradient_matches_dense_solve(
        self, direct: splx.SparseLinearSolver
    ) -> None:
        """Derivatives of a reused solve match a dense solve.

        The derivatives with respect to the matrix values and the right-hand side match
        the derivatives of a dense solve. The solve uses a state with an old
        factorization.
        """
        operators, matrices = create_perturbed_operators([0.0, 1e-3])
        solver = HybridDirectIterative(direct, RichardsonOptions(max_steps_stale=8))
        operator = operators[1]
        _, state = splx.linear_solve(
            operators[0], create_float64_right_hand_side(), solver
        )

        def loss(values: jax.Array, right_hand_side: jax.Array) -> jax.Array:
            perturbed = BCOOLinearOperator(
                BCOO((values, operator.matrix.indices), shape=operator.matrix.shape),
                tags=operator.tags,
            )
            solution, _ = splx.linear_solve(
                perturbed, right_hand_side, solver, state=state
            )
            return jnp.sum(solution.value**2)

        def dense_loss(values: jax.Array, right_hand_side: jax.Array) -> jax.Array:
            dense = BCOO(
                (values, operator.matrix.indices), shape=operator.matrix.shape
            ).todense()
            return jnp.sum(jnp.linalg.solve(dense, right_hand_side) ** 2)

        values = operator.matrix.data
        right_hand_side = jnp.asarray(create_float64_right_hand_side())
        gradient = jax.grad(loss, argnums=(0, 1))(values, right_hand_side)
        expected = jax.grad(dense_loss, argnums=(0, 1))(values, right_hand_side)
        state.release()

        for actual, reference in zip(gradient, expected):
            assert jnp.allclose(actual, reference, rtol=1e-6, atol=1e-8)
        del matrices

    @pytest.mark.cpu_only
    def test_gradient_through_a_stale_state(
        self, direct: splx.SparseLinearSolver
    ) -> None:
        """A derivative through a stale state is correct.

        A derivative with respect to the matrix values matches a dense solve. The solve
        uses a state that has an old factorization.
        """
        operators, _ = create_perturbed_operators([0.0, 1e-3, 2e-3])
        solver = HybridDirectIterative(direct, RichardsonOptions(max_steps_stale=8))
        state = solver.init(operators[0], {})
        _, _, _, stale_state = solver.update_and_compute(
            state, operators[1], create_float64_right_hand_side(), {}
        )
        operator = operators[2]

        def build(values: jax.Array) -> BCOOLinearOperator:
            return BCOOLinearOperator(
                BCOO((values, operator.matrix.indices), shape=operator.matrix.shape),
                tags=operator.tags,
            )

        def loss(values: jax.Array) -> jax.Array:
            solution, _ = splx.linear_solve(
                build(values),
                jnp.asarray(create_float64_right_hand_side()),
                solver,
                state=stale_state,
            )
            return jnp.sum(solution.value**2)

        def dense_loss(values: jax.Array) -> jax.Array:
            dense = BCOO(
                (values, operator.matrix.indices), shape=operator.matrix.shape
            ).todense()
            return jnp.sum(
                jnp.linalg.solve(dense, create_float64_right_hand_side()) ** 2
            )

        gradient = jax.grad(loss)(operator.matrix.data)
        stale_state.release()

        assert jnp.allclose(
            gradient, jax.grad(dense_loss)(operator.matrix.data), rtol=1e-6, atol=1e-8
        )

    @pytest.mark.cpu_only
    def test_vmap_over_right_hand_sides(self, direct: splx.SparseLinearSolver) -> None:
        """A batch of right-hand sides solves against one state.

        A `jax.vmap` over two right-hand sides solves each of them against one state.
        The solutions match a dense solve. The test skips `Pardiso`, which has no
        batching rule for its solve.
        """
        if isinstance(direct, splx.Pardiso):
            pytest.skip("`Pardiso` has no batching rule for its solve.")
        operators, matrices = create_perturbed_operators([0.0, 1e-3])
        solver = HybridDirectIterative(direct, RichardsonOptions(max_steps_stale=8))
        _, state = splx.linear_solve(
            operators[0], create_float64_right_hand_side(), solver
        )
        right_hand_sides = jnp.stack(
            [create_float64_right_hand_side(), 2.0 * create_float64_right_hand_side()]
        )

        def solve(right_hand_side: jax.Array) -> jax.Array:
            solution, _ = splx.linear_solve(
                operators[1], right_hand_side, solver, state=state
            )
            return solution.value

        solutions = jax.vmap(solve)(right_hand_sides)
        state.release()

        expected = np.linalg.solve(matrices[1], np.asarray(right_hand_sides).T).T
        assert jnp.allclose(solutions, expected, atol=1e-8)

    @pytest.mark.cpu_only
    def test_vmap_over_operators_keeps_the_branches(
        self,
        direct: splx.SparseLinearSolver,
    ) -> None:
        """A batch of operators keeps the branches of one solve.

        A batch of operators solves each index with the same `cond` count as one solve.
        One index is close enough to reuse the factorization and the other is not. A
        batched predicate would turn each `cond` into a select, which removes it from
        the jaxpr. The test skips `Pardiso`.
        """
        if isinstance(direct, splx.Pardiso):
            pytest.skip("`Pardiso` has no batching rule for its solve.")
        operators, matrices = create_perturbed_operators([0.0, 1e-3, 0.9])
        solver = HybridDirectIterative(direct, RichardsonOptions(max_steps_stale=2))
        state = solver.init(operators[0], {})
        template = operators[1].matrix
        values = jnp.stack([operators[1].matrix.data, operators[2].matrix.data])

        def solve(batch_values: jax.Array) -> jax.Array:
            matrix = BCOO(
                (batch_values, template.indices),
                shape=template.shape,
                indices_sorted=template.indices_sorted,
                unique_indices=template.unique_indices,
            )
            operator = BCOOLinearOperator(matrix, tags=operators[1].tags)
            solution, _, _, _ = solver.update_and_compute(
                state, operator, jnp.asarray(create_float64_right_hand_side()), {}
            )
            return solution

        single = jax.make_jaxpr(solve)(values[0])
        batched = jax.make_jaxpr(jax.vmap(solve))(values)
        solutions = jax.vmap(solve)(values)
        state.release()

        assert _count_conds(batched.jaxpr) == _count_conds(single.jaxpr)
        for index, matrix in enumerate(matrices[1:]):
            expected = np.linalg.solve(matrix, create_float64_right_hand_side())
            assert jnp.allclose(solutions[index], expected, atol=1e-8)


class TestTransposeAndConjugate:
    """Transposed and conjugated states solve the matching system.

    The state transposes or conjugates its operator and its factorization.
    """

    @pytest.mark.cpu_only
    def test_transposed_stale_state_solves_the_transposed_system(
        self,
        direct: splx.SparseLinearSolver,
    ) -> None:
        """A transposed stale state solves the transposed system.

        Transposing a state that kept an old factorization gives a solve of the
        transposed system. The solve succeeds and matches a dense solve with the
        transposed matrix.
        """
        operators, matrices = create_perturbed_operators([0.0, 1e-3])
        solver = HybridDirectIterative(direct, RichardsonOptions(max_steps_stale=8))
        state = solver.init(operators[0], {})
        _, _, _, stale_state = solver.update_and_compute(
            state, operators[1], create_float64_right_hand_side(), {}
        )
        transposed_state, options = solver.transpose(stale_state, {})
        solution, result, _ = solver.compute(
            transposed_state, create_float64_right_hand_side(), options
        )
        stale_state.release()

        assert result == lx.RESULTS.successful
        expected = np.linalg.solve(matrices[1].T, create_float64_right_hand_side())
        assert jnp.allclose(solution, expected, atol=1e-8)

    @pytest.mark.cpu_only
    def test_conj_conjugates_the_operator_of_the_state(self, enable_x64: None) -> None:
        """A conjugated state holds the conjugate operator.

        `conj` of `HybridDirectIterative` returns a state with the operator `conj(A)`.
        `compute` on that state solves with `conj(A)`.
        """
        complex_matrix = COMPLEX_MATRIX.astype(jnp.complex128)
        operator = BCOOLinearOperator(BCOO.fromdense(complex_matrix))
        solver = HybridDirectIterative(KLU())
        state = solver.init(operator, {})
        conjugated, conjugated_options = solver.conj(state, {})
        assert conjugated_options == {}
        assert isinstance(conjugated.operator, lx.AbstractLinearOperator)
        assert jnp.allclose(conjugated.operator.as_matrix(), jnp.conj(complex_matrix))
        vector = RIGHT_HAND_SIDE.astype(jnp.complex128)
        solution, result, _ = solver.compute(conjugated, vector, {})
        state.release()
        assert result == lx.RESULTS.successful
        assert jnp.allclose(
            solution, jnp.linalg.solve(jnp.conj(complex_matrix), vector), atol=1e-8
        )

    @pytest.mark.cpu_only
    def test_transpose_of_a_symbolic_state_has_no_operator(
        self, enable_x64: None
    ) -> None:
        """A transposed symbolic state has no operator.

        `transpose` of a state from `init_symbolic` keeps `SymbolicAnalysisOnly` as the
        operator. The transposed state has the `transposed` flag set.
        """
        solver = HybridDirectIterative(KLU())
        state = solver.init_symbolic(BCOO.fromdense(SQUARE_MATRIX), {})
        transposed, _ = solver.transpose(state, {})
        assert isinstance(transposed.operator, splx.SymbolicAnalysisOnly)
        assert bool(transposed.transposed)
        state.release()

    @pytest.mark.cpu_only
    def test_conj_of_a_symbolic_state_keeps_the_symbolic_operator(
        self, enable_x64: None
    ) -> None:
        """A conjugated symbolic state has no operator.

        `conj` of a state from `init_symbolic` keeps `SymbolicAnalysisOnly` as the
        operator, because the state has no matrix values to conjugate.
        """
        solver = HybridDirectIterative(KLU())
        state = solver.init_symbolic(BCOO.fromdense(SQUARE_MATRIX), {})
        conjugated, _ = solver.conj(state, {})
        assert isinstance(conjugated.operator, splx.SymbolicAnalysisOnly)
        state.release()


class TestSymmetricOperators:
    """CG reuses the factorization of a symmetric operator.

    The factorization preconditions CG for a symmetric and a negative semidefinite
    operator.
    """

    @pytest.mark.cpu_only
    def test_cg_reuses_the_factorization_of_a_symmetric_operator(
        self,
        direct: splx.SparseLinearSolver,
    ) -> None:
        """Conjugate gradients reuses a symmetric factorization.

        Conjugate gradients reaches the tolerance with a stale factorization of a
        symmetric operator. The solve succeeds and reports `reused`.
        """
        operators, matrices = _symmetric_operators([0.0, 1e-3])
        solver = HybridDirectIterative(direct, CGOptions(max_steps_stale=20))

        _, reused = solve_sequence(solver, operators)

        assert reused.result == lx.RESULTS.successful
        assert reused.stats["reused"]
        assert (
            compute_dense_relative_residual(matrices[1], reused.value)
            <= REFINEMENT_TOLERANCE
        )

    @pytest.mark.cpu_only
    def test_cg_reuses_the_factorization_of_a_negative_semidefinite_operator(
        self,
        direct: splx.SparseLinearSolver,
    ) -> None:
        """Conjugate gradients reuses a negative semidefinite factorization.

        Conjugate gradients reaches the tolerance with a stale factorization of a
        negative semidefinite operator. The solve succeeds and reports `reused`. The
        stale factorization works because the preconditioner is the negated inverse.
        """
        positive_operators, positive_matrices = _symmetric_operators([0.0, 1e-3])
        matrices = [-matrix for matrix in positive_matrices]
        tag = splx.find_sparsity_pattern_tag(positive_operators[0])
        operators = [
            BCOOLinearOperator(
                BCOO.fromdense(jnp.asarray(matrix)),
                tags=frozenset({tag, lx.negative_semidefinite_tag}),
            )
            for matrix in matrices
        ]
        solver = HybridDirectIterative(direct, CGOptions(max_steps_stale=20))

        _, reused = solve_sequence(solver, operators)

        assert reused.result == lx.RESULTS.successful
        assert reused.stats["reused"]
        assert (
            compute_dense_relative_residual(matrices[1], reused.value)
            <= REFINEMENT_TOLERANCE
        )
