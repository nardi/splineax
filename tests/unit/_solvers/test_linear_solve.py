"""Tests for `linear_solve` in `splineax._solvers._linear_solve`.

Most tests run for each solver of the `solver` fixture and each operator format of the
`make_operator` fixture. A dense solve is the reference.
"""

from __future__ import annotations

import warnings

import equinox as eqx
import jax
import jax.numpy as jnp
import lineax as lx
import numpy as np
import pytest
from jax.experimental.sparse import BCOO, BCSR
from jaxtyping import PyTree

import splineax as splx
import splineax._solvers._linear_solve as _linear_solve_module
from splineax import (
    BCOOLinearOperator,
    BCSRLinearOperator,
    Pardiso,
    PerformanceWarning,
    create_sparsity_coloring_tag,
)
from splineax._solvers._linear_solve import linear_solve
from splineax._solvers._protocols import SolutionTrackingSolverState, StatefulSolver
from splineax._solvers._tangents import create_symbolic_zero_tangents, has_tangent

from ..conftest import (
    COMPLEX_MATRIX,
    COMPLEX_RIGHT_HAND_SIDE,
    JACOBIAN_RIGHT_HAND_SIDE,
    RIGHT_HAND_SIDE,
    SQUARE_MATRIX,
    SQUARE_POINT,
    WIDE_MATRIX,
    OperatorFactory,
    solve_jacobian_densely,
    square_function,
)
from .conftest import EXPECTED_SOLUTION
from .jacobi_solver import UntrackedJacobiSolver


def _unsorted_bcoo(dense_matrix: jax.Array) -> BCOO:
    """A coalesced `BCOO` whose stored entries are deliberately *not* in sorted order,
    by reversing the entry order of the canonical (sorted) representation."""
    canonical = BCOO.fromdense(dense_matrix)
    reversed_bcoo = BCOO(
        (canonical.data[::-1], canonical.indices[::-1]), shape=canonical.shape
    )
    assert not reversed_bcoo.indices_sorted
    return reversed_bcoo


def jvp_operator(point: jax.Array, tag: object) -> lx.FunctionLinearOperator:
    """A `lineax.FunctionLinearOperator` of the JVP of `square_function` at `point`."""

    def jvp_of_function(tangent: jax.Array) -> jax.Array:
        _, output_tangent = jax.jvp(
            lambda input_point: square_function(input_point, None), (point,), (tangent,)
        )
        return output_tangent

    return lx.FunctionLinearOperator(
        jvp_of_function, jax.ShapeDtypeStruct(point.shape, point.dtype), tags=tag
    )


class TestBasicSolve:
    """`linear_solve` solves a sparse system.

    Each solver in the `solver` fixture returns the dense solution.
    """

    def test_solve_matches_numpy(
        self, make_operator: OperatorFactory, solver: lx.AbstractLinearSolver
    ) -> None:
        """The solution matches a dense reference.

        The test solves in both operator formats and compares the solution with the
        dense solution of the reference matrix. This is the core check that the solver
        works in both formats. The absolute tolerance is `1e-5`.
        """
        operator = make_operator(SQUARE_MATRIX)
        solution = lx.linear_solve(operator, RIGHT_HAND_SIDE, solver=solver).value
        expected = jnp.linalg.solve(
            np.asarray(SQUARE_MATRIX), np.asarray(RIGHT_HAND_SIDE)
        )
        assert jnp.allclose(solution, expected, atol=1e-5)

    def test_solve_matches_dense_lu(
        self, make_operator: OperatorFactory, solver: lx.AbstractLinearSolver
    ) -> None:
        """The solution matches the dense `LU` solution.

        The solution equals the solution of the `LU` solver of Lineax. Both solves use
        the same operator. A discrepancy then points to the solver and not to the
        reference.
        """
        operator = make_operator(SQUARE_MATRIX)
        sparse_solution = lx.linear_solve(
            operator, RIGHT_HAND_SIDE, solver=solver
        ).value
        lu_solution = lx.linear_solve(operator, RIGHT_HAND_SIDE, solver=lx.LU()).value
        assert jnp.allclose(sparse_solution, lu_solution, atol=1e-5)

    def test_result_is_successful(
        self, make_operator: OperatorFactory, solver: lx.AbstractLinearSolver
    ) -> None:
        """A well-posed solve reports success.

        A solve of a well-posed system has the result `RESULTS.successful`. The result
        confirms that `compute` reports success. The solve also returns a usable
        solution when no error is raised.
        """
        operator = make_operator(SQUARE_MATRIX)
        solution = lx.linear_solve(operator, RIGHT_HAND_SIDE, solver=solver)
        assert solution.result == lx.RESULTS.successful

    def test_reuses_state_across_vectors(
        self, make_operator: OperatorFactory, solver: lx.AbstractLinearSolver
    ) -> None:
        """One state solves several right-hand sides.

        `init` reads only the operator, and `compute` solves for a vector. A state from
        `init` gives the dense solution for each of two right-hand sides.
        """
        operator = make_operator(SQUARE_MATRIX)
        state = solver.init(operator, options={})
        # Match the operator dtype: a `KLU` solve enables x64 globally, after which a
        # freshly created array would default to float64 and mismatch the (float32)
        # operator.
        second_rhs = jnp.array([4.0, 3.0, 2.0, 1.0]).astype(RIGHT_HAND_SIDE.dtype)
        for rhs in (RIGHT_HAND_SIDE, second_rhs):
            solution = lx.linear_solve(operator, rhs, solver=solver, state=state).value
            expected = jnp.linalg.solve(np.asarray(SQUARE_MATRIX), np.asarray(rhs))
            assert jnp.allclose(solution, expected, atol=1e-5)

    def test_complex_solve(
        self, make_operator: OperatorFactory, solver: lx.AbstractLinearSolver
    ) -> None:
        """A complex solve matches the dense solution.

        The test solves a complex system and compares the solution with the dense
        solution. Each backend runs its `complex128` path. The test skips `Pardiso`,
        because `pardiso_mkl_jax` does not support complex matrices yet.
        `AutoSparseLinearSolver` selects `KLU` for this case.
        """
        if isinstance(solver, Pardiso):
            pytest.skip(
                "`pardiso_mkl_jax` does not support complex matrices yet. "
                "`AutoSparseLinearSolver` selects `KLU` for this case, see "
                "`test_auto_falls_back_to_klu_for_complex_when_pardiso_chosen`."
            )
        operator = make_operator(COMPLEX_MATRIX)
        solution = lx.linear_solve(
            operator, COMPLEX_RIGHT_HAND_SIDE, solver=solver
        ).value
        expected = jnp.linalg.solve(
            np.asarray(COMPLEX_MATRIX), np.asarray(COMPLEX_RIGHT_HAND_SIDE)
        )
        assert jnp.allclose(solution, expected, atol=1e-5)

    def test_non_square_raises(
        self, make_operator: OperatorFactory, solver: lx.AbstractLinearSolver
    ) -> None:
        """A non-square operator raises an error.

        `init` with a non-square operator raises `ValueError`. The solvers only handle
        square systems. The error is raised instead of producing a nonsense solution.
        """
        operator = make_operator(WIDE_MATRIX)
        with pytest.raises(ValueError):
            solver.init(operator, options={})

    @pytest.mark.parametrize("fmt", ["bcoo", "bcsr"])
    def test_solve_with_unsorted_indices(
        self, fmt: str, solver: lx.AbstractLinearSolver
    ) -> None:
        """An unsorted operator still solves.

        A coalesced operator with unsorted indices solves in the `BCOO` and `BCSR`
        formats. `Spsolve` canonicalizes the index order in `init`, and `KLU` is order-
        agnostic. `Spsolve` and `Pardiso` raise a `PerformanceWarning`, which the test
        silences. The solution matches the dense solution.
        """
        unsorted_bcoo = _unsorted_bcoo(SQUARE_MATRIX)
        if fmt == "bcoo":
            operator = BCOOLinearOperator(unsorted_bcoo)
        else:
            # `BCSR.from_bcoo` sorts, so build an unsorted `BCSR` by reversing the
            # column order *within each row* of the sorted one (preserving `indptr`,
            # hence the same matrix, but with non-ascending column indices inside each
            # row).
            sorted_bcsr = BCSR.from_bcoo(unsorted_bcoo.sort_indices())
            indptr = np.asarray(sorted_bcsr.indptr)
            data = np.array(sorted_bcsr.data)
            indices = np.array(sorted_bcsr.indices)
            for start, end in zip(indptr[:-1], indptr[1:]):
                data[start:end] = data[start:end][::-1]
                indices[start:end] = indices[start:end][::-1]
            unsorted_bcsr = BCSR(
                (jnp.asarray(data), jnp.asarray(indices), sorted_bcsr.indptr),
                shape=sorted_bcsr.shape,
            )
            assert not unsorted_bcsr.indices_sorted
            operator = BCSRLinearOperator(unsorted_bcsr)

        # `Spsolve` and `Pardiso` raise a `PerformanceWarning` for this deliberately
        # unsorted operator (`KLU` is order-agnostic and raises none), which is expected
        # here and so silenced rather than asserted on.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", PerformanceWarning)
            solution = lx.linear_solve(operator, RIGHT_HAND_SIDE, solver=solver).value
        expected = jnp.linalg.solve(
            np.asarray(SQUARE_MATRIX), np.asarray(RIGHT_HAND_SIDE)
        )
        assert jnp.allclose(solution, expected, atol=1e-5)

    def test_linear_solve_with_a_lineax_solver_and_no_state(
        self, enable_x64: None
    ) -> None:
        """A Lineax solver solves without a state.

        A Lineax solver solves without a `state` argument, and the returned state is
        `None`. The solution matches the dense solution.
        """
        operator = lx.MatrixLinearOperator(SQUARE_MATRIX)
        solution, state = linear_solve(operator, RIGHT_HAND_SIDE, lx.LU())
        expected = jnp.linalg.solve(
            np.asarray(SQUARE_MATRIX), np.asarray(RIGHT_HAND_SIDE)
        )
        assert state is None
        assert jnp.allclose(solution.value, expected, atol=1e-5)

    @pytest.mark.cpu_only
    def test_linear_solve_without_a_solver_uses_the_auto_solver(
        self, enable_x64: None
    ) -> None:
        """A solve without a solver selects a solver itself.

        `splineax.linear_solve` with no `solver` argument solves with
        `AutoSparseLinearSolver`. The solution matches the dense solution with an
        absolute tolerance of `1e-5`.
        """
        operator = BCOOLinearOperator(BCOO.fromdense(SQUARE_MATRIX))
        solution, state = splx.linear_solve(operator, RIGHT_HAND_SIDE)
        state.release()
        expected = jnp.linalg.solve(
            np.asarray(SQUARE_MATRIX), np.asarray(RIGHT_HAND_SIDE)
        )
        assert jnp.allclose(solution.value, expected, atol=1e-5)

    def test_linear_solve_with_a_lineax_solver_returns_the_state(
        self, enable_x64: None
    ) -> None:
        """A Lineax solver keeps the state that it receives.

        A Lineax solver without the stateful API solves through `lineax.linear_solve`.
        `splineax.linear_solve` then returns the incoming state unchanged.
        """
        operator = lx.MatrixLinearOperator(SQUARE_MATRIX)
        incoming = lx.LU().init(operator, {})
        solution, state = splx.linear_solve(
            operator, RIGHT_HAND_SIDE, lx.LU(), state=incoming
        )
        expected = jnp.linalg.solve(
            np.asarray(SQUARE_MATRIX), np.asarray(RIGHT_HAND_SIDE)
        )
        assert state is incoming
        assert jnp.allclose(solution.value, expected, atol=1e-5)

    def test_explicit_zeros_in_the_pattern_solve_correctly(
        self, solver: lx.AbstractLinearSolver
    ) -> None:
        """A pattern entry with the value zero gives the solution of a matrix without it.

        The matrix has a subdiagonal that is in the pattern with explicit zero values.
        The solution equals the dense solution of the matrix without the subdiagonal.
        """
        size = 5
        dense = 4.0 * np.eye(size) + np.eye(size, k=1)
        rows = np.concatenate(
            [np.arange(size), np.arange(size - 1), np.arange(1, size)]
        )
        columns = np.concatenate(
            [np.arange(size), np.arange(1, size), np.arange(size - 1)]
        )
        values = np.concatenate(
            [np.full(size, 4.0), np.ones(size - 1), np.zeros(size - 1)]
        )
        matrix = BCOO(
            (jnp.asarray(values), jnp.stack([rows, columns], axis=1)),
            shape=(size, size),
        )
        vector = jnp.arange(1.0, size + 1.0)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", PerformanceWarning)
            solution = lx.linear_solve(BCOOLinearOperator(matrix), vector, solver)
        np.testing.assert_allclose(solution.value, np.linalg.solve(dense, vector))


class TestTransforms:
    """`linear_solve` works under JAX transforms.

    A solve gives the same result under `jax.jit` and `jax.vmap`, and it has
    derivatives.
    """

    def test_solve_under_jit(
        self, make_operator: OperatorFactory, solver: lx.AbstractLinearSolver
    ) -> None:
        """A solve works under `jax.jit`.

        The solution under `jax.jit` matches the dense solution. `jax.jit` runs the
        backend inside a compiled computation.
        """
        operator = make_operator(SQUARE_MATRIX)

        @jax.jit
        def solve(b: jax.Array) -> jax.Array:
            return lx.linear_solve(operator, b, solver=solver).value

        expected = jnp.linalg.solve(
            np.asarray(SQUARE_MATRIX), np.asarray(RIGHT_HAND_SIDE)
        )
        assert jnp.allclose(solve(RIGHT_HAND_SIDE), expected, atol=1e-5)

    def test_solve_under_vmap(
        self, make_operator: OperatorFactory, solver: lx.AbstractLinearSolver
    ) -> None:
        """A solve works under `jax.vmap`.

        `jax.vmap` over a stack of two right-hand sides solves each one, and each
        solution matches the dense solution. Each backend runs its own batching rule.
        For example, `Spsolve` uses a sequential rule, and `klujax` uses a native rule.
        """
        operator = make_operator(SQUARE_MATRIX)
        right_hand_sides = jnp.stack([RIGHT_HAND_SIDE, RIGHT_HAND_SIDE[::-1]])

        def solve(b: jax.Array) -> jax.Array:
            return lx.linear_solve(operator, b, solver=solver).value

        solutions = jax.vmap(solve)(right_hand_sides)
        expected = np.stack(
            [
                np.linalg.solve(np.asarray(SQUARE_MATRIX), np.asarray(b))
                for b in right_hand_sides
            ]
        )
        assert jnp.allclose(solutions, expected, atol=1e-5)

    def test_differentiable_wrt_vector(
        self, make_operator: OperatorFactory, solver: lx.AbstractLinearSolver
    ) -> None:
        """A solve is differentiable with respect to the vector.

        Forward and reverse mode give the analytic Jacobian of the solve. The derivative
        of `A^-1 b` with respect to `b` is `A^-1`. The reverse path also uses the
        `transpose` method of the solver, which Lineax calls in its backward pass.
        """
        operator = make_operator(SQUARE_MATRIX)

        def solve(b: jax.Array) -> jax.Array:
            return lx.linear_solve(operator, b, solver=solver).value

        expected_jacobian = jnp.linalg.inv(SQUARE_MATRIX)
        assert jnp.allclose(
            jax.jacfwd(solve)(RIGHT_HAND_SIDE), expected_jacobian, atol=1e-5
        )
        assert jnp.allclose(
            jax.jacrev(solve)(RIGHT_HAND_SIDE), expected_jacobian, atol=1e-5
        )

    @pytest.mark.parametrize("fmt", ["bcoo", "bcsr"])
    def test_differentiable_wrt_matrix(
        self, fmt: str, solver: lx.AbstractLinearSolver
    ) -> None:
        """A solve is differentiable with respect to the matrix.

        The derivative with respect to the matrix entries matches the derivative of the
        dense `lx.LU` solve. The operator is built from a `data` vector with a fixed
        sparsity pattern, so the Jacobian goes through the sparse solve. The test checks
        `jax.jacfwd` and `jax.jacrev` in the `BCOO` and `BCSR` formats.
        """
        canonical = BCOO.fromdense(SQUARE_MATRIX)
        data0, indices, shape = canonical.data, canonical.indices, canonical.shape

        def solve_sparse(data: jax.Array) -> jax.Array:
            bcoo = BCOO((data, indices), shape=shape)
            if fmt == "bcoo":
                operator = BCOOLinearOperator(bcoo)
            else:
                operator = BCSRLinearOperator(BCSR.from_bcoo(bcoo))
            return lx.linear_solve(operator, RIGHT_HAND_SIDE, solver=solver).value

        def solve_dense(data: jax.Array) -> jax.Array:
            dense = BCOO((data, indices), shape=shape).todense()
            operator = lx.MatrixLinearOperator(dense)
            return lx.linear_solve(operator, RIGHT_HAND_SIDE, solver=lx.LU()).value

        reference_jacobian = jax.jacrev(solve_dense)(data0)
        assert jnp.allclose(
            jax.jacfwd(solve_sparse)(data0), reference_jacobian, atol=1e-5
        )
        assert jnp.allclose(
            jax.jacrev(solve_sparse)(data0), reference_jacobian, atol=1e-5
        )

    def test_untracked_state_solves_and_differentiates(self, enable_x64: None) -> None:
        """A state without a `track` method solves and differentiates.

        `UntrackedJacobiSolver` has a stateful API, but its state is not a
        `SolutionTrackingSolverState`. A solve returns such a state and the solution of
        the Jacobi solver. The tangent solve of `jax.jvp` reuses the state and does not
        track the solution.
        """
        operator = BCOOLinearOperator(BCOO.fromdense(SQUARE_MATRIX))
        solver = UntrackedJacobiSolver()
        diagonal = jnp.diag(SQUARE_MATRIX)

        solution, state = splx.linear_solve(operator, RIGHT_HAND_SIDE, solver)
        assert not isinstance(state, SolutionTrackingSolverState)
        assert jnp.allclose(solution.value, RIGHT_HAND_SIDE / diagonal)

        _, tangent = jax.jvp(
            lambda vector: splx.linear_solve(operator, vector, solver)[0].value,
            (RIGHT_HAND_SIDE,),
            (RIGHT_HAND_SIDE,),
        )
        assert jnp.allclose(tangent, RIGHT_HAND_SIDE / diagonal)

    def test_jvp_raises_for_a_solver_without_full_rank_assumption(
        self, enable_x64: None
    ) -> None:
        """A solve with a solver for any rank has no derivative.

        `jax.jvp` of a solve raises `NotImplementedError` if `assume_full_rank` of the
        solver returns `False`. The message mentions a full-rank operator.
        """
        operator = BCOOLinearOperator(BCOO.fromdense(SQUARE_MATRIX))
        solver = UntrackedJacobiSolver(full_rank=False)
        with pytest.raises(NotImplementedError, match="full-rank"):
            jax.jvp(
                lambda vector: splx.linear_solve(operator, vector, solver)[0].value,
                (RIGHT_HAND_SIDE,),
                (RIGHT_HAND_SIDE,),
            )

    @pytest.mark.cpu_only
    @pytest.mark.parametrize(
        "solver",
        [splx.KLU(), UntrackedJacobiSolver()],
        ids=["tracked_state", "untracked_state"],
    )
    def test_jvp_rule_without_tangents_returns_symbolic_zeros(
        self, enable_x64: None, solver: StatefulSolver[PyTree]
    ) -> None:
        """A solve without input tangents has symbolic zero tangents.

        The JVP rule returns symbolic zero tangents and solves no tangent system if no
        input has a tangent. The rule tracks the solution only on a state with a `track`
        method. `jax.jvp` does not call the rule in this case, so the test calls the
        rule directly.
        """
        operator = BCOOLinearOperator(BCOO.fromdense(SQUARE_MATRIX))
        tangents = (
            create_symbolic_zero_tangents(operator),
            create_symbolic_zero_tangents(RIGHT_HAND_SIDE),
            None,
        )
        (solution, state), output_tangents = _linear_solve_module._stateful_solve_jvp(
            (operator, RIGHT_HAND_SIDE, None),
            tangents,
            solver=solver,
            options=None,
            throw=True,
        )
        state.release()
        assert jnp.allclose(
            solution.value, solver.compute(state, RIGHT_HAND_SIDE, {})[0]
        )
        assert not has_tangent(output_tangents)


class TestStatefulApi:
    """A solver state is reused across solves.

    The state from `linear_solve`, `init` or `init_symbolic` solves new vectors and new
    values.
    """

    def test_linear_solve_returns_solution_and_state(
        self, make_operator: OperatorFactory, solver: splx.SparseLinearSolver
    ) -> None:
        """`splineax.linear_solve` returns a solution and a state.

        `splineax.linear_solve` returns a `(solution, state)` tuple. The solution
        matches `EXPECTED_SOLUTION`. `init` builds a fresh state when no state is
        passed.
        """
        operator = make_operator(SQUARE_MATRIX)
        solution, state = linear_solve(operator, RIGHT_HAND_SIDE, solver)
        state.release()
        assert jnp.allclose(solution.value, EXPECTED_SOLUTION, atol=1e-5)

    def test_reuse_across_vectors_via_update(
        self, make_operator: OperatorFactory, solver: splx.SparseLinearSolver
    ) -> None:
        """The returned state reuses the factorization.

        The state that `splineax.linear_solve` returns reuses the factorization across
        right-hand sides. Each solve with this state matches the dense solution.
        """
        operator = make_operator(SQUARE_MATRIX)
        second_rhs = jnp.array([4.0, 3.0, 2.0, 1.0]).astype(RIGHT_HAND_SIDE.dtype)
        solution, state = linear_solve(operator, RIGHT_HAND_SIDE, solver)
        for rhs in (RIGHT_HAND_SIDE, second_rhs):
            solution, state = linear_solve(operator, rhs, solver, state=state)
            expected = jnp.linalg.solve(np.asarray(SQUARE_MATRIX), np.asarray(rhs))
            assert jnp.allclose(solution.value, expected, atol=1e-5)
        state.release()

    def test_linear_solve_state_type_is_stable(
        self, make_operator: OperatorFactory, solver: splx.SparseLinearSolver
    ) -> None:
        """The type of the returned state does not change.

        `splineax.linear_solve` returns a state of the type that it receives. The state
        can be passed straight into the next call. A `TypeVar` asserts this at type-
        check time.
        """
        operator = make_operator(SQUARE_MATRIX)
        _, state = linear_solve(operator, RIGHT_HAND_SIDE, solver)
        first_type = type(state)
        _, state = linear_solve(operator, RIGHT_HAND_SIDE, solver, state=state)
        assert type(state) is first_type
        state.release()

    def test_init_update_solve(
        self, make_operator: OperatorFactory, solver: splx.SparseLinearSolver
    ) -> None:
        """A state from `init` and `update` solves.

        A state from `init` and `update` with the same operator gives
        `EXPECTED_SOLUTION` in `lineax.linear_solve`.
        """
        operator = make_operator(SQUARE_MATRIX)
        state = solver.init(operator, {})
        state = solver.update(state, operator)
        solution = lx.linear_solve(
            operator, RIGHT_HAND_SIDE, solver=solver, state=state
        ).value
        state.release()
        assert jnp.allclose(solution, EXPECTED_SOLUTION, atol=1e-5)

    def test_init_symbolic_then_update_solves(
        self, make_operator: OperatorFactory, solver: splx.SparseLinearSolver
    ) -> None:
        """A state from `init_symbolic` solves after `update`.

        `init_symbolic` creates a state from only a sparsity pattern. After `update`
        with the values of the operator, the solve matches `EXPECTED_SOLUTION`.
        """
        operator = make_operator(SQUARE_MATRIX)
        state = solver.init_symbolic(BCOO.fromdense(SQUARE_MATRIX))
        state = solver.update(state, operator)
        solution = lx.linear_solve(
            operator, RIGHT_HAND_SIDE, solver=solver, state=state
        ).value
        state.release()
        assert jnp.allclose(solution, EXPECTED_SOLUTION, atol=1e-5)

    def test_transpose_of_state_solves_transposed(
        self, make_operator: OperatorFactory, solver: splx.SparseLinearSolver
    ) -> None:
        """A transposed state solves the transposed system.

        A transposed state gives the solution of `A^T`. The test calls `transpose` on
        the state and `compute` on the result, so the factorization is reused.
        """
        operator = make_operator(SQUARE_MATRIX)
        expected = jnp.linalg.solve(
            np.asarray(SQUARE_MATRIX).T, np.asarray(RIGHT_HAND_SIDE)
        )
        state = solver.init(operator, {})
        transposed_state, _ = solver.transpose(state, {})
        solution = np.asarray(solver.compute(transposed_state, RIGHT_HAND_SIDE, {})[0])
        state.release()
        assert jnp.allclose(solution, expected, atol=1e-5)

    def test_repeated_update_is_a_no_op(
        self, make_operator: OperatorFactory, solver: splx.SparseLinearSolver
    ) -> None:
        """A repeated `update` is a no-op.

        `update` with the same operator returns the same state object. Repeated calls
        cost nothing and build no new factorization.
        """
        operator = make_operator(SQUARE_MATRIX)
        state = solver.init(operator, {})
        again = solver.update(state, operator)
        twice = solver.update(again, operator)
        assert again is state
        assert twice is state
        state.release()

    def test_state_solve_under_jit(
        self, make_operator: OperatorFactory, solver: splx.SparseLinearSolver
    ) -> None:
        """A state works as an argument of a jitted function.

        A state that is passed into a function under `eqx.filter_jit` gives
        `EXPECTED_SOLUTION`. The state survives tracing for each solver of the `solver`
        fixture.
        """
        operator = make_operator(SQUARE_MATRIX)

        @eqx.filter_jit
        def run(state, b):
            return lx.linear_solve(operator, b, solver=solver, state=state).value

        state = solver.init(operator, {})
        solution = np.asarray(run(state, RIGHT_HAND_SIDE))
        state.release()
        assert jnp.allclose(solution, EXPECTED_SOLUTION, atol=1e-5)


class TestReleaseOrder:
    """A released state is freed after its solves.

    The `release` call runs after each solve that uses the state, also when JAX can
    reorder the calls.
    """

    def test_release_ordered_under_jit(self, solver: splx.SparseLinearSolver) -> None:
        """The release is ordered after the solve under `jit`.

        A state that is opened, solved and released in one `eqx.filter_jit` function
        gives `EXPECTED_SOLUTION`. The native release is ordered after the solve.
        """
        sparsity = BCOO.fromdense(SQUARE_MATRIX)
        indices, shape = sparsity.indices, sparsity.shape

        @eqx.filter_jit
        def run(data, b):
            operator = BCOOLinearOperator(
                BCOO((data, indices), shape=shape, indices_sorted=True)
            )
            solution, state = linear_solve(operator, b, solver)
            state.release()
            return solution.value

        solution = np.asarray(run(sparsity.data, RIGHT_HAND_SIDE))
        assert jnp.allclose(solution, EXPECTED_SOLUTION, atol=1e-5)

    def test_release_ordered_in_while_loop(
        self, solver: splx.SparseLinearSolver
    ) -> None:
        """The release is ordered after a loop of solves.

        A state solved in a `lax.fori_loop` gives the accumulated answer, which is three
        times `EXPECTED_SOLUTION`. The state is released after the loop, so the release
        is ordered after the solve of every iteration.
        """
        sparsity = BCOO.fromdense(SQUARE_MATRIX)
        indices, shape = sparsity.indices, sparsity.shape
        iterations = 3

        @eqx.filter_jit
        def run(data, b):
            operator = BCOOLinearOperator(
                BCOO((data, indices), shape=shape, indices_sorted=True)
            )
            state = solver.init(operator, {})

            def body(_, carry):
                state, total = carry
                solution, state = linear_solve(operator, b, solver, state=state)
                return state, total + solution.value

            state, total = jax.lax.fori_loop(
                0, iterations, body, (state, jnp.zeros_like(b))
            )
            state.release()
            return total

        total = np.asarray(run(sparsity.data, RIGHT_HAND_SIDE))
        assert jnp.allclose(total, iterations * EXPECTED_SOLUTION, atol=1e-5)


class TestTaggedOperators:
    """`linear_solve` solves with tagged operators.

    Jacobian, function and transposed operators with a sparsity pattern tag give the
    dense solution.
    """

    def test_sparsity_tag_reuse_solves_new_values(
        self,
        solver: splx.SparseLinearSolver,
    ) -> None:
        """A shared sparsity tag lets `update` reuse the analysis.

        Operators that share a sparsity tag let `update` reuse the analysis. The tag
        comes from `create_sparsity_pattern_tag`. The solve with the second operator
        matches the dense solution for the new values.
        """
        sparsity = BCOO.fromdense(SQUARE_MATRIX)
        tag = splx.create_sparsity_pattern_tag(sparsity)
        first = BCOOLinearOperator(sparsity, tags=tag)
        second_matrix = 2.0 * SQUARE_MATRIX
        second = BCOOLinearOperator(BCOO.fromdense(second_matrix), tags=tag)

        state = solver.init(first, {})
        state = solver.update(state, second)
        solution = lx.linear_solve(
            second, RIGHT_HAND_SIDE, solver=solver, state=state
        ).value
        state.release()

        expected = jnp.linalg.solve(
            np.asarray(second_matrix), np.asarray(RIGHT_HAND_SIDE)
        )
        assert jnp.allclose(solution, expected, atol=1e-5)

    def test_jacobian_operator_solve_matches_numpy(self, solver) -> None:
        """A tagged Jacobian operator solves.

        A solve of a `JacobianLinearOperator` with a sparsity coloring tag matches the
        dense solution from `solve_jacobian_densely`.
        """
        tag = create_sparsity_coloring_tag(square_function, SQUARE_POINT)
        point = SQUARE_POINT.astype(jnp.float64)
        operator = lx.JacobianLinearOperator(square_function, point, tags=tag)
        solution, _ = linear_solve(
            operator, JACOBIAN_RIGHT_HAND_SIDE.astype(jnp.float64), solver
        )
        np.testing.assert_allclose(
            solution.value, solve_jacobian_densely(point), atol=1e-6
        )

    def test_function_operator_solve_matches_numpy(self, solver) -> None:
        """A tagged JVP operator solves.

        A solve of a `FunctionLinearOperator` of a JVP with a sparsity coloring tag
        matches the dense solution from `solve_jacobian_densely`.
        """
        tag = create_sparsity_coloring_tag(square_function, SQUARE_POINT)
        point = SQUARE_POINT.astype(jnp.float64)
        solution, _ = linear_solve(
            jvp_operator(point, tag),
            JACOBIAN_RIGHT_HAND_SIDE.astype(jnp.float64),
            solver,
        )
        np.testing.assert_allclose(
            solution.value, solve_jacobian_densely(point), atol=1e-6
        )

    def test_transposed_operator_solve_matches_numpy(self, solver) -> None:
        """The transpose of a tagged operator solves.

        The transpose of a tagged operator has the transposed tag. A solve with this
        transpose matches the dense solution with `A^T`.
        """
        tag = create_sparsity_coloring_tag(square_function, SQUARE_POINT)
        point = SQUARE_POINT.astype(jnp.float64)
        operator = lx.JacobianLinearOperator(square_function, point, tags=tag)
        solution, _ = linear_solve(
            operator.transpose(), JACOBIAN_RIGHT_HAND_SIDE.astype(jnp.float64), solver
        )
        np.testing.assert_allclose(
            solution.value, solve_jacobian_densely(point, transpose=True), atol=1e-6
        )

    @pytest.mark.parametrize("source", ["tag", "operator"])
    def test_init_symbolic_then_update_across_points(self, solver, source: str) -> None:
        """`init_symbolic` accepts a tag or a tagged operator.

        `update` adds operators at new points to the state. Each solve matches the dense
        solution at its point.
        """
        tag = create_sparsity_coloring_tag(square_function, SQUARE_POINT)
        first_point = SQUARE_POINT.astype(jnp.float64)
        first = lx.JacobianLinearOperator(square_function, first_point, tags=tag)
        state = solver.init_symbolic(tag if source == "tag" else first)
        for point in (first_point, first_point + 0.25):
            operator = lx.JacobianLinearOperator(square_function, point, tags=tag)
            solution, state = linear_solve(
                operator,
                JACOBIAN_RIGHT_HAND_SIDE.astype(jnp.float64),
                solver,
                state=state,
            )
            np.testing.assert_allclose(
                solution.value, solve_jacobian_densely(point), atol=1e-6
            )
        if hasattr(state, "release"):
            state.release()

    def test_gradient_through_a_tagged_jacobian_solve(self, solver) -> None:
        """A tagged Jacobian solve is differentiable.

        `jax.grad` and `jax.jit` differentiate a tagged Jacobian solve. The custom JVP
        of `splineax.linear_solve` works with a function stored inside a
        `lineax.JacobianLinearOperator`. The gradient matches a dense reference.
        """
        tag = create_sparsity_coloring_tag(square_function, SQUARE_POINT)
        right_hand_side = JACOBIAN_RIGHT_HAND_SIDE.astype(jnp.float64)

        def loss(point: jax.Array, tagged_solver) -> jax.Array:
            operator = lx.JacobianLinearOperator(square_function, point, tags=tag)
            solution, _ = linear_solve(operator, right_hand_side, tagged_solver)
            return jnp.sum(solution.value**2)

        def dense_loss(point: jax.Array) -> jax.Array:
            jacobian = jax.jacfwd(
                lambda input_point: square_function(input_point, None)
            )(point)
            return jnp.sum(jnp.linalg.solve(jacobian, right_hand_side) ** 2)

        point = SQUARE_POINT.astype(jnp.float64)
        gradient = jax.jit(jax.grad(loss), static_argnums=1)(point, solver)
        np.testing.assert_allclose(gradient, jax.grad(dense_loss)(point), rtol=1e-6)
