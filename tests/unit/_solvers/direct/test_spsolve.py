"""Demonstrations for `splineax._solvers.direct._spsolve`."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import lineax as lx
import numpy as np
import pytest
from jax.experimental.sparse import BCOO

import splineax as splx
from splineax import BCOOLinearOperator
from splineax._solvers.direct._spsolve import (
    Spsolve,
    SpsolveReordering,
    SpsolveState,
)

from ...conftest import (
    NONSYMMETRIC_MATRIX,
    RIGHT_HAND_SIDE,
    SQUARE_MATRIX,
    WIDE_MATRIX,
    OperatorFactory,
    create_tagged_operator,
    list_operations,
    select_records,
)


class TestSolve:
    """`Spsolve` solves a sparse system.

    A solve gives the dense solution for each reordering, also under `jax.vmap`.
    """

    def test_linear_solve_matches_the_dense_solution(
        self,
        make_operator: OperatorFactory,
    ) -> None:
        """A sparse solve matches the dense solution.

        `Spsolve` solves a sparse linear system through `splineax.linear_solve`. The
        solution matches the solution of a dense solve. The operator is a `BCOO` or a
        `BCSR` matrix.
        """
        operator = make_operator(SQUARE_MATRIX)
        solution, state = splx.linear_solve(operator, RIGHT_HAND_SIDE, Spsolve())
        expected = jnp.linalg.solve(SQUARE_MATRIX, RIGHT_HAND_SIDE)
        np.testing.assert_allclose(solution.value, expected, rtol=1e-5)
        assert isinstance(state, SpsolveState)
        state.release()

    def test_compute_reuses_the_state_for_more_right_hand_sides(
        self,
    ) -> None:
        """One state solves for several right-hand sides.

        A state from `init` solves for more than one right-hand side. The state has the
        matrix, so `compute` needs no further operator.
        """
        solver = Spsolve()
        state = solver.init(create_tagged_operator(SQUARE_MATRIX), {})
        for scale in (1.0, 2.0):
            solution, result, _ = solver.compute(state, scale * RIGHT_HAND_SIDE, {})
            assert result == lx.RESULTS.successful
            expected = scale * jnp.linalg.solve(SQUARE_MATRIX, RIGHT_HAND_SIDE)
            np.testing.assert_allclose(solution, expected, rtol=1e-5)

    def test_each_reordering_solves_the_system(
        self,
    ) -> None:
        """Every reordering option solves the system.

        `Spsolve` accepts each value of `SpsolveReordering`. On CPU the reordering has
        no effect on the solution, because SciPy ignores it.
        """
        operator = create_tagged_operator(SQUARE_MATRIX)
        expected = jnp.linalg.solve(SQUARE_MATRIX, RIGHT_HAND_SIDE)
        assert [reordering.value for reordering in SpsolveReordering] == [0, 1, 2, 3]
        for reordering in SpsolveReordering:
            solver = Spsolve(reorder=reordering)
            solution, state = splx.linear_solve(operator, RIGHT_HAND_SIDE, solver)
            np.testing.assert_allclose(solution.value, expected, rtol=1e-5)
            state.release()

    def test_solve_composes_with_vmap(
        self,
    ) -> None:
        """A solve works under `jax.vmap`.

        `Spsolve` solves a batch of right-hand sides under `jax.vmap`. `spsolve` has no
        batching rule, so the solver adds a rule that loops over the batch.
        """
        solver = Spsolve()
        state = solver.init(create_tagged_operator(SQUARE_MATRIX), {})
        batch = jnp.stack([RIGHT_HAND_SIDE, 2.0 * RIGHT_HAND_SIDE])
        solutions = jax.vmap(lambda vector: solver.compute(state, vector, {})[0])(batch)
        expected = jnp.linalg.solve(SQUARE_MATRIX, batch.T).T
        np.testing.assert_allclose(solutions, expected, rtol=1e-5)

    def test_a_state_ignores_track_and_release(
        self,
    ) -> None:
        """A state has no memory to track or release.

        `SpsolveState` has no memory to release. The `track` method returns the same
        state, and `release` returns `None`.
        """
        state = Spsolve().init(create_tagged_operator(SQUARE_MATRIX), {})
        assert state.track(jnp.array([1.0])) is state
        assert state.release() is None


class TestUpdate:
    """`Spsolve.update` stores the new operator.

    An update with the same operator keeps the state, and another operator gives a new
    state.
    """

    def test_update_with_the_same_operator_keeps_the_state(
        self,
    ) -> None:
        """An update with the same operator keeps the state.

        `update` returns the same matrix for the operator that the state has. The
        profile records the update as a no-operation.
        """
        solver = Spsolve()
        operator = create_tagged_operator(SQUARE_MATRIX)
        profile = splx.create_solve_profile()
        with profile:
            state = solver.init(operator, {})
            updated = solver.update(state, operator, {})
            jax.block_until_ready(updated)
        for new_leaf, old_leaf in zip(
            jax.tree.leaves(updated), jax.tree.leaves(state), strict=True
        ):
            np.testing.assert_allclose(new_leaf, old_leaf)
        (record,) = select_records(profile, "update")
        assert record.outputs["outcome"] == "noop"

    def test_update_with_another_operator_builds_a_new_state(
        self,
    ) -> None:
        """An update with another operator rebuilds the state.

        `update` builds a new state for another operator. `Spsolve` keeps no
        factorization, so the profile records a rebuilt update with the reason "No
        factorization to reuse".
        """
        solver = Spsolve()
        profile = splx.create_solve_profile()
        with profile:
            state = solver.init(create_tagged_operator(SQUARE_MATRIX), {})
            updated = solver.update(
                state, create_tagged_operator(2.0 * SQUARE_MATRIX), {}
            )
            solution, _, _ = solver.compute(updated, RIGHT_HAND_SIDE, {})
        expected = jnp.linalg.solve(2.0 * SQUARE_MATRIX, RIGHT_HAND_SIDE)
        np.testing.assert_allclose(solution, expected, rtol=1e-5)
        (record,) = select_records(profile, "update")
        assert record.outputs["outcome"] == "rebuilt"
        assert record.outputs["reason"] == "No factorization to reuse"

    def test_a_symbolic_state_is_filled_by_update(
        self,
    ) -> None:
        """An update fills a symbolic state with matrix values.

        `init_symbolic` returns a state without a matrix, which `update` fills.
        `Spsolve` cannot analyze a sparsity pattern, so the profile records only an
        event.
        """
        solver = Spsolve()
        profile = splx.create_solve_profile()
        with profile:
            state = solver.init_symbolic(BCOO.fromdense(SQUARE_MATRIX), {})
            updated = solver.update(state, create_tagged_operator(SQUARE_MATRIX), {})
            solution, _, _ = solver.compute(updated, RIGHT_HAND_SIDE, {})
        expected = jnp.linalg.solve(SQUARE_MATRIX, RIGHT_HAND_SIDE)
        np.testing.assert_allclose(solution, expected, rtol=1e-5)
        assert list_operations(profile)[0] == "init_symbolic"

    def test_update_and_compute_solves_with_the_new_operator(
        self,
    ) -> None:
        """A combined update and solve uses the new operator.

        `update_and_compute` updates the state, then solves in one call. The returned
        state has the new operator.
        """
        solver = Spsolve()
        state = solver.init(create_tagged_operator(SQUARE_MATRIX), {})
        operator = create_tagged_operator(3.0 * SQUARE_MATRIX)
        solution, result, _, new_state = solver.update_and_compute(
            state, operator, RIGHT_HAND_SIDE, {}
        )
        assert result == lx.RESULTS.successful
        expected = jnp.linalg.solve(3.0 * SQUARE_MATRIX, RIGHT_HAND_SIDE)
        np.testing.assert_allclose(solution, expected, rtol=1e-5)
        assert isinstance(new_state, SpsolveState)


class TestTransposeAndConjugate:
    """Transposed and conjugated states solve the matching system.

    The state stores the transposed or conjugated operator.
    """

    def test_transposed_state_solves_the_transposed_system(
        self,
    ) -> None:
        """A transposed state solves the transposed system.

        `transpose` returns a state that solves with the transposed matrix. The matrix
        is not symmetric, so the transposed solution differs from the original.
        """
        solver = Spsolve()
        state = solver.init(create_tagged_operator(NONSYMMETRIC_MATRIX), {})
        transposed_state, options = solver.transpose(state, {})
        solution, _, _ = solver.compute(transposed_state, RIGHT_HAND_SIDE, options)
        expected = jnp.linalg.solve(NONSYMMETRIC_MATRIX.T, RIGHT_HAND_SIDE)
        np.testing.assert_allclose(solution, expected, rtol=1e-5)

    def test_conjugated_state_solves_the_conjugated_system(
        self,
    ) -> None:
        """A conjugated state solves the conjugated system.

        `conj` returns a state that solves with the complex conjugate of the matrix. The
        matrix has complex entries, so the conjugate changes the solution.
        """
        matrix = (NONSYMMETRIC_MATRIX + 1j * jnp.eye(4)).astype(jnp.complex64)
        right_hand_side = (RIGHT_HAND_SIDE + 0j).astype(jnp.complex64)
        solver = Spsolve()
        state = solver.init(create_tagged_operator(matrix), {})
        conjugated_state, options = solver.conj(state, {})
        solution, _, _ = solver.compute(conjugated_state, right_hand_side, options)
        expected = jnp.linalg.solve(matrix.conj(), right_hand_side)
        np.testing.assert_allclose(solution, expected, rtol=1e-4)


class TestLimits:
    """`Spsolve` has limits on its input.

    The solver needs a square matrix with full rank and a state with an operator.
    """

    def test_the_solver_assumes_full_rank(
        self,
    ) -> None:
        """The solver assumes full rank.

        `Spsolve` assumes that the operator has full rank. The solver can only solve
        with square nonsingular operators.
        """
        assert Spsolve().assume_full_rank() is True

    def test_a_symbolic_state_cannot_solve(
        self,
    ) -> None:
        """A symbolic state cannot solve.

        `compute` raises `ValueError` for a state from `init_symbolic`. The state has no
        matrix values, so a solve needs an `update` first.
        """
        solver = Spsolve()
        state = solver.init_symbolic(BCOO.fromdense(SQUARE_MATRIX), {})
        with pytest.raises(ValueError, match="symbolic-only state"):
            solver.compute(state, RIGHT_HAND_SIDE, {})

    def test_a_rectangular_operator_raises_an_error(
        self,
    ) -> None:
        """A rectangular operator raises an error.

        `init` raises `ValueError` for an operator that is not square. The message names
        `Spsolve`.
        """
        operator = BCOOLinearOperator(BCOO.fromdense(WIDE_MATRIX))
        with pytest.raises(ValueError, match="`Spsolve` may only be used"):
            Spsolve().init(operator, {})
