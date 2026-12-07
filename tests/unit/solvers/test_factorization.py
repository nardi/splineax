"""Behavioural factorization-reuse suite, shared across all sparse solvers.

Every solver in this package exposes the same stateful API: `init` and `init_symbolic`
build a state, `update` folds in a new operator reusing prior work, `release` frees it,
and `state.track` orders that release after solves. `splineax.linear_solve` ties these
together and returns a `(solution, state)` tuple. This module checks that contract at the
public API level, parametrised over the `solver` fixture (spsolve, klu, pardiso, auto)
from [conftest.py](conftest.py).

Solver-internal lifecycle tests (which factorization each tier reuses, native handle
behaviour) stay solver-specific in [test_klu.py](test_klu.py) and
[test_pardiso.py](test_pardiso.py). The basic solve suite lives in
[test_solvers.py](test_solvers.py).
"""

from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp
import lineax as lx
import numpy as np
from jax.experimental.sparse import BCOO

import splineax as splx
from splineax import BCOOLinearOperator
from splineax.solvers._control_flow import conditional_update

from .conftest import RIGHT_HAND_SIDE, SQUARE_MATRIX, OperatorFactory

_EXPECTED = jnp.linalg.solve(np.asarray(SQUARE_MATRIX), np.asarray(RIGHT_HAND_SIDE))


def test_linear_solve_returns_solution_and_state(
    make_operator: OperatorFactory, solver: splx.SparseLinearSolver
) -> None:
    """`splineax.linear_solve` returns a `(solution, state)` tuple that solves correctly,
    building a fresh state through `init` when none is passed."""
    operator = make_operator(SQUARE_MATRIX)
    solution, state = splx.linear_solve(operator, RIGHT_HAND_SIDE, solver)
    state.release()
    assert jnp.allclose(solution.value, _EXPECTED, atol=1e-5)


def test_reuse_across_vectors_via_update(
    make_operator: OperatorFactory, solver: splx.SparseLinearSolver
) -> None:
    """Threading the returned state back into `splineax.linear_solve` reuses the
    factorization across right-hand sides, and every solve is correct."""
    operator = make_operator(SQUARE_MATRIX)
    second_rhs = jnp.array([4.0, 3.0, 2.0, 1.0]).astype(RIGHT_HAND_SIDE.dtype)
    solution, state = splx.linear_solve(operator, RIGHT_HAND_SIDE, solver)
    for rhs in (RIGHT_HAND_SIDE, second_rhs):
        solution, state = splx.linear_solve(operator, rhs, solver, state=state)
        expected = jnp.linalg.solve(np.asarray(SQUARE_MATRIX), np.asarray(rhs))
        assert jnp.allclose(solution.value, expected, atol=1e-5)
    state.release()


def test_linear_solve_state_type_is_stable(
    make_operator: OperatorFactory, solver: splx.SparseLinearSolver
) -> None:
    """The state passed into `splineax.linear_solve` comes back as the same type, so it can
    be threaded straight into the next call (asserted at type-check time by a `TypeVar`)."""
    operator = make_operator(SQUARE_MATRIX)
    _, state = splx.linear_solve(operator, RIGHT_HAND_SIDE, solver)
    first_type = type(state)
    _, state = splx.linear_solve(operator, RIGHT_HAND_SIDE, solver, state=state)
    assert type(state) is first_type
    state.release()


def test_init_update_solve(
    make_operator: OperatorFactory, solver: splx.SparseLinearSolver
) -> None:
    """The explicit `init`/`update` path solves correctly through `lineax.linear_solve`."""
    operator = make_operator(SQUARE_MATRIX)
    state = solver.init(operator, {})
    state = solver.update(state, operator)
    solution = lx.linear_solve(
        operator, RIGHT_HAND_SIDE, solver=solver, state=state
    ).value
    state.release()
    assert jnp.allclose(solution, _EXPECTED, atol=1e-5)


def test_init_symbolic_then_update_solves(
    make_operator: OperatorFactory, solver: splx.SparseLinearSolver
) -> None:
    """`init_symbolic` builds a state from a pattern alone; `update` then folds in the
    operator's values, and the solve is correct."""
    operator = make_operator(SQUARE_MATRIX)
    state = solver.init_symbolic(BCOO.fromdense(SQUARE_MATRIX))
    state = solver.update(state, operator)
    solution = lx.linear_solve(
        operator, RIGHT_HAND_SIDE, solver=solver, state=state
    ).value
    state.release()
    assert jnp.allclose(solution, _EXPECTED, atol=1e-5)


def test_transpose_of_state_solves_transposed(
    make_operator: OperatorFactory, solver: splx.SparseLinearSolver
) -> None:
    """Transposing a state and solving must recover the A^T solution, reusing the
    factorization."""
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
    make_operator: OperatorFactory, solver: splx.SparseLinearSolver
) -> None:
    """`update` with the same operator object is a no-op: it returns the same state,
    so repeated calls pay nothing and build no new factorization."""
    operator = make_operator(SQUARE_MATRIX)
    state = solver.init(operator, {})
    again = solver.update(state, operator)
    twice = solver.update(again, operator)
    assert again is state
    assert twice is state
    state.release()


def test_state_solve_under_jit(
    make_operator: OperatorFactory, solver: splx.SparseLinearSolver
) -> None:
    """A state passes into a jitted function that solves and returns the result, so any
    tier survives tracing."""
    operator = make_operator(SQUARE_MATRIX)

    @eqx.filter_jit
    def run(state, b):
        return lx.linear_solve(operator, b, solver=solver, state=state).value

    state = solver.init(operator, {})
    solution = np.asarray(run(state, RIGHT_HAND_SIDE))
    state.release()
    assert jnp.allclose(solution, _EXPECTED, atol=1e-5)


def test_release_ordered_under_jit(solver: splx.SparseLinearSolver) -> None:
    """Opening a state, solving, tracking, and releasing all inside one jitted function
    must give the right answer, so the native release is ordered after the solve."""
    sparsity = BCOO.fromdense(SQUARE_MATRIX)
    indices, shape = sparsity.indices, sparsity.shape

    @eqx.filter_jit
    def run(data, b):
        operator = BCOOLinearOperator(
            BCOO((data, indices), shape=shape, indices_sorted=True)
        )
        solution, state = splx.linear_solve(operator, b, solver)
        state.release()
        return solution.value

    solution = np.asarray(run(sparsity.data, RIGHT_HAND_SIDE))
    assert jnp.allclose(solution, _EXPECTED, atol=1e-5)


def test_release_ordered_in_while_loop(solver: splx.SparseLinearSolver) -> None:
    """Solving repeatedly against one state inside a `lax.fori_loop`, then releasing after
    the loop, must give the right accumulated answer, so the release is ordered after
    every iteration's solve."""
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
            solution, state = splx.linear_solve(operator, b, solver, state=state)
            return state, total + solution.value

        state, total = jax.lax.fori_loop(
            0, iterations, body, (state, jnp.zeros_like(b))
        )
        state.release()
        return total

    total = np.asarray(run(sparsity.data, RIGHT_HAND_SIDE))
    assert jnp.allclose(total, iterations * _EXPECTED, atol=1e-5)


def test_sparsity_tag_reuse_solves_new_values(
    solver: splx.SparseLinearSolver,
) -> None:
    """Two operators sharing a tag from `create_sparsity_pattern_tag` let `update` reuse the analysis for
    a matrix with the same pattern but new values, and the solve stays correct."""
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

    expected = jnp.linalg.solve(np.asarray(second_matrix), np.asarray(RIGHT_HAND_SIDE))
    assert jnp.allclose(solution, expected, atol=1e-5)


def _shared_pattern_operators() -> tuple[BCOOLinearOperator, BCOOLinearOperator]:
    """Two operators with the same sparsity pattern and different values."""
    sparsity = BCOO.fromdense(SQUARE_MATRIX)
    tag = splx.create_sparsity_pattern_tag(sparsity)
    first = BCOOLinearOperator(sparsity, tags=tag)
    second = BCOOLinearOperator(BCOO.fromdense(2.0 * SQUARE_MATRIX), tags=tag)
    return first, second


def test_conditional_update_selects_the_state_at_runtime(
    solver: splx.SparseLinearSolver,
) -> None:
    """Under `jit` a traced predicate picks between the updated state and the old one, so
    one compiled function covers both outcomes."""
    first, second = _shared_pattern_operators()
    state = solver.init(first, {})

    @jax.jit
    def solve(refactor: jax.Array) -> jax.Array:
        updated = conditional_update(solver.update, state, second, {}, refactor)
        return lx.linear_solve(
            second, RIGHT_HAND_SIDE, solver=solver, state=updated
        ).value

    refactored = solve(jnp.array(True))
    kept = solve(jnp.array(False))
    state.release()

    new_expected = jnp.linalg.solve(2.0 * SQUARE_MATRIX, RIGHT_HAND_SIDE)
    assert jnp.allclose(refactored, new_expected, atol=1e-5)
    assert jnp.allclose(kept, _EXPECTED, atol=1e-5)


def test_conditional_update_keeps_its_branch_under_vmap(
    solver: splx.SparseLinearSolver,
) -> None:
    """A batched predicate stays a `cond` under `vmap` instead of becoming a select.

    A select would run the update at every index of the batch dimension, even when no
    index asks for it.
    """
    first, second = _shared_pattern_operators()
    state = solver.init(first, {})

    def update(refactor: jax.Array) -> object:
        return conditional_update(solver.update, state, second, {}, refactor)

    batched = jax.make_jaxpr(jax.vmap(update))(jnp.array([True, False]))
    state.release()

    assert "cond" in {eqn.primitive.name for eqn in batched.jaxpr.eqns}


def test_update_and_compute_matches_update_then_solve(
    solver: splx.SparseLinearSolver,
) -> None:
    """`update_and_compute` returns the solution for the new operator and a state that
    solves that operator again."""
    first, second = _shared_pattern_operators()
    state = solver.init(first, {})
    solution, result, _, updated = solver.update_and_compute(
        state, second, RIGHT_HAND_SIDE, {}
    )
    again = lx.linear_solve(second, RIGHT_HAND_SIDE, solver=solver, state=updated).value
    updated.release()

    new_expected = jnp.linalg.solve(2.0 * SQUARE_MATRIX, RIGHT_HAND_SIDE)
    assert result == lx.RESULTS.successful
    assert jnp.allclose(solution, new_expected, atol=1e-5)
    assert jnp.allclose(again, new_expected, atol=1e-5)
