"""Tests for the linear solve handlers in
`splineax.transform.primitives._linear_solve`."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import lineax as lx
import numpy as np
import pytest
from jax import make_jaxpr
from jax.experimental.sparse import BCOO

import splineax as splx
from tests.conftest import SparseSolverCase
from tests.unit.solvers.jacobi_solver import UntrackedJacobiSolver
from tests.unit.transform.conftest import (
    DENSE_MATRIX,
    count_primitive,
    create_first_right_hand_side,
    create_matrix,
    create_second_right_hand_side,
    create_sparse_data,
    create_sparse_indices,
    create_two_solve_function,
)

pytestmark = pytest.mark.usefixtures("enable_x64")


@pytest.mark.cpu_only
def test_reuses_factorization_across_solves() -> None:
    """Two solves with one pattern give one analysis in the pruned jaxpr."""
    tag = splx.create_sparsity_pattern_tag(BCOO.fromdense(create_matrix()))
    fn = create_two_solve_function(tag)
    run = splx.thread_solver_state(fn)
    b1, b2 = create_first_right_hand_side(), create_second_right_hand_side()
    threaded = make_jaxpr(lambda d: run(d, b1, b2))(create_sparse_data())
    plain = make_jaxpr(lambda d: fn(d, b1, b2))(create_sparse_data())
    assert count_primitive(plain.jaxpr, "analyze") == 2
    assert count_primitive(threaded.jaxpr, "analyze") == 1


@pytest.mark.cpu_only
def test_returned_solution_state_is_the_threaded_state() -> None:
    """A function that returns the full `Solution`s still analyzes once. Each `Solution`
    carries the threaded state its solve used, so the `init` `lineax` ran is dead and
    pruned."""
    tag = splx.create_sparsity_pattern_tag(BCOO.fromdense(create_matrix()))
    indices = create_sparse_indices()
    solver = splx.KLU()

    def fn(data: jax.Array, b1: jax.Array, b2: jax.Array):
        operator = splx.BCOOLinearOperator(
            BCOO((data, indices), shape=(3, 3)), tags=tag
        )
        return (
            lx.linear_solve(operator, b1, solver),
            lx.linear_solve(operator, b2, solver),
        )

    run = splx.thread_solver_state(fn)
    b1, b2 = create_first_right_hand_side(), create_second_right_hand_side()
    threaded = make_jaxpr(lambda d: run(d, b1, b2))(create_sparse_data())
    assert count_primitive(threaded.jaxpr, "analyze") == 1
    solution1, solution2 = run(create_sparse_data(), b1, b2)
    expected1, expected2 = fn(create_sparse_data(), b1, b2)
    assert jnp.allclose(solution1.value, expected1.value, atol=1e-8)
    assert jnp.allclose(solution2.value, expected2.value, atol=1e-8)


@pytest.mark.cpu_only
def test_filter_primitive_round_trip() -> None:
    """Reconstructing and rebinding a `linear_solve_p` equation reproduces the solve, so
    a change in equinox's private encoding is caught here."""
    from lineax._solve import linear_solve_p

    from splineax.transform._equations import reconstruct_solve_arguments
    from splineax.transform._interpreter import StateThreadingInterpreter
    from splineax.transform._solver_state import NoSolverState, ThreadedSolverState

    indices = create_sparse_indices()

    def solve(data, b):
        op = splx.BCOOLinearOperator(BCOO((data, indices), shape=(3, 3)))
        return lx.linear_solve(op, b, splx.KLU()).value

    closed = make_jaxpr(solve)(create_sparse_data(), create_first_right_hand_side())

    # Running the interpreter reconstructs and rebinds the solve, so a matching output
    # is the round-trip through equinox's encoding.
    interpreter = StateThreadingInterpreter(
        ThreadedSolverState(lambda _: False, NoSolverState())
    )
    outputs = interpreter.interpret(
        closed.jaxpr,
        closed.consts,
        [create_sparse_data(), create_first_right_hand_side()],
    )
    assert jnp.allclose(
        outputs[0],
        solve(create_sparse_data(), create_first_right_hand_side()),
        atol=1e-8,
    )

    # The reconstruction also recovers the solver, which is static, from a solve
    # equation.
    solve_eqns = [
        eqn
        for eqn in closed.jaxpr.eqns[0].params["jaxpr"].jaxpr.eqns
        if eqn.primitive is linear_solve_p
    ]
    _, _, _, _, solver, _ = reconstruct_solve_arguments(
        solve_eqns[0], [None] * len(solve_eqns[0].invars)
    )
    assert isinstance(solver, splx.KLU)


def test_threads_a_solve_that_vmap_batched(sparse_solver: SparseSolverCase) -> None:
    """A solve with a batched vector uses the factorization of an earlier solve.

    Under `jax.vmap` the solve is a batched form of `linear_solve_p`. The transform runs
    it against the threaded state, so the function analyzes one time.
    """
    tag = splx.create_sparsity_pattern_tag(BCOO.fromdense(create_matrix()))
    solver = sparse_solver.make_solver()
    indices = create_sparse_indices()

    def function(data: jax.Array, vectors: jax.Array) -> tuple[jax.Array, jax.Array]:
        operator = splx.BCOOLinearOperator(
            BCOO((data, indices), shape=(3, 3)), tags=tag
        )
        first = lx.linear_solve(operator, vectors[0], solver).value
        batched = jax.vmap(
            lambda vector: lx.linear_solve(operator, vector, solver).value
        )
        return first, batched(vectors)

    vectors = jnp.stack(
        [
            create_first_right_hand_side(),
            create_second_right_hand_side(),
            2.0 * create_first_right_hand_side(),
        ]
    )
    run = splx.thread_solver_state(function)
    profile = splx.create_solve_profile()
    with profile:
        threaded = jax.block_until_ready(run(create_sparse_data(), vectors))
    expected = function(create_sparse_data(), vectors)
    assert jnp.allclose(threaded[0], expected[0], atol=1e-8)
    assert jnp.allclose(threaded[1], expected[1], atol=1e-8)
    generic_operations = [
        record.operation for record in profile.records if record.solver is None
    ]
    assert generic_operations.count("init") == 1
    assert generic_operations.count("compute") == 2


@pytest.mark.cpu_only
def test_explicit_state_is_replaced_for_a_matched_solve() -> None:
    """A `state=` the function passes to `lineax.linear_solve` is discarded for a
    threaded solve, and the transform substitutes its own state built from the operator.

    The function seeds a stale state factored from matrix `a`, then solves matrix `b`.
    The untransformed run reuses that stale factorization and returns `a`'s solution.
    The transform ignores the stale state, updates to `b`, and returns `b`'s solution.
    """
    indices = create_sparse_indices()
    tag = splx.create_sparsity_pattern_tag(BCOO.fromdense(create_matrix()))
    data_a = create_sparse_data()
    data_b = 2.0 * data_a
    matrix_a = np.asarray(DENSE_MATRIX)
    matrix_b = 2.0 * matrix_a
    solution_a = np.linalg.solve(matrix_a, np.asarray(create_first_right_hand_side()))
    solution_b = np.linalg.solve(matrix_b, np.asarray(create_first_right_hand_side()))

    def fn(data_a, data_b, b):
        solver = splx.KLU()
        operator_a = splx.BCOOLinearOperator(
            BCOO((data_a, indices), shape=(3, 3)), tags=tag
        )
        operator_b = splx.BCOOLinearOperator(
            BCOO((data_b, indices), shape=(3, 3)), tags=tag
        )
        stale = solver.init(operator_a)
        return lx.linear_solve(operator_b, b, solver, state=stale).value

    plain = fn(data_a, data_b, create_first_right_hand_side())
    transformed = splx.thread_solver_state(fn)(
        data_a, data_b, create_first_right_hand_side()
    )
    assert jnp.allclose(plain, solution_a, atol=1e-8)
    assert jnp.allclose(transformed, solution_b, atol=1e-8)


def test_explicit_state_survives_an_unthreaded_solve() -> None:
    """A `state=` on a solve the filter skips passes through untouched, so the transform
    leaves a stale dense factorization in place and returns the same as the plain run.

    This is the counterpart to a threaded solve, where the same stale state is
    discarded.
    """
    matrix_a = np.asarray(DENSE_MATRIX)
    matrix_b = 2.0 * matrix_a
    solution_a = np.linalg.solve(matrix_a, np.asarray(create_first_right_hand_side()))

    def fn(matrix_a, matrix_b, b):
        stale = lx.LU().init(lx.MatrixLinearOperator(matrix_a), {})
        return lx.linear_solve(
            lx.MatrixLinearOperator(matrix_b), b, lx.LU(), state=stale
        ).value

    plain = fn(matrix_a, matrix_b, create_first_right_hand_side())
    transformed = splx.thread_solver_state(fn)(
        matrix_a, matrix_b, create_first_right_hand_side()
    )
    assert jnp.allclose(transformed, plain, atol=1e-8)
    assert jnp.allclose(transformed, solution_a, atol=1e-8)


@pytest.mark.cpu_only
def test_gradient_with_respect_to_the_matrix_matches_the_plain_function() -> None:
    """The gradient with respect to the matrix values matches the untransformed
    function, when the operator of the solve depends on the tangent."""
    tag = splx.create_sparsity_pattern_tag(BCOO.fromdense(create_matrix()))
    indices = create_sparse_indices()

    def function(data: jax.Array, right_hand_side: jax.Array) -> jax.Array:
        operator = splx.BCOOLinearOperator(
            BCOO((data, indices), shape=(3, 3)), tags=tag
        )
        return lx.linear_solve(operator, right_hand_side, splx.KLU()).value

    def fn(data: jax.Array, right_hand_side: jax.Array) -> jax.Array:
        return function(data, right_hand_side) + function(1.1 * data, right_hand_side)

    run = splx.thread_solver_state(fn)
    data, right_hand_side = create_sparse_data(), create_first_right_hand_side()
    assert jnp.allclose(
        jax.grad(lambda d: jnp.sum(run(d, right_hand_side)))(data),
        jax.grad(lambda d: jnp.sum(fn(d, right_hand_side)))(data),
        atol=1e-8,
    )


@pytest.mark.cpu_only
def test_gradient_with_respect_to_the_vector_without_a_prior_solve() -> None:
    """A first solve with no prior state gives the gradient with respect to its vector,
    matching the untransformed function."""
    tag = splx.create_sparsity_pattern_tag(BCOO.fromdense(create_matrix()))
    indices = create_sparse_indices()

    def fn(data: jax.Array, right_hand_side: jax.Array) -> jax.Array:
        operator = splx.BCOOLinearOperator(
            BCOO((data, indices), shape=(3, 3)), tags=tag
        )
        return lx.linear_solve(operator, right_hand_side, splx.KLU()).value

    run = splx.thread_solver_state(fn)
    data, right_hand_side = create_sparse_data(), create_first_right_hand_side()
    assert jnp.allclose(
        jax.grad(lambda b: jnp.sum(run(data, b)))(right_hand_side),
        jax.grad(lambda b: jnp.sum(fn(data, b)))(right_hand_side),
        atol=1e-8,
    )


@pytest.mark.cpu_only
def test_batched_operator_runs_unthreaded_after_a_prior_solve() -> None:
    """A solve that `jax.vmap` batches over the operator runs as it was written, so the
    result matches the untransformed function after a prior solve."""
    tag = splx.create_sparsity_pattern_tag(BCOO.fromdense(create_matrix()))
    indices = create_sparse_indices()

    def function(data_batch: jax.Array, vector: jax.Array):
        def solve_one(data: jax.Array) -> jax.Array:
            operator = splx.BCOOLinearOperator(
                BCOO((data, indices), shape=(3, 3)), tags=tag
            )
            return lx.linear_solve(operator, vector, splx.KLU()).value

        first = solve_one(data_batch[0])
        return first, jax.vmap(solve_one)(data_batch)

    data_batch = jnp.stack([create_sparse_data(), 2.0 * create_sparse_data()])
    run = splx.thread_solver_state(function)
    threaded = run(data_batch, create_first_right_hand_side())
    expected = function(data_batch, create_first_right_hand_side())
    assert jnp.allclose(threaded[0], expected[0], atol=1e-8)
    assert jnp.allclose(threaded[1], expected[1], atol=1e-8)


@pytest.mark.cpu_only
def test_custom_jvp_tangent_solve_without_a_prior_state_threads() -> None:
    """A tangent solve in a `custom_jvp` rule, run before any solve in the rule, matches
    the untransformed function when the state does not exist yet."""
    tag = splx.create_sparsity_pattern_tag(BCOO.fromdense(create_matrix()))
    indices = create_sparse_indices()

    def operator_of(data: jax.Array) -> splx.BCOOLinearOperator:
        return splx.BCOOLinearOperator(BCOO((data, indices), shape=(3, 3)), tags=tag)

    @jax.custom_jvp
    def solve(data: jax.Array, right_hand_side: jax.Array) -> jax.Array:
        return lx.linear_solve(operator_of(data), right_hand_side, splx.KLU()).value

    @solve.defjvp
    def solve_jvp(primals, tangents):
        data, right_hand_side = primals
        _, right_hand_side_tangent = tangents
        solution_tangent = lx.linear_solve(
            operator_of(data), right_hand_side_tangent, splx.KLU()
        ).value
        solution = lx.linear_solve(operator_of(data), right_hand_side, splx.KLU()).value
        return solution, solution_tangent

    run = splx.thread_solver_state(solve)
    data, right_hand_side = create_sparse_data(), create_first_right_hand_side()
    assert jnp.allclose(
        jax.jvp(run, (data, right_hand_side), (jnp.zeros_like(data), right_hand_side))[
            1
        ],
        jax.jvp(
            solve, (data, right_hand_side), (jnp.zeros_like(data), right_hand_side)
        )[1],
        atol=1e-8,
    )


@pytest.mark.cpu_only
def test_custom_jvp_tangent_solve_with_a_tangent_operator_keeps_the_state() -> None:
    """A tangent solve whose operator depends on a tangent, run after a prior solve in
    the same rule, gives the value of the untransformed function."""
    tag = splx.create_sparsity_pattern_tag(BCOO.fromdense(create_matrix()))
    indices = create_sparse_indices()

    def operator_of(data: jax.Array) -> splx.BCOOLinearOperator:
        return splx.BCOOLinearOperator(BCOO((data, indices), shape=(3, 3)), tags=tag)

    @jax.custom_jvp
    def solve(data: jax.Array, right_hand_side: jax.Array) -> jax.Array:
        return lx.linear_solve(operator_of(data), right_hand_side, splx.KLU()).value

    @solve.defjvp
    def solve_jvp(primals, tangents):
        data, right_hand_side = primals
        data_tangent, right_hand_side_tangent = tangents
        solution = lx.linear_solve(operator_of(data), right_hand_side, splx.KLU()).value
        # Adding a zero multiple of the tangent keeps the operator dependent on it.
        solution_tangent = lx.linear_solve(
            operator_of(data + 0.0 * data_tangent),
            right_hand_side_tangent,
            splx.KLU(),
        ).value
        return solution, solution_tangent

    def fn(data: jax.Array, right_hand_side: jax.Array) -> jax.Array:
        return solve(data, right_hand_side) + solve(1.1 * data, right_hand_side)

    run = splx.thread_solver_state(fn)
    data, right_hand_side = create_sparse_data(), create_first_right_hand_side()
    assert jnp.allclose(
        jax.grad(lambda b: jnp.sum(run(data, b)))(right_hand_side),
        jax.grad(lambda b: jnp.sum(fn(data, b)))(right_hand_side),
        atol=1e-8,
    )


def test_batched_solve_threads_a_state_without_solution_tracking() -> None:
    """A batched solve threads a solver state that has no `track` method unchanged, and
    the result matches the plain function."""
    matrix = jnp.diag(jnp.array([2.0, 4.0, 5.0]))

    def function(matrix: jax.Array, vectors: jax.Array) -> tuple[jax.Array, jax.Array]:
        operator = lx.MatrixLinearOperator(matrix)
        first = lx.linear_solve(operator, vectors[0], UntrackedJacobiSolver()).value
        batched = jax.vmap(
            lambda vector: (
                lx.linear_solve(operator, vector, UntrackedJacobiSolver()).value
            )
        )
        return first, batched(vectors)

    vectors = jnp.arange(6.0).reshape(2, 3)
    threaded = splx.thread_solver_state(function)(matrix, vectors)
    expected = function(matrix, vectors)
    assert jnp.allclose(threaded[0], expected[0])
    assert jnp.allclose(threaded[1], expected[1])
