"""Tests for the handlers in `splineax._transform.primitives._linear_solve`."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import lineax as lx
import numpy as np
import pytest
from jax import make_jaxpr
from jax.experimental.sparse import BCOO
from jax.extend.core import JaxprEqn

import splineax as splx
from splineax._transform import thread_solver_state
from splineax._transform._environment import JaxprEnvironment
from splineax._transform._equations import JaxprArgs, JaxprReturn, SolveArguments
from splineax._transform._solver_state import ThreadedSolverState
from splineax._transform.primitives._linear_solve import (
    thread_batched_linear_solve,
    thread_linear_solve,
)

from ....conftest import SparseSolverCase
from ..._solvers.jacobi_solver import UntrackedJacobiSolver
from ..conftest import (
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
def test_interpreter_calls_thread_linear_solve_for_each_selected_solve(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The interpreter calls `thread_linear_solve` for each selected solve.

    This test solves two times, so the handler is called two times. The output of the
    transformed function matches the plain function with a tolerance of 1e-8.
    """
    calls: list[JaxprEqn] = []

    def recording_handler(
        threaded_state: ThreadedSolverState,
        eqn: JaxprEqn,
        arguments: SolveArguments,
        environment: JaxprEnvironment,
        depends_on_tangent: bool = False,
        operator_depends_on_tangent: bool = False,
    ) -> JaxprReturn:
        calls.append(eqn)
        return thread_linear_solve(
            threaded_state,
            eqn,
            arguments,
            environment,
            depends_on_tangent,
            operator_depends_on_tangent,
        )

    monkeypatch.setattr(
        "splineax._transform._interpreter.thread_linear_solve", recording_handler
    )
    tag = splx.create_sparsity_pattern_tag(BCOO.fromdense(create_matrix()))
    fn = create_two_solve_function(tag)
    b1, b2 = create_first_right_hand_side(), create_second_right_hand_side()
    got = thread_solver_state(fn)(create_sparse_data(), b1, b2)
    expected = fn(create_sparse_data(), b1, b2)
    assert len(calls) == 2
    assert jnp.allclose(got[0], expected[0], atol=1e-8)
    assert jnp.allclose(got[1], expected[1], atol=1e-8)


@pytest.mark.cpu_only
def test_interpreter_calls_thread_batched_linear_solve_for_a_batched_vector(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The interpreter calls `thread_batched_linear_solve` for a batched vector.

    The interpreter calls the handler for a solve with a batched vector. The handler
    returns values, because an earlier solve created the solver state and only the
    vector is batched. The test records one call. The batched output matches the plain
    function.
    """
    results: list[JaxprReturn | None] = []

    def recording_handler(
        threaded_state: ThreadedSolverState,
        eqn: JaxprEqn,
        solve_eqn: JaxprEqn,
        operands: JaxprArgs,
        environment: JaxprEnvironment,
    ) -> JaxprReturn | None:
        result = thread_batched_linear_solve(
            threaded_state, eqn, solve_eqn, operands, environment
        )
        results.append(result)
        return result

    monkeypatch.setattr(
        "splineax._transform._interpreter.thread_batched_linear_solve",
        recording_handler,
    )
    tag = splx.create_sparsity_pattern_tag(BCOO.fromdense(create_matrix()))
    indices = create_sparse_indices()

    def function(data: jax.Array, vectors: jax.Array) -> tuple[jax.Array, jax.Array]:
        operator = splx.BCOOLinearOperator(
            BCOO((data, indices), shape=(3, 3)), tags=tag
        )
        first = lx.linear_solve(operator, vectors[0], splx.KLU()).value
        batched = jax.vmap(
            lambda vector: lx.linear_solve(operator, vector, splx.KLU()).value
        )
        return first, batched(vectors)

    vectors = jnp.stack(
        [create_first_right_hand_side(), create_second_right_hand_side()]
    )
    got = thread_solver_state(function)(create_sparse_data(), vectors)
    expected = function(create_sparse_data(), vectors)
    assert len(results) == 1
    assert results[0] is not None
    assert jnp.allclose(got[1], expected[1], atol=1e-8)


@pytest.mark.cpu_only
def test_reuses_factorization_across_solves() -> None:
    """Two solves with one pattern share one analysis.

    The pruned jaxpr of the transformed function has one `analyze` equation. The jaxpr
    of the plain function has two.
    """
    tag = splx.create_sparsity_pattern_tag(BCOO.fromdense(create_matrix()))
    fn = create_two_solve_function(tag)
    run = thread_solver_state(fn)
    b1, b2 = create_first_right_hand_side(), create_second_right_hand_side()
    threaded = make_jaxpr(lambda d: run(d, b1, b2))(create_sparse_data())
    plain = make_jaxpr(lambda d: fn(d, b1, b2))(create_sparse_data())
    assert count_primitive(plain.jaxpr, "analyze") == 2
    assert count_primitive(threaded.jaxpr, "analyze") == 1


@pytest.mark.cpu_only
def test_returned_solution_state_is_the_threaded_state() -> None:
    """A function that returns full solutions still analyzes once.

    Each `lineax.Solution` that the function returns carries the threaded state that its
    solve used. The `init` that `lineax` ran is dead and pruned, so the transformed
    jaxpr has one `analyze` equation. The values of both solutions match the plain
    function.
    """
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

    run = thread_solver_state(fn)
    b1, b2 = create_first_right_hand_side(), create_second_right_hand_side()
    threaded = make_jaxpr(lambda d: run(d, b1, b2))(create_sparse_data())
    assert count_primitive(threaded.jaxpr, "analyze") == 1
    solution1, solution2 = run(create_sparse_data(), b1, b2)
    expected1, expected2 = fn(create_sparse_data(), b1, b2)
    assert jnp.allclose(solution1.value, expected1.value, atol=1e-8)
    assert jnp.allclose(solution2.value, expected2.value, atol=1e-8)


def test_threads_a_solve_that_vmap_batched(sparse_solver: SparseSolverCase) -> None:
    """A batched solve uses the factorization of an earlier solve.

    A solve with a batched vector uses the factorization of an earlier solve. Under
    `jax.vmap` the solve is a batched form of `linear_solve_p`. The transform runs it
    against the threaded state, so the transformed function analyzes one time. Among the
    records without a solver name, `init` appears once and `compute` appears twice. The
    output matches the plain function.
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
    run = thread_solver_state(function)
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
    """The transform replaces an explicit state of a matched solve.

    The transform replaces the `state` argument of a threaded solve. The traced function
    seeds a stale state that is factored from the first matrix, and then solves the
    second matrix. The untransformed run reuses the stale factorization and returns the
    solution of the first matrix. The transform builds its own state from the operator
    and ignores the stale state. It updates the state to the second matrix and returns
    the solution of the second matrix.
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
    transformed = thread_solver_state(fn)(
        data_a, data_b, create_first_right_hand_side()
    )
    assert jnp.allclose(plain, solution_a, atol=1e-8)
    assert jnp.allclose(transformed, solution_b, atol=1e-8)


def test_explicit_state_survives_an_unthreaded_solve() -> None:
    """An explicit state of an unthreaded solve passes through.

    A `state` argument on a solve that the filter skips passes through untouched. The
    transform leaves a stale dense factorization in place, and the result matches the
    plain run and the solution of the first matrix. A threaded solve is the counterpart,
    because it discards the same stale state.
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
    transformed = thread_solver_state(fn)(
        matrix_a, matrix_b, create_first_right_hand_side()
    )
    assert jnp.allclose(transformed, plain, atol=1e-8)
    assert jnp.allclose(transformed, solution_a, atol=1e-8)


@pytest.mark.cpu_only
def test_gradient_with_respect_to_the_matrix_matches_the_plain_function() -> None:
    """The gradient with respect to the matrix matches the plain function.

    Two `KLU` solves use operators with the matrix values `data` and `1.1 * data`. The
    operator of each solve depends on the tangent. The gradient with respect to the
    matrix values of the transformed function matches the plain function.
    """
    tag = splx.create_sparsity_pattern_tag(BCOO.fromdense(create_matrix()))
    indices = create_sparse_indices()

    def function(data: jax.Array, right_hand_side: jax.Array) -> jax.Array:
        operator = splx.BCOOLinearOperator(
            BCOO((data, indices), shape=(3, 3)), tags=tag
        )
        return lx.linear_solve(operator, right_hand_side, splx.KLU()).value

    def fn(data: jax.Array, right_hand_side: jax.Array) -> jax.Array:
        return function(data, right_hand_side) + function(1.1 * data, right_hand_side)

    run = thread_solver_state(fn)
    data, right_hand_side = create_sparse_data(), create_first_right_hand_side()
    assert jnp.allclose(
        jax.grad(lambda d: jnp.sum(run(d, right_hand_side)))(data),
        jax.grad(lambda d: jnp.sum(fn(d, right_hand_side)))(data),
        atol=1e-8,
    )


@pytest.mark.cpu_only
def test_gradient_with_respect_to_the_vector_without_a_prior_solve() -> None:
    """The first solve gives the gradient with respect to its vector.

    A function has one `KLU` solve and no prior solve, so no solver state exists before
    it. The gradient with respect to the right-hand side of the transformed function
    matches the plain function.
    """
    tag = splx.create_sparsity_pattern_tag(BCOO.fromdense(create_matrix()))
    indices = create_sparse_indices()

    def fn(data: jax.Array, right_hand_side: jax.Array) -> jax.Array:
        operator = splx.BCOOLinearOperator(
            BCOO((data, indices), shape=(3, 3)), tags=tag
        )
        return lx.linear_solve(operator, right_hand_side, splx.KLU()).value

    run = thread_solver_state(fn)
    data, right_hand_side = create_sparse_data(), create_first_right_hand_side()
    assert jnp.allclose(
        jax.grad(lambda b: jnp.sum(run(data, b)))(right_hand_side),
        jax.grad(lambda b: jnp.sum(fn(data, b)))(right_hand_side),
        atol=1e-8,
    )


@pytest.mark.cpu_only
def test_batched_operator_runs_unthreaded_after_a_prior_solve() -> None:
    """A solve with a batched operator runs as written.

    A function solves once, and then solves again under `jax.vmap` with a batch of
    operators. The `vmap` batches the operator of the second solve, so the transform
    does not thread a state through it. Both results match the plain function.
    """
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
    run = thread_solver_state(function)
    threaded = run(data_batch, create_first_right_hand_side())
    expected = function(data_batch, create_first_right_hand_side())
    assert jnp.allclose(threaded[0], expected[0], atol=1e-8)
    assert jnp.allclose(threaded[1], expected[1], atol=1e-8)


@pytest.mark.cpu_only
def test_custom_jvp_tangent_solve_without_a_prior_state_threads() -> None:
    """A tangent solve without a prior state is threaded.

    A `custom_jvp` rule solves for the tangent before any other solve in the rule, so
    the state does not exist yet. The tangent from the transformed function matches the
    tangent from the plain function.
    """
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

    run = thread_solver_state(solve)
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
    """A tangent solve with a tangent operator keeps the state.

    A `custom_jvp` rule solves for the primal first. Then it solves for the tangent with
    an operator that depends on the tangent of the matrix. The gradient with respect to
    the right-hand side of the transformed function matches the plain function.
    """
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

    run = thread_solver_state(fn)
    data, right_hand_side = create_sparse_data(), create_first_right_hand_side()
    assert jnp.allclose(
        jax.grad(lambda b: jnp.sum(run(data, b)))(right_hand_side),
        jax.grad(lambda b: jnp.sum(fn(data, b)))(right_hand_side),
        atol=1e-8,
    )


def test_batched_solve_threads_a_state_without_solution_tracking() -> None:
    """A batched solve threads a state that has no `track` method.

    The solver is an `UntrackedJacobiSolver`, whose state has no `track` method. The
    function solves once and then solves under `jax.vmap` over the vectors. Both results
    from the transformed function match the plain function.
    """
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
    threaded = thread_solver_state(function)(matrix, vectors)
    expected = function(matrix, vectors)
    assert jnp.allclose(threaded[0], expected[0])
    assert jnp.allclose(threaded[1], expected[1])
