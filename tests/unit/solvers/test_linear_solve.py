"""Tests for `linear_solve` in `splineax.solvers._linear_solve`.

Most tests run for each solver of the `solver` fixture and each operator format of the
`make_operator` fixture. A dense solve is the reference."""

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
import splineax.solvers._linear_solve as _linear_solve_module
from splineax import (
    BCOOLinearOperator,
    BCSRLinearOperator,
    Pardiso,
    PerformanceWarning,
    create_sparsity_coloring_tag,
)
from splineax.solvers._protocols import SolutionTrackingSolverState, StatefulSolver
from splineax.solvers._tangents import create_symbolic_zero_tangents, has_tangent
from tests.unit.conftest import (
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
from tests.unit.solvers.conftest import EXPECTED_SOLUTION
from tests.unit.solvers.jacobi_solver import UntrackedJacobiSolver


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


def test_solve_matches_numpy(
    make_operator: OperatorFactory, solver: lx.AbstractLinearSolver
) -> None:
    """The core proof that the solver works for both operator formats: the solution must
    match `numpy.linalg.solve` against the dense reference matrix."""
    operator = make_operator(SQUARE_MATRIX)
    solution = lx.linear_solve(operator, RIGHT_HAND_SIDE, solver=solver).value
    expected = jnp.linalg.solve(np.asarray(SQUARE_MATRIX), np.asarray(RIGHT_HAND_SIDE))
    assert jnp.allclose(solution, expected, atol=1e-5)


def test_explicit_zeros_in_the_pattern_solve_correctly(
    solver: lx.AbstractLinearSolver,
) -> None:
    """A pattern entry with the value zero gives the same solution as no entry."""
    size = 5
    dense = 4.0 * np.eye(size) + np.eye(size, k=1)
    # The subdiagonal is in the pattern, with explicit zero values.
    rows = np.concatenate([np.arange(size), np.arange(size - 1), np.arange(1, size)])
    columns = np.concatenate([np.arange(size), np.arange(1, size), np.arange(size - 1)])
    values = np.concatenate([np.full(size, 4.0), np.ones(size - 1), np.zeros(size - 1)])
    matrix = BCOO(
        (jnp.asarray(values), jnp.stack([rows, columns], axis=1)), shape=(size, size)
    )
    vector = jnp.arange(1.0, size + 1.0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", PerformanceWarning)
        solution = lx.linear_solve(BCOOLinearOperator(matrix), vector, solver)
    np.testing.assert_allclose(solution.value, np.linalg.solve(dense, vector))


def test_solve_matches_dense_lu(
    make_operator: OperatorFactory, solver: lx.AbstractLinearSolver
) -> None:
    """Cross-check against Lineax's own dense `LU` path on the same operator, so that
    any discrepancy is attributable to the solver rather than to the reference."""
    operator = make_operator(SQUARE_MATRIX)
    sparse_solution = lx.linear_solve(operator, RIGHT_HAND_SIDE, solver=solver).value
    lu_solution = lx.linear_solve(operator, RIGHT_HAND_SIDE, solver=lx.LU()).value
    assert jnp.allclose(sparse_solution, lu_solution, atol=1e-5)


def test_result_is_successful(
    make_operator: OperatorFactory, solver: lx.AbstractLinearSolver
) -> None:
    """A well-posed solve must report `RESULTS.successful`, confirming `compute` reports
    success (and that the no-throw path returns a usable solution)."""
    operator = make_operator(SQUARE_MATRIX)
    solution = lx.linear_solve(operator, RIGHT_HAND_SIDE, solver=solver)
    assert solution.result == lx.RESULTS.successful


def test_reuses_state_across_vectors(
    make_operator: OperatorFactory, solver: lx.AbstractLinearSolver
) -> None:
    """`init` reads only the operator, and `compute` solves for a vector. One `state`
    gives correct solutions for more than one right-hand side."""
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
    make_operator: OperatorFactory, solver: lx.AbstractLinearSolver
) -> None:
    """The solution of a complex system matches `numpy.linalg.solve`.

    The test runs the `complex128` path of each backend."""
    if isinstance(solver, Pardiso):
        pytest.skip(
            "`pardiso_mkl_jax` does not support complex matrices yet. "
            "`AutoSparseLinearSolver` selects `KLU` for this case, see "
            "`test_auto_falls_back_to_klu_for_complex_when_pardiso_chosen`."
        )
    operator = make_operator(COMPLEX_MATRIX)
    solution = lx.linear_solve(operator, COMPLEX_RIGHT_HAND_SIDE, solver=solver).value
    expected = jnp.linalg.solve(
        np.asarray(COMPLEX_MATRIX), np.asarray(COMPLEX_RIGHT_HAND_SIDE)
    )
    assert jnp.allclose(solution, expected, atol=1e-5)


def test_non_square_raises(
    make_operator: OperatorFactory, solver: lx.AbstractLinearSolver
) -> None:
    """Both solvers only handle square systems, so initializing on a non-square operator
    must fail loudly rather than producing nonsense."""
    operator = make_operator(WIDE_MATRIX)
    with pytest.raises(ValueError):
        solver.init(operator, options={})


@pytest.mark.parametrize("fmt", ["bcoo", "bcsr"])
def test_solve_with_unsorted_indices(fmt: str, solver: lx.AbstractLinearSolver) -> None:
    """A coalesced but *unsorted* operator (in either format) must still solve
    correctly: `Spsolve` canonicalizes the index order in `init`, while `KLU` is
    order-agnostic."""
    unsorted_bcoo = _unsorted_bcoo(SQUARE_MATRIX)
    if fmt == "bcoo":
        operator = BCOOLinearOperator(unsorted_bcoo)
    else:
        # `BCSR.from_bcoo` sorts, so build an unsorted `BCSR` by reversing the column
        # order *within each row* of the sorted one (preserving `indptr`, hence the same
        # matrix, but with non-ascending column indices inside each row).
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
    expected = jnp.linalg.solve(np.asarray(SQUARE_MATRIX), np.asarray(RIGHT_HAND_SIDE))
    assert jnp.allclose(solution, expected, atol=1e-5)


def test_solve_under_jit(
    make_operator: OperatorFactory, solver: lx.AbstractLinearSolver
) -> None:
    """The solve must be traceable: wrapping it in `jax.jit` (so the backend runs inside
    a compiled computation) must still give the right answer."""
    operator = make_operator(SQUARE_MATRIX)

    @jax.jit
    def solve(b: jax.Array) -> jax.Array:
        return lx.linear_solve(operator, b, solver=solver).value

    expected = jnp.linalg.solve(np.asarray(SQUARE_MATRIX), np.asarray(RIGHT_HAND_SIDE))
    assert jnp.allclose(solve(RIGHT_HAND_SIDE), expected, atol=1e-5)


def test_solve_under_vmap(
    make_operator: OperatorFactory, solver: lx.AbstractLinearSolver
) -> None:
    """`jax.vmap` over a stack of right-hand sides solves each one.

    The test runs the batching rule of each backend, for example the sequential rule of
    `Spsolve` and the native rule of `klujax`."""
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
    make_operator: OperatorFactory, solver: lx.AbstractLinearSolver
) -> None:
    """Forward- and reverse-mode AD through the solve w.r.t. the right-hand side must
    yield the analytic Jacobian `d/db (A^-1 b) = A^-1`. The reverse path additionally
    exercises the solver's `transpose` method (used by Lineax's backward pass)."""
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
def test_differentiable_wrt_matrix(fmt: str, solver: lx.AbstractLinearSolver) -> None:
    """The derivative with respect to the matrix entries matches the dense `lx.LU`
    solve.

    The operator is built from a `data` vector with a fixed sparsity pattern, so the
    Jacobian goes through the sparse solve. The test checks `jax.jacfwd` and
    `jax.jacrev`."""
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
    assert jnp.allclose(jax.jacfwd(solve_sparse)(data0), reference_jacobian, atol=1e-5)
    assert jnp.allclose(jax.jacrev(solve_sparse)(data0), reference_jacobian, atol=1e-5)


def test_linear_solve_returns_solution_and_state(
    make_operator: OperatorFactory, solver: splx.SparseLinearSolver
) -> None:
    """`splineax.linear_solve` returns a `(solution, state)` tuple that solves
    correctly, building a fresh state through `init` when none is passed."""
    operator = make_operator(SQUARE_MATRIX)
    solution, state = splx.linear_solve(operator, RIGHT_HAND_SIDE, solver)
    state.release()
    assert jnp.allclose(solution.value, EXPECTED_SOLUTION, atol=1e-5)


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
    """The state passed into `splineax.linear_solve` comes back as the same type, so it
    can be threaded straight into the next call (asserted at type-check time by a
    `TypeVar`)."""
    operator = make_operator(SQUARE_MATRIX)
    _, state = splx.linear_solve(operator, RIGHT_HAND_SIDE, solver)
    first_type = type(state)
    _, state = splx.linear_solve(operator, RIGHT_HAND_SIDE, solver, state=state)
    assert type(state) is first_type
    state.release()


def test_init_update_solve(
    make_operator: OperatorFactory, solver: splx.SparseLinearSolver
) -> None:
    """A state from `init_symbolic` and `update` solves in `lineax.linear_solve`."""
    operator = make_operator(SQUARE_MATRIX)
    state = solver.init(operator, {})
    state = solver.update(state, operator)
    solution = lx.linear_solve(
        operator, RIGHT_HAND_SIDE, solver=solver, state=state
    ).value
    state.release()
    assert jnp.allclose(solution, EXPECTED_SOLUTION, atol=1e-5)


def test_init_symbolic_then_update_solves(
    make_operator: OperatorFactory, solver: splx.SparseLinearSolver
) -> None:
    """`init_symbolic` makes a state from only a sparsity pattern. After `update` with
    the values of the operator, the solve is correct."""
    operator = make_operator(SQUARE_MATRIX)
    state = solver.init_symbolic(BCOO.fromdense(SQUARE_MATRIX))
    state = solver.update(state, operator)
    solution = lx.linear_solve(
        operator, RIGHT_HAND_SIDE, solver=solver, state=state
    ).value
    state.release()
    assert jnp.allclose(solution, EXPECTED_SOLUTION, atol=1e-5)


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
    assert jnp.allclose(solution, EXPECTED_SOLUTION, atol=1e-5)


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
    assert jnp.allclose(solution, EXPECTED_SOLUTION, atol=1e-5)


def test_release_ordered_in_while_loop(solver: splx.SparseLinearSolver) -> None:
    """Solving repeatedly against one state inside a `lax.fori_loop`, then releasing
    after the loop, must give the right accumulated answer, so the release is ordered
    after every iteration's solve."""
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
    assert jnp.allclose(total, iterations * EXPECTED_SOLUTION, atol=1e-5)


def test_sparsity_tag_reuse_solves_new_values(
    solver: splx.SparseLinearSolver,
) -> None:
    """Two operators sharing a tag from `create_sparsity_pattern_tag` let `update` reuse
    the analysis for a matrix with the same pattern but new values, and the solve stays
    correct."""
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


def test_jacobian_operator_solve_matches_numpy(solver) -> None:
    """A solve of a tagged `JacobianLinearOperator` matches a dense NumPy solve."""
    tag = create_sparsity_coloring_tag(square_function, SQUARE_POINT)
    point = SQUARE_POINT.astype(jnp.float64)
    operator = lx.JacobianLinearOperator(square_function, point, tags=tag)
    solution, _ = splx.linear_solve(
        operator, JACOBIAN_RIGHT_HAND_SIDE.astype(jnp.float64), solver
    )
    np.testing.assert_allclose(solution.value, solve_jacobian_densely(point), atol=1e-6)


def test_function_operator_solve_matches_numpy(solver) -> None:
    """A solve of a tagged `FunctionLinearOperator` of a JVP matches a NumPy solve."""
    tag = create_sparsity_coloring_tag(square_function, SQUARE_POINT)
    point = SQUARE_POINT.astype(jnp.float64)
    solution, _ = splx.linear_solve(
        jvp_operator(point, tag), JACOBIAN_RIGHT_HAND_SIDE.astype(jnp.float64), solver
    )
    np.testing.assert_allclose(solution.value, solve_jacobian_densely(point), atol=1e-6)


def test_transposed_operator_solve_matches_numpy(solver) -> None:
    """The transpose carries the transposed tag, so it solves with `A^T`."""
    tag = create_sparsity_coloring_tag(square_function, SQUARE_POINT)
    point = SQUARE_POINT.astype(jnp.float64)
    operator = lx.JacobianLinearOperator(square_function, point, tags=tag)
    solution, _ = splx.linear_solve(
        operator.transpose(), JACOBIAN_RIGHT_HAND_SIDE.astype(jnp.float64), solver
    )
    np.testing.assert_allclose(
        solution.value, solve_jacobian_densely(point, transpose=True), atol=1e-6
    )


@pytest.mark.parametrize("source", ["tag", "operator"])
def test_init_symbolic_then_update_across_points(solver, source: str) -> None:
    """`init_symbolic` reads the pattern from a tag or a tagged operator, and `update`
    folds in operators at new points."""
    tag = create_sparsity_coloring_tag(square_function, SQUARE_POINT)
    first_point = SQUARE_POINT.astype(jnp.float64)
    first = lx.JacobianLinearOperator(square_function, first_point, tags=tag)
    state = solver.init_symbolic(tag if source == "tag" else first)
    for point in (first_point, first_point + 0.25):
        operator = lx.JacobianLinearOperator(square_function, point, tags=tag)
        solution, state = splx.linear_solve(
            operator, JACOBIAN_RIGHT_HAND_SIDE.astype(jnp.float64), solver, state=state
        )
        np.testing.assert_allclose(
            solution.value, solve_jacobian_densely(point), atol=1e-6
        )
    if hasattr(state, "release"):
        state.release()


def test_gradient_through_a_tagged_jacobian_solve(solver) -> None:
    """The custom JVP of `splineax.linear_solve` carries the function inside a stored
    `lineax.JacobianLinearOperator` through `jax.grad` and `jax.jit`."""
    tag = create_sparsity_coloring_tag(square_function, SQUARE_POINT)
    right_hand_side = JACOBIAN_RIGHT_HAND_SIDE.astype(jnp.float64)

    def loss(point: jax.Array, tagged_solver) -> jax.Array:
        operator = lx.JacobianLinearOperator(square_function, point, tags=tag)
        solution, _ = splx.linear_solve(operator, right_hand_side, tagged_solver)
        return jnp.sum(solution.value**2)

    def dense_loss(point: jax.Array) -> jax.Array:
        jacobian = jax.jacfwd(lambda input_point: square_function(input_point, None))(
            point
        )
        return jnp.sum(jnp.linalg.solve(jacobian, right_hand_side) ** 2)

    point = SQUARE_POINT.astype(jnp.float64)
    gradient = jax.jit(jax.grad(loss), static_argnums=1)(point, solver)
    np.testing.assert_allclose(gradient, jax.grad(dense_loss)(point), rtol=1e-6)


@pytest.mark.cpu_only
def test_linear_solve_without_a_solver_uses_the_auto_solver(enable_x64: None) -> None:
    """`splineax.linear_solve` with no solver solves with `AutoSparseLinearSolver`."""
    operator = BCOOLinearOperator(BCOO.fromdense(SQUARE_MATRIX))
    solution, state = splx.linear_solve(operator, RIGHT_HAND_SIDE)
    state.release()
    expected = jnp.linalg.solve(np.asarray(SQUARE_MATRIX), np.asarray(RIGHT_HAND_SIDE))
    assert jnp.allclose(solution.value, expected, atol=1e-5)


def test_linear_solve_with_a_lineax_solver_returns_the_state(
    enable_x64: None,
) -> None:
    """A lineax solver without the stateful API solves through `lineax.linear_solve`,
    and `splineax.linear_solve` returns the incoming state unchanged."""
    operator = lx.MatrixLinearOperator(SQUARE_MATRIX)
    incoming = lx.LU().init(operator, {})
    solution, state = splx.linear_solve(
        operator, RIGHT_HAND_SIDE, lx.LU(), state=incoming
    )
    expected = jnp.linalg.solve(np.asarray(SQUARE_MATRIX), np.asarray(RIGHT_HAND_SIDE))
    assert state is incoming
    assert jnp.allclose(solution.value, expected, atol=1e-5)


def test_untracked_state_solves_and_differentiates(enable_x64: None) -> None:
    """A solver whose state has no `track` method solves, and its tangent solve reuses
    the state without tracking the solution."""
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
    enable_x64: None,
) -> None:
    """`jax.jvp` of a solve raises `NotImplementedError` if the solver does not assume
    a full-rank operator."""
    operator = BCOOLinearOperator(BCOO.fromdense(SQUARE_MATRIX))
    solver = UntrackedJacobiSolver(full_rank=False)
    with pytest.raises(NotImplementedError, match="full-rank"):
        jax.jvp(
            lambda vector: splx.linear_solve(operator, vector, solver)[0].value,
            (RIGHT_HAND_SIDE,),
            (RIGHT_HAND_SIDE,),
        )


def test_linear_solve_with_a_lineax_solver_and_no_state(enable_x64: None) -> None:
    """A lineax solver solves without a `state` argument, and the returned state is
    `None`."""
    operator = lx.MatrixLinearOperator(SQUARE_MATRIX)
    solution, state = splx.linear_solve(operator, RIGHT_HAND_SIDE, lx.LU())
    expected = jnp.linalg.solve(np.asarray(SQUARE_MATRIX), np.asarray(RIGHT_HAND_SIDE))
    assert state is None
    assert jnp.allclose(solution.value, expected, atol=1e-5)


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "solver",
    [splx.KLU(), UntrackedJacobiSolver()],
    ids=["tracked_state", "untracked_state"],
)
def test_jvp_rule_without_tangents_returns_symbolic_zeros(
    enable_x64: None, solver: StatefulSolver[PyTree]
) -> None:
    """The JVP rule returns symbolic zero tangents and solves no tangent system if no
    input has a tangent. The rule tracks the solution only on a state with a `track`
    method.

    `jax.jvp` does not call the rule in this case, so the test calls it directly."""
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
    assert jnp.allclose(solution.value, solver.compute(state, RIGHT_HAND_SIDE, {})[0])
    assert not has_tangent(output_tangents)
