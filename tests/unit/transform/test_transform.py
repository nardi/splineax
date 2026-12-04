"""Tests for `thread_solver_state` in `splineax.transform._transform`."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import lineax as lx
import pytest
from jax import make_jaxpr
from jax.experimental.sparse import BCOO
from jaxtyping import Array

import splineax as splx
from tests.conftest import SparseSolverCase
from tests.unit.conftest import (
    RIGHT_HAND_SIDE,
    SQUARE_MATRIX,
    create_chained_solves,
    list_operations,
)
from tests.unit.transform.conftest import (
    CUDSS_ANALYZE_TARGET,
    count_primitive,
    create_custom_jvp_solve,
    create_first_right_hand_side,
    create_fresh_system,
    create_matrix,
    create_second_right_hand_side,
    create_sparse_data,
    create_sparse_indices,
    create_two_solve_function,
)


def _check_gradient_of_root(make_solver) -> None:
    """Check the reverse derivative of a root solve with `make_solver` for both solves.

    The solver is the linear solver of Newton and of the implicit adjoint. The function is
    linear, so the gradient of the sum of the root is the sum of the columns of the
    inverse of the matrix.
    """
    optx = pytest.importorskip("optimistix")
    dense = jnp.array([[3.0, 1.0], [1.0, 2.0]])
    tag = splx.create_sparsity_pattern_tag(BCOO.fromdense(jnp.ones_like(dense)))

    def sum_of_root(right_hand_side: jax.Array) -> jax.Array:
        sparse_solver = make_solver()
        root_solver = optx.Newton(rtol=1e-10, atol=1e-10, linear_solver=sparse_solver)

        def solve() -> jax.Array:
            return optx.root_find(
                lambda value, target: dense @ value - target,
                root_solver,
                jnp.zeros_like(right_hand_side),
                args=right_hand_side,
                tags=frozenset({tag}),
                adjoint=optx.ImplicitAdjoint(linear_solver=sparse_solver),
            ).value

        return jnp.sum(splx.thread_solver_state(solve)())

    gradient = jax.jit(jax.grad(sum_of_root))(jnp.array([2.0, -8.0]))
    assert jnp.allclose(gradient, jnp.sum(jnp.linalg.inv(dense), axis=0), atol=1e-8)


@pytest.mark.usefixtures("enable_x64")
@pytest.mark.cpu_only
def test_output_matches_untransformed() -> None:
    """The transform reproduces the function's output, with no state in or out by default."""
    fn = create_two_solve_function(
        splx.create_sparsity_pattern_tag(BCOO.fromdense(create_matrix()))
    )
    run = splx.thread_solver_state(fn)
    got = run(
        create_sparse_data(),
        create_first_right_hand_side(),
        create_second_right_hand_side(),
    )
    expected = fn(
        create_sparse_data(),
        create_first_right_hand_side(),
        create_second_right_hand_side(),
    )
    assert jnp.allclose(got[0], expected[0], atol=1e-8)
    assert jnp.allclose(got[1], expected[1], atol=1e-8)


@pytest.mark.usefixtures("enable_x64")
@pytest.mark.cpu_only
def test_composes_with_jit_vmap_and_diff() -> None:
    """`jit`, `vmap`, `jacfwd`, and `jacrev` of the wrapped function match the plain one."""
    tag = splx.create_sparsity_pattern_tag(BCOO.fromdense(create_matrix()))
    fn = create_two_solve_function(tag)
    run = splx.thread_solver_state(fn)
    data = create_sparse_data()

    def first(bb):
        return run(data, bb, create_second_right_hand_side())[0]

    def first_plain(bb):
        return fn(data, bb, create_second_right_hand_side())[0]

    assert jnp.allclose(
        jax.jit(first)(create_first_right_hand_side()),
        first_plain(create_first_right_hand_side()),
        atol=1e-8,
    )
    batch = jnp.stack(
        [
            create_first_right_hand_side(),
            create_second_right_hand_side(),
            create_first_right_hand_side() + 1.0,
        ]
    )
    assert jnp.allclose(jax.vmap(first)(batch), jax.vmap(first_plain)(batch), atol=1e-8)
    assert jnp.allclose(
        jax.jacfwd(first)(create_first_right_hand_side()),
        jax.jacfwd(first_plain)(create_first_right_hand_side()),
        atol=1e-8,
    )
    assert jnp.allclose(
        jax.jacrev(first)(create_first_right_hand_side()),
        jax.jacrev(first_plain)(create_first_right_hand_side()),
        atol=1e-8,
    )


@pytest.mark.usefixtures("enable_x64")
@pytest.mark.cpu_only
def test_differentiates_through_the_matrix() -> None:
    """A gradient with respect to the matrix values matches the untransformed function."""
    tag = splx.create_sparsity_pattern_tag(BCOO.fromdense(create_matrix()))
    fn = create_two_solve_function(tag)
    run = splx.thread_solver_state(fn)

    def loss(data, algorithm):
        return jnp.sum(
            algorithm(
                data, create_first_right_hand_side(), create_second_right_hand_side()
            )[0]
            ** 2
        )

    grad_run = jax.grad(lambda d: loss(d, run))(create_sparse_data())
    grad_plain = jax.grad(lambda d: loss(d, fn))(create_sparse_data())
    assert jnp.allclose(grad_run, grad_plain, atol=1e-6)


@pytest.mark.usefixtures("enable_x64")
@pytest.mark.cpu_only
def test_vmap_over_operators_agrees_both_ways() -> None:
    """Transforming a vmap and vmapping a transform agree, threading one non-batched state."""
    tag = splx.create_sparsity_pattern_tag(BCOO.fromdense(create_matrix()))
    indices = create_sparse_indices()

    def fn(data, b):
        operator = splx.BCOOLinearOperator(
            BCOO((data, indices), shape=(3, 3)), tags=tag
        )
        return lx.linear_solve(operator, b, splx.KLU()).value

    scales = jnp.array([1.0, 2.0, 0.5])
    batched_data = scales[:, None] * create_sparse_data()[None, :]

    outer = jax.vmap(splx.thread_solver_state(fn))(
        batched_data, jnp.stack([create_first_right_hand_side()] * 3)
    )
    inner = splx.thread_solver_state(jax.vmap(fn))(
        batched_data, jnp.stack([create_first_right_hand_side()] * 3)
    )
    reference = jax.vmap(fn)(
        batched_data, jnp.stack([create_first_right_hand_side()] * 3)
    )
    assert jnp.allclose(outer, reference, atol=1e-8)
    assert jnp.allclose(inner, reference, atol=1e-8)


@pytest.mark.usefixtures("enable_x64")
@pytest.mark.cpu_only
def test_vmap_over_operators_while_profiling() -> None:
    """A `vmap` of a transform with a batched operator runs while a profile is active.

    `KLU` has no batching rule for `analyze`. The records of `init` must not batch the
    indices of the matrix, which are the same for each element of the batch.
    """
    tag = splx.create_sparsity_pattern_tag(BCOO.fromdense(create_matrix()))
    indices = create_sparse_indices()

    def fn(data, b):
        operator = splx.BCOOLinearOperator(
            BCOO((data, indices), shape=(3, 3)), tags=tag
        )
        return lx.linear_solve(operator, b, splx.KLU()).value

    batched_data = jnp.array([1.0, 2.0])[:, None] * create_sparse_data()[None, :]
    vectors = jnp.stack([create_first_right_hand_side()] * 2)
    profile = splx.create_solve_profile()
    with profile:
        outer = jax.vmap(splx.thread_solver_state(fn))(batched_data, vectors)
    assert jnp.allclose(outer, jax.vmap(fn)(batched_data, vectors), atol=1e-8)
    assert [record.operation for record in profile.records].count("analyze") == 1


@pytest.mark.usefixtures("enable_x64")
@pytest.mark.cudss_gpu
def test_cudss_state_threads_through_the_transform() -> None:
    """On a GPU the transform threads a `CuDSS` state like any other. The output matches
    the plain function, and two solves sharing a pattern analyze once."""
    tag = splx.create_sparsity_pattern_tag(BCOO.fromdense(create_matrix()))
    fn = create_two_solve_function(tag, splx.CuDSS())
    run = splx.thread_solver_state(fn)
    got = run(
        create_sparse_data(),
        create_first_right_hand_side(),
        create_second_right_hand_side(),
    )
    expected = fn(
        create_sparse_data(),
        create_first_right_hand_side(),
        create_second_right_hand_side(),
    )
    assert jnp.allclose(got[0], expected[0], atol=1e-8)
    assert jnp.allclose(got[1], expected[1], atol=1e-8)

    b1, b2 = create_first_right_hand_side(), create_second_right_hand_side()
    threaded = make_jaxpr(lambda d: run(d, b1, b2))(create_sparse_data())
    plain = make_jaxpr(lambda d: fn(d, b1, b2))(create_sparse_data())
    assert count_primitive(plain.jaxpr, CUDSS_ANALYZE_TARGET) == 2
    assert count_primitive(threaded.jaxpr, CUDSS_ANALYZE_TARGET) == 1


@pytest.mark.usefixtures("enable_x64")
@pytest.mark.cpu_only
def test_return_final_state_paths() -> None:
    """`return_final_state` controls whether the state is handed back or released.

    A single-output `fn` keeps the two shapes, an array alone versus an `(array, state)`
    pair, unambiguous.
    """
    tag = splx.create_sparsity_pattern_tag(BCOO.fromdense(create_matrix()))
    indices = create_sparse_indices()

    def fn(data, b):
        operator = splx.BCOOLinearOperator(
            BCOO((data, indices), shape=(3, 3)), tags=tag
        )
        return lx.linear_solve(operator, b, splx.KLU()).value

    expected = fn(create_sparse_data(), create_first_right_hand_side())

    # Default with no initial state: the output alone, released inside.
    out = splx.thread_solver_state(fn)(
        create_sparse_data(), create_first_right_hand_side()
    )
    assert isinstance(out, jax.Array)
    assert jnp.allclose(out, expected, atol=1e-8)

    # Explicit true: the output paired with the state.
    keep = splx.thread_solver_state(fn, return_final_state=True)
    out_true, state = keep(create_sparse_data(), create_first_right_hand_side())
    assert jnp.allclose(out_true, expected, atol=1e-8)

    # Default with an initial state passed at call time: the pair again.
    out_seed, seeded = splx.thread_solver_state(fn)(
        create_sparse_data(), create_first_right_hand_side(), state=state
    )
    assert jnp.allclose(out_seed, expected, atol=1e-8)
    seeded.release()

    # Explicit false: the output alone even though a state was threaded.
    out_false = splx.thread_solver_state(fn, return_final_state=False)(
        create_sparse_data(), create_first_right_hand_side()
    )
    assert isinstance(out_false, jax.Array)
    assert jnp.allclose(out_false, expected, atol=1e-8)


@pytest.mark.usefixtures("enable_x64")
def test_release_frees_the_factorization_of_a_tangent_solve(
    sparse_solver: SparseSolverCase,
) -> None:
    """The final state contains the factorization that a tangent solve uses.

    The tangent solve of the rule refactors the threaded state. The `release` at the end
    of the function reads the state from after that refactor. The solver then does not
    rebuild a factorization that the `release` freed too early.
    """
    tag = splx.create_sparsity_pattern_tag(BCOO.fromdense(create_matrix()))
    solve = create_custom_jvp_solve(tag, sparse_solver.make_solver())
    run = splx.thread_solver_state(lambda data, b: solve(data, b))
    jacobian = jax.jit(jax.jacfwd(run, argnums=1))
    jax.block_until_ready(
        jacobian(create_sparse_data(), create_first_right_hand_side())
    )
    rebuilds_before = sparse_solver.rebuild_total()
    result = jax.block_until_ready(
        jacobian(create_sparse_data(), create_first_right_hand_side())
    )
    assert jnp.allclose(result, jnp.linalg.inv(create_matrix()), atol=1e-8)
    assert sparse_solver.rebuild_total() == rebuilds_before


@pytest.mark.usefixtures("enable_x64")
@pytest.mark.parametrize("transformation", [jax.jacfwd, jax.jacrev])
def test_kept_state_releases_after_a_derivative(
    transformation, sparse_solver: SparseSolverCase
) -> None:
    """A kept final state that is tracked with a Jacobian releases after its solves."""
    tag = splx.create_sparsity_pattern_tag(BCOO.fromdense(create_matrix()))
    solve = create_custom_jvp_solve(tag, sparse_solver.make_solver())
    run = splx.thread_solver_state(
        lambda data, b: solve(data, b), return_final_state=True
    )

    @jax.jit
    def jacobian_then_release(data: jax.Array, b: jax.Array) -> jax.Array:
        jacobian, state = transformation(run, argnums=1, has_aux=True)(data, b)
        state.track(jacobian).release()
        return jacobian

    jax.block_until_ready(
        jacobian_then_release(create_sparse_data(), create_first_right_hand_side())
    )
    rebuilds_before = sparse_solver.rebuild_total()
    result = jax.block_until_ready(
        jacobian_then_release(create_sparse_data(), create_first_right_hand_side())
    )
    assert jnp.allclose(result, jnp.linalg.inv(create_matrix()), atol=1e-8)
    assert sparse_solver.rebuild_total() == rebuilds_before


@pytest.mark.usefixtures("enable_x64")
def test_reverse_mode_of_an_implicit_adjoint(sparse_solver: SparseSolverCase) -> None:
    """The gradient of a root solve is correct when a sparse solver does both solves."""
    _check_gradient_of_root(sparse_solver.make_solver)


@pytest.mark.usefixtures("enable_x64")
@pytest.mark.cpu_only
@pytest.mark.parametrize("iterative", [True, False])
def test_reverse_mode_of_an_implicit_adjoint_with_the_default_solver(
    iterative: bool,
) -> None:
    """The gradient of a root solve is correct when its solves refine iteratively."""
    _check_gradient_of_root(lambda: splx.AutoSparseLinearSolver(iterative=iterative))


@pytest.mark.usefixtures("enable_x64")
@pytest.mark.parametrize("transformation", [jax.jacfwd, jax.jacrev])
def test_jacobian_inside_the_transform_does_not_rebuild(
    transformation, sparse_solver: SparseSolverCase
) -> None:
    """A root find with an implicit adjoint reuses its factorization below a Jacobian.

    The solve of the adjoint is batched by the Jacobian transformation. The transform
    threads it, so the last factorization is freed and no call builds it again.
    """
    optx = pytest.importorskip("optimistix")
    size = 4
    dense = 3.0 * jnp.eye(size) - jnp.eye(size, k=1) - jnp.eye(size, k=-1)
    tag = splx.create_sparsity_pattern_tag(
        BCOO.fromdense(jnp.where(dense != 0, 1.0, 0.0))
    )

    def find_root(right_hand_side: jax.Array) -> jax.Array:
        solver = sparse_solver.make_solver()
        return optx.root_find(
            lambda value, target: dense @ value + 0.1 * value**3 - target,
            optx.Newton(rtol=1e-10, atol=1e-10, linear_solver=solver),
            jnp.zeros(size),
            args=right_hand_side,
            tags=frozenset({tag}),
            adjoint=optx.ImplicitAdjoint(linear_solver=sparse_solver.make_solver()),
        ).value

    right_hand_side = jnp.linspace(1.0, 2.0, size)
    expected = transformation(find_root)(right_hand_side)
    run = jax.jit(splx.thread_solver_state(transformation(find_root)))
    jax.block_until_ready(run(right_hand_side))
    rebuilds_before = sparse_solver.rebuild_total()
    result = jax.block_until_ready(run(right_hand_side))
    assert jnp.allclose(result, expected, atol=1e-8)
    assert sparse_solver.rebuild_total() == rebuilds_before
    # A new function stages again, because a profile is active now.
    profiled = jax.jit(splx.thread_solver_state(transformation(find_root)))
    profile = splx.create_solve_profile()
    with profile:
        jax.block_until_ready(profiled(right_hand_side))
    if transformation is jax.jacfwd:
        generic_operations = [
            record.operation for record in profile.records if record.solver is None
        ]
        assert generic_operations.count("init") == 1


@pytest.mark.usefixtures("enable_x64")
def test_jacrev_inside_the_transform_records_one_state(
    sparse_solver: SparseSolverCase,
) -> None:
    """The profile of a root find below `jax.jacrev` has one `init`.

    The backward pass of `jax.jacrev` holds the `init` of the adjoint solve in a different
    jaxpr than the solve. The transform replaces that `init`, so nothing uses its result
    and the compiler removes its records.
    """
    optx = pytest.importorskip("optimistix")
    size = 5
    dense, tag = create_fresh_system(size)

    def find_root(right_hand_side: jax.Array) -> jax.Array:
        return optx.root_find(
            lambda value, target: dense @ value + 0.1 * value**3 - target,
            optx.Newton(
                rtol=1e-10, atol=1e-10, linear_solver=sparse_solver.make_solver()
            ),
            jnp.zeros(size),
            args=right_hand_side,
            tags=frozenset({tag}),
            adjoint=optx.ImplicitAdjoint(linear_solver=sparse_solver.make_solver()),
        ).value

    run = jax.jit(splx.thread_solver_state(jax.jacrev(find_root)))
    profile = splx.create_solve_profile()
    with profile:
        jax.block_until_ready(run(jnp.linspace(1.0, 2.0, size)))
    assert len(profile.sequences) == 1


@pytest.mark.cpu_only
def test_stateful_transform_profiles_one_sequence_in_program_order(
    enable_x64: None,
) -> None:
    """A jitted `thread_solver_state` of two naive `lineax.linear_solve` calls records
    one sequence in program order. The `init` that `lineax` runs itself has no record.
    The transform uses the threaded state instead of the state of this `init`, so the
    `init` is removed."""
    sparsity = BCOO.fromdense(SQUARE_MATRIX)
    tag = splx.create_sparsity_pattern_tag(sparsity)
    first = splx.BCOOLinearOperator(sparsity, tags=tag)
    second = splx.BCOOLinearOperator(BCOO.fromdense(2.0 * SQUARE_MATRIX), tags=tag)

    @eqx.filter_jit
    @splx.thread_solver_state
    def solve_two(
        first: splx.BCOOLinearOperator, second: splx.BCOOLinearOperator
    ) -> tuple[lx.Solution, lx.Solution]:
        # The full `Solution`s are returned, so their `state` fields stay live.
        return (
            lx.linear_solve(first, RIGHT_HAND_SIDE, splx.KLU()),
            lx.linear_solve(second, RIGHT_HAND_SIDE, splx.KLU()),
        )

    profile = splx.create_solve_profile()
    with profile:
        jax.block_until_ready(solve_two(first, second))
    generic_ops = [
        record.operation for record in profile.records if record.solver is None
    ]
    assert generic_ops == [
        "init",
        "compute",
        "track",
        "update",
        "compute",
        "track",
        "release",
    ]
    assert len(profile.sequences) == 1
    assert list_operations(profile).count("analyze") == 1


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    ("transform", "batch_rhs"),
    [
        (eqx.filter_jit, False),
        (lambda fn: eqx.filter_jit(jax.vmap(fn, in_axes=(None, 0))), True),
        (lambda fn: eqx.filter_jit(jax.jacfwd(fn, argnums=1)), False),
        (lambda fn: eqx.filter_jit(jax.grad(fn, argnums=1)), False),
    ],
    ids=["jit", "vmap", "jacfwd", "grad"],
)
def test_stateful_transform_profile_matches_hand_written_solves(
    enable_x64: None,
    transform: Callable[[Callable[[Array, Array], Array]], Callable[..., Any]],
    batch_rhs: bool,
) -> None:
    """A `thread_solver_state` of naive `lineax.linear_solve` calls records the same
    operations, in the same order, as the same solves written by hand with
    `splineax.linear_solve`, under `jit`, `vmap`, `jacfwd`, and `grad`."""
    sparsity = BCOO.fromdense(SQUARE_MATRIX)
    tag = splx.create_sparsity_pattern_tag(sparsity)

    def operator_of(values: Array) -> splx.BCOOLinearOperator:
        return splx.BCOOLinearOperator(
            BCOO(
                (values, sparsity.indices),
                shape=sparsity.shape,
                indices_sorted=True,
            ),
            tags=tag,
        )

    def naive_solves(data: Array, rhs: Array) -> Array:
        first = lx.linear_solve(operator_of(data), rhs, splx.KLU())
        second = lx.linear_solve(operator_of(2.0 * data), first.value, splx.KLU())
        return second.value.sum()

    rhs = (
        jnp.stack([RIGHT_HAND_SIDE, 2.0 * RIGHT_HAND_SIDE])
        if batch_rhs
        else RIGHT_HAND_SIDE
    )
    profiles = []
    for fn in (
        create_chained_solves(sparsity),
        splx.thread_solver_state(naive_solves),
    ):
        profile = splx.create_solve_profile()
        with profile:
            jax.block_until_ready(transform(fn)(sparsity.data, rhs))
        profiles.append(profile)
    hand_written, transformed = profiles

    def operations(profile: splx.SolveProfile) -> list[tuple[str | None, str]]:
        return [(record.solver, record.operation) for record in profile.records]

    assert operations(transformed) == operations(hand_written)
