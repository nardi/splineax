"""Tests for the `cond`, `scan` and `while` handlers in
`splineax.transform.primitives._control_flow`."""

from __future__ import annotations

import itertools
from collections.abc import Callable

import jax
import jax.numpy as jnp
import lineax as lx
import numpy as np
import pytest
from jax import make_jaxpr
from jax.experimental.sparse import BCOO
from jaxtyping import Array

import splineax as splx
from splineax import (
    KLU,
    create_sparsity_coloring_tag,
)
from tests.conftest import SparseSolverCase
from tests.unit.conftest import (
    RIGHT_HAND_SIDE,
    SQUARE_MATRIX,
    SQUARE_POINT,
    square_function,
)
from tests.unit.transform.conftest import (
    CUDSS_ANALYZE_TARGET,
    count_primitive,
    create_first_right_hand_side,
    create_loop_only_while_function,
    create_matrix,
    create_second_right_hand_side,
    create_sparse_data,
    create_sparse_indices,
)


def _cond_fn(tag: object):
    """A function that solves once, then solves again inside one `cond` branch."""
    indices = create_sparse_indices()

    def fn(data: jax.Array, b: jax.Array, flag: jax.Array):
        operator = splx.BCOOLinearOperator(
            BCOO((data, indices), shape=(3, 3)), tags=tag
        )
        first = lx.linear_solve(operator, b, splx.KLU()).value
        second = jax.lax.cond(
            flag > 0,
            lambda: lx.linear_solve(operator, b * 2.0, splx.KLU()).value,
            lambda: b,
        )
        return first + second

    return fn


def _cond_constant_fn(tag: object):
    """A function whose `cond` branch solves with a vector scaled by a closed-over
    array.

    The array is concrete, so the traced branch holds it as a constant of its jaxpr.
    """
    indices = create_sparse_indices()
    scale = jnp.asarray(np.array([1.0, 2.0, 3.0]))

    def fn(data: jax.Array, b: jax.Array, flag: jax.Array):
        operator = splx.BCOOLinearOperator(
            BCOO((data, indices), shape=(3, 3)), tags=tag
        )
        first = lx.linear_solve(operator, b, splx.KLU()).value
        second = jax.lax.cond(
            flag > 0,
            lambda: lx.linear_solve(operator, b * scale, splx.KLU()).value,
            lambda: b * scale,
        )
        return first + second

    return fn


def _scan_fn(tag: object, solver: lx.AbstractLinearSolver | None = None):
    """A function that solves once, then solves each step of a `scan` over right-hand
    sides.

    Solves with `KLU` unless another `solver` is given.
    """
    indices = create_sparse_indices()
    solver = splx.KLU() if solver is None else solver

    def fn(data: jax.Array, b: jax.Array):
        operator = splx.BCOOLinearOperator(
            BCOO((data, indices), shape=(3, 3)), tags=tag
        )
        start = lx.linear_solve(operator, b, solver).value

        def body(carry: jax.Array, rhs: jax.Array):
            solution = lx.linear_solve(operator, carry + rhs, solver).value
            return solution, solution

        final, _ = jax.lax.scan(body, start, jnp.stack([b, b * 2.0, b * 3.0]))
        return final

    return fn


def _while_fn(tag: object):
    """A function that solves once, then solves in each step of a `while_loop`."""
    indices = create_sparse_indices()

    def fn(data: jax.Array, b: jax.Array):
        operator = splx.BCOOLinearOperator(
            BCOO((data, indices), shape=(3, 3)), tags=tag
        )
        start = lx.linear_solve(operator, b, splx.KLU()).value

        def body(carry):
            i, x = carry
            return i + 1, lx.linear_solve(operator, x + b, splx.KLU()).value

        _, final = jax.lax.while_loop(lambda c: c[0] < 3, body, (0, start))
        return final

    return fn


def _loop_only_scan_fn(tag: object):
    """A function whose only solves are inside a `scan`, with no solve before it."""
    indices = create_sparse_indices()

    def fn(data: jax.Array, b: jax.Array):
        operator = splx.BCOOLinearOperator(
            BCOO((data, indices), shape=(3, 3)), tags=tag
        )

        def body(carry: jax.Array, rhs: jax.Array):
            solution = lx.linear_solve(operator, carry + rhs, splx.KLU()).value
            return solution, solution

        final, _ = jax.lax.scan(body, b, jnp.stack([b, b * 2.0, b * 3.0]))
        return final

    return fn


def _loop_of_solves(
    loop: str, solver: lx.AbstractLinearSolver
) -> Callable[[Array, Array], Array]:
    """Return a function that solves one time, then three times in a `scan` or a
    `while`.

    The `loop` is `"scan"`, `"while"` or `"unrolled"`, which is a Python loop.

    Each solve in the loop has new matrix values, so each iteration refactors.
    """
    sparsity = BCOO.fromdense(SQUARE_MATRIX)
    tag = splx.create_sparsity_pattern_tag(sparsity)
    values = jnp.asarray(sparsity.data, dtype=jnp.float64)

    def solve(scale: Array, vector: Array) -> Array:
        operator = splx.BCOOLinearOperator(
            BCOO((scale * values, sparsity.indices), shape=sparsity.shape),
            tags=tag,
        )
        return lx.linear_solve(operator, vector, solver).value

    def scan_of_solves(scale: Array, vector: Array) -> Array:
        start = solve(scale, vector)
        scales = scale * jnp.arange(2.0, 5.0)
        final, _ = jax.lax.scan(
            lambda carry, step_scale: (solve(step_scale, carry), None), start, scales
        )
        return final

    def while_of_solves(scale: Array, vector: Array) -> Array:
        def body(carry: tuple[Array, Array]) -> tuple[Array, Array]:
            count, value = carry
            return count + 1, solve(scale * (count + 2.0), value)

        _, final = jax.lax.while_loop(
            lambda carry: carry[0] < 3, body, (jnp.asarray(0), solve(scale, vector))
        )
        return final

    def unrolled_solves(scale: Array, vector: Array) -> Array:
        value = solve(scale, vector)
        for step_scale in scale * jnp.arange(2.0, 5.0):
            value = solve(step_scale, value)
        return value

    return {
        "scan": scan_of_solves,
        "while": while_of_solves,
        "unrolled": unrolled_solves,
    }[loop]


def _operations_in_order(
    run: Callable[[Array, Array], Array], vector: Array
) -> list[tuple[str | None, str]]:
    """Run `run` under a profile and return its operations, adjacent repeats as one.

    A record with a batched value fires one time for each batch element, so adjacent
    records of one operation count as one.
    """
    profile = splx.create_solve_profile()
    with profile:
        jax.block_until_ready(jax.jit(run)(jnp.asarray(1.0), vector))
    return [
        key
        for key, _ in itertools.groupby(
            (record.solver, record.operation) for record in profile.records
        )
    ]


def _without_unordered_records(
    operations: list[tuple[str | None, str]],
) -> list[tuple[str | None, str]]:
    """Return `operations` without the records of `CuDSS` that have no fixed position.

    Under `jit`, `CuDSS` records `release` as an event, and an event has no order
    relative to the other records. Nothing reads the state that the last `track`
    returns, so dead code elimination removes that `track` from a Python loop and keeps
    it in a `scan` or a `while`.
    """
    kept = [key for key in operations if key[1] != "release"]
    if kept and kept[-1] == (None, "track"):
        kept.pop()
    return kept


def tagged_operator_at(
    point: jax.Array, operator_kind: str, tag: object
) -> lx.AbstractLinearOperator:
    """Build a tagged Jacobian operator, or a function operator of its linearization."""
    if operator_kind == "jacobian":
        return lx.JacobianLinearOperator(square_function, point, tags=tag)
    _, linearized = jax.linearize(
        lambda input_point: square_function(input_point, None), point
    )
    return lx.FunctionLinearOperator(
        linearized, jax.eval_shape(lambda: point), tags=tag
    )


def run_loop(loop_kind: str, step, initial: jax.Array) -> jax.Array:
    """Run `step` four times from `initial`, in a `scan` or a `while_loop`."""
    if loop_kind == "scan":
        return jax.lax.scan(
            lambda value, _: (step(value), None), initial, None, length=4
        )[0]
    return jax.lax.while_loop(
        lambda carry: carry[0] < 4,
        lambda carry: (carry[0] + 1, step(carry[1])),
        (0, initial),
    )[1]


@pytest.mark.usefixtures("enable_x64")
@pytest.mark.cpu_only
def test_threads_a_solve_inside_cond() -> None:
    """A solve in a `cond` branch is threaded, and both branches match the plain run."""
    tag = splx.create_sparsity_pattern_tag(BCOO.fromdense(create_matrix()))
    fn = _cond_fn(tag)
    run = splx.thread_solver_state(fn)
    for flag in (jnp.array(1.0), jnp.array(-1.0)):
        got = run(create_sparse_data(), create_first_right_hand_side(), flag)
        assert jnp.allclose(
            got,
            fn(create_sparse_data(), create_first_right_hand_side(), flag),
            atol=1e-8,
        )


@pytest.mark.usefixtures("enable_x64")
@pytest.mark.cpu_only
def test_reuses_factorization_across_a_cond() -> None:
    """The branch solve reuses the state from the solve before the `cond`, so the taken
    branch analyzes zero extra times and the pruned jaxpr holds one analysis."""
    tag = splx.create_sparsity_pattern_tag(BCOO.fromdense(create_matrix()))
    run = splx.thread_solver_state(_cond_fn(tag))
    b1, flag = create_first_right_hand_side(), jnp.array(1.0)
    threaded = make_jaxpr(lambda d: run(d, b1, flag))(create_sparse_data())
    assert count_primitive(threaded.jaxpr, "analyze") == 1


@pytest.mark.usefixtures("enable_x64")
@pytest.mark.cpu_only
def test_cond_composes_with_jit_vmap_and_grad() -> None:
    """`jit`, `vmap`, and `grad` of a function whose `cond` threads a solve match the
    plain one, so the branch rewrite composes with the outer transforms."""
    tag = splx.create_sparsity_pattern_tag(BCOO.fromdense(create_matrix()))
    fn = _cond_fn(tag)
    run = splx.thread_solver_state(fn)
    data, flag = create_sparse_data(), jnp.array(1.0)

    def loss(algorithm, b):
        return jnp.sum(algorithm(data, b, flag) ** 2)

    assert jnp.allclose(
        jax.jit(lambda b: run(data, b, flag))(create_first_right_hand_side()),
        fn(data, create_first_right_hand_side(), flag),
        atol=1e-8,
    )
    batch = jnp.stack(
        [
            create_first_right_hand_side(),
            create_second_right_hand_side(),
            create_first_right_hand_side() + 1.0,
        ]
    )
    assert jnp.allclose(
        jax.vmap(lambda b: run(data, b, flag))(batch),
        jax.vmap(lambda b: fn(data, b, flag))(batch),
        atol=1e-8,
    )
    assert jnp.allclose(
        jax.grad(lambda b: loss(run, b))(create_first_right_hand_side()),
        jax.grad(lambda b: loss(fn, b))(create_first_right_hand_side()),
        atol=1e-6,
    )


@pytest.mark.usefixtures("enable_x64")
@pytest.mark.cpu_only
def test_cond_branch_with_constants_composes_with_transforms() -> None:
    """A `cond` branch that closes over an array matches the plain run under `jit`,
    `grad`, `vmap` and a `while_loop` that writes to a `Ref`."""
    tag = splx.create_sparsity_pattern_tag(BCOO.fromdense(create_matrix()))
    fn = _cond_constant_fn(tag)
    run = splx.thread_solver_state(fn)
    data, flag = create_sparse_data(), jnp.array(1.0)

    def loss(algorithm, b):
        return jnp.sum(algorithm(data, b, flag) ** 2)

    assert jnp.allclose(
        jax.jit(lambda b: run(data, b, flag))(create_first_right_hand_side()),
        fn(data, create_first_right_hand_side(), flag),
        atol=1e-8,
    )
    assert jnp.allclose(
        jax.grad(lambda b: loss(run, b))(create_first_right_hand_side()),
        jax.grad(lambda b: loss(fn, b))(create_first_right_hand_side()),
        atol=1e-6,
    )
    batch = jnp.stack([create_first_right_hand_side(), create_second_right_hand_side()])
    assert jnp.allclose(
        jax.vmap(lambda b: run(data, b, flag))(batch),
        jax.vmap(lambda b: fn(data, b, flag))(batch),
        atol=1e-8,
    )

    def accumulate(algorithm, b):
        total = jax.new_ref(jnp.zeros(3))

        def body(carry):
            index, vector = carry
            total[...] += algorithm(data, vector, flag)
            return index + 1, vector + 1.0

        jax.lax.while_loop(lambda carry: carry[0] < 2, body, (0, b))
        return total[...]

    assert jnp.allclose(
        jax.jit(lambda b: accumulate(run, b))(create_first_right_hand_side()),
        accumulate(fn, create_first_right_hand_side()),
        atol=1e-8,
    )


@pytest.mark.usefixtures("enable_x64")
@pytest.mark.cpu_only
def test_threads_a_solve_inside_scan() -> None:
    """A solve in a `scan` body is threaded, so the output matches and the shared
    pattern analyzes once across the prior solve and every iteration."""
    tag = splx.create_sparsity_pattern_tag(BCOO.fromdense(create_matrix()))
    fn = _scan_fn(tag)
    run = splx.thread_solver_state(fn)
    assert jnp.allclose(
        run(create_sparse_data(), create_first_right_hand_side()),
        fn(create_sparse_data(), create_first_right_hand_side()),
        atol=1e-8,
    )
    threaded = make_jaxpr(lambda d: run(d, create_first_right_hand_side()))(
        create_sparse_data()
    )
    assert count_primitive(threaded.jaxpr, "analyze") == 1


@pytest.mark.usefixtures("enable_x64")
@pytest.mark.cpu_only
def test_threads_a_solve_inside_while() -> None:
    """A solve in a `while_loop` body is threaded, so the output matches and the shared
    pattern analyzes once across the prior solve and every iteration."""
    tag = splx.create_sparsity_pattern_tag(BCOO.fromdense(create_matrix()))
    fn = _while_fn(tag)
    run = splx.thread_solver_state(fn)
    assert jnp.allclose(
        run(create_sparse_data(), create_first_right_hand_side()),
        fn(create_sparse_data(), create_first_right_hand_side()),
        atol=1e-8,
    )
    threaded = make_jaxpr(lambda d: run(d, create_first_right_hand_side()))(
        create_sparse_data()
    )
    assert count_primitive(threaded.jaxpr, "analyze") == 1


@pytest.mark.usefixtures("enable_x64")
@pytest.mark.cpu_only
def test_scan_composes_with_jit_and_grad() -> None:
    """`jit` and `grad` of a function whose `scan` threads a solve match the plain one,
    so the loop-carry rewrite composes with the outer transforms."""
    tag = splx.create_sparsity_pattern_tag(BCOO.fromdense(create_matrix()))
    fn = _scan_fn(tag)
    run = splx.thread_solver_state(fn)
    data = create_sparse_data()
    assert jnp.allclose(
        jax.jit(lambda b: run(data, b))(create_first_right_hand_side()),
        fn(data, create_first_right_hand_side()),
        atol=1e-8,
    )
    assert jnp.allclose(
        jax.grad(lambda b: jnp.sum(run(data, b) ** 2))(create_first_right_hand_side()),
        jax.grad(lambda b: jnp.sum(fn(data, b) ** 2))(create_first_right_hand_side()),
        atol=1e-6,
    )


@pytest.mark.usefixtures("enable_x64")
@pytest.mark.cudss_gpu
def test_cudss_state_threads_through_a_scan_under_jit_and_grad() -> None:
    """A `CuDSS` solve in a `scan` body is threaded, analyzing once across the prior
    solve and every iteration, and `jit` and `grad` of the transformed function match
    the plain one."""
    tag = splx.create_sparsity_pattern_tag(BCOO.fromdense(create_matrix()))
    fn = _scan_fn(tag, splx.CuDSS())
    run = splx.thread_solver_state(fn)
    data = create_sparse_data()
    threaded = make_jaxpr(lambda d: run(d, create_first_right_hand_side()))(data)
    assert count_primitive(threaded.jaxpr, CUDSS_ANALYZE_TARGET) == 1
    assert jnp.allclose(
        jax.jit(lambda b: run(data, b))(create_first_right_hand_side()),
        fn(data, create_first_right_hand_side()),
        atol=1e-8,
    )
    assert jnp.allclose(
        jax.grad(lambda b: jnp.sum(run(data, b) ** 2))(create_first_right_hand_side()),
        jax.grad(lambda b: jnp.sum(fn(data, b) ** 2))(create_first_right_hand_side()),
        atol=1e-6,
    )


@pytest.mark.usefixtures("enable_x64")
@pytest.mark.cpu_only
def test_scan_without_prior_state_threads() -> None:
    """A `scan` whose only solves are inside it has its first iteration unrolled to
    create the state, so the output matches and the shared pattern analyzes once."""
    tag = splx.create_sparsity_pattern_tag(BCOO.fromdense(create_matrix()))
    fn = _loop_only_scan_fn(tag)
    run = splx.thread_solver_state(fn)
    assert jnp.allclose(
        run(create_sparse_data(), create_first_right_hand_side()),
        fn(create_sparse_data(), create_first_right_hand_side()),
        atol=1e-8,
    )
    threaded = make_jaxpr(lambda d: run(d, create_first_right_hand_side()))(
        create_sparse_data()
    )
    assert count_primitive(threaded.jaxpr, "analyze") == 1


@pytest.mark.usefixtures("enable_x64")
@pytest.mark.cpu_only
def test_while_without_prior_state_threads() -> None:
    """A `while_loop` whose only solves are inside it unrolls its first iteration behind
    a guard, so the output matches and the shared pattern analyzes once."""
    tag = splx.create_sparsity_pattern_tag(BCOO.fromdense(create_matrix()))
    fn = create_loop_only_while_function(tag)
    run = splx.thread_solver_state(fn)
    assert jnp.allclose(
        run(create_sparse_data(), create_first_right_hand_side()),
        fn(create_sparse_data(), create_first_right_hand_side()),
        atol=1e-8,
    )
    threaded = make_jaxpr(lambda d: run(d, create_first_right_hand_side()))(
        create_sparse_data()
    )
    assert count_primitive(threaded.jaxpr, "analyze") == 1


@pytest.mark.usefixtures("enable_x64")
@pytest.mark.cpu_only
def test_while_without_prior_state_batches_under_a_profile() -> None:
    """A `vmap` of a loop-only `while_loop` still traces while a profile records, since
    the loop is guarded by a select and not by a `cond`, which cannot hold the profile's
    callbacks when it is batched."""
    tag = splx.create_sparsity_pattern_tag(BCOO.fromdense(create_matrix()))
    fn = create_loop_only_while_function(tag)
    run = splx.thread_solver_state(fn)
    right_hand_sides = jnp.stack(
        [create_first_right_hand_side(), create_second_right_hand_side()]
    )
    with splx.create_solve_profile():
        batched = jax.vmap(lambda b: run(create_sparse_data(), b))(right_hand_sides)
    expected = jnp.stack(
        [
            fn(create_sparse_data(), create_first_right_hand_side()),
            fn(create_sparse_data(), create_second_right_hand_side()),
        ]
    )
    assert jnp.allclose(batched, expected, atol=1e-8)


@pytest.mark.usefixtures("enable_x64")
@pytest.mark.cpu_only
def test_while_that_runs_zero_times_keeps_its_carry() -> None:
    """When the loop condition is false at once, the unrolled solve is discarded and the
    original carry is returned, matching the untransformed function."""
    tag = splx.create_sparsity_pattern_tag(BCOO.fromdense(create_matrix()))
    indices = create_sparse_indices()

    def fn(data, b):
        operator = splx.BCOOLinearOperator(
            BCOO((data, indices), shape=(3, 3)), tags=tag
        )

        def body(carry):
            i, x = carry
            return i + 1, lx.linear_solve(operator, x + b, splx.KLU()).value

        _, final = jax.lax.while_loop(lambda c: c[0] < 0, body, (0, b))
        return final

    run = splx.thread_solver_state(fn)
    assert jnp.allclose(
        run(create_sparse_data(), create_first_right_hand_side()),
        fn(create_sparse_data(), create_first_right_hand_side()),
        atol=1e-8,
    )


@pytest.mark.usefixtures("enable_x64")
@pytest.mark.cpu_only
def test_incompatible_seed_state_raises_a_clear_error() -> None:
    """A state whose structure differs from the loop-carry structure, such as one from
    `init_symbolic`, cannot be carried, so threading it into a loop raises a clear
    error."""
    tag = splx.create_sparsity_pattern_tag(BCOO.fromdense(create_matrix()))
    run = splx.thread_solver_state(_loop_only_scan_fn(tag))
    symbolic_state = splx.KLU().init_symbolic(BCOO.fromdense(create_matrix()))
    with pytest.raises(ValueError, match="pytree structure"):
        run(create_sparse_data(), create_first_right_hand_side(), state=symbolic_state)


@pytest.mark.parametrize("loop", ["scan", "while"])
@pytest.mark.parametrize("batched", [False, True])
def test_stateful_transform_sorts_loop_records_by_iteration(
    enable_x64: None, sparse_solver: SparseSolverCase, loop: str, batched: bool
) -> None:
    """The records of a threaded loop are in the order of the same solves in a Python
    loop.

    The state that each iteration passes on makes the records of an iteration depend on
    the records of the previous iteration, also under `vmap`.
    """
    if batched and sparse_solver.solver_name == "Pardiso":
        pytest.skip("The `factor` call of `pardiso_mkl_jax` has no batching rule.")
    vector = jnp.asarray(RIGHT_HAND_SIDE, dtype=jnp.float64)
    runs = {
        name: splx.thread_solver_state(
            _loop_of_solves(name, sparse_solver.make_solver())
        )
        for name in (loop, "unrolled")
    }
    if batched:
        runs = {name: jax.vmap(run, in_axes=(None, 0)) for name, run in runs.items()}
        vector = jnp.stack([vector, 2.0 * vector])
    operations = _operations_in_order(runs[loop], vector)
    reference = _operations_in_order(runs["unrolled"], vector)
    if sparse_solver.solver_name == "CuDSS":
        operations = _without_unordered_records(operations)
        reference = _without_unordered_records(reference)
    assert operations == reference
    # The reference has the operations of four solves, so a loop that is not sorted by
    # iteration would differ from it.
    assert [operation for _, operation in operations].count("compute") == 4


def test_stateful_transform_sorts_an_unrolled_iteration_first(
    enable_x64: None, sparse_solver: SparseSolverCase
) -> None:
    """A loop without a prior state has its first iteration unrolled, and the records of
    that iteration come before the records of the other iterations."""
    sparsity = BCOO.fromdense(SQUARE_MATRIX)
    tag = splx.create_sparsity_pattern_tag(sparsity)
    values = jnp.asarray(sparsity.data, dtype=jnp.float64)
    vector = jnp.asarray(RIGHT_HAND_SIDE, dtype=jnp.float64)
    solver = sparse_solver.make_solver()

    @splx.thread_solver_state
    def scan_of_solves(scale: Array) -> Array:
        def step(carry: Array, step_scale: Array) -> tuple[Array, None]:
            operator = splx.BCOOLinearOperator(
                BCOO((step_scale * values, sparsity.indices), shape=sparsity.shape),
                tags=tag,
            )
            return lx.linear_solve(operator, carry, solver).value, None

        final, _ = jax.lax.scan(step, vector, scale * jnp.arange(1.0, 4.0))
        return final

    profile = splx.create_solve_profile()
    with profile:
        jax.block_until_ready(jax.jit(scan_of_solves)(jnp.asarray(1.0)))
    generic_operations = [
        record.operation for record in profile.records if record.solver is None
    ]
    expected_operations = [
        "init",
        "compute",
        "track",
        *["update", "compute", "track"] * 2,
    ]
    if sparse_solver.solver_name == "CuDSS":
        # `CuDSS` records `release` under `jit` as an event, which has no fixed
        # position.
        generic_operations = [
            operation for operation in generic_operations if operation != "release"
        ]
    else:
        expected_operations.append("release")
    assert generic_operations == expected_operations


@pytest.mark.parametrize("loop_kind", ["scan", "while_loop"])
@pytest.mark.parametrize("operator_kind", ["jacobian", "function"])
def test_transform_threads_a_tagged_operator_through_a_loop(
    solver, operator_kind: str, loop_kind: str
) -> None:
    """`thread_solver_state` carries a solver state through a loop whose solves use a
    tagged Jacobian or function operator, and the result matches the plain loop."""
    tag = create_sparsity_coloring_tag(square_function, SQUARE_POINT)

    def newton_step(point: jax.Array) -> jax.Array:
        operator = tagged_operator_at(point, operator_kind, tag)
        step = lx.linear_solve(operator, square_function(point, None), solver).value
        return point - step

    def newton(initial: jax.Array) -> jax.Array:
        return run_loop(loop_kind, newton_step, initial)

    initial = SQUARE_POINT.astype(jnp.float64)
    expected = newton(initial)
    threaded = splx.thread_solver_state(newton)
    np.testing.assert_allclose(threaded(initial), expected, rtol=1e-10)
    np.testing.assert_allclose(jax.jit(threaded)(initial), expected, rtol=1e-10)


@pytest.mark.cpu_only
def test_transform_threads_a_tagged_operator_through_a_hybrid_loop(
    enable_x64: None,
) -> None:
    """The state of `HybridDirectIterative` keeps the operator it solves, so it stores
    the sparse equivalent of a tagged operator as well."""
    tag = create_sparsity_coloring_tag(square_function, SQUARE_POINT)
    hybrid = splx.HybridDirectIterative(
        KLU(), splx.RichardsonOptions(max_steps_stale=8)
    )

    def newton_step(point: jax.Array) -> jax.Array:
        operator = tagged_operator_at(point, "jacobian", tag)
        step = lx.linear_solve(operator, square_function(point, None), hybrid).value
        return point - step

    def newton(initial: jax.Array) -> jax.Array:
        return run_loop("scan", newton_step, initial)

    initial = SQUARE_POINT.astype(jnp.float64)
    # The threaded state reuses a factorization that is stale, and refines it
    # iteratively. The plain loop factorizes every step, so the two differ slightly at
    # the tolerance.
    np.testing.assert_allclose(
        jax.jit(splx.thread_solver_state(newton))(initial),
        newton(initial),
        atol=1e-10,
    )


@pytest.mark.usefixtures("enable_x64")
@pytest.mark.cpu_only
@pytest.mark.parametrize("solve_first", [False, True], ids=["no_prior", "prior"])
@pytest.mark.parametrize("length", [0, 1], ids=["zero_steps", "one_step"])
def test_scan_of_zero_or_one_step_matches_the_plain_function(
    length: int, solve_first: bool
) -> None:
    """A `scan` of zero or one step gives the output of the untransformed function,
    with or without a solve before it."""
    tag = splx.create_sparsity_pattern_tag(BCOO.fromdense(create_matrix()))
    indices = create_sparse_indices()

    def fn(data: jax.Array, b: jax.Array) -> jax.Array:
        operator = splx.BCOOLinearOperator(
            BCOO((data, indices), shape=(3, 3)), tags=tag
        )
        start = b
        if solve_first:
            start = lx.linear_solve(operator, b, splx.KLU()).value

        def body(carry: jax.Array, rhs: jax.Array):
            solution = lx.linear_solve(operator, carry + rhs, splx.KLU()).value
            return solution, solution

        final, _ = jax.lax.scan(body, start, jnp.broadcast_to(b, (length, 3)))
        return final

    run = splx.thread_solver_state(fn)
    assert jnp.allclose(
        run(create_sparse_data(), create_first_right_hand_side()),
        fn(create_sparse_data(), create_first_right_hand_side()),
        atol=1e-8,
    )
