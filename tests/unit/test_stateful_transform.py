"""Tests for `thread_solver_state`.

The transform is checked against the untransformed function on hand-written algorithms, so
the benchmark is exact: same output, plus a threaded state that reuses a factorization. It
covers correctness, factorization reuse, composition with `jit`/`vmap`/`jacfwd`/`jacrev`,
per-signature caching, the filter-primitive round-trip, threading through a `cond`, `scan`,
`while_loop`, `remat`, `custom_jvp`, and `custom_vjp`, the lifecycle paths, and the solver
filter. The tests solve through the CPU-only `KLU`, and a GPU pair repeats the
threading and reuse checks through `CuDSS`.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import lineax as lx
import numpy as np
import pytest
from jax import make_jaxpr
from jax.experimental.sparse import BCOO

import splineax as splx

from ..conftest import SparseSolverCase

pytestmark = pytest.mark.usefixtures("enable_x64")

# Kept as float64 numpy arrays. This module is imported before x64 is enabled, so a `jnp`
# constant here would round to float32 and then mismatch the float64 arrays the tests build
# under the fixture. The helpers convert to `jnp` inside the tests instead.
_DENSE = np.array([[10.0, 2.0, 0.0], [3.0, 14.0, 5.0], [0.0, 6.0, 18.0]])
_B1_NP = np.array([1.0, 2.0, 3.0])
_B2_NP = np.array([3.0, 2.0, 1.0])


def _dense() -> jax.Array:
    return jnp.asarray(_DENSE)


def _b1() -> jax.Array:
    return jnp.asarray(_B1_NP)


def _b2() -> jax.Array:
    return jnp.asarray(_B2_NP)


def _indices() -> jax.Array:
    return BCOO.fromdense(_dense()).indices


def _data() -> jax.Array:
    return BCOO.fromdense(_dense()).data


def _two_solve_fn(tag: object, solver: lx.AbstractLinearSolver | None = None):
    """A function that solves one matrix against two right-hand sides, sharing a pattern.

    Solves with `KLU` unless another `solver` is given.
    """
    indices = _indices()
    solver = splx.KLU() if solver is None else solver

    def fn(data: jax.Array, b1: jax.Array, b2: jax.Array):
        operator = splx.BCOOLinearOperator(
            BCOO((data, indices), shape=(3, 3)), tags=tag
        )
        x1 = lx.linear_solve(operator, b1, solver).value
        x2 = lx.linear_solve(operator, b2, solver).value
        return x1, x2

    return fn


def _count_primitive(jaxpr, needle: str) -> int:
    """Count equations whose primitive name, or the `name` of the FFI target the equation
    calls, contains `needle`, recursing into sub-jaxprs."""
    total = 0
    for eqn in jaxpr.eqns:
        target = eqn.params.get("name")
        if needle in eqn.primitive.name or (
            isinstance(target, str) and needle in target
        ):
            total += 1
        for value in eqn.params.values():
            inner = getattr(value, "jaxpr", value)
            if hasattr(inner, "eqns"):
                total += _count_primitive(inner, needle)
    return total


@pytest.mark.cpu_only
def test_output_matches_untransformed() -> None:
    """The transform reproduces the function's output, with no state in or out by default."""
    fn = _two_solve_fn(splx.create_sparsity_pattern_tag(BCOO.fromdense(_dense())))
    run = splx.thread_solver_state(fn)
    got = run(_data(), _b1(), _b2())
    expected = fn(_data(), _b1(), _b2())
    assert jnp.allclose(got[0], expected[0], atol=1e-8)
    assert jnp.allclose(got[1], expected[1], atol=1e-8)


@pytest.mark.cpu_only
def test_reuses_factorization_across_solves() -> None:
    """Two solves sharing a pattern analyze once, so the pruned jaxpr holds one analysis."""
    tag = splx.create_sparsity_pattern_tag(BCOO.fromdense(_dense()))
    fn = _two_solve_fn(tag)
    run = splx.thread_solver_state(fn)
    b1, b2 = _b1(), _b2()
    threaded = make_jaxpr(lambda d: run(d, b1, b2))(_data())
    plain = make_jaxpr(lambda d: fn(d, b1, b2))(_data())
    assert _count_primitive(plain.jaxpr, "analyze") == 2
    assert _count_primitive(threaded.jaxpr, "analyze") == 1


@pytest.mark.cpu_only
def test_returned_solution_state_is_the_threaded_state() -> None:
    """A function that returns the full `Solution`s still analyzes once. Each `Solution`
    carries the threaded state its solve used, so the `init` `lineax` ran is dead and
    pruned."""
    tag = splx.create_sparsity_pattern_tag(BCOO.fromdense(_dense()))
    indices = _indices()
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
    b1, b2 = _b1(), _b2()
    threaded = make_jaxpr(lambda d: run(d, b1, b2))(_data())
    assert _count_primitive(threaded.jaxpr, "analyze") == 1
    solution1, solution2 = run(_data(), b1, b2)
    expected1, expected2 = fn(_data(), b1, b2)
    assert jnp.allclose(solution1.value, expected1.value, atol=1e-8)
    assert jnp.allclose(solution2.value, expected2.value, atol=1e-8)


@pytest.mark.cpu_only
def test_composes_with_jit_vmap_and_diff() -> None:
    """`jit`, `vmap`, `jacfwd`, and `jacrev` of the wrapped function match the plain one."""
    tag = splx.create_sparsity_pattern_tag(BCOO.fromdense(_dense()))
    fn = _two_solve_fn(tag)
    run = splx.thread_solver_state(fn)
    data = _data()

    def first(bb):
        return run(data, bb, _b2())[0]

    def first_plain(bb):
        return fn(data, bb, _b2())[0]

    assert jnp.allclose(jax.jit(first)(_b1()), first_plain(_b1()), atol=1e-8)
    batch = jnp.stack([_b1(), _b2(), _b1() + 1.0])
    assert jnp.allclose(jax.vmap(first)(batch), jax.vmap(first_plain)(batch), atol=1e-8)
    assert jnp.allclose(
        jax.jacfwd(first)(_b1()), jax.jacfwd(first_plain)(_b1()), atol=1e-8
    )
    assert jnp.allclose(
        jax.jacrev(first)(_b1()), jax.jacrev(first_plain)(_b1()), atol=1e-8
    )


@pytest.mark.cpu_only
def test_differentiates_through_the_matrix() -> None:
    """A gradient with respect to the matrix values matches the untransformed function."""
    tag = splx.create_sparsity_pattern_tag(BCOO.fromdense(_dense()))
    fn = _two_solve_fn(tag)
    run = splx.thread_solver_state(fn)

    def loss(data, algorithm):
        return jnp.sum(algorithm(data, _b1(), _b2())[0] ** 2)

    grad_run = jax.grad(lambda d: loss(d, run))(_data())
    grad_plain = jax.grad(lambda d: loss(d, fn))(_data())
    assert jnp.allclose(grad_run, grad_plain, atol=1e-6)


@pytest.mark.cpu_only
def test_vmap_over_operators_agrees_both_ways() -> None:
    """Transforming a vmap and vmapping a transform agree, threading one non-batched state."""
    tag = splx.create_sparsity_pattern_tag(BCOO.fromdense(_dense()))
    indices = _indices()

    def fn(data, b):
        operator = splx.BCOOLinearOperator(
            BCOO((data, indices), shape=(3, 3)), tags=tag
        )
        return lx.linear_solve(operator, b, splx.KLU()).value

    scales = jnp.array([1.0, 2.0, 0.5])
    batched_data = scales[:, None] * _data()[None, :]

    outer = jax.vmap(splx.thread_solver_state(fn))(batched_data, jnp.stack([_b1()] * 3))
    inner = splx.thread_solver_state(jax.vmap(fn))(batched_data, jnp.stack([_b1()] * 3))
    reference = jax.vmap(fn)(batched_data, jnp.stack([_b1()] * 3))
    assert jnp.allclose(outer, reference, atol=1e-8)
    assert jnp.allclose(inner, reference, atol=1e-8)


@pytest.mark.cpu_only
def test_vmap_over_operators_while_profiling() -> None:
    """A `vmap` of a transform with a batched operator runs while a profile is active.

    `KLU` has no batching rule for `analyze`. The records of `init` must not batch the
    indices of the matrix, which are the same for each element of the batch.
    """
    tag = splx.create_sparsity_pattern_tag(BCOO.fromdense(_dense()))
    indices = _indices()

    def fn(data, b):
        operator = splx.BCOOLinearOperator(
            BCOO((data, indices), shape=(3, 3)), tags=tag
        )
        return lx.linear_solve(operator, b, splx.KLU()).value

    batched_data = jnp.array([1.0, 2.0])[:, None] * _data()[None, :]
    vectors = jnp.stack([_b1()] * 2)
    profile = splx.create_solve_profile()
    with profile:
        outer = jax.vmap(splx.thread_solver_state(fn))(batched_data, vectors)
    assert jnp.allclose(outer, jax.vmap(fn)(batched_data, vectors), atol=1e-8)
    assert [record.operation for record in profile.records].count("analyze") == 1


@pytest.mark.cpu_only
def test_caches_the_staged_jaxpr_per_signature() -> None:
    """Repeated calls with one signature stage the interpreter once; a new signature stages
    again."""
    tag = splx.create_sparsity_pattern_tag(BCOO.fromdense(_dense()))
    indices = _indices()
    traces: list[bool] = []

    def fn(data, b):
        traces.append(True)
        operator = splx.BCOOLinearOperator(
            BCOO((data, indices), shape=(3, 3)), tags=tag
        )
        return lx.linear_solve(operator, b, splx.KLU()).value

    run = splx.thread_solver_state(fn)
    run(_data(), _b1())
    run(_data(), _b2())
    after_same = len(traces)
    # A different dtype is a new signature, so it stages once more.
    run(_data().astype(jnp.float32), _b1().astype(jnp.float32))
    assert after_same == 1, "same signature staged the function more than once"
    assert len(traces) == 2, "a new signature did not stage exactly once"


@pytest.mark.cpu_only
def test_filter_primitive_round_trip() -> None:
    """Reconstructing and rebinding a `linear_solve_p` equation reproduces the solve, so a
    change in equinox's private encoding is caught here."""
    from lineax._solve import linear_solve_p

    from splineax.transform._equations import reconstruct_solve_arguments
    from splineax.transform._interpreter import StateThreadingInterpreter
    from splineax.transform._solver_state import NoSolverState, ThreadedSolverState

    indices = _indices()

    def solve(data, b):
        op = splx.BCOOLinearOperator(BCOO((data, indices), shape=(3, 3)))
        return lx.linear_solve(op, b, splx.KLU()).value

    closed = make_jaxpr(solve)(_data(), _b1())

    # Running the interpreter reconstructs and rebinds the solve, so a matching output is the
    # round-trip through equinox's encoding.
    interpreter = StateThreadingInterpreter(
        ThreadedSolverState(lambda _: False, NoSolverState())
    )
    outputs = interpreter.interpret(closed.jaxpr, closed.consts, [_data(), _b1()])
    assert jnp.allclose(outputs[0], solve(_data(), _b1()), atol=1e-8)

    # The reconstruction also recovers the solver, which is static, from a solve equation.
    solve_eqns = [
        eqn
        for eqn in closed.jaxpr.eqns[0].params["jaxpr"].jaxpr.eqns
        if eqn.primitive is linear_solve_p
    ]
    _, _, _, _, solver, _ = reconstruct_solve_arguments(
        solve_eqns[0], [None] * len(solve_eqns[0].invars)
    )
    assert isinstance(solver, splx.KLU)


def _cond_fn(tag: object):
    """A function that solves once, then solves again inside one `cond` branch."""
    indices = _indices()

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


@pytest.mark.cpu_only
def test_threads_a_solve_inside_cond() -> None:
    """A solve inside a `cond` branch is threaded, so both branches match the plain run."""
    tag = splx.create_sparsity_pattern_tag(BCOO.fromdense(_dense()))
    fn = _cond_fn(tag)
    run = splx.thread_solver_state(fn)
    for flag in (jnp.array(1.0), jnp.array(-1.0)):
        got = run(_data(), _b1(), flag)
        assert jnp.allclose(got, fn(_data(), _b1(), flag), atol=1e-8)


@pytest.mark.cpu_only
def test_reuses_factorization_across_a_cond() -> None:
    """The branch solve reuses the state from the solve before the `cond`, so the taken
    branch analyzes zero extra times and the pruned jaxpr holds one analysis."""
    tag = splx.create_sparsity_pattern_tag(BCOO.fromdense(_dense()))
    run = splx.thread_solver_state(_cond_fn(tag))
    b1, flag = _b1(), jnp.array(1.0)
    threaded = make_jaxpr(lambda d: run(d, b1, flag))(_data())
    assert _count_primitive(threaded.jaxpr, "analyze") == 1


@pytest.mark.cpu_only
def test_cond_composes_with_jit_vmap_and_grad() -> None:
    """`jit`, `vmap`, and `grad` of a function whose `cond` threads a solve match the plain
    one, so the branch rewrite composes with the outer transforms."""
    tag = splx.create_sparsity_pattern_tag(BCOO.fromdense(_dense()))
    fn = _cond_fn(tag)
    run = splx.thread_solver_state(fn)
    data, flag = _data(), jnp.array(1.0)

    def loss(algorithm, b):
        return jnp.sum(algorithm(data, b, flag) ** 2)

    assert jnp.allclose(
        jax.jit(lambda b: run(data, b, flag))(_b1()),
        fn(data, _b1(), flag),
        atol=1e-8,
    )
    batch = jnp.stack([_b1(), _b2(), _b1() + 1.0])
    assert jnp.allclose(
        jax.vmap(lambda b: run(data, b, flag))(batch),
        jax.vmap(lambda b: fn(data, b, flag))(batch),
        atol=1e-8,
    )
    assert jnp.allclose(
        jax.grad(lambda b: loss(run, b))(_b1()),
        jax.grad(lambda b: loss(fn, b))(_b1()),
        atol=1e-6,
    )


@pytest.mark.cpu_only
def test_cond_without_prior_state_raises() -> None:
    """Threading into a `cond` needs a state already, so a first solve inside a branch with
    no prior state raises a clear error."""
    indices = _indices()

    def fn(data, b, flag):
        operator = splx.BCOOLinearOperator(BCOO((data, indices), shape=(3, 3)))
        return jax.lax.cond(
            flag > 0,
            lambda: lx.linear_solve(operator, b, splx.KLU()).value,
            lambda: b,
        )

    with pytest.raises(NotImplementedError, match="cond"):
        splx.thread_solver_state(fn)(_data(), _b1(), jnp.array(1.0))


def _cond_constant_fn(tag: object):
    """A function whose `cond` branch solves with a vector scaled by a closed-over array.

    The array is concrete, so the traced branch holds it as a constant of its jaxpr.
    """
    indices = _indices()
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


@pytest.mark.cpu_only
def test_cond_branch_with_constants_composes_with_transforms() -> None:
    """A `cond` branch that closes over an array matches the plain run under `jit`,
    `grad`, `vmap` and a `while_loop` that writes to a `Ref`."""
    tag = splx.create_sparsity_pattern_tag(BCOO.fromdense(_dense()))
    fn = _cond_constant_fn(tag)
    run = splx.thread_solver_state(fn)
    data, flag = _data(), jnp.array(1.0)

    def loss(algorithm, b):
        return jnp.sum(algorithm(data, b, flag) ** 2)

    assert jnp.allclose(
        jax.jit(lambda b: run(data, b, flag))(_b1()), fn(data, _b1(), flag), atol=1e-8
    )
    assert jnp.allclose(
        jax.grad(lambda b: loss(run, b))(_b1()),
        jax.grad(lambda b: loss(fn, b))(_b1()),
        atol=1e-6,
    )
    batch = jnp.stack([_b1(), _b2()])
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
        jax.jit(lambda b: accumulate(run, b))(_b1()),
        accumulate(fn, _b1()),
        atol=1e-8,
    )


def _static_argument_fn():
    """A function that takes its tag, solver, and two other static values as arguments."""
    indices = _indices()
    traces: list[bool] = []

    def function(data, b, tag, solver, label, postprocess):
        traces.append(True)
        operator = splx.BCOOLinearOperator(
            BCOO((data, indices), shape=(3, 3)), tags=tag
        )
        solution = lx.linear_solve(operator, b, solver).value
        return postprocess["function"](solution) if label == "apply" else solution

    return function, traces


class _UnhashableSetting:
    """A static argument leaf that is not hashable and that equals each other instance."""

    __hash__ = None

    def __eq__(self, other: object) -> bool:
        return isinstance(other, _UnhashableSetting)


def test_accepts_static_argument_leaves(sparse_solver: SparseSolverCase) -> None:
    """A tag, a solver, a string, and a callable are valid arguments, also under `jit`."""
    tag = splx.create_sparsity_pattern_tag(BCOO.fromdense(_dense()))
    function, _ = _static_argument_fn()
    run = splx.thread_solver_state(function)
    static_arguments = (
        tag,
        sparse_solver.make_solver(),
        "apply",
        {"function": jnp.sin},
    )
    expected = function(_data(), _b1(), *static_arguments)
    assert jnp.allclose(run(_data(), _b1(), *static_arguments), expected, atol=1e-8)
    jitted = jax.jit(lambda data, b: run(data, b, *static_arguments))
    assert jnp.allclose(jitted(_data(), _b1()), expected, atol=1e-8)


def test_caches_the_staged_jaxpr_per_static_argument(
    sparse_solver: SparseSolverCase,
) -> None:
    """Equal static leaves share one staged jaxpr, and a new static value stages again."""
    tag = splx.create_sparsity_pattern_tag(BCOO.fromdense(_dense()))
    function, traces = _static_argument_fn()
    run = splx.thread_solver_state(function)
    solver = sparse_solver.make_solver()
    run(_data(), _b1(), tag, solver, "apply", {"function": jnp.sin})
    run(_data(), _b2(), tag, solver, "apply", {"function": jnp.sin})
    assert len(traces) == 1, "equal static leaves staged the function more than once"
    plain = run(_data(), _b1(), tag, solver, "skip", {"function": jnp.sin})
    assert len(traces) == 2, "a new string did not stage exactly once"
    assert jnp.allclose(plain, jnp.linalg.solve(_dense(), _b1()), atol=1e-8)
    run(_data(), _b1(), tag, solver, "apply", {"function": jnp.cos})
    assert len(traces) == 3, "a new callable did not stage exactly once"


def test_caches_an_unhashable_static_leaf_by_identity(
    sparse_solver: SparseSolverCase,
) -> None:
    """A static leaf that is not hashable shares a staged jaxpr only with itself."""
    tag = splx.create_sparsity_pattern_tag(BCOO.fromdense(_dense()))
    function, traces = _static_argument_fn()
    run = splx.thread_solver_state(function)
    solver = sparse_solver.make_solver()
    setting = _UnhashableSetting()
    run(_data(), _b1(), tag, solver, "skip", {"function": setting})
    run(_data(), _b2(), tag, solver, "skip", {"function": setting})
    assert len(traces) == 1, "one unhashable leaf staged the function more than once"
    run(_data(), _b1(), tag, solver, "skip", {"function": _UnhashableSetting()})
    assert len(traces) == 2, "another unhashable leaf did not stage exactly once"


def test_stages_again_when_a_profile_becomes_active(
    sparse_solver: SparseSolverCase,
) -> None:
    """A jaxpr that was staged without a profile is not used while a profile records."""
    tag = splx.create_sparsity_pattern_tag(BCOO.fromdense(_dense()))
    run = splx.thread_solver_state(_two_solve_fn(tag, sparse_solver.make_solver()))
    run(_data(), _b1(), _b2())
    profile = splx.create_solve_profile()
    with profile:
        jax.block_until_ready(run(_data(), _b1(), _b2()))
    assert [record.operation for record in profile.records].count("init") == 1


def _scan_fn(tag: object, solver: lx.AbstractLinearSolver | None = None):
    """A function that solves once, then solves each step of a `scan` over right-hand sides.

    Solves with `KLU` unless another `solver` is given.
    """
    indices = _indices()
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
    """A function that solves once, then solves each step of a fixed-count `while_loop`."""
    indices = _indices()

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


@pytest.mark.cpu_only
def test_threads_a_solve_inside_scan() -> None:
    """A solve in a `scan` body is threaded, so the output matches and the shared pattern
    analyzes once across the prior solve and every iteration."""
    tag = splx.create_sparsity_pattern_tag(BCOO.fromdense(_dense()))
    fn = _scan_fn(tag)
    run = splx.thread_solver_state(fn)
    assert jnp.allclose(run(_data(), _b1()), fn(_data(), _b1()), atol=1e-8)
    threaded = make_jaxpr(lambda d: run(d, _b1()))(_data())
    assert _count_primitive(threaded.jaxpr, "analyze") == 1


@pytest.mark.cpu_only
def test_threads_a_solve_inside_while() -> None:
    """A solve in a `while_loop` body is threaded, so the output matches and the shared
    pattern analyzes once across the prior solve and every iteration."""
    tag = splx.create_sparsity_pattern_tag(BCOO.fromdense(_dense()))
    fn = _while_fn(tag)
    run = splx.thread_solver_state(fn)
    assert jnp.allclose(run(_data(), _b1()), fn(_data(), _b1()), atol=1e-8)
    threaded = make_jaxpr(lambda d: run(d, _b1()))(_data())
    assert _count_primitive(threaded.jaxpr, "analyze") == 1


@pytest.mark.cpu_only
def test_scan_composes_with_jit_and_grad() -> None:
    """`jit` and `grad` of a function whose `scan` threads a solve match the plain one, so
    the loop-carry rewrite composes with the outer transforms."""
    tag = splx.create_sparsity_pattern_tag(BCOO.fromdense(_dense()))
    fn = _scan_fn(tag)
    run = splx.thread_solver_state(fn)
    data = _data()
    assert jnp.allclose(
        jax.jit(lambda b: run(data, b))(_b1()), fn(data, _b1()), atol=1e-8
    )
    assert jnp.allclose(
        jax.grad(lambda b: jnp.sum(run(data, b) ** 2))(_b1()),
        jax.grad(lambda b: jnp.sum(fn(data, b) ** 2))(_b1()),
        atol=1e-6,
    )


_CUDSS_ANALYZE = "spineax_token_analyze"
"""The FFI target name prefix of cuDSS's analysis phase, one per dtype."""


@pytest.mark.cudss_gpu
def test_cudss_state_threads_through_the_transform() -> None:
    """On a GPU the transform threads a `CuDSS` state like any other. The output matches
    the plain function, and two solves sharing a pattern analyze once."""
    tag = splx.create_sparsity_pattern_tag(BCOO.fromdense(_dense()))
    fn = _two_solve_fn(tag, splx.CuDSS())
    run = splx.thread_solver_state(fn)
    got = run(_data(), _b1(), _b2())
    expected = fn(_data(), _b1(), _b2())
    assert jnp.allclose(got[0], expected[0], atol=1e-8)
    assert jnp.allclose(got[1], expected[1], atol=1e-8)

    b1, b2 = _b1(), _b2()
    threaded = make_jaxpr(lambda d: run(d, b1, b2))(_data())
    plain = make_jaxpr(lambda d: fn(d, b1, b2))(_data())
    assert _count_primitive(plain.jaxpr, _CUDSS_ANALYZE) == 2
    assert _count_primitive(threaded.jaxpr, _CUDSS_ANALYZE) == 1


@pytest.mark.cudss_gpu
def test_cudss_state_threads_through_a_scan_under_jit_and_grad() -> None:
    """A `CuDSS` solve in a `scan` body is threaded, analyzing once across the prior solve
    and every iteration, and `jit` and `grad` of the transformed function match the plain
    one."""
    tag = splx.create_sparsity_pattern_tag(BCOO.fromdense(_dense()))
    fn = _scan_fn(tag, splx.CuDSS())
    run = splx.thread_solver_state(fn)
    data = _data()
    threaded = make_jaxpr(lambda d: run(d, _b1()))(data)
    assert _count_primitive(threaded.jaxpr, _CUDSS_ANALYZE) == 1
    assert jnp.allclose(
        jax.jit(lambda b: run(data, b))(_b1()), fn(data, _b1()), atol=1e-8
    )
    assert jnp.allclose(
        jax.grad(lambda b: jnp.sum(run(data, b) ** 2))(_b1()),
        jax.grad(lambda b: jnp.sum(fn(data, b) ** 2))(_b1()),
        atol=1e-6,
    )


def _loop_only_scan_fn(tag: object):
    """A function whose only solves are inside a `scan`, with no solve before it."""
    indices = _indices()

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


def _loop_only_while_fn(tag: object):
    """A function whose only solves are inside a `while_loop`, with no solve before it."""
    indices = _indices()

    def fn(data: jax.Array, b: jax.Array):
        operator = splx.BCOOLinearOperator(
            BCOO((data, indices), shape=(3, 3)), tags=tag
        )

        def body(carry):
            i, x = carry
            return i + 1, lx.linear_solve(operator, x + b, splx.KLU()).value

        _, final = jax.lax.while_loop(lambda c: c[0] < 3, body, (0, b))
        return final

    return fn


@pytest.mark.cpu_only
def test_scan_without_prior_state_threads() -> None:
    """A `scan` whose only solves are inside it has its first iteration unrolled to create the
    state, so the output matches and the shared pattern analyzes once."""
    tag = splx.create_sparsity_pattern_tag(BCOO.fromdense(_dense()))
    fn = _loop_only_scan_fn(tag)
    run = splx.thread_solver_state(fn)
    assert jnp.allclose(run(_data(), _b1()), fn(_data(), _b1()), atol=1e-8)
    threaded = make_jaxpr(lambda d: run(d, _b1()))(_data())
    assert _count_primitive(threaded.jaxpr, "analyze") == 1


@pytest.mark.cpu_only
def test_while_without_prior_state_threads() -> None:
    """A `while_loop` whose only solves are inside it unrolls its first iteration behind a
    guard, so the output matches and the shared pattern analyzes once."""
    tag = splx.create_sparsity_pattern_tag(BCOO.fromdense(_dense()))
    fn = _loop_only_while_fn(tag)
    run = splx.thread_solver_state(fn)
    assert jnp.allclose(run(_data(), _b1()), fn(_data(), _b1()), atol=1e-8)
    threaded = make_jaxpr(lambda d: run(d, _b1()))(_data())
    assert _count_primitive(threaded.jaxpr, "analyze") == 1


@pytest.mark.cpu_only
def test_while_without_prior_state_batches_under_a_profile() -> None:
    """A `vmap` of a loop-only `while_loop` still traces while a profile records, since the
    loop is guarded by a select and not by a `cond`, which cannot hold the profile's
    callbacks when it is batched."""
    tag = splx.create_sparsity_pattern_tag(BCOO.fromdense(_dense()))
    fn = _loop_only_while_fn(tag)
    run = splx.thread_solver_state(fn)
    right_hand_sides = jnp.stack([_b1(), _b2()])
    with splx.create_solve_profile():
        batched = jax.vmap(lambda b: run(_data(), b))(right_hand_sides)
    expected = jnp.stack([fn(_data(), _b1()), fn(_data(), _b2())])
    assert jnp.allclose(batched, expected, atol=1e-8)


@pytest.mark.cpu_only
def test_transform_leaves_a_jitted_function_unchanged() -> None:
    """Transforming a call of a jitted loop does not rewrite the loop the jit has cached, so
    calling the jitted function afterwards still gives the plain result."""
    tag = splx.create_sparsity_pattern_tag(BCOO.fromdense(_dense()))
    fn = _loop_only_while_fn(tag)
    jitted = jax.jit(fn)
    run = splx.thread_solver_state(lambda data, b: jitted(data, b))
    assert jnp.allclose(run(_data(), _b1()), fn(_data(), _b1()), atol=1e-8)
    assert jnp.allclose(jitted(_data(), _b1()), fn(_data(), _b1()), atol=1e-8)


@pytest.mark.cpu_only
def test_while_that_runs_zero_times_keeps_its_carry() -> None:
    """When the loop condition is false at once, the unrolled solve is discarded and the
    original carry is returned, matching the untransformed function."""
    tag = splx.create_sparsity_pattern_tag(BCOO.fromdense(_dense()))
    indices = _indices()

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
    assert jnp.allclose(run(_data(), _b1()), fn(_data(), _b1()), atol=1e-8)


@pytest.mark.cpu_only
def test_incompatible_seed_state_raises_a_clear_error() -> None:
    """A state whose structure differs from the loop-carry structure, such as one from
    `init_symbolic`, cannot be carried, so threading it into a loop raises a clear error."""
    tag = splx.create_sparsity_pattern_tag(BCOO.fromdense(_dense()))
    run = splx.thread_solver_state(_loop_only_scan_fn(tag))
    symbolic_state = splx.KLU().init_symbolic(BCOO.fromdense(_dense()))
    with pytest.raises(ValueError, match="pytree structure"):
        run(_data(), _b1(), state=symbolic_state)


@pytest.mark.cpu_only
def test_remat_without_a_solve_passes_through() -> None:
    """`remat` is not inlined, so a `remat` with no matched solve rebinds and stays intact."""
    tag = splx.create_sparsity_pattern_tag(BCOO.fromdense(_dense()))
    indices = _indices()

    def fn(data, b):
        rescaled = jax.checkpoint(lambda v: v * 2.0)(b)
        operator = splx.BCOOLinearOperator(
            BCOO((data, indices), shape=(3, 3)), tags=tag
        )
        return lx.linear_solve(operator, rescaled, splx.KLU()).value

    run = splx.thread_solver_state(fn)
    got = run(_data(), _b1())
    assert jnp.allclose(got, fn(_data(), _b1()), atol=1e-8)
    # The transformed jaxpr still holds the rematerialisation boundary.
    threaded = make_jaxpr(lambda d: run(d, _b1()))(_data())
    assert _count_primitive(threaded.jaxpr, "remat") == 1


def _remat_fn(tag: object):
    """A function that solves once, then solves again inside a `jax.checkpoint`."""
    indices = _indices()

    def fn(data: jax.Array, b: jax.Array):
        operator = splx.BCOOLinearOperator(
            BCOO((data, indices), shape=(3, 3)), tags=tag
        )
        first = lx.linear_solve(operator, b, splx.KLU()).value

        def solve(v):
            return lx.linear_solve(operator, v, splx.KLU()).value

        return first + jax.checkpoint(solve)(b * 2.0)

    return fn


@pytest.mark.cpu_only
def test_threads_a_solve_inside_remat() -> None:
    """A solve inside a `jax.checkpoint` is threaded, so the output matches, the shared
    pattern analyzes once, and the rematerialisation boundary survives."""
    tag = splx.create_sparsity_pattern_tag(BCOO.fromdense(_dense()))
    fn = _remat_fn(tag)
    run = splx.thread_solver_state(fn)
    assert jnp.allclose(run(_data(), _b1()), fn(_data(), _b1()), atol=1e-8)
    threaded = make_jaxpr(lambda d: run(d, _b1()))(_data())
    assert _count_primitive(threaded.jaxpr, "analyze") == 1
    assert _count_primitive(threaded.jaxpr, "remat2") == 1


@pytest.mark.cpu_only
def test_remat_threads_a_first_solve_without_prior_state() -> None:
    """A `remat` runs once, so a first solve inside it may create the state, unlike a loop.
    With no prior solve the output still matches the untransformed function."""
    indices = _indices()

    def fn(data, b):
        def solve(v):
            operator = splx.BCOOLinearOperator(BCOO((data, indices), shape=(3, 3)))
            return lx.linear_solve(operator, v, splx.KLU()).value

        return jax.checkpoint(solve)(b)

    run = splx.thread_solver_state(fn)
    assert jnp.allclose(run(_data(), _b1()), fn(_data(), _b1()), atol=1e-8)


@pytest.mark.cpu_only
def test_remat_composes_with_grad() -> None:
    """`grad` of a function whose `remat` threads a solve matches the plain one, so the
    rewrite keeps working under the rematerialising backward pass."""
    tag = splx.create_sparsity_pattern_tag(BCOO.fromdense(_dense()))
    fn = _remat_fn(tag)
    run = splx.thread_solver_state(fn)
    data = _data()
    assert jnp.allclose(
        jax.grad(lambda b: jnp.sum(run(data, b) ** 2))(_b1()),
        jax.grad(lambda b: jnp.sum(fn(data, b) ** 2))(_b1()),
        atol=1e-6,
    )


@pytest.mark.cpu_only
def test_return_final_state_paths() -> None:
    """`return_final_state` controls whether the state is handed back or released.

    A single-output `fn` keeps the two shapes, an array alone versus an `(array, state)`
    pair, unambiguous.
    """
    tag = splx.create_sparsity_pattern_tag(BCOO.fromdense(_dense()))
    indices = _indices()

    def fn(data, b):
        operator = splx.BCOOLinearOperator(
            BCOO((data, indices), shape=(3, 3)), tags=tag
        )
        return lx.linear_solve(operator, b, splx.KLU()).value

    expected = fn(_data(), _b1())

    # Default with no initial state: the output alone, released inside.
    out = splx.thread_solver_state(fn)(_data(), _b1())
    assert isinstance(out, jax.Array)
    assert jnp.allclose(out, expected, atol=1e-8)

    # Explicit true: the output paired with the state.
    keep = splx.thread_solver_state(fn, return_final_state=True)
    out_true, state = keep(_data(), _b1())
    assert jnp.allclose(out_true, expected, atol=1e-8)

    # Default with an initial state passed at call time: the pair again.
    out_seed, seeded = splx.thread_solver_state(fn)(_data(), _b1(), state=state)
    assert jnp.allclose(out_seed, expected, atol=1e-8)
    seeded.release()

    # Explicit false: the output alone even though a state was threaded.
    out_false = splx.thread_solver_state(fn, return_final_state=False)(_data(), _b1())
    assert isinstance(out_false, jax.Array)
    assert jnp.allclose(out_false, expected, atol=1e-8)


def _custom_jvp_solve(tag: object, solver: lx.AbstractLinearSolver | None = None):
    """A `custom_jvp` function that solves `A x = b` for the values of `A`, with its own
    rule.

    The rule solves the tangent system `A dx = db - dA x` with the same solver, so a
    solve appears in the primal and in the rule. Solves with `KLU` unless another `solver`
    is given.
    """
    indices = _indices()
    solver = splx.KLU() if solver is None else solver

    def operator_of(data: jax.Array) -> splx.BCOOLinearOperator:
        return splx.BCOOLinearOperator(BCOO((data, indices), shape=(3, 3)), tags=tag)

    @jax.custom_jvp
    def solve(data: jax.Array, right_hand_side: jax.Array) -> jax.Array:
        return lx.linear_solve(operator_of(data), right_hand_side, solver).value

    @solve.defjvp
    def solve_jvp(primals, tangents):
        data, right_hand_side = primals
        data_tangent, right_hand_side_tangent = tangents
        solution = solve(data, right_hand_side)
        tangent_right_hand_side = right_hand_side_tangent - operator_of(
            data_tangent
        ).mv(solution)
        solution_tangent = lx.linear_solve(
            operator_of(data), tangent_right_hand_side, solver
        ).value
        return solution, solution_tangent

    return solve


def _function_calling_solve_twice(solve):
    """A function that calls a `custom_jvp` solve twice, on two scalings of its matrix."""

    def fn(data: jax.Array, right_hand_side: jax.Array) -> jax.Array:
        return solve(data, right_hand_side) + solve(1.1 * data, right_hand_side)

    return fn


@pytest.mark.cpu_only
def test_custom_jvp_solves_thread_one_state_by_default() -> None:
    """Two calls of a `custom_jvp` solve share one analysis, and the output matches."""
    tag = splx.create_sparsity_pattern_tag(BCOO.fromdense(_dense()))
    fn = _function_calling_solve_twice(_custom_jvp_solve(tag))
    run = splx.thread_solver_state(fn)
    assert jnp.allclose(run(_data(), _b1()), fn(_data(), _b1()), atol=1e-8)
    threaded = make_jaxpr(lambda data: run(data, _b1()))(_data())
    plain = make_jaxpr(lambda data: fn(data, _b1()))(_data())
    assert _count_primitive(plain.jaxpr, "analyze") == 2
    assert _count_primitive(threaded.jaxpr, "analyze") == 1


@pytest.mark.cpu_only
def test_custom_jvp_threading_keeps_its_rule() -> None:
    """Derivatives of a threaded `custom_jvp` solve match the plain function in forward
    mode, in reverse mode, and under `jit`.

    The rule solves a tangent system. The threaded state depends on the primal values
    only, so the batched tangents of `jacfwd` and the transposed solve of `grad` work.
    """
    tag = splx.create_sparsity_pattern_tag(BCOO.fromdense(_dense()))
    fn = _function_calling_solve_twice(_custom_jvp_solve(tag))
    run = splx.thread_solver_state(fn)
    data, right_hand_side = _data(), _b1()
    assert jnp.allclose(
        jax.jacfwd(run)(data, right_hand_side),
        jax.jacfwd(fn)(data, right_hand_side),
        atol=1e-8,
    )
    _, tangent = jax.jvp(run, (data, right_hand_side), (data, right_hand_side))
    _, expected_tangent = jax.jvp(fn, (data, right_hand_side), (data, right_hand_side))
    assert jnp.allclose(tangent, expected_tangent, atol=1e-8)

    def loss(function):
        return lambda values: jnp.sum(function(values, right_hand_side) ** 2)

    assert jnp.allclose(
        jax.jit(jax.grad(loss(run)))(data), jax.grad(loss(fn))(data), atol=1e-8
    )


def test_release_frees_the_factorization_of_a_tangent_solve(
    sparse_solver: SparseSolverCase,
) -> None:
    """The final state contains the factorization that a tangent solve uses.

    The tangent solve of the rule refactors the threaded state. The `release` at the end
    of the function reads the state from after that refactor. The solver then does not
    rebuild a factorization that the `release` freed too early.
    """
    tag = splx.create_sparsity_pattern_tag(BCOO.fromdense(_dense()))
    solve = _custom_jvp_solve(tag, sparse_solver.make_solver())
    run = splx.thread_solver_state(lambda data, b: solve(data, b))
    jacobian = jax.jit(jax.jacfwd(run, argnums=1))
    jax.block_until_ready(jacobian(_data(), _b1()))
    rebuilds_before = sparse_solver.rebuild_total()
    result = jax.block_until_ready(jacobian(_data(), _b1()))
    assert jnp.allclose(result, jnp.linalg.inv(_dense()), atol=1e-8)
    assert sparse_solver.rebuild_total() == rebuilds_before


@pytest.mark.parametrize("transformation", [jax.jacfwd, jax.jacrev])
def test_kept_state_releases_after_a_derivative(
    transformation, sparse_solver: SparseSolverCase
) -> None:
    """A kept final state that is tracked with a Jacobian releases after its solves."""
    tag = splx.create_sparsity_pattern_tag(BCOO.fromdense(_dense()))
    solve = _custom_jvp_solve(tag, sparse_solver.make_solver())
    run = splx.thread_solver_state(
        lambda data, b: solve(data, b), return_final_state=True
    )

    @jax.jit
    def jacobian_then_release(data: jax.Array, b: jax.Array) -> jax.Array:
        jacobian, state = transformation(run, argnums=1, has_aux=True)(data, b)
        state.track(jacobian).release()
        return jacobian

    jax.block_until_ready(jacobian_then_release(_data(), _b1()))
    rebuilds_before = sparse_solver.rebuild_total()
    result = jax.block_until_ready(jacobian_then_release(_data(), _b1()))
    assert jnp.allclose(result, jnp.linalg.inv(_dense()), atol=1e-8)
    assert sparse_solver.rebuild_total() == rebuilds_before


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


def test_reverse_mode_of_an_implicit_adjoint(sparse_solver: SparseSolverCase) -> None:
    """The gradient of a root solve is correct when a sparse solver does both solves."""
    _check_gradient_of_root(sparse_solver.make_solver)


@pytest.mark.cpu_only
@pytest.mark.parametrize("iterative", [True, False])
def test_reverse_mode_of_an_implicit_adjoint_with_the_default_solver(
    iterative: bool,
) -> None:
    """The gradient of a root solve is correct when its solves refine iteratively."""
    _check_gradient_of_root(lambda: splx.AutoSparseLinearSolver(iterative=iterative))


def test_threads_a_solve_that_vmap_batched(sparse_solver: SparseSolverCase) -> None:
    """A solve with a batched vector uses the factorization of an earlier solve.

    Under `jax.vmap` the solve is a batched form of `linear_solve_p`. The transform runs it
    against the threaded state, so the function analyzes one time.
    """
    tag = splx.create_sparsity_pattern_tag(BCOO.fromdense(_dense()))
    solver = sparse_solver.make_solver()
    indices = _indices()

    def function(data: jax.Array, vectors: jax.Array) -> tuple[jax.Array, jax.Array]:
        operator = splx.BCOOLinearOperator(
            BCOO((data, indices), shape=(3, 3)), tags=tag
        )
        first = lx.linear_solve(operator, vectors[0], solver).value
        batched = jax.vmap(
            lambda vector: lx.linear_solve(operator, vector, solver).value
        )
        return first, batched(vectors)

    vectors = jnp.stack([_b1(), _b2(), 2.0 * _b1()])
    run = splx.thread_solver_state(function)
    profile = splx.create_solve_profile()
    with profile:
        threaded = jax.block_until_ready(run(_data(), vectors))
    expected = function(_data(), vectors)
    assert jnp.allclose(threaded[0], expected[0], atol=1e-8)
    assert jnp.allclose(threaded[1], expected[1], atol=1e-8)
    generic_operations = [
        record.operation for record in profile.records if record.solver is None
    ]
    assert generic_operations.count("init") == 1
    assert generic_operations.count("compute") == 2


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


def _fresh_system(size: int) -> tuple[jax.Array, object]:
    """A tridiagonal matrix of this size and its sparsity tag.

    `lineax` caches the trace of a solve for each solver and shape. A cached trace has the
    records of the profile that was active when `lineax` made it. A test that counts records
    uses a size that no other test uses.
    """
    dense = 3.0 * jnp.eye(size) - jnp.eye(size, k=1) - jnp.eye(size, k=-1)
    return dense, splx.create_sparsity_pattern_tag(BCOO.fromdense(dense))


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
    dense, tag = _fresh_system(size)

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


def test_keeps_the_records_of_a_solve_that_the_filter_rejects(
    sparse_solver: SparseSolverCase,
) -> None:
    """A solve that the transform does not thread keeps the records of its own `init`."""
    dense, tag = _fresh_system(6)
    solver = sparse_solver.make_solver()
    indices = BCOO.fromdense(dense).indices

    def function(data: jax.Array, vector: jax.Array) -> jax.Array:
        operator = splx.BCOOLinearOperator(
            BCOO((data, indices), shape=dense.shape), tags=tag
        )
        return lx.linear_solve(operator, vector, solver).value

    run = splx.thread_solver_state(function, filter_solver=lambda solver: False)
    profile = splx.create_solve_profile()
    with profile:
        jax.block_until_ready(run(BCOO.fromdense(dense).data, jnp.ones(dense.shape[0])))
    operations = [record.operation for record in profile.records]
    assert operations.count("init") == 1
    assert operations.count("compute") == 1


@pytest.mark.cpu_only
def test_custom_jvp_solve_threads_through_a_scan() -> None:
    """A `custom_jvp` solve in a loop body reuses the carried state on every step."""
    tag = splx.create_sparsity_pattern_tag(BCOO.fromdense(_dense()))
    solve = _custom_jvp_solve(tag)

    def fn(data: jax.Array, right_hand_side: jax.Array) -> jax.Array:
        def step(value, _):
            return solve(data, right_hand_side + 0.1 * value), None

        return jax.lax.scan(step, right_hand_side, None, length=4)[0]

    run = splx.thread_solver_state(fn)
    assert jnp.allclose(run(_data(), _b1()), fn(_data(), _b1()), atol=1e-8)
    assert jnp.allclose(
        jax.jacfwd(run)(_data(), _b1()), jax.jacfwd(fn)(_data(), _b1()), atol=1e-8
    )


def _custom_vjp_solve(tag: object, symbolic_zeros: bool):
    """A `custom_vjp` function that solves `A x = b` for the values of `A`.

    The backward function solves the transposed system `A^T y = ct` with the same solver.
    """
    indices = _indices()

    def operator_of(data: jax.Array) -> splx.BCOOLinearOperator:
        return splx.BCOOLinearOperator(BCOO((data, indices), shape=(3, 3)), tags=tag)

    @jax.custom_vjp
    def solve(data: jax.Array, right_hand_side: jax.Array) -> jax.Array:
        return lx.linear_solve(operator_of(data), right_hand_side, splx.KLU()).value

    def solve_forward(data, right_hand_side):
        if symbolic_zeros:
            data, right_hand_side = data.value, right_hand_side.value
        solution = solve(data, right_hand_side)
        return solution, (data, solution)

    def solve_backward(residuals, cotangent):
        data, solution = residuals
        adjoint = lx.linear_solve(
            operator_of(data).transpose(), cotangent, splx.KLU()
        ).value
        # `dA` receives `-y x^T`, restricted to the entries of the pattern.
        data_cotangent = -adjoint[indices[:, 0]] * solution[indices[:, 1]]
        return data_cotangent, adjoint

    solve.defvjp(solve_forward, solve_backward, symbolic_zeros=symbolic_zeros)
    return solve


@pytest.mark.cpu_only
@pytest.mark.parametrize("symbolic_zeros", [False, True])
def test_custom_vjp_solves_thread_one_state_by_default(symbolic_zeros: bool) -> None:
    """Two calls of a `custom_vjp` solve share one analysis, and the gradient through
    their forward and backward functions matches the plain function."""
    tag = splx.create_sparsity_pattern_tag(BCOO.fromdense(_dense()))
    fn = _function_calling_solve_twice(_custom_vjp_solve(tag, symbolic_zeros))
    run = splx.thread_solver_state(fn)
    data, right_hand_side = _data(), _b1()
    assert jnp.allclose(
        run(data, right_hand_side), fn(data, right_hand_side), atol=1e-8
    )
    threaded = make_jaxpr(lambda values: run(values, right_hand_side))(data)
    assert _count_primitive(threaded.jaxpr, "analyze") == 1

    def loss(function):
        return lambda values: jnp.sum(function(values, right_hand_side) ** 2)

    assert jnp.allclose(
        jax.jit(jax.grad(loss(run)))(data), jax.grad(loss(fn))(data), atol=1e-8
    )


def _analysis_count(function, *arguments) -> int:
    """Count the analyses in the jaxpr of `function`, which includes a backward pass."""
    return _count_primitive(make_jaxpr(function)(*arguments).jaxpr, "analyze")


@pytest.mark.cpu_only
def test_custom_vjp_backward_solves_reuse_the_forward_analysis() -> None:
    """The backward function solves the transposed system. It is traced, so its solve is
    found, and the transposed update reuses the analysis of the forward solves."""
    tag = splx.create_sparsity_pattern_tag(BCOO.fromdense(_dense()))
    fn = _function_calling_solve_twice(_custom_vjp_solve(tag, False))
    run = splx.thread_solver_state(fn)
    data, right_hand_side = _data(), _b1()

    def loss(function):
        return lambda values: jnp.sum(function(values, right_hand_side) ** 2)

    assert _analysis_count(jax.grad(loss(fn)), data) == 4
    assert _analysis_count(jax.grad(loss(run)), data) == 1
    assert jnp.allclose(jax.grad(loss(run))(data), jax.grad(loss(fn))(data), atol=1e-8)


@pytest.mark.cpu_only
def test_custom_vjp_backward_may_branch_on_a_concrete_residual() -> None:
    """A backward function can branch in Python on a residual that is a concrete value,
    as the loop adjoints of `equinox` do, so such a residual is not traced."""
    indices = _indices()
    tag = splx.create_sparsity_pattern_tag(BCOO.fromdense(_dense()))

    def operator_of(data: jax.Array) -> splx.BCOOLinearOperator:
        return splx.BCOOLinearOperator(BCOO((data, indices), shape=(3, 3)), tags=tag)

    @jax.custom_vjp
    def solve(data: jax.Array, right_hand_side: jax.Array) -> jax.Array:
        return lx.linear_solve(operator_of(data), right_hand_side, splx.KLU()).value

    def solve_forward(data, right_hand_side):
        return solve(data, right_hand_side), (data, True)

    def solve_backward(residuals, cotangent):
        data, scaled = residuals
        adjoint = lx.linear_solve(
            operator_of(data).transpose(), cotangent, splx.KLU()
        ).value
        # The branch is taken on a value, which a traced residual would not allow.
        if scaled:
            adjoint = 2.0 * adjoint
        return jnp.zeros_like(data), adjoint

    solve.defvjp(solve_forward, solve_backward)

    def fn(data, right_hand_side):
        return solve(data, right_hand_side) + solve(1.1 * data, right_hand_side)

    run = splx.thread_solver_state(fn)
    data, right_hand_side = _data(), _b1()
    assert jnp.allclose(
        jax.grad(lambda b: jnp.sum(run(data, b) ** 2))(right_hand_side),
        jax.grad(lambda b: jnp.sum(fn(data, b) ** 2))(right_hand_side),
        atol=1e-8,
    )


@pytest.mark.cpu_only
def test_filter_solver_skips_a_dense_solve() -> None:
    """The default filter threads only stateful solvers, so a dense `lineax.LU()` passes
    through, and a predicate filter works too."""

    def mixed(matrix, b):
        return lx.linear_solve(lx.MatrixLinearOperator(matrix), b, lx.LU()).value

    got = splx.thread_solver_state(mixed)(_DENSE, _b1())
    assert jnp.allclose(
        got, np.linalg.solve(np.asarray(_DENSE), np.asarray(_b1())), atol=1e-8
    )

    tag = splx.create_sparsity_pattern_tag(BCOO.fromdense(_dense()))
    predicate = splx.thread_solver_state(
        _two_solve_fn(tag), filter_solver=lambda solver: isinstance(solver, splx.KLU)
    )
    out = predicate(_data(), _b1(), _b2())
    assert jnp.allclose(out[0], _two_solve_fn(tag)(_data(), _b1(), _b2())[0], atol=1e-8)


@pytest.mark.cpu_only
def test_explicit_state_is_replaced_for_a_matched_solve() -> None:
    """A `state=` the function passes to `lineax.linear_solve` is discarded for a threaded
    solve, and the transform substitutes its own state built from the operator.

    The function seeds a stale state factored from matrix `a`, then solves matrix `b`. The
    untransformed run reuses that stale factorization and returns `a`'s solution. The
    transform ignores the stale state, updates to `b`, and returns `b`'s solution.
    """
    indices = _indices()
    tag = splx.create_sparsity_pattern_tag(BCOO.fromdense(_dense()))
    data_a = _data()
    data_b = 2.0 * data_a
    matrix_a = np.asarray(_DENSE)
    matrix_b = 2.0 * matrix_a
    solution_a = np.linalg.solve(matrix_a, np.asarray(_b1()))
    solution_b = np.linalg.solve(matrix_b, np.asarray(_b1()))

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

    plain = fn(data_a, data_b, _b1())
    transformed = splx.thread_solver_state(fn)(data_a, data_b, _b1())
    assert jnp.allclose(plain, solution_a, atol=1e-8)
    assert jnp.allclose(transformed, solution_b, atol=1e-8)


def test_explicit_state_survives_an_unthreaded_solve() -> None:
    """A `state=` on a solve the filter skips passes through untouched, so the transform
    leaves a stale dense factorization in place and returns the same as the plain run.

    This is the counterpart to a threaded solve, where the same stale state is discarded.
    """
    matrix_a = np.asarray(_DENSE)
    matrix_b = 2.0 * matrix_a
    solution_a = np.linalg.solve(matrix_a, np.asarray(_b1()))

    def fn(matrix_a, matrix_b, b):
        stale = lx.LU().init(lx.MatrixLinearOperator(matrix_a), {})
        return lx.linear_solve(
            lx.MatrixLinearOperator(matrix_b), b, lx.LU(), state=stale
        ).value

    plain = fn(matrix_a, matrix_b, _b1())
    transformed = splx.thread_solver_state(fn)(matrix_a, matrix_b, _b1())
    assert jnp.allclose(transformed, plain, atol=1e-8)
    assert jnp.allclose(transformed, solution_a, atol=1e-8)
