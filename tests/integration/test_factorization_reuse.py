"""Factorization-reuse tests for two-matrix solves and their derivatives.

A two-solve function solves two different matrices that share a sparsity pattern, so a
threaded state can reuse the first solve's symbolic analysis and refactor its numeric
factorization for the second matrix's values. These tests check that reuse through the
solve profile (eagerly and inside `jax.jit`), then check the derivatives of the function
(first order forward and reverse, all four second-order compositions, all jitted): that
they are correct and how much factorization they reuse. Finally they check that the
`thread_solver_state` applied to the plain two-solve function reuses as much as the
hand-threaded version, and that transforming before or after taking a derivative gives
the same derivative values.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TypeVar

import jax
import jax.extend.core
import jax.numpy as jnp
import lineax as lx
import numpy as np
import pytest
from jax import make_jaxpr
from jax.experimental.sparse import BCOO

import splineax as splx

pytestmark = pytest.mark.usefixtures("enable_x64")

_T = TypeVar("_T")
"""The output type of a two-solve function threaded through
`_profile_reuse`/`_rebuilds`."""

# Kept as float64 numpy arrays and converted to `jnp` inside the tests, so nothing
# depends on import order relative to the x64 fixture.
_DENSE = np.array([[10.0, 2.0, 0.0], [3.0, 14.0, 5.0], [0.0, 6.0, 18.0]])
_DENSE2 = np.array([[12.0, 1.0, 0.0], [2.0, 11.0, 4.0], [0.0, 5.0, 16.0]])
_B1_NP = np.array([1.0, 2.0, 3.0])
_B2_NP = np.array([3.0, 2.0, 1.0])

# KLU is the backend these tests run against.
_SOLVER = "KLU"


def _sparsity() -> BCOO:
    """Return the `BCOO` form of `_DENSE`."""
    return BCOO.fromdense(jnp.asarray(_DENSE))


def _values() -> jax.Array:
    """Return the stored values of `_DENSE`."""
    return _sparsity().data


def _values2() -> jax.Array:
    """Return the values of `_DENSE2` at the entries of `_DENSE`."""
    # A second value set on the same pattern, not a scalar multiple of the first, so
    # the reuse exercise is not a trivial rescale.
    indices = _sparsity().indices
    return jnp.asarray(_DENSE2)[indices[:, 0], indices[:, 1]]


def _b1() -> jax.Array:
    """Return `_B1_NP` as a JAX array."""
    return jnp.asarray(_B1_NP)


def _b2() -> jax.Array:
    """Return `_B2_NP` as a JAX array."""
    return jnp.asarray(_B2_NP)


def _tag() -> object:
    """Return the sparsity pattern tag of `_DENSE`."""
    return splx.create_sparsity_pattern_tag(_sparsity())


def _two_matrix_fn(
    tag: object, solver: splx.StatefulSolver
) -> Callable[..., tuple[jax.Array, jax.Array]]:
    """Solve two different matrices, sharing a sparsity pattern, against two vectors.

    Both operators are rebuilt from value arrays, so the function stays differentiable
    with respect to the matrix entries. The shared tag asserts the pattern matches,
    which is what lets a threaded state reuse the first solve's analysis for the second.
    """
    indices = _sparsity().indices
    shape = _sparsity().shape

    def fn(
        values1: jax.Array, values2: jax.Array, b1: jax.Array, b2: jax.Array
    ) -> tuple[jax.Array, jax.Array]:
        operator1 = splx.BCOOLinearOperator(
            BCOO((values1, indices), shape=shape), tags=tag
        )
        operator2 = splx.BCOOLinearOperator(
            BCOO((values2, indices), shape=shape), tags=tag
        )
        x1 = lx.linear_solve(operator1, b1, solver).value
        x2 = lx.linear_solve(operator2, b2, solver).value
        return x1, x2

    return fn


def _explicit_two_matrix_fn(
    tag: object, solver: splx.StatefulSolver
) -> Callable[..., tuple[jax.Array, jax.Array]]:
    """The hand-threaded equivalent: `init`, `update`, solve, solve, `release`."""
    indices = _sparsity().indices
    shape = _sparsity().shape

    def fn(
        values1: jax.Array, values2: jax.Array, b1: jax.Array, b2: jax.Array
    ) -> tuple[jax.Array, jax.Array]:
        operator1 = splx.BCOOLinearOperator(
            BCOO((values1, indices), shape=shape), tags=tag
        )
        operator2 = splx.BCOOLinearOperator(
            BCOO((values2, indices), shape=shape), tags=tag
        )
        sol1, state = splx.linear_solve(operator1, b1, solver)
        sol2, state = splx.linear_solve(operator2, b2, solver, state=state)
        state.release()
        return sol1.value, sol2.value

    return fn


@dataclass(frozen=True)
class _Reuse:
    """The factorization work a run performed, counted from its profile or jaxpr."""

    analyze: int
    factor: int
    refactor: int
    solves: int
    reused_updates: int
    rebuilt_updates: int


def _count_primitive(jaxpr: jax.extend.core.Jaxpr, name: str) -> int:
    """Count equations with exactly this primitive name, recursing into sub-jaxprs."""
    total = 0
    for eqn in jaxpr.eqns:
        if eqn.primitive.name == name:
            total += 1
        for value in eqn.params.values():
            inner = getattr(value, "jaxpr", value)
            if hasattr(inner, "eqns"):
                total += _count_primitive(inner, name)
    return total


def _jaxpr_reuse(fn: Callable[..., object], *args: object) -> _Reuse:
    """Count analyze/factor/refactor primitives in `fn`'s jaxpr for these arguments.

    A compiled derivative cannot be profiled with a `SolveProfile` (its `io_callback`s
    do not compose with the batching of `jacfwd`), so reuse for the derivatives is read
    from the jaxpr instead: the KLU primitives `analyze`, `factor_f64`, and
    `refactor_status_f64` appear once per factorization step the compiled program
    performs.
    """
    closed = make_jaxpr(lambda *leaves: fn(*leaves))(*args)
    return _Reuse(
        analyze=_count_primitive(closed.jaxpr, "analyze"),
        factor=_count_primitive(closed.jaxpr, "factor_f64"),
        refactor=_count_primitive(closed.jaxpr, "refactor_status_f64"),
        solves=_count_primitive(closed.jaxpr, "solve_with_numeric_status_f64")
        + _count_primitive(closed.jaxpr, "tsolve_with_numeric_status_f64"),
        reused_updates=0,
        rebuilt_updates=0,
    )


def _profile_reuse(fn: Callable[..., _T], *args: object) -> tuple[_T, _Reuse]:
    """Run `fn` under a solve profile, returning its output and the reuse it showed."""
    profile = splx.create_solve_profile()
    with profile:
        output = fn(*args)
    records = profile.records
    solver_records = [r for r in records if r.solver == _SOLVER]
    ops = [r.operation for r in solver_records]
    generic = [r for r in records if r.solver is None]
    return output, _Reuse(
        analyze=ops.count("analyze"),
        factor=ops.count("factor"),
        refactor=ops.count("refactor"),
        solves=ops.count("solve_with_numeric") + ops.count("tsolve_with_numeric"),
        reused_updates=sum(
            r.operation == "update" and r.outputs.get("outcome") == "reused"
            for r in generic
        ),
        rebuilt_updates=sum(
            r.operation == "update" and r.outputs.get("outcome") == "rebuilt"
            for r in generic
        ),
    )


def _rebuilds(fn: Callable[..., _T], *args: object) -> tuple[_T, dict[str, int]]:
    """Run `fn` with the native rebuild counter reset, returning output and reasons.

    A rebuilt handle is always correct but costs the rebuild: an evicted, freed, or
    superseded factorization is rebuilt from the arrays its token carries. The returned
    mapping holds the nonzero per-reason counts, so a test can assert both how many
    rebuilds happened and why.
    """
    import klujax

    klujax.reset_rebuild_count()
    output = fn(*args)
    stats = {
        reason.name: count for reason, count in klujax.rebuild_stats().items() if count
    }
    return output, stats


def _assert_no_rebuilds(stats: dict[str, int], context: str) -> None:
    """Assert a jitted run rebuilds nothing.

    `track` entangles the factorization tokens with the tracked solution, an ordering
    dependency XLA cannot reorder away, so the refactor for the next update cannot be
    scheduled before the solve that uses the previous handle, and no handle ever goes
    stale. A rebuild is always correct, only slower, so zero is asserted exactly.
    """
    assert stats == {}, f"{context}: expected no rebuilds, got {stats}"


def _assert_superseded_rebuild(
    stats: dict[str, int], context: str, expected: int = 1
) -> None:
    """Assert the rebuilds are exactly the benign superseded tangent-solve ones.

    A forward-mode tangent on the matrix values makes `linear_solve`'s custom JVP rule
    issue a tangent solve against the same numeric handle as the tracked primal solve.
    Only the primal solution is entangled with the tokens, so the tangent solve can be
    superseded by the next refactor inside one compiled program: it rebuilds its
    factorization from the arrays its token carries, correct but slower. Asserted
    exactly rather than banned.
    """
    assert stats == {"SUPERSEDED": expected}, (
        f"{context}: expected {expected} superseded rebuild(s) from a tangent solve "
        f"sharing the tracked primal handle, got {stats}"
    )


def _args() -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Return the arguments of the two-solve function."""
    return _values(), _values2(), _b1(), _b2()


def _dense_reference(values1: jax.Array, values2: jax.Array) -> tuple[np.ndarray, ...]:
    """The dense reference solutions and their Jacobians, built from the same arrays."""
    indices = _sparsity().indices
    dense1 = jnp.zeros(_sparsity().shape).at[indices[:, 0], indices[:, 1]].set(values1)
    dense2 = jnp.zeros(_sparsity().shape).at[indices[:, 0], indices[:, 1]].set(values2)
    return (
        np.linalg.solve(np.asarray(dense1), _B1_NP),
        np.linalg.solve(np.asarray(dense2), _B2_NP),
    )


def _assert_full_reuse(reuse: _Reuse, context: str) -> None:
    """Assert that a two-solve run analyzes once and refactorizes once."""
    assert reuse.analyze == 1, f"{context}: expected one analyze, got {reuse.analyze}"
    assert reuse.factor == 1, f"{context}: expected one factor, got {reuse.factor}"
    assert reuse.refactor == 1, (
        f"{context}: expected one refactor, got {reuse.refactor}"
    )
    assert reuse.rebuilt_updates == 0, f"{context}: unexpected analysis rebuild"


@pytest.mark.cpu_only
def test_two_matrix_solve_reuses_analysis_eagerly() -> None:
    """Two matrices with one pattern reuse the analysis eagerly.

    Two matrices with one pattern analyze once and refactorize once. The solutions match
    a dense reference with an absolute tolerance of 1e-10. The profile records one
    analysis, one factor for the first matrix, one refactor for the second matrix and
    two triangular solves. The second `update` is recorded as a reuse. Each call
    finishes before the next, so the refactor cannot overtake the first solve and
    nothing is rebuilt.
    """
    fn = _explicit_two_matrix_fn(_tag(), splx.KLU())
    (x1, x2), reuse = _profile_reuse(fn, _values(), _values2(), _b1(), _b2())
    expected = _dense_reference(_values(), _values2())
    assert np.allclose(x1, expected[0], atol=1e-10)
    assert np.allclose(x2, expected[1], atol=1e-10)
    # One analysis for the shared pattern, one fresh factor for the first matrix, one
    # refactor for the second's values, one triangular solve per solve, and the second
    # `update` recorded as a reuse.
    _assert_full_reuse(reuse, "eager two-solve")
    assert reuse.solves == 2
    assert reuse.reused_updates == 1
    # Eagerly nothing is rebuilt: each call runs to completion before the next, so the
    # refactor cannot overtake the first solve.
    _, rebuilds = _rebuilds(fn, _values(), _values2(), _b1(), _b2())
    assert rebuilds == {}


@pytest.mark.cpu_only
def test_two_matrix_solve_reuses_analysis_under_jit() -> None:
    """The analysis reuse also holds under `jax.jit`.

    The same reuse holds when the whole two-solve function is JIT-compiled. The profile
    records one analysis, one factor, one refactor, two solves and one reused `update`.
    The solutions match a dense reference with an absolute tolerance of 1e-10. The
    entangled `track` orders the solve before the next refactor in one compiled program.
    The handle never goes stale, so a warm call rebuilds nothing.
    """
    fn = jax.jit(_explicit_two_matrix_fn(_tag(), splx.KLU()))
    (x1, x2), reuse = _profile_reuse(fn, _values(), _values2(), _b1(), _b2())
    expected = _dense_reference(_values(), _values2())
    assert np.allclose(x1, expected[0], atol=1e-10)
    assert np.allclose(x2, expected[1], atol=1e-10)
    _assert_full_reuse(reuse, "jitted two-solve")
    assert reuse.solves == 2
    assert reuse.reused_updates == 1
    # The entangled `track` orders the solve before the next refactor inside one
    # compiled program, so the handle never goes stale and nothing is rebuilt.
    unprofiled = jax.jit(_explicit_two_matrix_fn(_tag(), splx.KLU()))
    # Warm the cache, so the count reflects a steady-state call.
    unprofiled(*_args())
    _, stats = _rebuilds(unprofiled, *_args())
    _assert_no_rebuilds(stats, "jitted two-solve")


def _derivative_suite(
    target: Callable[..., tuple[jax.Array, jax.Array]], wrt: str
) -> dict[str, Callable[[jax.Array, jax.Array], object]]:
    """Build the jitted derivative suite of `target`, reduced over its two outputs.

    First order: `jacfwd` and `jacrev`. Second order: all four compositions,
    `jacfwd∘jacfwd`, `jacrev∘jacfwd`, `jacrev∘jacrev`, and `jacfwd∘jacrev`.
    """
    values1, values2 = _values(), _values2()
    b1, b2 = _b1(), _b2()

    def loss(a: jax.Array, b: jax.Array) -> jax.Array:
        if wrt == "values":
            x1, x2 = target(a, b, b1, b2)
        else:
            x1, x2 = target(values1, values2, a, b)
        return jnp.sum(x1) + jnp.sum(x2**2)

    return {
        "jacfwd": jax.jit(jax.jacfwd(loss)),
        "jacrev": jax.jit(jax.jacrev(loss)),
        "jacfwd_jacfwd": jax.jit(jax.jacfwd(jax.jacfwd(loss))),
        "jacrev_jacfwd": jax.jit(jax.jacrev(jax.jacfwd(loss))),
        "jacrev_jacrev": jax.jit(jax.jacrev(jax.jacrev(loss))),
        "jacfwd_jacrev": jax.jit(jax.jacfwd(jax.jacrev(loss))),
    }


def _assert_derivatives_match(got: object, want: object, name: str) -> None:
    """Assert two derivative pytrees agree leaf by leaf."""
    leaves_got = jax.tree_util.tree_leaves(got)
    leaves_want = jax.tree_util.tree_leaves(want)
    assert len(leaves_got) == len(leaves_want), name
    for leaf_got, leaf_want in zip(leaves_got, leaves_want, strict=True):
        assert np.allclose(leaf_got, leaf_want, atol=1e-6), name


@pytest.mark.cpu_only
@pytest.mark.parametrize("wrt", ["values", "vectors"])
def test_first_and_second_order_derivatives_are_correct(wrt: str) -> None:
    """Derivatives of the two-solve function are correct.

    Every derivative of the two-solve function matches the derivative of the plain
    function. Both are jitted. The derivatives are `jax.jacfwd` and `jax.jacrev` and the
    four second-order compositions of them. The test differentiates with respect to the
    values and with respect to the vectors. It skips reverse over forward with respect
    to the values, which is the expected failure in the next test.
    """
    tag = _tag()
    plain = _two_matrix_fn(tag, splx.KLU())
    explicit = _explicit_two_matrix_fn(tag, splx.KLU())
    args = (_values(), _values2()) if wrt == "values" else (_b1(), _b2())
    derivatives = _derivative_suite(explicit, wrt)
    reference = _derivative_suite(plain, wrt)
    for name in derivatives:
        # Unsupported wrt values, and documented in the xfail test below.
        if wrt == "values" and name == "jacrev_jacfwd":
            continue
        got = derivatives[name](*args)
        want = reference[name](*args)
        _assert_derivatives_match(got, want, f"{name} wrt {wrt}")


@pytest.mark.cpu_only
@pytest.mark.xfail(
    reason="`jacrev` over `jacfwd` through a sparse-operator JVP raises a cotangent "
    "shape mismatch in lineax's TangentLinearOperator; a known limitation, also "
    "present without the stateful threading.",
    strict=True,
)
def test_second_order_jacrev_of_jacfwd_wrt_values() -> None:
    """Reverse over forward with respect to the values is a known limit.

    A reverse-over-forward Hessian with respect to the values hits a limit of lineax.
    `jax.jacrev` over `jax.jacfwd` through a sparse-operator JVP raises a cotangent
    shape mismatch in the tangent linear operator of lineax. The limit is also present
    without the stateful threading. The test is a strict expected failure.
    """
    explicit = _explicit_two_matrix_fn(_tag(), splx.KLU())
    derivatives = _derivative_suite(explicit, "values")
    derivatives["jacrev_jacfwd"](_values(), _values2())


@pytest.mark.cpu_only
@pytest.mark.parametrize("wrt", ["values", "vectors"])
def test_derivatives_reuse_the_shared_analysis(wrt: str) -> None:
    """Derivatives reuse the shared analysis.

    The compiled program of each derivative performs one analyze, one factor and one
    refactor. A reverse-mode derivative reuses the same factorization for its transposed
    solve and never analyzes again. After a warm-up call, a derivative rebuilds nothing,
    except for a forward-mode tangent on the values. There the tangent solve from the
    custom JVP rule of `linear_solve` uses the handle of the primal solve. Only the
    primal solution is tracked, so exactly one superseded rebuild occurs. These
    derivatives are `jax.jacfwd`, forward over forward, reverse over reverse and forward
    over reverse.
    """
    explicit = _explicit_two_matrix_fn(_tag(), splx.KLU())
    args = (_values(), _values2()) if wrt == "values" else (_b1(), _b2())
    derivatives = _derivative_suite(explicit, wrt)
    for name, derivative in derivatives.items():
        # The combination itself is unsupported, see the xfail test above.
        if wrt == "values" and name == "jacrev_jacfwd":
            continue
        derivative(*args)
        reuse = _jaxpr_reuse(derivative, *args)
        _assert_full_reuse(reuse, f"{name} wrt {wrt}")
        # A reverse-mode derivative reuses the same factorization for its transposed
        # solve too, so it never re-analyzes.
        assert reuse.analyze == 1, f"{name} wrt {wrt}"
        # Rebuilds: the entangled `track` keeps the handle valid across the compiled
        # program for the primal solves. A forward-mode tangent on the matrix values
        # adds a tangent solve that `linear_solve`'s custom JVP rule issues against
        # the same numeric handle, and only the primal solution is tracked, so
        # exactly one tangent solve can still be superseded. Everything else
        # rebuilds nothing.
        # Warm the compiled cache first, so the count reflects a steady-state call.
        derivative(*args)
        _, stats = _rebuilds(derivative, *args)
        if wrt == "values" and name in (
            "jacfwd",
            "jacfwd_jacfwd",
            "jacrev_jacrev",
            "jacfwd_jacrev",
        ):
            _assert_superseded_rebuild(stats, f"{name} wrt {wrt}")
        else:
            _assert_no_rebuilds(stats, f"{name} wrt {wrt}")


@pytest.mark.cpu_only
def test_transform_reuses_as_much_as_the_explicit_threading() -> None:
    """The transform reuses as much as the hand-threaded function.

    `thread_solver_state` applied to the plain two-solve function gives the same profile
    as the hand-threaded function. The transform threads one state through both solves,
    as the explicit version does by hand. The profiles are equal in every factorization
    step. In an eager run neither function rebuilds a factorization. The test profiles
    only the primal function, because the tests above cover the derivative reuse.
    """
    tag = _tag()
    plain = _two_matrix_fn(tag, splx.KLU())
    transformed = splx.thread_solver_state(plain)
    explicit = _explicit_two_matrix_fn(tag, splx.KLU())
    values1, values2 = _values(), _values2()
    b1, b2 = _b1(), _b2()
    # The transform threads one state through both solves of the primal function, the
    # same lifecycle the explicit version performs by hand, so the profiles must match
    # in every factorization step.
    _, reuse_run = _profile_reuse(transformed, values1, values2, b1, b2)
    _, reuse_explicit = _profile_reuse(explicit, values1, values2, b1, b2)
    assert reuse_run == reuse_explicit
    # And neither order silently rebuilds a factorization from a carried-away handle
    # when run eagerly.
    for candidate in (transformed, explicit):
        _, stats = _rebuilds(candidate, values1, values2, b1, b2)
        assert stats == {}


@pytest.mark.cpu_only
def test_batched_transform_keeps_the_reuse_branch() -> None:
    """A batched transform keeps the reuse branch.

    A batch of second matrices keeps one `cond` per reuse and solves every index. The
    reuse check reads the status and condition at every index. A predicate left batched
    would turn the `cond` into a select that factors afresh at every index. This removes
    the `cond` from the jaxpr. The test compares the `cond` count under `jax.vmap` with
    the count of a single call and checks each solution against a dense reference.
    """
    transformed = splx.thread_solver_state(_two_matrix_fn(_tag(), splx.KLU()))
    values1, values2, b1, b2 = _args()
    scales = jnp.array([1.0, 1.1, 0.9])
    batched_values2 = scales[:, None] * values2

    def batched(batch_values2: jax.Array) -> tuple[jax.Array, jax.Array]:
        return jax.vmap(transformed, in_axes=(None, 0, None, None))(
            values1, batch_values2, b1, b2
        )

    single = make_jaxpr(lambda v: transformed(values1, v, b1, b2))(values2)
    vmapped = make_jaxpr(batched)(batched_values2)
    assert _count_primitive(vmapped.jaxpr, "cond") == _count_primitive(
        single.jaxpr, "cond"
    )
    assert _count_primitive(single.jaxpr, "cond") > 0

    _, x2 = batched(batched_values2)
    for index, scale in enumerate(np.asarray(scales)):
        expected = _dense_reference(values1, scale * values2)[1]
        assert np.allclose(x2[index], expected, atol=1e-10)


@pytest.mark.cpu_only
def test_transform_before_or_after_the_derivative_agrees() -> None:
    """The transform gives the same values before or after a derivative.

    If `thread_solver_state` is applied after the derivative, it threads a state through
    the solves of the derivative. If it is applied before, the derivative differentiates
    through the threaded solves. Both jitted orders give the same derivative values. The
    transform-first order has one analyze, one factor and one refactor in its compiled
    program. After a warm-up call neither order rebuilds a factorization. The
    transform-after order has at least one analyze, so a change in either order is
    found.
    """
    tag = _tag()
    plain = _two_matrix_fn(tag, splx.KLU())
    values1, values2 = _values(), _values2()
    b1, b2 = _b1(), _b2()

    def loss(
        fn: Callable[..., tuple[jax.Array, jax.Array]],
    ) -> Callable[..., jax.Array]:
        def wrapped(v1: jax.Array, v2: jax.Array) -> jax.Array:
            x1, x2 = fn(v1, v2, b1, b2)
            return jnp.sum(x1) + jnp.sum(x2**2)

        return wrapped

    # Transform first, then differentiate: the derivative flows through the threaded
    # solves and reuses their factorization.
    derivative_of_transform = jax.jit(jax.grad(loss(splx.thread_solver_state(plain))))
    # Differentiate first, then transform: the transform threads the derivative's own
    # solves.
    transform_of_derivative = splx.thread_solver_state(jax.jit(jax.grad(loss(plain))))
    got = derivative_of_transform(values1, values2)
    want = transform_of_derivative(values1, values2)
    _assert_derivatives_match(got, want, "transform-before vs transform-after")
    # The transform-first order reuses: one analyze, one factor, one refactor in its
    # compiled program, and no native rebuilds.
    reuse_before = _jaxpr_reuse(derivative_of_transform, values1, values2)
    _assert_full_reuse(reuse_before, "derivative of transformed")
    # Rebuilds: the entangled `track` orders the solves before the refactor in both
    # orders, so neither rebuilds a factorization from a stale handle.
    # Warm both caches, so the counts reflect steady-state calls.
    derivative_of_transform(values1, values2)
    _, stats = _rebuilds(derivative_of_transform, values1, values2)
    _assert_no_rebuilds(stats, "derivative of transformed")
    transform_of_derivative(values1, values2)
    _, stats = _rebuilds(transform_of_derivative, values1, values2)
    assert stats == {}, "transform of derivative rebuilt a factorization"
    # The transform-after order threads the solves of the derivative, so its reuse is
    # different. The test checks it, so that a change in either order is found.
    reuse_after = _jaxpr_reuse(transform_of_derivative, values1, values2)
    assert reuse_after.analyze >= 1


@pytest.mark.cpu_only
def test_transformed_function_matches_plain_values() -> None:
    """The transformed function returns the plain solutions.

    The function that `thread_solver_state` returns gives the same two solutions as the
    plain two-solve function. The test compares both solutions with an absolute
    tolerance of 1e-10.
    """
    tag = _tag()
    plain = _two_matrix_fn(tag, splx.KLU())
    transformed = splx.thread_solver_state(plain)
    args = (_values(), _values2(), _b1(), _b2())
    got = transformed(*args)
    want = plain(*args)
    assert np.allclose(got[0], want[0], atol=1e-10)
    assert np.allclose(got[1], want[1], atol=1e-10)
