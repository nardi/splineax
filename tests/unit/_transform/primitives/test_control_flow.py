"""Tests for the `cond`, `scan` and `while` handlers in
`splineax._transform.primitives._control_flow`."""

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
from splineax._transform import thread_solver_state
from splineax._transform.primitives import PRIMITIVE_THREADERS
from splineax._transform.primitives._control_flow import (
    thread_cond,
    thread_scan,
    thread_while,
)

from ....conftest import SparseSolverCase
from ...conftest import (
    RIGHT_HAND_SIDE,
    SQUARE_MATRIX,
    SQUARE_POINT,
    square_function,
)
from ..conftest import (
    CUDSS_ANALYZE_TARGET,
    count_primitive,
    create_first_right_hand_side,
    create_loop_only_while_function,
    create_matrix,
    create_second_right_hand_side,
    create_sparse_data,
    create_sparse_indices,
    record_threader_calls,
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
    """A function whose `cond` branch solves with a vector scaled by a closed-over array.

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


class TestCond:
    """A solve inside a `cond` is threaded.

    `thread_cond` threads the solver state through each branch of the `cond`.
    """

    @pytest.mark.usefixtures("enable_x64")
    @pytest.mark.cpu_only
    def test_threads_a_solve_inside_cond(
        self,
    ) -> None:
        """A solve in a `cond` branch is threaded.

        The output of the transformed function matches the plain function. The test uses
        one condition for each branch.
        """
        tag = splx.create_sparsity_pattern_tag(BCOO.fromdense(create_matrix()))
        fn = _cond_fn(tag)
        run = thread_solver_state(fn)
        for flag in (jnp.array(1.0), jnp.array(-1.0)):
            got = run(create_sparse_data(), create_first_right_hand_side(), flag)
            assert jnp.allclose(
                got,
                fn(create_sparse_data(), create_first_right_hand_side(), flag),
                atol=1e-8,
            )

    @pytest.mark.usefixtures("enable_x64")
    @pytest.mark.cpu_only
    def test_interpreter_calls_thread_cond_for_a_cond_with_a_solve(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """The interpreter calls `thread_cond` for a `cond` with a solve.

        The registry maps the primitive name `cond` to `thread_cond`. The interpreter
        calls the handler once for a `cond` that contains a selected solve. The output
        matches the plain function.
        """
        assert PRIMITIVE_THREADERS["cond"] is thread_cond
        calls = record_threader_calls(monkeypatch, "cond")
        tag = splx.create_sparsity_pattern_tag(BCOO.fromdense(create_matrix()))
        fn = _cond_fn(tag)
        got = thread_solver_state(fn)(
            create_sparse_data(), create_first_right_hand_side(), jnp.array(1.0)
        )
        assert calls == ["cond"]
        assert jnp.allclose(
            got,
            fn(create_sparse_data(), create_first_right_hand_side(), jnp.array(1.0)),
            atol=1e-8,
        )

    @pytest.mark.usefixtures("enable_x64")
    @pytest.mark.cpu_only
    def test_reuses_factorization_across_a_cond(
        self,
    ) -> None:
        """A `cond` branch reuses the state of an earlier solve.

        The branch solve reuses the state from the solve before the `cond`. The taken
        branch analyzes zero extra times, so the pruned jaxpr has one analysis.
        """
        tag = splx.create_sparsity_pattern_tag(BCOO.fromdense(create_matrix()))
        run = thread_solver_state(_cond_fn(tag))
        b1, flag = create_first_right_hand_side(), jnp.array(1.0)
        threaded = make_jaxpr(lambda d: run(d, b1, flag))(create_sparse_data())
        assert count_primitive(threaded.jaxpr, "analyze") == 1

    @pytest.mark.usefixtures("enable_x64")
    @pytest.mark.cpu_only
    def test_cond_composes_with_jit_vmap_and_grad(
        self,
    ) -> None:
        """A threaded `cond` composes with `jax.jit`, `jax.vmap` and `jax.grad`.

        The functions `jax.jit`, `jax.vmap` and `jax.grad` return the same values for a
        function with a threaded `cond` as for the plain function. The tolerance is 1e-8
        for `jax.jit` and `jax.vmap`, and 1e-6 for `jax.grad`.
        """
        tag = splx.create_sparsity_pattern_tag(BCOO.fromdense(create_matrix()))
        fn = _cond_fn(tag)
        run = thread_solver_state(fn)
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
    def test_cond_branch_with_constants_composes_with_transforms(self) -> None:
        """A `cond` branch with a constant array composes with JAX transforms.

        The branch closes over an array. The transformed function matches the plain
        function under `jax.jit`, `jax.grad`, `jax.vmap` and a `jax.lax.while_loop` that
        writes to a `Ref`.
        """
        tag = splx.create_sparsity_pattern_tag(BCOO.fromdense(create_matrix()))
        fn = _cond_constant_fn(tag)
        run = thread_solver_state(fn)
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
        batch = jnp.stack(
            [create_first_right_hand_side(), create_second_right_hand_side()]
        )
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


class TestScan:
    """A solve inside a `scan` is threaded.

    `thread_scan` adds the solver state to the carry of the `scan`.
    """

    @pytest.mark.usefixtures("enable_x64")
    @pytest.mark.cpu_only
    def test_threads_a_solve_inside_scan(
        self,
    ) -> None:
        """A solve in a `scan` body is threaded.

        The output matches the plain function. The shared pattern analyzes once across
        the prior solve and every iteration.
        """
        tag = splx.create_sparsity_pattern_tag(BCOO.fromdense(create_matrix()))
        fn = _scan_fn(tag)
        run = thread_solver_state(fn)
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
    def test_interpreter_calls_thread_scan_for_a_scan_with_a_solve(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """The interpreter calls `thread_scan` for a `scan` with a solve.

        The registry maps the primitive name `scan` to `thread_scan`. The interpreter
        calls the handler once for a `scan` that contains a selected solve. The output
        matches the plain function.
        """
        assert PRIMITIVE_THREADERS["scan"] is thread_scan
        calls = record_threader_calls(monkeypatch, "scan")
        tag = splx.create_sparsity_pattern_tag(BCOO.fromdense(create_matrix()))
        fn = _scan_fn(tag)
        got = thread_solver_state(fn)(
            create_sparse_data(), create_first_right_hand_side()
        )
        assert calls == ["scan"]
        assert jnp.allclose(
            got,
            fn(create_sparse_data(), create_first_right_hand_side()),
            atol=1e-8,
        )

    @pytest.mark.usefixtures("enable_x64")
    @pytest.mark.cpu_only
    def test_scan_composes_with_jit_and_grad(
        self,
    ) -> None:
        """A threaded `scan` composes with `jax.jit` and `jax.grad`.

        The functions `jax.jit` and `jax.grad` return the same values for a function
        with a threaded `scan` as for the plain function. The rewrite of the loop carry
        is valid under both transforms.
        """
        tag = splx.create_sparsity_pattern_tag(BCOO.fromdense(create_matrix()))
        fn = _scan_fn(tag)
        run = thread_solver_state(fn)
        data = create_sparse_data()
        assert jnp.allclose(
            jax.jit(lambda b: run(data, b))(create_first_right_hand_side()),
            fn(data, create_first_right_hand_side()),
            atol=1e-8,
        )
        assert jnp.allclose(
            jax.grad(lambda b: jnp.sum(run(data, b) ** 2))(
                create_first_right_hand_side()
            ),
            jax.grad(lambda b: jnp.sum(fn(data, b) ** 2))(
                create_first_right_hand_side()
            ),
            atol=1e-6,
        )

    @pytest.mark.usefixtures("enable_x64")
    @pytest.mark.cudss_gpu
    def test_cudss_state_threads_through_a_scan_under_jit_and_grad(
        self,
    ) -> None:
        """A `CuDSS` state threads through a `scan` on a GPU.

        A `CuDSS` solve in a `scan` body is threaded and analyzes once. The analysis is
        shared across the prior solve and every iteration. Under `jax.jit` and
        `jax.grad`, the transformed function matches the plain function.
        """
        tag = splx.create_sparsity_pattern_tag(BCOO.fromdense(create_matrix()))
        fn = _scan_fn(tag, splx.CuDSS())
        run = thread_solver_state(fn)
        data = create_sparse_data()
        threaded = make_jaxpr(lambda d: run(d, create_first_right_hand_side()))(data)
        assert count_primitive(threaded.jaxpr, CUDSS_ANALYZE_TARGET) == 1
        assert jnp.allclose(
            jax.jit(lambda b: run(data, b))(create_first_right_hand_side()),
            fn(data, create_first_right_hand_side()),
            atol=1e-8,
        )
        assert jnp.allclose(
            jax.grad(lambda b: jnp.sum(run(data, b) ** 2))(
                create_first_right_hand_side()
            ),
            jax.grad(lambda b: jnp.sum(fn(data, b) ** 2))(
                create_first_right_hand_side()
            ),
            atol=1e-6,
        )

    @pytest.mark.usefixtures("enable_x64")
    @pytest.mark.cpu_only
    def test_scan_without_prior_state_threads(
        self,
    ) -> None:
        """A `scan` without a prior state is threaded.

        A `scan` whose only solves are in its body unrolls its first iteration. The
        unrolled iteration creates the state. The output matches the plain function, and
        the shared pattern analyzes once.
        """
        tag = splx.create_sparsity_pattern_tag(BCOO.fromdense(create_matrix()))
        fn = _loop_only_scan_fn(tag)
        run = thread_solver_state(fn)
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
    def test_incompatible_seed_state_raises_a_clear_error(
        self,
    ) -> None:
        """An incompatible seed state raises an error.

        A seed state whose structure differs from the loop carry raises a `ValueError`
        with a message that names the pytree structure. A state from `init_symbolic` is
        one example, because the loop cannot carry it.
        """
        tag = splx.create_sparsity_pattern_tag(BCOO.fromdense(create_matrix()))
        run = thread_solver_state(_loop_only_scan_fn(tag))
        symbolic_state = splx.KLU().init_symbolic(BCOO.fromdense(create_matrix()))
        with pytest.raises(ValueError, match="pytree structure"):
            run(
                create_sparse_data(),
                create_first_right_hand_side(),
                state=symbolic_state,
            )

    @pytest.mark.usefixtures("enable_x64")
    @pytest.mark.cpu_only
    @pytest.mark.parametrize("solve_first", [False, True], ids=["no_prior", "prior"])
    @pytest.mark.parametrize("length", [0, 1], ids=["zero_steps", "one_step"])
    def test_scan_of_zero_or_one_step_matches_the_plain_function(
        self, length: int, solve_first: bool
    ) -> None:
        """A scan of zero or one step matches the plain function.

        A `scan` with a solve in its body runs for `length` steps, which is 0 or 1. The
        function either solves before the `scan` or starts it without a prior solve. In
        each case the transformed function returns the same value as the plain function.
        """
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

        run = thread_solver_state(fn)
        assert jnp.allclose(
            run(create_sparse_data(), create_first_right_hand_side()),
            fn(create_sparse_data(), create_first_right_hand_side()),
            atol=1e-8,
        )


class TestWhile:
    """A solve inside a `while` loop is threaded.

    `thread_while` adds the solver state to the carry of the loop.
    """

    @pytest.mark.usefixtures("enable_x64")
    @pytest.mark.cpu_only
    def test_threads_a_solve_inside_while(
        self,
    ) -> None:
        """A solve in a `while_loop` body is threaded.

        The output matches the plain function. The shared pattern analyzes once across
        the prior solve and every iteration.
        """
        tag = splx.create_sparsity_pattern_tag(BCOO.fromdense(create_matrix()))
        fn = _while_fn(tag)
        run = thread_solver_state(fn)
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
    def test_interpreter_calls_thread_while_for_a_while_with_a_solve(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """The interpreter calls `thread_while` for a `while` with a solve.

        The registry maps the primitive name `while` to `thread_while`. The interpreter
        calls the handler once for a `while` with a selected solve. The output matches
        the plain function.
        """
        assert PRIMITIVE_THREADERS["while"] is thread_while
        calls = record_threader_calls(monkeypatch, "while")
        tag = splx.create_sparsity_pattern_tag(BCOO.fromdense(create_matrix()))
        fn = _while_fn(tag)
        got = thread_solver_state(fn)(
            create_sparse_data(), create_first_right_hand_side()
        )
        assert calls == ["while"]
        assert jnp.allclose(
            got,
            fn(create_sparse_data(), create_first_right_hand_side()),
            atol=1e-8,
        )

    @pytest.mark.usefixtures("enable_x64")
    @pytest.mark.cpu_only
    def test_while_without_prior_state_threads(
        self,
    ) -> None:
        """A `while_loop` without a prior state is threaded.

        A `while_loop` whose only solves are in its body unrolls its first iteration.
        The first iteration runs behind a guard, so the output matches, and the shared
        pattern analyzes once.
        """
        tag = splx.create_sparsity_pattern_tag(BCOO.fromdense(create_matrix()))
        fn = create_loop_only_while_function(tag)
        run = thread_solver_state(fn)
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
    def test_while_without_prior_state_batches_under_a_profile(
        self,
    ) -> None:
        """A batched loop without a prior state traces under a profile.

        A `jax.vmap` of a `while_loop` without a prior state still traces while a
        profile records. The loop is guarded by a select and not by a `cond`. A `cond`
        cannot hold the callbacks of the profile when it is batched. The output matches
        the plain function for each batch element.
        """
        tag = splx.create_sparsity_pattern_tag(BCOO.fromdense(create_matrix()))
        fn = create_loop_only_while_function(tag)
        run = thread_solver_state(fn)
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
    def test_while_that_runs_zero_times_keeps_its_carry(
        self,
    ) -> None:
        """A loop that runs zero times keeps its carry.

        A `while_loop` that runs zero times returns its original carry. When the loop
        condition is false at once, the unrolled solve is discarded. The result matches
        the untransformed function.
        """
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

        run = thread_solver_state(fn)
        assert jnp.allclose(
            run(create_sparse_data(), create_first_right_hand_side()),
            fn(create_sparse_data(), create_first_right_hand_side()),
            atol=1e-8,
        )


class TestLoopRecords:
    """The records of a threaded loop are in iteration order.

    The profile records of a loop have the order of the same solves in a Python loop.
    """

    @pytest.mark.parametrize("loop", ["scan", "while"])
    @pytest.mark.parametrize("batched", [False, True])
    def test_stateful_transform_sorts_loop_records_by_iteration(
        self,
        enable_x64: None,
        sparse_solver: SparseSolverCase,
        loop: str,
        batched: bool,
    ) -> None:
        """Loop records are sorted by iteration.

        The records of a threaded loop are in the order of the same solves in a Python
        loop. The state that each iteration passes on makes the records of an iteration
        depend on the records of the previous iteration, also under `jax.vmap`. The test
        compares a `scan` and a `while` loop with the unrolled Python loop. The
        reference has four `compute` records.
        """
        if batched and sparse_solver.solver_name == "Pardiso":
            pytest.skip("The `factor` call of `pardiso_mkl_jax` has no batching rule.")
        vector = jnp.asarray(RIGHT_HAND_SIDE, dtype=jnp.float64)
        runs = {
            name: thread_solver_state(
                _loop_of_solves(name, sparse_solver.make_solver())
            )
            for name in (loop, "unrolled")
        }
        if batched:
            runs = {
                name: jax.vmap(run, in_axes=(None, 0)) for name, run in runs.items()
            }
            vector = jnp.stack([vector, 2.0 * vector])
        operations = _operations_in_order(runs[loop], vector)
        reference = _operations_in_order(runs["unrolled"], vector)
        if sparse_solver.solver_name == "CuDSS":
            operations = _without_unordered_records(operations)
            reference = _without_unordered_records(reference)
        assert operations == reference
        # The reference has the operations of four solves, so a loop that is not sorted
        # by iteration would differ from it.
        assert [operation for _, operation in operations].count("compute") == 4

    def test_stateful_transform_sorts_an_unrolled_iteration_first(
        self, enable_x64: None, sparse_solver: SparseSolverCase
    ) -> None:
        """The records of an unrolled first iteration come first.

        A loop without a prior state has its first iteration unrolled. The records of
        that iteration come before the records of the other iterations. For a `scan`
        with three solves, the records without a solver name are `init`, `compute`,
        `track`, and then `update`, `compute`, `track` two times. The last record is
        `release`, except for `CuDSS`, which records `release` as an event without a
        fixed position.
        """
        sparsity = BCOO.fromdense(SQUARE_MATRIX)
        tag = splx.create_sparsity_pattern_tag(sparsity)
        values = jnp.asarray(sparsity.data, dtype=jnp.float64)
        vector = jnp.asarray(RIGHT_HAND_SIDE, dtype=jnp.float64)
        solver = sparse_solver.make_solver()

        @thread_solver_state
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


class TestTaggedOperators:
    """A tagged operator is threaded through a loop.

    The solves inside the loop use a tagged Jacobian or function operator.
    """

    @pytest.mark.parametrize("loop_kind", ["scan", "while_loop"])
    @pytest.mark.parametrize("operator_kind", ["jacobian", "function"])
    def test_transform_threads_a_tagged_operator_through_a_loop(
        self, solver, operator_kind: str, loop_kind: str
    ) -> None:
        """A tagged operator threads through a loop.

        The function `thread_solver_state` threads a tagged operator through a `scan`
        and through a `while_loop`. The solves use a tagged Jacobian operator or a
        tagged function operator. The result matches the plain loop, also under
        `jax.jit`.
        """
        tag = create_sparsity_coloring_tag(square_function, SQUARE_POINT)

        def newton_step(point: jax.Array) -> jax.Array:
            operator = tagged_operator_at(point, operator_kind, tag)
            step = lx.linear_solve(operator, square_function(point, None), solver).value
            return point - step

        def newton(initial: jax.Array) -> jax.Array:
            return run_loop(loop_kind, newton_step, initial)

        initial = SQUARE_POINT.astype(jnp.float64)
        expected = newton(initial)
        threaded = thread_solver_state(newton)
        np.testing.assert_allclose(threaded(initial), expected, rtol=1e-10)
        np.testing.assert_allclose(jax.jit(threaded)(initial), expected, rtol=1e-10)

    @pytest.mark.cpu_only
    def test_transform_threads_a_tagged_operator_through_a_hybrid_loop(
        self,
        enable_x64: None,
    ) -> None:
        """A hybrid solver state keeps a tagged operator through a loop.

        The state of `HybridDirectIterative` keeps the operator that its solve uses. The
        state also stores the sparse equivalent of a tagged operator. A jitted `scan` of
        Newton steps matches the plain loop with a tolerance of 1e-10. The threaded
        state reuses a stale factorization and refines it iteratively, so the two loops
        differ slightly at the tolerance.
        """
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
        # iteratively. The plain loop factorizes every step, so the two differ slightly
        # at the tolerance.
        np.testing.assert_allclose(
            jax.jit(thread_solver_state(newton))(initial),
            newton(initial),
            atol=1e-10,
        )
