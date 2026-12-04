"""Tests for the `remat`, `custom_jvp` and `custom_vjp` handlers in
`splineax._transform.primitives._autodiff`."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import lineax as lx
import pytest
from jax import make_jaxpr
from jax.experimental.sparse import BCOO

import splineax as splx
from splineax._transform import thread_solver_state
from splineax._transform.primitives import PRIMITIVE_THREADERS
from splineax._transform.primitives._autodiff import (
    thread_custom_jvp_call,
    thread_custom_vjp_call,
    thread_remat,
)

from ..conftest import (
    count_primitive,
    create_custom_jvp_solve,
    create_first_right_hand_side,
    create_matrix,
    create_sparse_data,
    create_sparse_indices,
    record_threader_calls,
)

pytestmark = pytest.mark.usefixtures("enable_x64")


def _remat_fn(tag: object):
    """A function that solves once, then solves again inside a `jax.checkpoint`."""
    indices = create_sparse_indices()

    def fn(data: jax.Array, b: jax.Array):
        operator = splx.BCOOLinearOperator(
            BCOO((data, indices), shape=(3, 3)), tags=tag
        )
        first = lx.linear_solve(operator, b, splx.KLU()).value

        def solve(v):
            return lx.linear_solve(operator, v, splx.KLU()).value

        return first + jax.checkpoint(solve)(b * 2.0)

    return fn


def _function_calling_solve_twice(solve):
    """A function that calls a `custom_jvp` solve on two scalings of its matrix."""

    def fn(data: jax.Array, right_hand_side: jax.Array) -> jax.Array:
        return solve(data, right_hand_side) + solve(1.1 * data, right_hand_side)

    return fn


def _custom_vjp_solve(tag: object, symbolic_zeros: bool):
    """A `custom_vjp` function that solves `A x = b` for the values of `A`.

    The backward function solves the transposed system `A^T y = ct` with the same
    solver.
    """
    indices = create_sparse_indices()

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


def _analysis_count(function, *arguments) -> int:
    """Count the analyses in the jaxpr of `function`, which includes a backward pass."""
    return count_primitive(make_jaxpr(function)(*arguments).jaxpr, "analyze")


class TestRemat:
    """A solve inside a `remat` is threaded.

    `thread_remat` threads the solver state and keeps the checkpoint.
    """

    @pytest.mark.cpu_only
    def test_threads_a_solve_inside_remat(
        self,
    ) -> None:
        """A solve inside `jax.checkpoint` is threaded.

        The output of the transformed function matches the plain function. The shared
        pattern analyzes once, and the rematerialization boundary survives as one
        `remat2` equation.
        """
        tag = splx.create_sparsity_pattern_tag(BCOO.fromdense(create_matrix()))
        fn = _remat_fn(tag)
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
        assert count_primitive(threaded.jaxpr, "remat2") == 1

    @pytest.mark.cpu_only
    def test_interpreter_calls_thread_remat_for_a_remat_with_a_solve(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """The interpreter calls `thread_remat` for a remat with a solve.

        The registry maps the primitive name `remat2` to `thread_remat`. A function with
        a solve inside `jax.checkpoint` causes one call of the handler. The output of
        the transformed function matches the plain function.
        """
        assert PRIMITIVE_THREADERS["remat2"] is thread_remat
        calls = record_threader_calls(monkeypatch, "remat2")
        tag = splx.create_sparsity_pattern_tag(BCOO.fromdense(create_matrix()))
        fn = _remat_fn(tag)
        got = thread_solver_state(fn)(
            create_sparse_data(), create_first_right_hand_side()
        )
        assert calls == ["remat2"]
        assert jnp.allclose(
            got, fn(create_sparse_data(), create_first_right_hand_side()), atol=1e-8
        )

    @pytest.mark.cpu_only
    def test_remat_without_a_solve_passes_through(
        self,
    ) -> None:
        """A remat equation without a solve passes through.

        A `remat` without a matched solve is bound again without a change. The output
        matches the plain function. The transformed jaxpr still has the
        rematerialization boundary, which is one `remat` equation.
        """
        tag = splx.create_sparsity_pattern_tag(BCOO.fromdense(create_matrix()))
        indices = create_sparse_indices()

        def fn(data, b):
            rescaled = jax.checkpoint(lambda v: v * 2.0)(b)
            operator = splx.BCOOLinearOperator(
                BCOO((data, indices), shape=(3, 3)), tags=tag
            )
            return lx.linear_solve(operator, rescaled, splx.KLU()).value

        run = thread_solver_state(fn)
        got = run(create_sparse_data(), create_first_right_hand_side())
        assert jnp.allclose(
            got, fn(create_sparse_data(), create_first_right_hand_side()), atol=1e-8
        )
        # The transformed jaxpr still holds the rematerialization boundary.
        threaded = make_jaxpr(lambda d: run(d, create_first_right_hand_side()))(
            create_sparse_data()
        )
        assert count_primitive(threaded.jaxpr, "remat") == 1

    @pytest.mark.cpu_only
    def test_remat_threads_a_first_solve_without_prior_state(
        self,
    ) -> None:
        """A first solve inside a remat can create the solver state.

        A `remat` runs once, so a first solve inside it can create the state, unlike a
        loop. With no prior solve, the output matches the untransformed function.
        """
        indices = create_sparse_indices()

        def fn(data, b):
            def solve(v):
                operator = splx.BCOOLinearOperator(BCOO((data, indices), shape=(3, 3)))
                return lx.linear_solve(operator, v, splx.KLU()).value

            return jax.checkpoint(solve)(b)

        run = thread_solver_state(fn)
        assert jnp.allclose(
            run(create_sparse_data(), create_first_right_hand_side()),
            fn(create_sparse_data(), create_first_right_hand_side()),
            atol=1e-8,
        )

    @pytest.mark.cpu_only
    def test_remat_composes_with_grad(
        self,
    ) -> None:
        """A threaded remat composes with `jax.grad`.

        The `jax.grad` of a function whose `remat` threads a solve matches the plain
        function, with a tolerance of 1e-6. The rewrite is valid in the backward pass,
        which rematerializes the solve.
        """
        tag = splx.create_sparsity_pattern_tag(BCOO.fromdense(create_matrix()))
        fn = _remat_fn(tag)
        run = thread_solver_state(fn)
        data = create_sparse_data()
        assert jnp.allclose(
            jax.grad(lambda b: jnp.sum(run(data, b) ** 2))(
                create_first_right_hand_side()
            ),
            jax.grad(lambda b: jnp.sum(fn(data, b) ** 2))(
                create_first_right_hand_side()
            ),
            atol=1e-6,
        )


class TestCustomJvp:
    """A solve inside a `custom_jvp` function is threaded.

    `thread_custom_jvp_call` rebuilds the function so it takes and returns the solver
    state.
    """

    @pytest.mark.cpu_only
    def test_custom_jvp_solves_thread_one_state_by_default(
        self,
    ) -> None:
        """Custom JVP solves share one state by default.

        Two calls of a `custom_jvp` solve share one analysis. The jaxpr of the plain
        function has two `analyze` equations and the transformed jaxpr has one. The
        output matches the plain function.
        """
        tag = splx.create_sparsity_pattern_tag(BCOO.fromdense(create_matrix()))
        fn = _function_calling_solve_twice(create_custom_jvp_solve(tag))
        run = thread_solver_state(fn)
        assert jnp.allclose(
            run(create_sparse_data(), create_first_right_hand_side()),
            fn(create_sparse_data(), create_first_right_hand_side()),
            atol=1e-8,
        )
        threaded = make_jaxpr(lambda data: run(data, create_first_right_hand_side()))(
            create_sparse_data()
        )
        plain = make_jaxpr(lambda data: fn(data, create_first_right_hand_side()))(
            create_sparse_data()
        )
        assert count_primitive(plain.jaxpr, "analyze") == 2
        assert count_primitive(threaded.jaxpr, "analyze") == 1

    @pytest.mark.cpu_only
    def test_interpreter_calls_thread_custom_jvp_call_for_each_custom_jvp_solve(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """The interpreter calls `thread_custom_jvp_call` for each custom JVP solve.

        The registry maps the primitive name `custom_jvp_call` to
        `thread_custom_jvp_call`. This test calls the solve two times, so the handler is
        called two times. The output matches the plain function.
        """
        assert PRIMITIVE_THREADERS["custom_jvp_call"] is thread_custom_jvp_call
        calls = record_threader_calls(monkeypatch, "custom_jvp_call")
        tag = splx.create_sparsity_pattern_tag(BCOO.fromdense(create_matrix()))
        fn = _function_calling_solve_twice(create_custom_jvp_solve(tag))
        got = thread_solver_state(fn)(
            create_sparse_data(), create_first_right_hand_side()
        )
        assert calls == ["custom_jvp_call", "custom_jvp_call"]
        assert jnp.allclose(
            got, fn(create_sparse_data(), create_first_right_hand_side()), atol=1e-8
        )

    @pytest.mark.cpu_only
    def test_custom_jvp_threading_keeps_its_rule(
        self,
    ) -> None:
        """A threaded custom JVP solve keeps its rule.

        Derivatives of a threaded `custom_jvp` solve match the plain function in forward
        mode, in reverse mode and under `jax.jit`. The rule solves a tangent system. The
        threaded state depends on the primal values only, so the batched tangents of
        `jax.jacfwd` and the transposed solve of `jax.grad` work.
        """
        tag = splx.create_sparsity_pattern_tag(BCOO.fromdense(create_matrix()))
        fn = _function_calling_solve_twice(create_custom_jvp_solve(tag))
        run = thread_solver_state(fn)
        data, right_hand_side = create_sparse_data(), create_first_right_hand_side()
        assert jnp.allclose(
            jax.jacfwd(run)(data, right_hand_side),
            jax.jacfwd(fn)(data, right_hand_side),
            atol=1e-8,
        )
        _, tangent = jax.jvp(run, (data, right_hand_side), (data, right_hand_side))
        _, expected_tangent = jax.jvp(
            fn, (data, right_hand_side), (data, right_hand_side)
        )
        assert jnp.allclose(tangent, expected_tangent, atol=1e-8)

        def loss(function):
            return lambda values: jnp.sum(function(values, right_hand_side) ** 2)

        assert jnp.allclose(
            jax.jit(jax.grad(loss(run)))(data), jax.grad(loss(fn))(data), atol=1e-8
        )

    @pytest.mark.cpu_only
    def test_custom_jvp_solve_threads_through_a_scan(
        self,
    ) -> None:
        """A custom JVP solve threads through a scan.

        A `custom_jvp` solve in the body of a `jax.lax.scan` loop reuses the carried
        state on every step. The output and the `jax.jacfwd` of the transformed function
        match the plain function.
        """
        tag = splx.create_sparsity_pattern_tag(BCOO.fromdense(create_matrix()))
        solve = create_custom_jvp_solve(tag)

        def fn(data: jax.Array, right_hand_side: jax.Array) -> jax.Array:
            def step(value, _):
                return solve(data, right_hand_side + 0.1 * value), None

            return jax.lax.scan(step, right_hand_side, None, length=4)[0]

        run = thread_solver_state(fn)
        assert jnp.allclose(
            run(create_sparse_data(), create_first_right_hand_side()),
            fn(create_sparse_data(), create_first_right_hand_side()),
            atol=1e-8,
        )
        assert jnp.allclose(
            jax.jacfwd(run)(create_sparse_data(), create_first_right_hand_side()),
            jax.jacfwd(fn)(create_sparse_data(), create_first_right_hand_side()),
            atol=1e-8,
        )


class TestCustomVjp:
    """A solve inside a `custom_vjp` function is threaded.

    `thread_custom_vjp_call` threads the solver state through the forward and the
    backward function.
    """

    @pytest.mark.cpu_only
    @pytest.mark.parametrize("symbolic_zeros", [False, True])
    def test_custom_vjp_solves_thread_one_state_by_default(
        self, symbolic_zeros: bool
    ) -> None:
        """Custom VJP solves share one state by default.

        Two calls of a `custom_vjp` solve share one analysis. The gradient through their
        forward and backward functions matches the plain function. The test runs with
        and without symbolic zeros.
        """
        tag = splx.create_sparsity_pattern_tag(BCOO.fromdense(create_matrix()))
        fn = _function_calling_solve_twice(_custom_vjp_solve(tag, symbolic_zeros))
        run = thread_solver_state(fn)
        data, right_hand_side = create_sparse_data(), create_first_right_hand_side()
        assert jnp.allclose(
            run(data, right_hand_side), fn(data, right_hand_side), atol=1e-8
        )
        threaded = make_jaxpr(lambda values: run(values, right_hand_side))(data)
        assert count_primitive(threaded.jaxpr, "analyze") == 1

        def loss(function):
            return lambda values: jnp.sum(function(values, right_hand_side) ** 2)

        assert jnp.allclose(
            jax.jit(jax.grad(loss(run)))(data), jax.grad(loss(fn))(data), atol=1e-8
        )

    @pytest.mark.cpu_only
    def test_interpreter_calls_thread_custom_vjp_call_for_each_custom_vjp_solve(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """The interpreter calls `thread_custom_vjp_call` for each custom VJP solve.

        The registry maps the primitive name `custom_vjp_call` to
        `thread_custom_vjp_call`. This test calls the solve two times, so the handler is
        called two times. The output matches the plain function.
        """
        assert PRIMITIVE_THREADERS["custom_vjp_call"] is thread_custom_vjp_call
        calls = record_threader_calls(monkeypatch, "custom_vjp_call")
        tag = splx.create_sparsity_pattern_tag(BCOO.fromdense(create_matrix()))
        fn = _function_calling_solve_twice(_custom_vjp_solve(tag, False))
        got = thread_solver_state(fn)(
            create_sparse_data(), create_first_right_hand_side()
        )
        assert calls == ["custom_vjp_call", "custom_vjp_call"]
        assert jnp.allclose(
            got, fn(create_sparse_data(), create_first_right_hand_side()), atol=1e-8
        )

    @pytest.mark.cpu_only
    def test_custom_vjp_backward_solves_reuse_the_forward_analysis(
        self,
    ) -> None:
        """A custom VJP backward solve reuses the forward analysis.

        The backward function of a `custom_vjp` solves the transposed system. Because
        the backward function is traced, its solve is found. The jaxpr of `jax.grad` has
        four analyses for the plain function and one for the transformed function. The
        two gradients match.
        """
        tag = splx.create_sparsity_pattern_tag(BCOO.fromdense(create_matrix()))
        fn = _function_calling_solve_twice(_custom_vjp_solve(tag, False))
        run = thread_solver_state(fn)
        data, right_hand_side = create_sparse_data(), create_first_right_hand_side()

        def loss(function):
            return lambda values: jnp.sum(function(values, right_hand_side) ** 2)

        assert _analysis_count(jax.grad(loss(fn)), data) == 4
        assert _analysis_count(jax.grad(loss(run)), data) == 1
        assert jnp.allclose(
            jax.grad(loss(run))(data), jax.grad(loss(fn))(data), atol=1e-8
        )

    @pytest.mark.cpu_only
    def test_custom_vjp_backward_may_branch_on_a_concrete_residual(
        self,
    ) -> None:
        """A backward function can branch on a concrete residual.

        A backward function can branch in Python on a residual that is a concrete value.
        The loop adjoints of `equinox` do the same, so such a residual is not traced.
        The gradient with respect to the right-hand side matches the plain function.
        """
        indices = create_sparse_indices()
        tag = splx.create_sparsity_pattern_tag(BCOO.fromdense(create_matrix()))

        def operator_of(data: jax.Array) -> splx.BCOOLinearOperator:
            return splx.BCOOLinearOperator(
                BCOO((data, indices), shape=(3, 3)), tags=tag
            )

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

        run = thread_solver_state(fn)
        data, right_hand_side = create_sparse_data(), create_first_right_hand_side()
        assert jnp.allclose(
            jax.grad(lambda b: jnp.sum(run(data, b) ** 2))(right_hand_side),
            jax.grad(lambda b: jnp.sum(fn(data, b) ** 2))(right_hand_side),
            atol=1e-8,
        )

    @pytest.mark.cpu_only
    def test_custom_vjp_backward_without_a_solve_gives_its_cotangent(
        self,
    ) -> None:
        """A backward function without a solve gives its own cotangent.

        The forward function of a `custom_vjp` function solves, and the backward
        function does not. The gradient with respect to the right-hand side of the
        transformed function matches the gradient of the plain function.
        """
        indices = create_sparse_indices()
        tag = splx.create_sparsity_pattern_tag(BCOO.fromdense(create_matrix()))

        def operator_of(data: jax.Array) -> splx.BCOOLinearOperator:
            return splx.BCOOLinearOperator(
                BCOO((data, indices), shape=(3, 3)), tags=tag
            )

        @jax.custom_vjp
        def solve(data: jax.Array, right_hand_side: jax.Array) -> jax.Array:
            return lx.linear_solve(operator_of(data), right_hand_side, splx.KLU()).value

        def solve_forward(data, right_hand_side):
            solution = solve(data, right_hand_side)
            return solution, data

        def solve_backward(data, cotangent):
            return jnp.zeros_like(data), 3.0 * cotangent

        solve.defvjp(solve_forward, solve_backward)

        def fn(data: jax.Array, right_hand_side: jax.Array) -> jax.Array:
            return solve(data, right_hand_side) + solve(1.1 * data, right_hand_side)

        run = thread_solver_state(fn)
        data, right_hand_side = create_sparse_data(), create_first_right_hand_side()
        assert jnp.allclose(
            jax.grad(lambda b: jnp.sum(run(data, b)))(right_hand_side),
            jax.grad(lambda b: jnp.sum(fn(data, b)))(right_hand_side),
            atol=1e-8,
        )
