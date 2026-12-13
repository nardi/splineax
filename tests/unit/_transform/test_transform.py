"""Tests for `thread_solver_state` in `splineax._transform._transform`."""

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
from splineax._transform._transform import thread_solver_state

from ...conftest import SparseSolverCase
from ..conftest import (
    RIGHT_HAND_SIDE,
    SQUARE_MATRIX,
    create_chained_solves,
    list_operations,
)
from .conftest import (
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

    The solver is the linear solver of Newton and of the implicit adjoint. The function
    is linear, so the gradient of the sum of the root is the sum of the columns of the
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

        return jnp.sum(thread_solver_state(solve)())

    gradient = jax.jit(jax.grad(sum_of_root))(jnp.array([2.0, -8.0]))
    assert jnp.allclose(gradient, jnp.sum(jnp.linalg.inv(dense), axis=0), atol=1e-8)


class TestResults:
    """The transformed function returns the same values as the plain function.

    The values are equal under JAX transforms and for each solver.
    """

    @pytest.mark.usefixtures("enable_x64")
    @pytest.mark.cpu_only
    def test_output_matches_untransformed(
        self,
    ) -> None:
        """The transform returns the output of the function.

        By default, `thread_solver_state` returns the output of the function with no
        state. For a function with two solves, both outputs match the plain function
        with a tolerance of 1e-8.
        """
        fn = create_two_solve_function(
            splx.create_sparsity_pattern_tag(BCOO.fromdense(create_matrix()))
        )
        run = thread_solver_state(fn)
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
    def test_composes_with_jit_vmap_and_diff(
        self,
    ) -> None:
        """The transform composes with `jax.jit`, `jax.vmap` and derivatives.

        The functions `jax.jit`, `jax.vmap`, `jax.jacfwd` and `jax.jacrev` return the
        same values for the transformed function and for the plain function, with a
        tolerance of 1e-8. The test applies them to the first output of a function with
        two solves.
        """
        tag = splx.create_sparsity_pattern_tag(BCOO.fromdense(create_matrix()))
        fn = create_two_solve_function(tag)
        run = thread_solver_state(fn)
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
        assert jnp.allclose(
            jax.vmap(first)(batch), jax.vmap(first_plain)(batch), atol=1e-8
        )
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
    def test_differentiates_through_the_matrix(
        self,
    ) -> None:
        """A gradient with respect to the matrix values matches.

        The `jax.grad` of the squared sum of the first output returns the same gradient
        for the transformed and the plain function. The gradient is with respect to the
        matrix values, and the tolerance is 1e-6.
        """
        tag = splx.create_sparsity_pattern_tag(BCOO.fromdense(create_matrix()))
        fn = create_two_solve_function(tag)
        run = thread_solver_state(fn)

        def loss(data, algorithm):
            return jnp.sum(
                algorithm(
                    data,
                    create_first_right_hand_side(),
                    create_second_right_hand_side(),
                )[0]
                ** 2
            )

        grad_run = jax.grad(lambda d: loss(d, run))(create_sparse_data())
        grad_plain = jax.grad(lambda d: loss(d, fn))(create_sparse_data())
        assert jnp.allclose(grad_run, grad_plain, atol=1e-6)

    @pytest.mark.usefixtures("enable_x64")
    @pytest.mark.cpu_only
    def test_vmap_over_operators_agrees_both_ways(
        self,
    ) -> None:
        """The order of `jax.vmap` and the transform does not matter.

        The test batches the matrix values with three scale factors. A `jax.vmap` of the
        transformed function matches a `jax.vmap` of the plain function. A transform of
        a `jax.vmap` of the function matches it too. The tolerance is 1e-8.
        """
        tag = splx.create_sparsity_pattern_tag(BCOO.fromdense(create_matrix()))
        indices = create_sparse_indices()

        def fn(data, b):
            operator = splx.BCOOLinearOperator(
                BCOO((data, indices), shape=(3, 3)), tags=tag
            )
            return lx.linear_solve(operator, b, splx.KLU()).value

        scales = jnp.array([1.0, 2.0, 0.5])
        batched_data = scales[:, None] * create_sparse_data()[None, :]

        outer = jax.vmap(thread_solver_state(fn))(
            batched_data, jnp.stack([create_first_right_hand_side()] * 3)
        )
        inner = thread_solver_state(jax.vmap(fn))(
            batched_data, jnp.stack([create_first_right_hand_side()] * 3)
        )
        reference = jax.vmap(fn)(
            batched_data, jnp.stack([create_first_right_hand_side()] * 3)
        )
        assert jnp.allclose(outer, reference, atol=1e-8)
        assert jnp.allclose(inner, reference, atol=1e-8)

    @pytest.mark.usefixtures("enable_x64")
    @pytest.mark.cpu_only
    def test_vmap_over_operators_while_profiling(
        self,
    ) -> None:
        """A batched operator runs while a profile is active.

        A `jax.vmap` of the transformed function with a batched operator runs while a
        profile is active. `KLU` has no batching rule for `analyze`. The records of
        `init` do not batch the indices of the matrix, which are equal for each element
        of the batch. The output matches the plain function, and the profile has one
        `analyze` record.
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
            outer = jax.vmap(thread_solver_state(fn))(batched_data, vectors)
        assert jnp.allclose(outer, jax.vmap(fn)(batched_data, vectors), atol=1e-8)
        assert [record.operation for record in profile.records].count("analyze") == 1

    @pytest.mark.usefixtures("enable_x64")
    @pytest.mark.cudss_gpu
    def test_cudss_state_threads_through_the_transform(
        self,
    ) -> None:
        """A `CuDSS` state threads through the transform on a GPU.

        On a GPU, the transform threads a `CuDSS` state like any other state. The output
        matches the plain function. Two solves with one pattern analyze it once, so the
        transformed jaxpr has one `CuDSS` analyze call and the plain jaxpr has two.
        """
        tag = splx.create_sparsity_pattern_tag(BCOO.fromdense(create_matrix()))
        fn = create_two_solve_function(tag, splx.CuDSS())
        run = thread_solver_state(fn)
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


class TestFinalState:
    """The final state is returned or released.

    `return_final_state` selects the return value, and a released state frees each
    factorization.
    """

    @pytest.mark.usefixtures("enable_x64")
    @pytest.mark.cpu_only
    def test_return_final_state_paths(
        self,
    ) -> None:
        """`return_final_state` controls whether the state is returned.

        The argument chooses between returning the final state and releasing it. For a
        function with one output, the two shapes stay unambiguous, which are an array
        alone and an array with the state. With no initial state and the default
        argument, the output is an array alone. With `return_final_state=True`, or with
        a state passed at call time, the output is paired with the state. With
        `return_final_state=False`, the output is an array alone, although a state was
        threaded.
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
        out = thread_solver_state(fn)(
            create_sparse_data(), create_first_right_hand_side()
        )
        assert isinstance(out, jax.Array)
        assert jnp.allclose(out, expected, atol=1e-8)

        # Explicit true: the output paired with the state.
        keep = thread_solver_state(fn, return_final_state=True)
        out_true, state = keep(create_sparse_data(), create_first_right_hand_side())
        assert jnp.allclose(out_true, expected, atol=1e-8)

        # Default with an initial state passed at call time: the pair again.
        out_seed, seeded = thread_solver_state(fn)(
            create_sparse_data(), create_first_right_hand_side(), state=state
        )
        assert jnp.allclose(out_seed, expected, atol=1e-8)
        seeded.release()

        # Explicit false: the output alone even though a state was threaded.
        out_false = thread_solver_state(fn, return_final_state=False)(
            create_sparse_data(), create_first_right_hand_side()
        )
        assert isinstance(out_false, jax.Array)
        assert jnp.allclose(out_false, expected, atol=1e-8)

    @pytest.mark.usefixtures("enable_x64")
    def test_release_frees_the_factorization_of_a_tangent_solve(
        self,
        sparse_solver: SparseSolverCase,
    ) -> None:
        """The final state contains the factorization of a tangent solve.

        The tangent solve of the rule refactors the threaded state. The `release` at the
        end of the function reads the state from after that refactor. The solver then
        does not rebuild a factorization that the `release` freed too early. The test
        checks that a second call of the jitted `jax.jacfwd` adds no rebuild and returns
        the inverse of the matrix.
        """
        tag = splx.create_sparsity_pattern_tag(BCOO.fromdense(create_matrix()))
        solve = create_custom_jvp_solve(tag, sparse_solver.make_solver())
        run = thread_solver_state(lambda data, b: solve(data, b))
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
        self, transformation, sparse_solver: SparseSolverCase
    ) -> None:
        """A kept final state releases after a derivative.

        The transform keeps the final state with `return_final_state=True`. The test
        tracks the state with the Jacobian and releases it after the solves, for
        `jax.jacfwd` and `jax.jacrev`. A second call adds no rebuild and returns the
        inverse of the matrix.
        """
        tag = splx.create_sparsity_pattern_tag(BCOO.fromdense(create_matrix()))
        solve = create_custom_jvp_solve(tag, sparse_solver.make_solver())
        run = thread_solver_state(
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


class TestImplicitAdjoints:
    """The transform threads the solves of an implicit adjoint.

    A root find with an implicit adjoint reuses its factorization below a Jacobian.
    """

    @pytest.mark.usefixtures("enable_x64")
    def test_reverse_mode_of_an_implicit_adjoint(
        self, sparse_solver: SparseSolverCase
    ) -> None:
        """Reverse mode through an implicit adjoint is correct.

        A sparse solver does both solves of a root find, which are the Newton step and
        the implicit adjoint. The jitted `jax.grad` of the sum of the root equals the
        sum of the columns of the inverse of the matrix. The tolerance is 1e-8.
        """
        _check_gradient_of_root(sparse_solver.make_solver)

    @pytest.mark.usefixtures("enable_x64")
    @pytest.mark.cpu_only
    @pytest.mark.parametrize("iterative", [True, False])
    def test_reverse_mode_of_an_implicit_adjoint_with_the_default_solver(
        self,
        iterative: bool,
    ) -> None:
        """Reverse mode works with the default sparse solver.

        The `splineax.AutoSparseLinearSolver` does both solves of a root find, with the
        argument `iterative` set to true and to false. The jitted `jax.grad` of the sum
        of the root equals the sum of the columns of the inverse of the matrix. The
        tolerance is 1e-8.
        """
        _check_gradient_of_root(
            lambda: splx.AutoSparseLinearSolver(iterative=iterative)
        )

    @pytest.mark.usefixtures("enable_x64")
    @pytest.mark.parametrize("transformation", [jax.jacfwd, jax.jacrev])
    def test_jacobian_inside_the_transform_does_not_rebuild(
        self, transformation, sparse_solver: SparseSolverCase
    ) -> None:
        """A Jacobian inside the transform does not rebuild a factorization.

        A root find with an implicit adjoint reuses its factorization below a Jacobian.
        The Jacobian transformation batches the solve of the adjoint. The transform
        threads it, so the last factorization is freed and no call builds it again. A
        second jitted call adds no rebuild and matches the untransformed function. For
        `jax.jacfwd`, the profile of a new function has one `init` record without a
        solver name.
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
        run = jax.jit(thread_solver_state(transformation(find_root)))
        jax.block_until_ready(run(right_hand_side))
        rebuilds_before = sparse_solver.rebuild_total()
        result = jax.block_until_ready(run(right_hand_side))
        assert jnp.allclose(result, expected, atol=1e-8)
        assert sparse_solver.rebuild_total() == rebuilds_before
        # A new function stages again, because a profile is active now.
        profiled = jax.jit(thread_solver_state(transformation(find_root)))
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
        self,
        sparse_solver: SparseSolverCase,
    ) -> None:
        """A `jax.jacrev` inside the transform records one state.

        The profile of a root find below `jax.jacrev` has one sequence. The backward
        pass of `jax.jacrev` holds the `init` of the adjoint solve in a different jaxpr
        than the solve. The transform replaces that `init`, so nothing uses its result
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

        run = jax.jit(thread_solver_state(jax.jacrev(find_root)))
        profile = splx.create_solve_profile()
        with profile:
            jax.block_until_ready(run(jnp.linspace(1.0, 2.0, size)))
        assert len(profile.sequences) == 1


class TestProfiles:
    """The profile of a transformed function shows one solve sequence.

    The records match the records of solves that use a state directly.
    """

    @pytest.mark.cpu_only
    def test_stateful_transform_profiles_one_sequence_in_program_order(
        self,
        enable_x64: None,
    ) -> None:
        """A jitted transform records one sequence in program order.

        A jitted `thread_solver_state` function calls `lineax.linear_solve` directly for
        two solves. The profile has one sequence. The records without a solver name are
        `init`, `compute`, `track`, `update`, `compute`, `track` and `release`, in this
        order, and `analyze` appears once. The `init` that `lineax` runs itself has no
        record, because the transform uses the threaded state instead and removes this
        `init`.
        """
        sparsity = BCOO.fromdense(SQUARE_MATRIX)
        tag = splx.create_sparsity_pattern_tag(sparsity)
        first = splx.BCOOLinearOperator(sparsity, tags=tag)
        second = splx.BCOOLinearOperator(BCOO.fromdense(2.0 * SQUARE_MATRIX), tags=tag)

        @eqx.filter_jit
        @thread_solver_state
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
        self,
        enable_x64: None,
        transform: Callable[[Callable[[Array, Array], Array]], Callable[..., Any]],
        batch_rhs: bool,
    ) -> None:
        """A transform records the same operations as hand-written solves.

        Direct `lineax.linear_solve` calls that `thread_solver_state` transforms record
        the same operations as stateful solves. The stateful solves call
        `splineax.linear_solve` with a state, and the transform threads a state through
        the direct calls. The operations are in the same order. The comparison runs
        under `equinox.filter_jit`, `jax.vmap`, `jax.jacfwd` and `jax.grad`.
        """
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
            thread_solver_state(naive_solves),
        ):
            profile = splx.create_solve_profile()
            with profile:
                jax.block_until_ready(transform(fn)(sparsity.data, rhs))
            profiles.append(profile)
        hand_written, transformed = profiles

        def operations(profile: splx.SolveProfile) -> list[tuple[str | None, str]]:
            return [(record.solver, record.operation) for record in profile.records]

        assert operations(transformed) == operations(hand_written)
