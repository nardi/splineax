"""Demonstrations for `splineax._transform._equations`."""

from __future__ import annotations

from typing import cast

import jax
import jax.numpy as jnp
import lineax as lx
import numpy as np
import pytest
from jax import make_jaxpr
from jax.experimental.sparse import BCOO
from jax.extend.core import Jaxpr, JaxprEqn
from jaxtyping import PyTree

import splineax as splx
from splineax._transform._equations import (
    JaxprArgs,
    JaxprReturn,
    JaxprValue,
    SolveArguments,
    SolverFilter,
    bind_linear_solve,
    collect_runtime_values,
    find_linear_solve_equation,
    find_state_substitutions,
    is_selected_linear_solve,
    matches_solver_filter,
    operator_depends_on_tangent,
    reconstruct_solve_arguments,
)
from splineax._transform._interpreter import StateThreadingInterpreter
from splineax._transform._jaxprs import find_nested_jaxprs
from splineax._transform._solver_state import NoSolverState, ThreadedSolverState

from .._solvers.jacobi_solver import JacobiSolver, JacobiState
from .conftest import (
    DENSE_MATRIX,
    create_first_right_hand_side,
    create_matrix,
    create_second_right_hand_side,
    create_sparse_data,
    create_sparse_indices,
    create_two_solve_function,
    find_first_solve,
)

pytestmark = pytest.mark.usefixtures("enable_x64")


class TestSolverFilters:
    """A solver filter selects the solves to thread.

    A filter is a solver class or a predicate that takes a solver.
    """

    def test_solver_filter_is_a_solver_class_or_a_predicate(
        self,
    ) -> None:
        """A solver filter is a solver class or a predicate.

        A `SolverFilter` is a solver class or a predicate that takes a solver. In this
        test, `matches_solver_filter` selects a `splineax.KLU` solver with the class
        `splineax.KLU` and with a predicate function. Both forms select the same solver.
        """

        def select_klu(solver: lx.AbstractLinearSolver) -> bool:
            return isinstance(solver, splx.KLU)

        class_filter: SolverFilter = splx.KLU
        predicate_filter: SolverFilter = select_klu
        assert matches_solver_filter(splx.KLU(), class_filter)
        assert matches_solver_filter(splx.KLU(), predicate_filter)

    def test_matches_solver_filter_rejects_a_solver_that_the_filter_does_not_select(
        self,
    ) -> None:
        """A solver filter rejects a solver that it does not select.

        The default dense solver `lineax.LU` is not a `splineax.KLU`. The
        `matches_solver_filter` call returns false for `lineax.LU` with the class
        `splineax.KLU` as filter. It also returns false with a predicate that always
        returns false.
        """
        assert not matches_solver_filter(lx.LU(), splx.KLU)
        assert not matches_solver_filter(lx.LU(), lambda solver: False)

    @pytest.mark.cpu_only
    def test_is_selected_linear_solve_applies_the_filter_to_the_solver(
        self,
    ) -> None:
        """A solve equation is selected if the filter selects its solver.

        The `is_selected_linear_solve` call returns true for a solve equation with the
        filter `splineax.KLU`. It returns false with the filter `lineax.LU`. An equation
        of another primitive, such as `add`, is never selected.
        """
        tag = splx.create_sparsity_pattern_tag(BCOO.fromdense(create_matrix()))
        function = create_two_solve_function(tag)
        first_vector = create_first_right_hand_side()
        solve_equation, _ = find_first_solve(
            function, create_sparse_data(), first_vector, first_vector
        )
        assert is_selected_linear_solve(solve_equation, splx.KLU)
        assert not is_selected_linear_solve(solve_equation, lx.LU)
        add_equation = make_jaxpr(lambda x: x + 1.0)(first_vector).jaxpr.eqns[0]
        assert not is_selected_linear_solve(add_equation, splx.KLU)


class TestEquationInspection:
    """The equation functions read the values of a solve equation.

    They find the solve equation, its runtime values and its tangent flags.
    """

    def test_jaxpr_aliases_describe_the_values_of_an_equation(
        self,
    ) -> None:
        """The jaxpr aliases describe the values of an equation.

        `JaxprArgs` and `JaxprReturn` are lists of values that an equation reads and
        writes. A `JaxprValue` is an array or a Python scalar from a literal. The test
        creates a `JaxprArgs` list of an array and a scalar. For this list,
        `collect_runtime_values` returns a `JaxprReturn` list with one value.
        """
        value: JaxprValue = jnp.ones(2)
        operands: JaxprArgs = [value, 2.0]
        outputs: JaxprReturn = collect_runtime_values(operands)
        assert len(operands) == 2
        assert len(outputs) == 1

    def test_collect_runtime_values_returns_the_array_leaves(
        self,
    ) -> None:
        """Runtime values are the array leaves of a pytree.

        Given a dictionary with an array, a Python scalar and a string,
        `collect_runtime_values` returns a list with the array only. The scalar and the
        string leaf are not runtime values.
        """
        tree = {"array": jnp.ones(2), "scalar": 3.0, "label": "text"}
        values = collect_runtime_values(tree)
        assert len(values) == 1
        assert jnp.allclose(values[0], jnp.ones(2))

    @pytest.mark.cpu_only
    def test_find_linear_solve_equation_returns_a_solve_equation(
        self,
    ) -> None:
        """A solve equation is its own linear solve equation.

        For a `linear_solve_p` equation, `find_linear_solve_equation` returns the
        equation itself. For an `add` equation, which has another primitive, it returns
        `None`.
        """
        tag = splx.create_sparsity_pattern_tag(BCOO.fromdense(create_matrix()))
        function = create_two_solve_function(tag)
        first_vector = create_first_right_hand_side()
        solve_equation, _ = find_first_solve(
            function, create_sparse_data(), first_vector, first_vector
        )
        assert find_linear_solve_equation(solve_equation) is solve_equation
        add_equation = make_jaxpr(lambda x: x + 1.0)(first_vector).jaxpr.eqns[0]
        assert find_linear_solve_equation(add_equation) is None

    @pytest.mark.cpu_only
    def test_find_linear_solve_equation_unwraps_a_batched_solve(
        self,
    ) -> None:
        """A batched solve is unwrapped to a linear solve equation.

        A solve that `jax.vmap` batched is an equation of the primitive `vprim` in the
        body of the `pjit` equation. The `find_linear_solve_equation` call returns an
        equation of `linear_solve_p` with the same operands.
        """
        tag = splx.create_sparsity_pattern_tag(BCOO.fromdense(create_matrix()))
        function = create_two_solve_function(tag)
        batched = jax.vmap(function, in_axes=(0, None, None))
        data = jnp.stack([create_sparse_data(), 2.0 * create_sparse_data()])
        closed = make_jaxpr(batched)(
            data, create_first_right_hand_side(), create_second_right_hand_side()
        )
        pjit_equation = closed.jaxpr.eqns[0]
        inner = pjit_equation.params["jaxpr"].jaxpr
        batched_equation = next(
            eqn for eqn in inner.eqns if eqn.primitive.name == "vprim"
        )
        solve_equation = find_linear_solve_equation(batched_equation)
        assert solve_equation is not None
        assert solve_equation.primitive.name == "linear_solve"
        assert solve_equation.invars == batched_equation.invars

    @pytest.mark.cpu_only
    def test_operator_depends_on_tangent_reads_the_flags_of_the_operator_operands(
        self,
    ) -> None:
        """An operator depends on a tangent through its operands.

        The `operator_depends_on_tangent` call takes a solve equation and one flag for
        each operand. It returns false if no flag is set. It returns false if only the
        flag of the vector is set. A flag on the vector alone does not make the operator
        depend on a tangent. It returns true if all flags are set.
        """
        tag = splx.create_sparsity_pattern_tag(BCOO.fromdense(create_matrix()))
        function = create_two_solve_function(tag)
        first_vector = create_first_right_hand_side()
        solve_equation, _ = find_first_solve(
            function, create_sparse_data(), first_vector, first_vector
        )
        operand_count = len(solve_equation.invars)
        # Integer markers show which operand the vector is.
        markers = reconstruct_solve_arguments(
            solve_equation, list(range(operand_count))
        )
        vector_position = markers[2]
        vector_only = [position == vector_position for position in range(operand_count)]
        assert not operator_depends_on_tangent(solve_equation, [False] * operand_count)
        assert not operator_depends_on_tangent(solve_equation, vector_only)
        assert operator_depends_on_tangent(solve_equation, [True] * operand_count)

    @pytest.mark.cpu_only
    def test_find_state_substitutions_maps_the_state_operands_to_the_new_state(
        self,
    ) -> None:
        """State operands map to the leaves of the new state.

        The `find_state_substitutions` call maps each state operand of a solve equation
        to the leaf of the new state. The keys of the map are operands of the equation.
        A new state of `None` has another structure and gives an empty map, so the state
        that `lineax` created is kept.
        """
        tag = splx.create_sparsity_pattern_tag(BCOO.fromdense(create_matrix()))
        function = create_two_solve_function(tag)
        first_vector = create_first_right_hand_side()
        solve_equation, operands = find_first_solve(
            function, create_sparse_data(), first_vector, first_vector
        )
        state = reconstruct_solve_arguments(solve_equation, operands)[1]
        substitutions = find_state_substitutions(solve_equation, state)
        assert set(substitutions) <= set(solve_equation.invars)
        assert find_state_substitutions(solve_equation, None) == {}


_TAG = splx.create_sparsity_pattern_tag(BCOO.fromdense(create_matrix()))
"""The sparsity pattern tag of the test matrix."""

_INDICES = create_sparse_indices()
"""The indices of the sparse test matrix."""


def _solve_with_state(
    data: jax.Array, right_hand_side: jax.Array
) -> tuple[jax.Array, PyTree]:
    """Solve with `KLU`, and return the solution value and the solver state."""
    operator = splx.BCOOLinearOperator(BCOO((data, _INDICES), shape=(3, 3)), tags=_TAG)
    solution, state = splx.linear_solve(operator, right_hand_side, splx.KLU())
    return solution.value, state


def _find_solve_equation(jaxpr: Jaxpr) -> JaxprEqn | None:
    """Return the first `linear_solve_p` equation in a jaxpr, including nested ones."""
    for equation in jaxpr.eqns:
        solve_equation = find_linear_solve_equation(equation)
        if solve_equation is not None:
            return solve_equation
        for nested in find_nested_jaxprs(equation):
            found = _find_solve_equation(nested)
            if found is not None:
                return found
    return None


def _create_solve_equation_and_state() -> tuple[JaxprEqn, PyTree]:
    """Return the `linear_solve_p` equation of a `KLU` solve and its concrete state."""
    jaxpr = jax.make_jaxpr(lambda data, rhs: _solve_with_state(data, rhs)[0])(
        create_sparse_data(), create_first_right_hand_side()
    )
    _, state = _solve_with_state(create_sparse_data(), create_first_right_hand_side())
    solve_equation = _find_solve_equation(jaxpr.jaxpr)
    assert solve_equation is not None
    return solve_equation, state


class TestStateSubstitutions:
    """A new state replaces only the operands that fit.

    `find_state_substitutions` returns an empty map when a leaf of the new state does
    not fit its operand in the solve equation. It leaves out an operand that the solve
    reads twice and a leaf that is static in the equation.
    """

    def test_state_with_a_python_leaf_gives_no_substitutions(
        self,
    ) -> None:
        """A state with a leaf that is no array gives no substitutions.

        The new state has the same structure as the state of a `KLU` solve, but each
        leaf is the Python float `0.0`. `find_state_substitutions` returns an empty map.
        """
        equation, state = _create_solve_equation_and_state()
        new_state = jax.tree_util.tree_map(lambda leaf: 0.0, state)
        assert find_state_substitutions(equation, new_state) == {}

    def test_state_leaf_with_another_shape_gives_no_substitutions(
        self,
    ) -> None:
        """A state leaf with another shape gives no substitutions.

        Each leaf of the new state has an extra axis of size 2, so it differs in shape
        from the operands of a `KLU` solve equation. `find_state_substitutions` returns
        an empty map.
        """
        equation, state = _create_solve_equation_and_state()
        new_state = jax.tree_util.tree_map(
            lambda leaf: jnp.zeros(leaf.shape + (2,), leaf.dtype), state
        )
        assert find_state_substitutions(equation, new_state) == {}

    def test_operand_read_twice_is_not_substituted(
        self,
    ) -> None:
        """An operand that the solve reads twice is not substituted.

        The test replaces the state operand at position 3 of a `KLU` solve equation with
        the operator operand at position 1, so the equation reads that operand twice.
        The map from `find_state_substitutions` has no entry for it.
        """
        equation, state = _create_solve_equation_and_state()
        invars = list(equation.invars)
        # The state leaf at position 3 reads the same var as the operator operand at 1.
        invars[3] = equation.invars[1]
        duplicated = equation.replace(invars=invars)
        substitutions = find_state_substitutions(duplicated, state)
        assert equation.invars[1] not in substitutions

    def test_static_state_leaf_is_not_substituted(
        self,
    ) -> None:
        """A static state leaf gets no substitution.

        A `JacobiState` has a Python float as its diagonal, which the solve equation
        keeps static. For a new state with a Python float diagonal,
        `find_state_substitutions` maps only the array leaf. The map has one entry, and
        its value is the new matrix.
        """
        operator = lx.MatrixLinearOperator(2.0 * jnp.eye(3))
        # The field annotation requires an array, so the cast hides the Python float
        # from the type check.
        state = JacobiState(
            cast(jax.Array, 2.0), lx.MatrixLinearOperator(3.0 * jnp.eye(3))
        )
        jaxpr = jax.make_jaxpr(
            lambda vector: (
                lx.linear_solve(operator, vector, JacobiSolver(), state=state).value
            )
        )(jnp.ones(3))
        equation = _find_solve_equation(jaxpr.jaxpr)
        assert equation is not None
        new_matrix = 5.0 * jnp.eye(3)
        # The new state also has a Python float as its diagonal.
        new_state = JacobiState(
            cast(jax.Array, 4.0), lx.MatrixLinearOperator(new_matrix)
        )
        substitutions = find_state_substitutions(equation, new_state)
        assert len(substitutions) == 1
        assert next(iter(substitutions.values())) is new_matrix


class TestRebinding:
    """A solve equation is rebuilt from its arguments.

    The reconstructed arguments bind a solve that gives the same outputs.
    """

    @pytest.mark.cpu_only
    def test_reconstruct_solve_arguments_recovers_the_static_solver(
        self,
    ) -> None:
        """Reconstructed solve arguments contain the static solver.

        The `reconstruct_solve_arguments` call returns the six solve arguments of a
        solve equation. The fifth argument is the `splineax.KLU` solver. The solver is
        static, so it is available when each operand is `None`. The list of operands has
        the same length as the list of equation operands. This test checks the private
        encoding of `equinox`, so a change in `equinox` fails here.
        """
        tag = splx.create_sparsity_pattern_tag(BCOO.fromdense(create_matrix()))
        function = create_two_solve_function(tag)
        first_vector = create_first_right_hand_side()
        solve_equation, operands = find_first_solve(
            function, create_sparse_data(), first_vector, first_vector
        )
        arguments: SolveArguments = reconstruct_solve_arguments(
            solve_equation, operands
        )
        assert len(arguments) == 6
        assert isinstance(arguments[4], splx.KLU)
        placeholder_arguments = reconstruct_solve_arguments(
            solve_equation, [None] * len(solve_equation.invars)
        )
        assert isinstance(placeholder_arguments[4], splx.KLU)

    @pytest.mark.cpu_only
    def test_bind_linear_solve_returns_the_solution_the_result_and_the_statistics(
        self,
    ) -> None:
        """`bind_linear_solve` reproduces a solve from its arguments.

        The `bind_linear_solve` call takes the reconstructed arguments of a solve
        equation. The first output is the solution, and the result code and the
        statistics follow it. The test compares the solution with `numpy.linalg.solve`,
        with a tolerance of 1e-8.
        """
        tag = splx.create_sparsity_pattern_tag(BCOO.fromdense(create_matrix()))
        function = create_two_solve_function(tag)
        first_vector = create_first_right_hand_side()
        solve_equation, operands = find_first_solve(
            function, create_sparse_data(), first_vector, first_vector
        )
        arguments = reconstruct_solve_arguments(solve_equation, operands)
        solution, _, _ = bind_linear_solve(arguments)
        assert jnp.allclose(
            solution, np.linalg.solve(DENSE_MATRIX, np.asarray(first_vector)), atol=1e-8
        )

    @pytest.mark.cpu_only
    def test_filter_primitive_round_trip(
        self,
    ) -> None:
        """A solve equation is reproduced by reconstruction and binding.

        The interpreter reconstructs the arguments of a `linear_solve_p` equation and
        binds the solve again. With a filter that selects no solver, the output matches
        the plain function with a tolerance of 1e-8. The reconstruction also recovers
        the static solver `splineax.KLU` from a solve equation with `None` operands. A
        change in the private encoding of `equinox` fails this test.
        """
        from lineax._solve import linear_solve_p

        indices = create_sparse_indices()

        def solve(data, b):
            op = splx.BCOOLinearOperator(BCOO((data, indices), shape=(3, 3)))
            return lx.linear_solve(op, b, splx.KLU()).value

        closed = make_jaxpr(solve)(create_sparse_data(), create_first_right_hand_side())

        # Running the interpreter reconstructs and rebinds the solve, so a matching
        # output is the round-trip through equinox's encoding.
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
