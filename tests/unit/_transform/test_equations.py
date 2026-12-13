"""Demonstrations for `splineax._transform._equations`."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import lineax as lx
import numpy as np
import pytest
from jax import make_jaxpr
from jax.experimental.sparse import BCOO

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
from splineax._transform._solver_state import NoSolverState, ThreadedSolverState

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


def test_solver_filter_is_a_solver_class_or_a_predicate() -> None:
    """A `SolverFilter` is a solver class or a predicate that takes a solver.

    Both forms select the same solver in this case.
    """

    def select_klu(solver: lx.AbstractLinearSolver) -> bool:
        return isinstance(solver, splx.KLU)

    class_filter: SolverFilter = splx.KLU
    predicate_filter: SolverFilter = select_klu
    assert matches_solver_filter(splx.KLU(), class_filter)
    assert matches_solver_filter(splx.KLU(), predicate_filter)


def test_matches_solver_filter_rejects_a_solver_that_the_filter_does_not_select() -> (
    None
):
    """A solver filter rejects each solver that it does not select.

    The default dense solver `lineax.LU` is not a `splineax.KLU`.
    """
    assert not matches_solver_filter(lx.LU(), splx.KLU)
    assert not matches_solver_filter(lx.LU(), lambda solver: False)


def test_jaxpr_aliases_describe_the_values_of_an_equation() -> None:
    """The jaxpr aliases are lists of values that an equation reads and writes.

    A value is an array or a Python scalar from a literal.
    """
    value: JaxprValue = jnp.ones(2)
    operands: JaxprArgs = [value, 2.0]
    outputs: JaxprReturn = collect_runtime_values(operands)
    assert len(operands) == 2
    assert len(outputs) == 1


def test_collect_runtime_values_returns_the_array_leaves() -> None:
    """The array leaves of a pytree are the runtime values.

    A Python scalar and a string leaf are not runtime values.
    """
    tree = {"array": jnp.ones(2), "scalar": 3.0, "label": "text"}
    values = collect_runtime_values(tree)
    assert len(values) == 1
    assert jnp.allclose(values[0], jnp.ones(2))


@pytest.mark.cpu_only
def test_find_linear_solve_equation_returns_a_solve_equation() -> None:
    """A `linear_solve_p` equation is its own solve equation.

    An equation of another primitive has none.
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
def test_find_linear_solve_equation_unwraps_a_batched_solve() -> None:
    """A solve that `jax.vmap` batched is an equation of the primitive `vprim`.

    The function returns an equation of `linear_solve_p` with the same operands.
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
    batched_equation = next(eqn for eqn in inner.eqns if eqn.primitive.name == "vprim")
    solve_equation = find_linear_solve_equation(batched_equation)
    assert solve_equation is not None
    assert solve_equation.primitive.name == "linear_solve"
    assert solve_equation.invars == batched_equation.invars


@pytest.mark.cpu_only
def test_reconstruct_solve_arguments_recovers_the_static_solver() -> None:
    """The reconstructed arguments of a solve equation contain the six solve arguments.

    The solver is static, so it is available when the operands are placeholders. The
    operands must have the same count as the equation operands. A test of this function
    also checks the private encoding of `equinox`, so a change in `equinox` fails here.
    """
    tag = splx.create_sparsity_pattern_tag(BCOO.fromdense(create_matrix()))
    function = create_two_solve_function(tag)
    first_vector = create_first_right_hand_side()
    solve_equation, operands = find_first_solve(
        function, create_sparse_data(), first_vector, first_vector
    )
    arguments: SolveArguments = reconstruct_solve_arguments(solve_equation, operands)
    assert len(arguments) == 6
    assert isinstance(arguments[4], splx.KLU)
    placeholder_arguments = reconstruct_solve_arguments(
        solve_equation, [None] * len(solve_equation.invars)
    )
    assert isinstance(placeholder_arguments[4], splx.KLU)


@pytest.mark.cpu_only
def test_bind_linear_solve_returns_the_solution_the_result_and_the_statistics() -> None:
    """Binding the reconstructed arguments reproduces the solve.

    The first output is the solution, and the function returns the result code and the
    statistics after it.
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
def test_is_selected_linear_solve_applies_the_filter_to_the_solver() -> None:
    """A solve equation is selected if the filter selects its solver.

    An equation of another primitive is never selected.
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


@pytest.mark.cpu_only
def test_operator_depends_on_tangent_reads_the_flags_of_the_operator_operands() -> None:
    """The operator depends on a tangent if one of its operands is flagged.

    A flag on the vector alone does not make the operator depend on a tangent.
    """
    tag = splx.create_sparsity_pattern_tag(BCOO.fromdense(create_matrix()))
    function = create_two_solve_function(tag)
    first_vector = create_first_right_hand_side()
    solve_equation, _ = find_first_solve(
        function, create_sparse_data(), first_vector, first_vector
    )
    operand_count = len(solve_equation.invars)
    # Integer markers show which operand the vector is.
    markers = reconstruct_solve_arguments(solve_equation, list(range(operand_count)))
    vector_position = markers[2]
    vector_only = [position == vector_position for position in range(operand_count)]
    assert not operator_depends_on_tangent(solve_equation, [False] * operand_count)
    assert not operator_depends_on_tangent(solve_equation, vector_only)
    assert operator_depends_on_tangent(solve_equation, [True] * operand_count)


@pytest.mark.cpu_only
def test_find_state_substitutions_maps_the_state_operands_to_the_new_state() -> None:
    """Each state operand of a solve is mapped to the leaf of the new state.

    A new state with another structure gives an empty map, so the state that `lineax`
    created is kept.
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


@pytest.mark.cpu_only
def test_filter_primitive_round_trip() -> None:
    """Reconstructing and rebinding a `linear_solve_p` equation reproduces the solve, so
    a change in equinox's private encoding is caught here."""
    from lineax._solve import linear_solve_p

    indices = create_sparse_indices()

    def solve(data, b):
        op = splx.BCOOLinearOperator(BCOO((data, indices), shape=(3, 3)))
        return lx.linear_solve(op, b, splx.KLU()).value

    closed = make_jaxpr(solve)(create_sparse_data(), create_first_right_hand_side())

    # Running the interpreter reconstructs and rebinds the solve, so a matching output
    # is the round-trip through equinox's encoding.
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
