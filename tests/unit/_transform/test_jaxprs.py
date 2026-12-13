"""Demonstrations for `splineax._transform._jaxprs`."""

from __future__ import annotations

import jax
import jax.core
import jax.numpy as jnp
import lineax as lx
import pytest
from jax import make_jaxpr
from jax.experimental.sparse import BCOO

import splineax as splx
from splineax._transform._jaxprs import (
    bind_equation,
    contains_selected_linear_solve,
    find_nested_jaxprs,
    prune_dead_equations,
    separate_constants,
)

from .conftest import (
    create_first_right_hand_side,
    create_matrix,
    create_second_right_hand_side,
    create_sparse_data,
    create_two_solve_function,
)

pytestmark = pytest.mark.usefixtures("enable_x64")


def test_find_nested_jaxprs_returns_the_bodies_of_an_equation() -> None:
    """An equation of a jitted function has the body of the function as a nested jaxpr.

    An equation without a body has no nested jaxpr.
    """
    closed = make_jaxpr(jax.jit(lambda x: x + 1.0))(jnp.ones(2))
    jit_equation = closed.jaxpr.eqns[0]
    nested = find_nested_jaxprs(jit_equation)
    assert len(nested) == 1
    assert nested[0].eqns[0].primitive.name == "add"
    assert find_nested_jaxprs(nested[0].eqns[0]) == []


@pytest.mark.cpu_only
def test_contains_selected_linear_solve_looks_into_nested_jaxprs() -> None:
    """A jaxpr contains a selected solve if a nested jaxpr contains one.

    A filter that does not select the solver of the solve gives false.
    """
    tag = splx.create_sparsity_pattern_tag(BCOO.fromdense(create_matrix()))
    closed = make_jaxpr(create_two_solve_function(tag))(
        create_sparse_data(),
        create_first_right_hand_side(),
        create_second_right_hand_side(),
    )
    assert contains_selected_linear_solve(closed.jaxpr, splx.KLU)
    assert not contains_selected_linear_solve(closed.jaxpr, lx.LU)


def test_contains_selected_linear_solve_is_false_without_a_solve() -> None:
    """A jaxpr without a solve does not contain a selected solve."""
    closed = make_jaxpr(lambda x: jnp.sin(x) + 1.0)(jnp.ones(2))
    assert not contains_selected_linear_solve(closed.jaxpr, splx.KLU)


def test_bind_equation_evaluates_an_equation_with_new_operands() -> None:
    """An equation is bound again with the primitive and the params of the equation.

    The result is a list of output values, also for a primitive with one output.
    """
    closed = make_jaxpr(lambda x: x * 2.0)(jnp.ones(2))
    outputs = bind_equation(closed.jaxpr.eqns[0], [jnp.arange(2.0), 3.0])
    assert len(outputs) == 1
    assert jnp.allclose(outputs[0], jnp.array([0.0, 3.0]))


def test_prune_dead_equations_removes_the_equations_that_nothing_reads() -> None:
    """A pruned jaxpr has no equation whose output is not read.

    The pruned jaxpr keeps each input, so it accepts the same arguments.
    """

    def function(x: jax.Array) -> jax.Array:
        # The exponential is dead code, because the function does not use it.
        jnp.exp(x)
        return x * 2.0

    traced = make_jaxpr(function)(jnp.ones(2))
    pruned = prune_dead_equations(traced)
    assert [eqn.primitive.name for eqn in traced.jaxpr.eqns] == ["exp", "mul"]
    assert [eqn.primitive.name for eqn in pruned.jaxpr.eqns] == ["mul"]
    assert len(pruned.jaxpr.invars) == len(traced.jaxpr.invars)


def test_separate_constants_moves_the_constants_to_the_first_invars() -> None:
    """A jaxpr with separated constants takes the constants as its first operands.

    The function also returns the values of the constants.
    """
    constant = jnp.arange(3.0)
    traced = make_jaxpr(lambda x: x + constant)(jnp.ones(3))
    assert len(traced.consts) == 1
    separated, values = separate_constants(traced)
    assert separated.consts == []
    assert len(separated.jaxpr.invars) == 2
    assert len(values) == 1
    assert jnp.allclose(values[0], constant)
    result = jax.core.eval_jaxpr(separated.jaxpr, [], values[0], jnp.ones(3))
    assert jnp.allclose(result[0], 1.0 + constant)
