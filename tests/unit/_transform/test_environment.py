"""Demonstrations for `splineax._transform._environment`."""

from __future__ import annotations

import jax.numpy as jnp
from jax import make_jaxpr
from jax.extend.core import Jaxpr, JaxprEqn, Literal

from splineax._transform._environment import JaxprEnvironment


def create_product_jaxpr() -> Jaxpr:
    """Return the jaxpr of `x * y + 1.0`, which has one literal operand."""
    return make_jaxpr(lambda x, y: x * y + 1.0)(2.0, 3.0).jaxpr


def find_equation(jaxpr: Jaxpr, primitive_name: str) -> JaxprEqn:
    """Return the first equation in `jaxpr` with the primitive `primitive_name`."""
    return next(eqn for eqn in jaxpr.eqns if eqn.primitive.name == primitive_name)


def test_environment_reads_the_values_of_variables_and_literals() -> None:
    """An environment reads the value of a variable and a literal.

    A `JaxprEnvironment` stores the arguments of the jaxpr under their variables. The
    `read` call returns 2.0 and 3.0 for the two variables of `x * y + 1.0`. It returns
    1.0 for the literal operand of the `add` equation.
    """
    jaxpr = create_product_jaxpr()
    environment = JaxprEnvironment(jaxpr, [], [jnp.asarray(2.0), jnp.asarray(3.0)])
    first_variable, second_variable = jaxpr.invars
    assert environment.read(first_variable) == 2.0
    assert environment.read(second_variable) == 3.0
    literal = next(
        atom for atom in find_equation(jaxpr, "add").invars if isinstance(atom, Literal)
    )
    assert environment.read(literal) == 1.0


def test_environment_marks_the_operands_that_depend_on_a_tangent() -> None:
    """An environment tracks the operands that depend on a tangent.

    The environment is created with `tangent_args=(True, False)`. For the `mul`
    equation, `read_tangent_flags` returns the flags for the two operands in this order.
    After `write_outputs` with `depends_on_tangent=True`, the output variable is in
    `tangent_variables`. Then `read_tangent_flags` for the `add` equation returns true
    for that variable and false for the literal, because a literal never depends on a
    tangent.
    """
    jaxpr = create_product_jaxpr()
    arguments = [jnp.asarray(2.0), jnp.asarray(3.0)]
    environment = JaxprEnvironment(jaxpr, [], arguments, tangent_args=(True, False))
    assert environment.read_tangent_flags(find_equation(jaxpr, "mul")) == [True, False]
    product_variable = find_equation(jaxpr, "mul").outvars[0]
    environment.write_outputs(
        find_equation(jaxpr, "mul"), [jnp.asarray(6.0)], depends_on_tangent=True
    )
    assert product_variable in environment.tangent_variables
    assert environment.read_tangent_flags(find_equation(jaxpr, "add")) == [True, False]


def test_environment_writes_the_outputs_of_an_equation() -> None:
    """An environment stores the outputs of an equation.

    After `write_outputs` for the `mul` equation with `depends_on_tangent=False`, `read`
    returns the stored value 6.0 for the output variable. The set `tangent_variables`
    stays empty, because no operand depends on a tangent.
    """
    jaxpr = create_product_jaxpr()
    environment = JaxprEnvironment(jaxpr, [], [jnp.asarray(2.0), jnp.asarray(3.0)])
    equation = find_equation(jaxpr, "mul")
    environment.write_outputs(equation, [jnp.asarray(6.0)], depends_on_tangent=False)
    assert environment.read(equation.outvars[0]) == 6.0
    assert environment.tangent_variables == set()


def test_environment_substitutes_the_values_of_variables() -> None:
    """An environment substitutes the values of variables.

    The `substitute_values` call replaces the value of the first variable with 5.0, and
    `read` returns the new value. The second variable keeps its value 3.0.
    """
    jaxpr = create_product_jaxpr()
    environment = JaxprEnvironment(jaxpr, [], [jnp.asarray(2.0), jnp.asarray(3.0)])
    first_variable, second_variable = jaxpr.invars
    environment.substitute_values({first_variable: jnp.asarray(5.0)})
    assert environment.read(first_variable) == 5.0
    assert environment.read(second_variable) == 3.0
