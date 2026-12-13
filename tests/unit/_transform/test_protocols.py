"""Demonstrations for `splineax._transform._protocols`."""

from __future__ import annotations

from collections.abc import Sequence

import jax
import jax.numpy as jnp
from jax import make_jaxpr
from jax.extend.core import Jaxpr, JaxprEqn
from jaxtyping import PyTree

import splineax as splx
from splineax._transform._equations import JaxprArgs, JaxprReturn, JaxprValue
from splineax._transform._interpreter import StateThreadingInterpreter
from splineax._transform._protocols import NestedInterpreter, PrimitiveThreader
from splineax._transform._solver_state import NoSolverState, ThreadedSolverState


def interpret_body_in_place(
    interpreter: NestedInterpreter, eqn: JaxprEqn, operands: JaxprArgs
) -> JaxprReturn:
    """Interpret the body of a `jit` equation with the interpreter that the caller
    passes."""
    body = eqn.params["jaxpr"]
    return interpreter.interpret(body.jaxpr, body.consts, operands)


class CountingInterpreter:
    """A `NestedInterpreter` that counts its calls and evaluates no equation."""

    def __init__(self) -> None:
        self.threaded_state = ThreadedSolverState(splx.KLU, NoSolverState())
        self.interpret_count = 0

    def create_child(self, solver_state: NoSolverState | PyTree) -> CountingInterpreter:
        """Return a new counting interpreter."""
        return CountingInterpreter()

    def interpret(
        self,
        jaxpr: Jaxpr,
        consts: Sequence[JaxprValue],
        args: Sequence[JaxprValue],
        tangent_args: Sequence[bool] = (),
    ) -> list[JaxprValue]:
        """Count the call, and return the arguments as the outputs."""
        self.interpret_count += 1
        return list(args)

    def interpret_nested_body(
        self,
        jaxpr: Jaxpr,
        consts: Sequence[JaxprValue],
        operands: Sequence[JaxprValue],
        state_leaves: list[JaxprValue],
        state_treedef: jax.tree_util.PyTreeDef,
        tangent_args: Sequence[bool] = (),
    ) -> tuple[list[JaxprValue], list[JaxprValue], jax.tree_util.PyTreeDef]:
        """Count the call, and return the operands with the state unchanged."""
        self.interpret_count += 1
        return list(operands), state_leaves, state_treedef


def create_jit_equation() -> JaxprEqn:
    """Return the equation of a jitted function that adds one."""
    closed = make_jaxpr(jax.jit(lambda x: x + 1.0))(jnp.arange(3.0))
    return closed.jaxpr.eqns[0]


def test_primitive_threader_is_called_with_an_interpreter_an_equation_and_operands() -> (
    None
):
    """A primitive threader takes an interpreter, an equation and operands.

    The `PrimitiveThreader` in this test interprets the body of a `jit` equation with
    the interpreter that it receives. The output is the operand plus one, which is the
    same as for an equation that is not jitted.
    """
    threader: PrimitiveThreader = interpret_body_in_place
    interpreter = StateThreadingInterpreter(
        ThreadedSolverState(splx.KLU, NoSolverState())
    )
    outputs = threader(interpreter, create_jit_equation(), [jnp.arange(3.0)])
    assert jnp.allclose(outputs[0], jnp.arange(3.0) + 1.0)


def test_nested_interpreter_is_satisfied_by_the_state_threading_interpreter() -> None:
    """`StateThreadingInterpreter` has the members of a `NestedInterpreter`.

    The interpreter of the transform has the members that a handler needs. A handler
    reads the solver state through `threaded_state`, and for a new interpreter this
    state is `NoSolverState`.
    """
    interpreter: NestedInterpreter = StateThreadingInterpreter(
        ThreadedSolverState(splx.KLU, NoSolverState())
    )
    assert interpreter.threaded_state.solver_state == NoSolverState()


def test_nested_interpreter_accepts_another_class_with_the_same_members() -> None:
    """Another class with the same members is a `NestedInterpreter`.

    A handler depends on the protocol, so another class can replace the interpreter. The
    `CountingInterpreter` in this test counts the calls and evaluates no equation. A
    handler that interprets a body with it counts one call and returns the operand
    unchanged.
    """
    interpreter = CountingInterpreter()
    nested: NestedInterpreter = interpreter
    outputs = interpret_body_in_place(nested, create_jit_equation(), [jnp.arange(3.0)])
    assert interpreter.interpret_count == 1
    assert jnp.allclose(outputs[0], jnp.arange(3.0))
