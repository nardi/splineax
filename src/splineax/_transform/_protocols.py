"""Contains `NestedInterpreter`, the protocol for the interpreter that the primitive
handlers use for nested jaxprs.

The handlers in `primitives` call the interpreter for the bodies in control flow and in
functions with custom derivatives. They depend on this protocol and not on
`StateThreadingInterpreter`, so that no handler module imports `_interpreter.py`.
"""

from collections.abc import Callable, Sequence
from typing import Protocol

import jax
from jax.extend.core import Jaxpr, JaxprEqn
from jaxtyping import PyTree

from splineax._transform._equations import JaxprArgs, JaxprReturn, JaxprValue
from splineax._transform._solver_state import NoSolverState, ThreadedSolverState

__all__ = ["NestedInterpreter", "PrimitiveThreader"]


class NestedInterpreter(Protocol):
    """A jaxpr interpreter that threads a solver state through a jaxpr and its nested
    bodies."""

    threaded_state: ThreadedSolverState
    """The solve filter and the solver state threaded so far."""

    def create_child(
        self, solver_state: NoSolverState | PyTree
    ) -> "NestedInterpreter": ...

    def interpret(
        self,
        jaxpr: Jaxpr,
        consts: Sequence[JaxprValue],
        args: Sequence[JaxprValue],
        tangent_args: Sequence[bool] = (),
    ) -> list[JaxprValue]: ...

    def interpret_nested_body(
        self,
        jaxpr: Jaxpr,
        consts: Sequence[JaxprValue],
        operands: Sequence[JaxprValue],
        state_leaves: list[JaxprValue],
        state_treedef: jax.tree_util.PyTreeDef,
        tangent_args: Sequence[bool] = (),
    ) -> tuple[list[JaxprValue], list[JaxprValue], jax.tree_util.PyTreeDef]: ...


PrimitiveThreader = Callable[[NestedInterpreter, JaxprEqn, JaxprArgs], JaxprReturn]
"""A handler that binds one equation with the solver state threaded through its body.

It takes the interpreter, the equation and the operand values, and returns the output
values. It reads and writes the solver state through `NestedInterpreter.threaded_state`.
"""
