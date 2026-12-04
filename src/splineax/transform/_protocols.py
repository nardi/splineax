"""The interface that the primitive handlers use to interpret nested jaxprs.

The handlers in `primitives` call back into the interpreter for the bodies of control flow
and of functions with custom derivatives. They depend on this Protocol and not on
`StateThreadingInterpreter`, so that no handler module imports the interpreter module.
"""

from collections.abc import Callable, Sequence
from typing import Any, Protocol

import jax
from jax.extend.core import Jaxpr, JaxprEqn
from jaxtyping import PyTree

from splineax.transform._solver_state import NoSolverState, ThreadedSolverState


class NestedInterpreter(Protocol):
    """An interpreter that threads a solver state through a jaxpr and its nested bodies."""

    threaded_state: ThreadedSolverState
    """The solve filter and the solver state threaded so far."""

    def create_child(
        self, solver_state: NoSolverState | PyTree
    ) -> "NestedInterpreter": ...

    def interpret(
        self,
        jaxpr: Jaxpr,
        consts: Sequence[Any],
        args: Sequence[Any],
        tangent_args: Sequence[bool] = (),
    ) -> list[Any]: ...

    def interpret_nested_body(
        self,
        jaxpr: Jaxpr,
        consts: Sequence[Any],
        operands: Sequence[Any],
        state_leaves: list[Any],
        state_treedef: jax.tree_util.PyTreeDef,
        tangent_args: Sequence[bool] = (),
    ) -> tuple[list[Any], list[Any], jax.tree_util.PyTreeDef]: ...


PrimitiveThreader = Callable[[NestedInterpreter, JaxprEqn, list[Any]], list[Any]]
"""A handler that binds one equation with the solver state threaded through its body.

It takes the interpreter, the equation and the operand values, and returns the output
values. It reads and writes the solver state through `NestedInterpreter.threaded_state`.
"""
