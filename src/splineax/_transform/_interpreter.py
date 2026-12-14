"""Contains `StateThreadingInterpreter`, the jaxpr interpreter that threads a solver
state through the solves in a jaxpr.

The interpreter evaluates the equations in a jaxpr in order. It passes a selected solve
to the handlers in `primitives._linear_solve`, and each primitive in the handler table
in `primitives` to its handler. It binds each other equation again without a change. The
handlers get the interpreter through the `NestedInterpreter` protocol, so they do not
import this module.
"""

from collections.abc import Sequence
from typing import cast

import jax
from jax.extend.core import ClosedJaxpr, Jaxpr, JaxprEqn, Primitive
from jaxtyping import PyTree
from lineax._solve import linear_solve_p

from splineax._jax_internals import as_closed_jaxpr
from splineax._transform._environment import JaxprEnvironment
from splineax._transform._equations import (
    JaxprValue,
    bind_linear_solve,
    collect_runtime_values,
    find_linear_solve_equation,
    is_selected_linear_solve,
    operator_depends_on_tangent,
    reconstruct_solve_arguments,
)
from splineax._transform._jaxprs import (
    bind_equation,
    contains_selected_linear_solve,
    find_nested_jaxprs,
)
from splineax._transform._solver_state import NoSolverState, ThreadedSolverState
from splineax._transform.primitives import (
    PRIMITIVE_THREADERS,
    thread_batched_linear_solve,
    thread_linear_solve,
)

__all__ = ["StateThreadingInterpreter"]

_INLINE_PRIMITIVES = frozenset({"pjit", "jit", "closed_call", "core_call"})
"""The higher-order primitives whose body the interpreter inlines.

These primitives only stage their body, so the values are the same if the interpreter
evaluates the body in place. `lineax` calls each solve inside one of these primitives,
so the interpreter must inline them to find the solves.
"""


class StateThreadingInterpreter:
    """A jaxpr interpreter like `jax.core.eval_jaxpr`, which threads one solver state
    through the solves."""

    threaded_state: ThreadedSolverState
    """The solve filter and the solver state threaded so far."""

    def __init__(self, threaded_state: ThreadedSolverState) -> None:
        self.threaded_state = threaded_state

    def create_child(
        self, solver_state: NoSolverState | PyTree
    ) -> "StateThreadingInterpreter":
        """Return an interpreter for a nested body, with `solver_state` as its initial
        solver state.

        The child has the same solve filter and a separate `ThreadedSolverState`. The
        parent gets the child solver state only if the parent calls
        `adopt_nested_solver_state`.
        """
        return StateThreadingInterpreter(
            ThreadedSolverState(self.threaded_state.solver_filter, solver_state)
        )

    def interpret(
        self,
        jaxpr: Jaxpr,
        consts: Sequence[JaxprValue],
        args: Sequence[JaxprValue],
        tangent_args: Sequence[bool] = (),
    ) -> list[JaxprValue]:
        """Evaluate `jaxpr` with the argument values `args`, and return its output
        values.

        `tangent_args` marks the arguments that are tangents. A solve that depends on
        one of them uses the threaded state, but the threaded state does not depend on
        the tangent, see `thread_linear_solve`.
        """
        environment = JaxprEnvironment(jaxpr, consts, args, tangent_args)
        for eqn in jaxpr.eqns:
            operands = [environment.read(atom) for atom in eqn.invars]
            operand_is_tangent = environment.read_tangent_flags(eqn)
            outputs = self.thread_equation(
                eqn, operands, environment, operand_is_tangent
            )
            environment.write_outputs(eqn, outputs, any(operand_is_tangent))
        return [environment.read(atom) for atom in jaxpr.outvars]

    def thread_equation(
        self,
        eqn: JaxprEqn,
        operands: list[JaxprValue],
        environment: JaxprEnvironment,
        operand_is_tangent: Sequence[bool] = (),
    ) -> list[JaxprValue]:
        """Return the output values that `eqn` produces, and thread the solver state
        through a selected solve.

        A selected `linear_solve_p` is threaded, and so is a selected solve that
        `jax.vmap` batched if only its vector is batched. The body that an inline
        primitive has is interpreted in place. A higher-order primitive without a
        handler that contains a selected solve raises an error. Each other equation is
        bound again, as in `jax.core.eval_jaxpr`. A threaded solve can change
        `environment`, see `thread_linear_solve`.
        """
        primitive: Primitive = eqn.primitive
        solver_filter = self.threaded_state.solver_filter
        if primitive is linear_solve_p:
            arguments = reconstruct_solve_arguments(eqn, operands)
            if self.threaded_state.selects_solver(arguments[4]):
                return thread_linear_solve(
                    self.threaded_state,
                    eqn,
                    arguments,
                    environment,
                    depends_on_tangent=any(operand_is_tangent),
                    operator_depends_on_tangent=operator_depends_on_tangent(
                        eqn, operand_is_tangent
                    ),
                )
            return collect_runtime_values(bind_linear_solve(arguments))

        solve_eqn = find_linear_solve_equation(eqn)
        if solve_eqn is not None and is_selected_linear_solve(eqn, solver_filter):
            threaded = thread_batched_linear_solve(
                self.threaded_state, eqn, solve_eqn, operands, environment
            )
            if threaded is not None:
                return threaded

        if primitive.name in _INLINE_PRIMITIVES:
            inner = as_closed_jaxpr(cast(Jaxpr | ClosedJaxpr, eqn.params["jaxpr"]))
            return self.interpret(
                inner.jaxpr, inner.consts, operands, operand_is_tangent
            )

        nested = find_nested_jaxprs(eqn)
        if any(
            contains_selected_linear_solve(inner, solver_filter) for inner in nested
        ):
            threader = PRIMITIVE_THREADERS.get(primitive.name)
            if threader is not None:
                return threader(self, eqn, operands)
            raise NotImplementedError(
                "`thread_solver_state` cannot thread a solver state through a "
                f"solve inside `{primitive.name}`. Move the solve out of it, or drop "
                "the transform for this function."
            )

        return bind_equation(eqn, operands)

    def interpret_nested_body(
        self,
        jaxpr: Jaxpr,
        consts: Sequence[JaxprValue],
        operands: Sequence[JaxprValue],
        state_leaves: list[JaxprValue],
        state_treedef: jax.tree_util.PyTreeDef,
        tangent_args: Sequence[bool] = (),
    ) -> tuple[list[JaxprValue], list[JaxprValue], jax.tree_util.PyTreeDef]:
        """Interpret a nested body with the solver state from `state_leaves`, and take
        the solver state that the body produces.

        A child interpreter threads the solver state through the body. Returns the body
        outputs, the threaded state leaves and the threaded state structure. If the
        first solve in the body creates the state, the returned structure is different
        from the structure that the input state has.
        """
        child = self.create_child(
            jax.tree_util.tree_unflatten(state_treedef, state_leaves)
        )
        outputs = child.interpret(jaxpr, consts, operands, tangent_args)
        self.threaded_state.adopt_nested_solver_state(child.threaded_state)
        out_leaves, out_treedef = jax.tree_util.tree_flatten(
            self.threaded_state.solver_state
        )
        return outputs, out_leaves, out_treedef
