"""The interpreter that threads a solver state through the solves of a jaxpr.

`StateThreadingInterpreter` evaluates the equations of a jaxpr in order. It sends a
selected solve to the handlers in `primitives._linear_solve`, and each primitive in the
handler table of `primitives` to its handler. It binds each other equation again without
a change. The handlers receive the interpreter through the `NestedInterpreter` protocol,
so they do not import this module.
"""

from collections.abc import Sequence
from typing import cast

import jax
from jax.extend.core import ClosedJaxpr, Jaxpr, JaxprEqn, Primitive
from jaxtyping import PyTree
from lineax._solve import linear_solve_p

from splineax.transform._environment import JaxprEnvironment
from splineax.transform._equations import (
    JaxprValue,
    bind_linear_solve,
    collect_runtime_values,
    find_linear_solve_equation,
    is_selected_linear_solve,
    operator_depends_on_tangent,
    reconstruct_solve_arguments,
)
from splineax.transform._jaxprs import (
    bind_equation,
    contains_selected_linear_solve,
    find_nested_jaxprs,
)
from splineax.transform._solver_state import NoSolverState, ThreadedSolverState
from splineax.transform.primitives import (
    PRIMITIVE_THREADERS,
    thread_batched_linear_solve,
    thread_linear_solve,
)

_INLINE_PRIMITIVES = frozenset({"pjit", "jit", "closed_call", "core_call"})
"""The higher-order primitives whose body the interpreter inlines.

Each is a pure staging boundary, so running its body in place computes the same values.
`lineax` wraps every solve in one of these, so inlining is required, not an
optimization.
"""


class StateThreadingInterpreter:
    """Walks a jaxpr like `eval_jaxpr`, threading one solver state through the
    solves."""

    threaded_state: ThreadedSolverState
    """The solve filter and the solver state threaded so far."""

    def __init__(self, threaded_state: ThreadedSolverState) -> None:
        self.threaded_state = threaded_state

    def create_child(
        self, solver_state: NoSolverState | PyTree
    ) -> "StateThreadingInterpreter":
        """Return an interpreter for a nested body that starts from `solver_state`.

        The child has the same solve filter. Its solver state is separate, so the parent
        does not see what the child threads until it adopts the solver state of the
        child.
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
        """Evaluate the jaxpr against these argument values, returning its output
        values.

        `tangent_args` flags the arguments that carry tangents. A solve that depends on
        one of them runs with the threaded state, and the state stays a function of the
        primal values alone, see `thread_linear_solve`.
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
        """Produce one equation's output values, threading the state through a matched
        solve.

        A matched `linear_solve_p` is threaded, and so is a matched solve that
        `jax.vmap` batched if only its vector is batched. An inline primitive has its
        body interpreted in place, a higher-order primitive that nests a matched solve
        raises, and everything else is rebound as `jax.core.eval_jaxpr` would. A
        threaded solve may rewrite `environment`, see `thread_linear_solve`.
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
            inner = cast(ClosedJaxpr, eqn.params["jaxpr"])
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
        """Interpret a nested body seeded with the carried state, returning its outputs.

        Runs a child interpreter over the body, threading the state rebuilt from
        `state_leaves`, and adopts the solver state of the child. Returns the body's own
        outputs, the threaded state's leaves, and that state's structure. The outgoing
        structure may differ from the incoming one when a first solve creates the state,
        which is why it is returned rather than assumed.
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
