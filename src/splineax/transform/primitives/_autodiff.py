"""The handlers for `remat`, `custom_jvp_call` and `custom_vjp_call`.

These primitives change how JAX differentiates a function. Each handler rebuilds the
wrapped function so that it also takes and returns the leaves of the solver state, and
keeps the differentiation behavior of the original.
"""

from collections.abc import Callable
from typing import Any, cast

import jax
import jax.core
import jax.numpy as jnp
import numpy as np
from jax import make_jaxpr
from jax._src.interpreters.partial_eval import convert_constvars_jaxpr
from jax.custom_derivatives import CustomVJPPrimal, SymbolicZero
from jax.extend.core import ClosedJaxpr, Jaxpr, JaxprEqn
from jax.interpreters.ad import Zero
from jaxtyping import Array

from splineax.transform._jaxprs import (
    contains_selected_linear_solve,
    prune_dead_equations,
)
from splineax.transform._protocols import NestedInterpreter


def _instantiate_zero(zero: SymbolicZero) -> Array | np.ndarray:
    """The array of zeros that a symbolic zero tangent stands for."""
    if zero.dtype == jax.dtypes.float0:
        return np.zeros(zero.shape, dtype=jax.dtypes.float0)
    return jnp.zeros(zero.shape, zero.dtype)


def thread_remat(
    interpreter: NestedInterpreter, eqn: JaxprEqn, operands: list[Any]
) -> list[Any]:
    """Thread the state through a `remat` whose body holds a matched solve.

    `remat` is not inlined, since that would drop the rematerialisation it exists for.
    Its body instead takes the state's leaves as extra operands and returns the threaded
    state's leaves as extra outputs, and the wrapper is rebound so the checkpointing is
    kept. Unlike a loop, a `remat` runs once and imposes no fixed carry, so a first solve
    inside it may create the state, and the incoming and outgoing states may differ in
    structure.
    """
    body = cast(Jaxpr, eqn.params["jaxpr"])
    state_leaves, state_treedef = jax.tree_util.tree_flatten(
        interpreter.threaded_state.solver_state
    )
    num_operands = len(operands)
    output_state_treedef = state_treedef

    def new_body(*args: Any) -> list[Any]:
        """Run the checkpointed body, threading the state alongside its operands."""
        nonlocal output_state_treedef
        incoming = jax.tree_util.tree_unflatten(
            state_treedef, list(args[num_operands:])
        )
        inner = interpreter.create_child(incoming)
        outputs = inner.interpret(body, [], list(args[:num_operands]))
        interpreter.threaded_state.adopt_nested_solver_state(inner.threaded_state)
        out_leaves, output_state_treedef = jax.tree_util.tree_flatten(
            interpreter.threaded_state.solver_state
        )
        return [*outputs, *out_leaves]

    traced = prune_dead_equations(make_jaxpr(new_body)(*operands, *state_leaves))
    bind_params = dict(eqn.primitive.get_bind_params(eqn.params))
    bind_params["jaxpr"] = convert_constvars_jaxpr(traced.jaxpr)
    results = eqn.primitive.bind(
        *traced.consts, *operands, *state_leaves, **bind_params
    )
    num_outputs = len(eqn.outvars)
    interpreter.threaded_state.solver_state = jax.tree_util.tree_unflatten(
        output_state_treedef, list(results[num_outputs:])
    )
    return list(results[:num_outputs])


def thread_custom_jvp_call(
    interpreter: NestedInterpreter, eqn: JaxprEqn, operands: list[Array]
) -> list[Array]:
    """Thread the state through a `custom_jvp` call whose function holds a matched solve.

    The function is rebuilt as a `custom_jvp` that takes the state's leaves as extra
    arguments and returns the threaded state's leaves as extra outputs. Its primal runs
    the original function under the interpreter, so its solves thread the state. Its
    differentiation rule runs the jaxpr of the original rule under the interpreter in the
    same way, so a solve in the rule threads the state as well. The state leaves get
    zero tangents, since a state is not a differentiable quantity.

    Like `remat` and unlike a loop, a custom-derivative call runs once and imposes no
    fixed carry, so a first solve inside it may create the state, and the incoming and
    outgoing states may differ in structure.
    """
    call_jaxpr = cast(ClosedJaxpr, eqn.params["call_jaxpr"])
    num_consts = cast(int, eqn.params["num_consts"])
    jvp_jaxpr_fun = eqn.params["jvp_jaxpr_fun"]
    original_symbolic_zeros = cast(bool, eqn.params["symbolic_zeros"])
    num_operands = len(operands)
    state_leaves, state_treedef = jax.tree_util.tree_flatten(
        interpreter.threaded_state.solver_state
    )
    output_state_treedef = state_treedef

    def threaded_primal(*arguments: Array) -> list[Array]:
        """Interpret the original function, threading the state alongside its arguments."""
        nonlocal output_state_treedef
        outputs, out_leaves, output_state_treedef = interpreter.interpret_nested_body(
            call_jaxpr.jaxpr,
            call_jaxpr.consts,
            list(arguments[:num_operands]),
            list(arguments[num_operands:]),
            state_treedef,
        )
        return [*outputs, *out_leaves]

    threaded_function = jax.custom_jvp(threaded_primal)

    def threaded_jvp_rule(
        primals: tuple[Array, ...], tangents: tuple[Array | SymbolicZero, ...]
    ) -> tuple[list[Array], list[Array | SymbolicZero]]:
        """Interpret the jaxpr of the original rule with the state threaded through it."""
        operand_primals = list(primals[:num_operands])
        operand_tangents = list(tangents[:num_operands])[num_consts:]
        if not original_symbolic_zeros:
            # A rule that did not ask for symbolic zeros gets arrays, as JAX would give.
            operand_tangents = [
                _instantiate_zero(tangent) if type(tangent) is SymbolicZero else tangent
                for tangent in operand_tangents
            ]
        # The rule takes the primals after the constants, and only the nonzero tangents.
        tangent_is_zero = [
            type(tangent) is SymbolicZero for tangent in operand_tangents
        ]
        rule_jaxpr, rule_consts, output_tangent_is_zero = jvp_jaxpr_fun.call_wrapped(
            *tangent_is_zero
        )
        nonzero_tangents = [
            tangent for tangent in operand_tangents if type(tangent) is not SymbolicZero
        ]
        num_primals = len(operand_primals) - num_consts
        num_rule_arguments = num_primals + len(nonzero_tangents)

        def interpret_rule(*flat_arguments: Array) -> list[Array]:
            """Interpret the rule's jaxpr, returning its outputs then the state leaves."""
            outputs, out_leaves, _ = interpreter.interpret_nested_body(
                rule_jaxpr,
                rule_consts,
                list(flat_arguments[:num_rule_arguments]),
                list(flat_arguments[num_rule_arguments:]),
                state_treedef,
                tangent_args=[False] * num_primals + [True] * len(nonzero_tangents),
            )
            return [*outputs, *out_leaves]

        # Staging the rule keeps its primal values traced. Run eagerly, a concrete scalar
        # would reach a rebuilt operator as a Python scalar, which equinox treats as
        # static, so a closure-converted function would reject it.
        flat_results = jax.jit(interpret_rule)(
            *operand_primals[num_consts:],
            *nonzero_tangents,
            *primals[num_operands:],
        )
        rule_outputs = flat_results[: len(rule_jaxpr.outvars)]
        out_leaves = flat_results[len(rule_jaxpr.outvars) :]
        num_outputs = len(output_tangent_is_zero)
        out_primals = rule_outputs[:num_outputs]
        nonzero_out_tangents = iter(rule_outputs[num_outputs:])
        out_tangents = [
            SymbolicZero(jax.typeof(primal_out).to_tangent_aval())
            if is_zero
            else next(nonzero_out_tangents)
            for primal_out, is_zero in zip(out_primals, output_tangent_is_zero)
        ]
        state_tangents = [
            SymbolicZero(jax.typeof(leaf).to_tangent_aval()) for leaf in out_leaves
        ]
        return [*out_primals, *out_leaves], [*out_tangents, *state_tangents]

    # The type stubs of JAX leave symbolic zeros out of the tangent type of a rule.
    threaded_function.defjvp(
        cast(Callable[..., tuple[list[Array], list[Array]]], threaded_jvp_rule),
        symbolic_zeros=True,
    )
    threaded_results = threaded_function(*operands, *state_leaves)
    num_outputs = len(eqn.outvars)
    interpreter.threaded_state.solver_state = jax.tree_util.tree_unflatten(
        output_state_treedef, list(threaded_results[num_outputs:])
    )
    return list(threaded_results[:num_outputs])


def thread_custom_vjp_call(
    interpreter: NestedInterpreter, eqn: JaxprEqn, operands: list[Array]
) -> list[Array]:
    """Thread the state through a `custom_vjp` call whose function holds a matched solve.

    The function is rebuilt as a `custom_vjp` that takes the state's leaves as extra
    arguments and returns the threaded state's leaves as extra outputs. Its primal and
    its forward function run the original ones under the interpreter, so their solves
    thread the state. The forward function also saves the state as a residual. Its
    backward function is the original one, traced to a jaxpr and interpreted with that
    state, so its solves reuse the forward factorization. The state leaves get no
    cotangent, since a state is not a differentiable quantity.
    """
    call_jaxpr = cast(ClosedJaxpr, eqn.params["call_jaxpr"])
    num_consts = cast(int, eqn.params["num_consts"])
    fwd_jaxpr_thunk = eqn.params["fwd_jaxpr_thunk"]
    symbolic_zeros = cast(bool, eqn.params["symbolic_zeros"])
    _, _, original_backward = eqn.primitive.get_bind_params(eqn.params)["subfuns"]
    num_operands = len(operands)
    num_outputs = len(eqn.outvars)
    state_leaves, state_treedef = jax.tree_util.tree_flatten(
        interpreter.threaded_state.solver_state
    )
    output_state_treedef = state_treedef
    num_original_residuals = 0

    def threaded_primal(*arguments: Array) -> list[Array]:
        """Interpret the original function, threading the state alongside its arguments."""
        nonlocal output_state_treedef
        outputs, out_leaves, output_state_treedef = interpreter.interpret_nested_body(
            call_jaxpr.jaxpr,
            call_jaxpr.consts,
            list(arguments[:num_operands]),
            list(arguments[num_operands:]),
            state_treedef,
        )
        return [*outputs, *out_leaves]

    threaded_function = jax.custom_vjp(threaded_primal)

    def threaded_forward(
        *arguments: Array | CustomVJPPrimal,
    ) -> tuple[list[Array], list[Array]]:
        """Interpret the original forward function, which returns the outputs and residuals.

        The state it returns is a residual too, for the backward function to use.
        """
        nonlocal output_state_treedef, num_original_residuals
        if symbolic_zeros:
            # The rule sees each argument as a value with a flag for a nonzero tangent.
            operand_values = [cast(CustomVJPPrimal, a).value for a in arguments]
            nonzero_flags = [cast(CustomVJPPrimal, a).perturbed for a in arguments]
        else:
            operand_values = [cast(Array, a) for a in arguments]
            nonzero_flags = [True] * len(arguments)
        forward_jaxpr, forward_consts = fwd_jaxpr_thunk.call_wrapped(
            *nonzero_flags[num_consts:num_operands]
        )
        results, out_leaves, output_state_treedef = interpreter.interpret_nested_body(
            forward_jaxpr,
            forward_consts,
            operand_values[num_consts:num_operands],
            operand_values[num_operands:],
            state_treedef,
        )
        # The forward jaxpr returns the residuals first and leaves out the ones that are
        # just an operand, which the original backward function expects in place. The
        # indices count the constants, too.
        num_residuals = len(results) - num_outputs
        pruned_residuals = iter(results[:num_residuals])
        _, _, input_forwards = eqn.params["out_trees"]()
        residuals = [
            next(pruned_residuals) if index is None else operand_values[index]
            for index in input_forwards
        ]
        num_original_residuals = len(residuals)
        return [*results[num_residuals:], *out_leaves], [*residuals, *out_leaves]

    def threaded_backward(
        residuals: list[Array], cotangents: list[Array | SymbolicZero]
    ) -> tuple[Array | None, ...]:
        """Interpret the original backward function, threading the state it was given.

        The backward function is traced to a jaxpr, so its solves are found and run under
        an interpreter seeded with the state that the forward function returned. A
        solve of a cotangent reads that state without replacing it.
        """
        original_residuals = residuals[:num_original_residuals]
        state_residuals = residuals[num_original_residuals:]
        output_cotangents = cotangents[:num_outputs]
        live_cotangents = [
            cotangent
            for cotangent in output_cotangents
            if type(cotangent) is not SymbolicZero
        ]
        result_is_zero: list[bool] = []
        # A residual that is a concrete value stays one while the function is traced,
        # since a backward function may branch on it in Python.
        residual_is_traced = [
            isinstance(residual, jax.core.Tracer) for residual in original_residuals
        ]

        def call_backward(*flat_arguments: Array) -> list[Array]:
            """Call the original backward function, leaving out its zero cotangents."""
            dynamic_values = iter(flat_arguments)
            full_residuals = [
                next(dynamic_values) if is_traced else residual
                for residual, is_traced in zip(original_residuals, residual_is_traced)
            ]
            restored_cotangents = [
                cotangent if type(cotangent) is SymbolicZero else next(dynamic_values)
                for cotangent in output_cotangents
            ]
            backward_results = original_backward.call_wrapped(
                *full_residuals, *restored_cotangents
            )
            result_is_zero[:] = [type(result) is Zero for result in backward_results]
            return [result for result in backward_results if type(result) is not Zero]

        dynamic_residuals = [
            residual
            for residual, is_traced in zip(original_residuals, residual_is_traced)
            if is_traced
        ]
        backward_arguments = [*dynamic_residuals, *live_cotangents]
        traced_backward = make_jaxpr(call_backward)(*backward_arguments)
        if contains_selected_linear_solve(
            traced_backward.jaxpr, interpreter.threaded_state.solver_filter
        ):
            num_arguments = len(backward_arguments)

            def interpret_backward(*flat_arguments: Array) -> list[Array]:
                """Interpret the traced backward function with the state seeded."""
                # The parent does not adopt the solver state of this child, since a
                # solve of a cotangent reads the forward state without replacing it.
                backward_interpreter = interpreter.create_child(
                    jax.tree_util.tree_unflatten(
                        output_state_treedef,
                        list(flat_arguments[num_arguments:]),
                    )
                )
                return backward_interpreter.interpret(
                    traced_backward.jaxpr,
                    traced_backward.consts,
                    list(flat_arguments[:num_arguments]),
                    tangent_args=[False] * len(dynamic_residuals)
                    + [True] * len(live_cotangents),
                )

            # Staging the interpreted function lets the `init` that `lineax` built for
            # each solve, which the threaded state replaces, be pruned as dead.
            staged_backward = prune_dead_equations(
                make_jaxpr(interpret_backward)(*backward_arguments, *state_residuals)
            )
            live_results = jax.core.eval_jaxpr(
                staged_backward.jaxpr,
                staged_backward.consts,
                *backward_arguments,
                *state_residuals,
            )
        else:
            live_results = jax.core.eval_jaxpr(
                traced_backward.jaxpr, traced_backward.consts, *backward_arguments
            )
        live_result_iterator = iter(live_results)
        operand_cotangents = [
            None if is_zero else next(live_result_iterator)
            for is_zero in result_is_zero
        ]
        return (*operand_cotangents, *[None] * len(state_leaves))

    threaded_function.defvjp(
        threaded_forward, threaded_backward, symbolic_zeros=symbolic_zeros
    )
    threaded_results = threaded_function(*operands, *state_leaves)
    # The state is not differentiable, so later equations see it as having no tangent.
    interpreter.threaded_state.solver_state = jax.tree_util.tree_unflatten(
        output_state_treedef,
        [jax.lax.stop_gradient(leaf) for leaf in threaded_results[num_outputs:]],
    )
    return list(threaded_results[:num_outputs])
