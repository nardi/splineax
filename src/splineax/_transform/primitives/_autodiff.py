"""Contains the handlers for `remat`, `custom_jvp_call` and `custom_vjp_call`.

These primitives change how JAX differentiates a function. Each handler creates the
function again, so that it also takes and returns the solver state leaves. The new
function is differentiated in the same way as the original function.
"""

from collections.abc import Callable
from typing import cast

import jax
import jax.core
from jax import make_jaxpr
from jax.custom_derivatives import CustomVJPPrimal, SymbolicZero
from jax.extend.core import ClosedJaxpr, Jaxpr, JaxprEqn
from jaxtyping import Array

from splineax._jax_internals import (
    Zero,
    as_closed_jaxpr,
    close_rule_jaxpr,
    read_backward_cotangents,
)
from splineax._solvers import create_zero_tangent_array
from splineax._transform._equations import JaxprArgs, JaxprReturn, JaxprValue
from splineax._transform._jaxprs import (
    contains_selected_linear_solve,
    prune_dead_equations,
    separate_constants,
)
from splineax._transform._protocols import NestedInterpreter

__all__ = ["thread_remat", "thread_custom_jvp_call", "thread_custom_vjp_call"]


def thread_remat(
    interpreter: NestedInterpreter, eqn: JaxprEqn, operands: JaxprArgs
) -> JaxprReturn:
    """Thread the solver state through a `remat` whose body contains a selected solve.

    `remat` is not inlined, because then the rematerialization would be lost. The new
    body takes the solver state leaves as additional operands, and returns the threaded
    state leaves as additional outputs. `remat` is bound again with the new body. Unlike
    a loop, a `remat` runs once and has no carry, so the first solve can be inside it.
    Then the input and output solver states have different structures.
    """
    body = cast(Jaxpr, eqn.params["jaxpr"])
    state_leaves, state_treedef = jax.tree_util.tree_flatten(
        interpreter.threaded_state.solver_state
    )
    num_operands = len(operands)
    output_state_treedef = state_treedef

    def new_body(*args: JaxprValue) -> list[JaxprValue]:
        """Interpret the `remat` body, with the solver state from the additional
        operands."""
        nonlocal output_state_treedef
        outputs, out_leaves, output_state_treedef = interpreter.interpret_nested_body(
            body,
            [],
            list(args[:num_operands]),
            list(args[num_operands:]),
            state_treedef,
        )
        return [*outputs, *out_leaves]

    traced = prune_dead_equations(make_jaxpr(new_body)(*operands, *state_leaves))
    bind_params = dict(eqn.primitive.get_bind_params(eqn.params))
    separated, consts = separate_constants(traced)
    bind_params["jaxpr"] = separated.jaxpr
    results = eqn.primitive.bind(*consts, *operands, *state_leaves, **bind_params)
    num_outputs = len(eqn.outvars)
    interpreter.threaded_state.solver_state = jax.tree_util.tree_unflatten(
        output_state_treedef, list(results[num_outputs:])
    )
    return list(results[:num_outputs])


def thread_custom_jvp_call(
    interpreter: NestedInterpreter, eqn: JaxprEqn, operands: list[Array]
) -> list[Array]:
    """Thread the solver state through a `custom_jvp` call whose function contains a
    selected solve.

    The new `custom_jvp` function takes the solver state leaves as additional arguments,
    and returns the threaded state leaves as additional outputs. Its primal function
    interprets the original function, so its solves use the threaded state. Its JVP rule
    interprets the original rule jaxpr in the same way. The solver state leaves have
    zero tangents, because the solver state is not differentiable.

    Like `remat`, a `custom_jvp` call runs once and has no carry. Thus the first solve
    can be inside it, and then the input and output solver states have different
    structures.
    """
    call_jaxpr = as_closed_jaxpr(cast(Jaxpr | ClosedJaxpr, eqn.params["call_jaxpr"]))
    num_consts = cast(int, eqn.params["num_consts"])
    jvp_jaxpr_fun = eqn.params["jvp_jaxpr_fun"]
    original_symbolic_zeros = cast(bool, eqn.params["symbolic_zeros"])
    num_operands = len(operands)
    state_leaves, state_treedef = jax.tree_util.tree_flatten(
        interpreter.threaded_state.solver_state
    )
    output_state_treedef = state_treedef

    def threaded_primal(*arguments: Array) -> list[Array]:
        """Interpret the original function, with the solver state from the additional
        arguments."""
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
        """Interpret the original rule jaxpr with the threaded solver state."""
        operand_primals = list(primals[:num_operands])
        operand_tangents = list(tangents[:num_operands])[num_consts:]
        if not original_symbolic_zeros:
            # A rule without `symbolic_zeros=True` gets arrays that contain zeros, as in
            # JAX.
            operand_tangents = [
                create_zero_tangent_array(tangent)
                if type(tangent) is SymbolicZero
                else tangent
                for tangent in operand_tangents
            ]
        # The rule takes the primal values after the constants, and only the tangents
        # that are not symbolic zeros.
        tangent_is_zero = [
            type(tangent) is SymbolicZero for tangent in operand_tangents
        ]
        rule_jaxpr, rule_consts, output_tangent_is_zero = jvp_jaxpr_fun.call_wrapped(
            *tangent_is_zero
        )
        rule = close_rule_jaxpr(rule_jaxpr, rule_consts)
        nonzero_tangents = [
            tangent for tangent in operand_tangents if type(tangent) is not SymbolicZero
        ]
        num_primals = len(operand_primals) - num_consts
        num_rule_arguments = num_primals + len(nonzero_tangents)

        def interpret_rule(*flat_arguments: Array) -> list[Array]:
            """Interpret the rule jaxpr, and return its outputs and then the solver
            state leaves."""
            outputs, out_leaves, _ = interpreter.interpret_nested_body(
                rule.jaxpr,
                rule.consts,
                list(flat_arguments[:num_rule_arguments]),
                list(flat_arguments[num_rule_arguments:]),
                state_treedef,
                tangent_args=[False] * num_primals + [True] * len(nonzero_tangents),
            )
            return [*outputs, *out_leaves]

        # The rule is staged, so that its primal values stay traced. Without staging, a
        # concrete scalar would be a Python scalar in a reconstructed operator. Equinox
        # makes a Python scalar static, and a closure-converted function then raises an
        # error for it.
        flat_results = jax.jit(interpret_rule)(
            *operand_primals[num_consts:],
            *nonzero_tangents,
            *primals[num_operands:],
        )
        rule_outputs = flat_results[: len(rule.jaxpr.outvars)]
        out_leaves = flat_results[len(rule.jaxpr.outvars) :]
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

    # The JAX type stubs do not include symbolic zeros in the rule tangent type.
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
    """Thread the solver state through a `custom_vjp` call whose function contains a
    selected solve.

    The new `custom_vjp` function takes the solver state leaves as additional arguments,
    and returns the threaded state leaves as additional outputs. Its primal function and
    its forward function interpret the original functions, so their solves use the
    threaded state. The forward function also returns the solver state as a residual.
    The backward function traces the original backward function to a jaxpr and
    interprets it with this solver state, so its solves use the factorization from the
    forward function. The solver state leaves have no cotangent, because the solver
    state is not differentiable.
    """
    call_jaxpr = as_closed_jaxpr(cast(Jaxpr | ClosedJaxpr, eqn.params["call_jaxpr"]))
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
        """Interpret the original function, with the solver state from the additional
        arguments."""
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
        """Interpret the original forward function, which returns the outputs and the
        residuals.

        The returned solver state is also a residual, which the backward function uses.
        """
        nonlocal output_state_treedef, num_original_residuals
        if symbolic_zeros:
            # The forward function gets each argument as a value and a flag that says
            # whether it has a tangent.
            operand_values = [cast(CustomVJPPrimal, a).value for a in arguments]
            nonzero_flags = [cast(CustomVJPPrimal, a).perturbed for a in arguments]
        else:
            operand_values = [cast(Array, a) for a in arguments]
            nonzero_flags = [True] * len(arguments)
        forward = close_rule_jaxpr(
            *fwd_jaxpr_thunk.call_wrapped(*nonzero_flags[num_consts:num_operands])
        )
        results, out_leaves, output_state_treedef = interpreter.interpret_nested_body(
            forward.jaxpr,
            forward.consts,
            operand_values[num_consts:num_operands],
            operand_values[num_operands:],
            state_treedef,
        )
        # The forward jaxpr returns the residuals first. It does not return a residual
        # that is also an operand, but the original backward function expects it at its
        # place. The indices include the constants.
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
        """Interpret the original backward function with the solver state from the
        residuals.

        The backward function is traced to a jaxpr, and an interpreter with the solver
        state from the forward function interprets it. A solve that depends on a
        cotangent reads this solver state and does not replace it.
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
        # A residual with a concrete value stays concrete while the function is traced,
        # because a backward function can use it in a Python condition.
        residual_is_traced = [
            isinstance(residual, jax.core.Tracer) for residual in original_residuals
        ]

        def call_backward(*flat_arguments: Array) -> list[Array]:
            """Call the original backward function, without the cotangents that are
            symbolic zeros."""
            dynamic_values = iter(flat_arguments)
            full_residuals = [
                next(dynamic_values) if is_traced else residual
                for residual, is_traced in zip(original_residuals, residual_is_traced)
            ]
            restored_cotangents = [
                cotangent if type(cotangent) is SymbolicZero else next(dynamic_values)
                for cotangent in output_cotangents
            ]
            backward_results = read_backward_cotangents(
                original_backward.call_wrapped(*full_residuals, *restored_cotangents)
            )
            result_is_zero[:] = [
                isinstance(result, Zero) for result in backward_results
            ]
            return [
                result for result in backward_results if not isinstance(result, Zero)
            ]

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
                """Interpret the traced backward function with the solver state from the
                residuals."""
                # The parent does not take the solver state from this child, because a
                # solve that depends on a cotangent does not replace the solver state
                # from the forward function.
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

            # The interpreted function is staged, so that `prune_dead_equations` can
            # remove the `init` equations that `lineax` created for each solve.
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
    # The solver state is not differentiable, so its variables are not marked as
    # tangents.
    interpreter.threaded_state.solver_state = jax.tree_util.tree_unflatten(
        output_state_treedef,
        [jax.lax.stop_gradient(leaf) for leaf in threaded_results[num_outputs:]],
    )
    return list(threaded_results[:num_outputs])
