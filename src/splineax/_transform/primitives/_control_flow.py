"""Contains the handlers for the control flow primitives `cond`, `scan` and `while`.

JAX traces a control flow primitive body once, and the body can run any number of times.
Thus a solve in the body cannot write the solver state to the interpreter. These
handlers add the solver state leaves to the body operands and the body outputs, and bind
the primitive again.
"""

from typing import cast

import jax
import jax.core
import jax.numpy as jnp
from jax import make_jaxpr
from jax.extend.core import ClosedJaxpr, Jaxpr, JaxprEqn
from jaxtyping import Array, Bool

from splineax._jax_internals import (
    as_closed_jaxpr,
    extend_scan_layout,
    match_jaxpr_type,
    read_scan_layout,
)
from splineax._transform._equations import JaxprArgs, JaxprReturn, JaxprValue
from splineax._transform._jaxprs import (
    bind_equation,
    prune_dead_equations,
    separate_constants,
)
from splineax._transform._protocols import NestedInterpreter
from splineax._transform._solver_state import NoSolverState

__all__ = ["thread_cond", "thread_scan", "thread_while"]


def thread_cond(
    interpreter: NestedInterpreter, eqn: JaxprEqn, operands: JaxprArgs
) -> JaxprReturn:
    """Thread the solver state through a `cond` whose branches contain a selected solve.

    Each new branch takes the solver state leaves as additional operands, and returns
    the threaded state leaves as additional outputs. Thus each branch has the same
    signature, whatever the number of its solves. The `cond` is bound again with the new
    branches, and its last outputs are the new solver state. A solver state must exist
    before the `cond`, because the branches must return solver states with the same
    structure.
    """
    interpreter.threaded_state.require_prior_solver_state("cond")
    branches = cast(tuple[ClosedJaxpr, ...], eqn.params["branches"])
    index, branch_operands = operands[0], operands[1:]
    num_operands = len(branch_operands)
    state_leaves, state_treedef = jax.tree_util.tree_flatten(
        interpreter.threaded_state.solver_state
    )

    def rewrite_branch(branch: ClosedJaxpr) -> ClosedJaxpr:
        """Return `branch` as a jaxpr that also threads the solver state."""

        def threaded(*args: JaxprValue) -> list[JaxprValue]:
            outputs, out_leaves, _ = interpreter.interpret_nested_body(
                branch.jaxpr,
                branch.consts,
                list(args[:num_operands]),
                list(args[num_operands:]),
                state_treedef,
            )
            return [*outputs, *out_leaves]

        return prune_dead_equations(
            make_jaxpr(threaded)(*branch_operands, *state_leaves)
        )

    new_branches = tuple(rewrite_branch(branch) for branch in branches)
    bind_params = dict(eqn.primitive.get_bind_params(eqn.params))
    bind_params["branches"] = new_branches
    results = eqn.primitive.bind(index, *branch_operands, *state_leaves, **bind_params)
    num_outputs = len(eqn.outvars)
    interpreter.threaded_state.solver_state = jax.tree_util.tree_unflatten(
        state_treedef, list(results[num_outputs:])
    )
    return list(results[:num_outputs])


def _check_loop_state_structure(
    region: str,
    seed_treedef: jax.tree_util.PyTreeDef,
    body_out_treedef: jax.tree_util.PyTreeDef,
) -> None:
    """Raise an error if the loop body returns a solver state with another structure
    than its input solver state.

    A loop carry has a fixed structure, so a solver state cannot be carried if `update`
    changes its pytree structure. The error message names this cause, which the JAX
    error does not.
    """
    if seed_treedef != body_out_treedef:
        raise ValueError(
            f"A solve threaded through `{region}` produced a state whose structure "
            "changed between iterations. A solver's states must share one pytree "
            "structure across `init`, `update`, and `track` to be carried through a "
            "loop. A state from `init_symbolic` differs, so `update` it before the "
            "loop."
        )


def _bind_scan_with_solver_state(
    interpreter: NestedInterpreter,
    eqn: JaxprEqn,
    num_consts: int,
    num_carry: int,
    length: int,
    consts_values: list[JaxprValue],
    carry_values: list[JaxprValue],
    stacked_xs: list[JaxprValue],
) -> tuple[list[JaxprValue], list[JaxprValue]]:
    """Bind a `scan` again, with the solver state that `interpreter` has as an
    additional carry.

    The solver state that `interpreter` has must exist and have a pytree structure that
    is valid for a loop carry. Returns the final carry leaves and the stacked output
    leaves from each iteration, and updates the solver state that `interpreter` has.
    """
    original_body = cast(Jaxpr | ClosedJaxpr, eqn.params["jaxpr"])
    body = as_closed_jaxpr(original_body)
    per_iteration_xs = [leaf[0] for leaf in stacked_xs]
    state_leaves, state_treedef = jax.tree_util.tree_flatten(
        interpreter.threaded_state.solver_state
    )
    num_state = len(state_leaves)
    body_out_treedef = state_treedef

    def new_body(*args: JaxprValue) -> list[JaxprValue]:
        """Interpret the `scan` body for one step, with the solver state from the
        additional carry."""
        nonlocal body_out_treedef
        offset = num_consts
        consts = list(args[:offset])
        carry = list(args[offset : offset + num_carry])
        offset += num_carry
        carried_state = list(args[offset : offset + num_state])
        offset += num_state
        per_iteration = list(args[offset:])
        outputs, out_leaves, body_out_treedef = interpreter.interpret_nested_body(
            body.jaxpr,
            body.consts,
            [*consts, *carry, *per_iteration],
            carried_state,
            state_treedef,
        )
        return [*outputs[:num_carry], *out_leaves, *outputs[num_carry:]]

    traced = prune_dead_equations(
        make_jaxpr(new_body)(
            *consts_values, *carry_values, *state_leaves, *per_iteration_xs
        )
    )
    _check_loop_state_structure("scan", state_treedef, body_out_treedef)
    hoisted_body, hoisted_consts = separate_constants(traced)
    bind_params = extend_scan_layout(
        eqn.primitive.get_bind_params(eqn.params), len(hoisted_consts), num_state
    )
    bind_params["jaxpr"] = match_jaxpr_type(hoisted_body, original_body)
    bind_params["length"] = length
    results = eqn.primitive.bind(
        *hoisted_consts,
        *consts_values,
        *carry_values,
        *state_leaves,
        *stacked_xs,
        **bind_params,
    )
    interpreter.threaded_state.solver_state = jax.tree_util.tree_unflatten(
        state_treedef, list(results[num_carry : num_carry + num_state])
    )
    carry_final = list(results[:num_carry])
    stacked_ys = list(results[num_carry + num_state :])
    return carry_final, stacked_ys


def thread_scan(
    interpreter: NestedInterpreter, eqn: JaxprEqn, operands: JaxprArgs
) -> JaxprReturn:
    """Thread the solver state through a `scan` whose body contains a selected solve.

    The solver state leaves are additional carries after the original carries. Thus each
    iteration uses the factorization from the previous iteration, and the final carry
    contains the solver state after the loop. If there is no solver state before the
    `scan`, the first iteration is unrolled to create it, because the carry must have
    the same structure in each iteration.
    """
    num_consts, num_carry = read_scan_layout(eqn.params)
    length = cast(int, eqn.params["length"])
    consts_values = operands[:num_consts]
    carry_values = operands[num_consts : num_consts + num_carry]
    stacked_xs = operands[num_consts + num_carry :]

    if length == 0:
        # The body does not run, so there is no solve.
        return bind_equation(eqn, operands)

    if not isinstance(interpreter.threaded_state.solver_state, NoSolverState):
        carry_final, stacked_ys = _bind_scan_with_solver_state(
            interpreter,
            eqn,
            num_consts,
            num_carry,
            length,
            consts_values,
            carry_values,
            stacked_xs,
        )
        return [*carry_final, *stacked_ys]

    # The first iteration is unrolled to create the solver state, and the `scan` runs
    # the other iterations.
    body = as_closed_jaxpr(cast(Jaxpr | ClosedJaxpr, eqn.params["jaxpr"]))
    first_xs = [leaf[0] for leaf in stacked_xs]
    _, no_state_treedef = jax.tree_util.tree_flatten(NoSolverState())
    outputs, first_state_leaves, first_state_treedef = (
        interpreter.interpret_nested_body(
            body.jaxpr,
            body.consts,
            [*consts_values, *carry_values, *first_xs],
            [],
            no_state_treedef,
        )
    )
    first_carry = list(outputs[:num_carry])
    first_ys = list(outputs[num_carry:])
    interpreter.threaded_state.solver_state = jax.tree_util.tree_unflatten(
        first_state_treedef, first_state_leaves
    )
    if length == 1:
        return [*first_carry, *[leaf[None] for leaf in first_ys]]
    tail_xs = [leaf[1:] for leaf in stacked_xs]
    carry_final, tail_ys = _bind_scan_with_solver_state(
        interpreter,
        eqn,
        num_consts,
        num_carry,
        length - 1,
        consts_values,
        first_carry,
        tail_xs,
    )
    stacked_ys = [
        jnp.concatenate([first[None], rest], axis=0)
        for first, rest in zip(first_ys, tail_ys)
    ]
    return [*carry_final, *stacked_ys]


def _bind_while_with_solver_state(
    interpreter: NestedInterpreter,
    eqn: JaxprEqn,
    cond_consts: list[JaxprValue],
    body_consts: list[JaxprValue],
    carry_values: list[JaxprValue],
    seed_leaves: list[JaxprValue],
    seed_treedef: jax.tree_util.PyTreeDef,
    start_condition: Bool[Array, ""] | None = None,
) -> tuple[list[JaxprValue], list[JaxprValue]]:
    """Bind a `while` again, with the solver state from `seed_leaves` as an additional
    carry.

    The new condition takes the solver state leaves and does not read them. The new body
    threads them. If `start_condition` is given, the loop also carries it unchanged, and
    runs only while it is true. Returns the final carry leaves and the final solver
    state leaves.
    """
    original_cond = cast(Jaxpr | ClosedJaxpr, eqn.params["cond_jaxpr"])
    original_body = cast(Jaxpr | ClosedJaxpr, eqn.params["body_jaxpr"])
    cond_jaxpr = as_closed_jaxpr(original_cond)
    body_jaxpr = as_closed_jaxpr(original_body)
    cond_nconsts = eqn.params["cond_nconsts"]
    body_nconsts = eqn.params["body_nconsts"]
    num_carry = len(carry_values)
    num_state = len(seed_leaves)
    body_out_treedef = seed_treedef
    start_condition_carry = [] if start_condition is None else [start_condition]

    def new_cond(*args: JaxprValue) -> list[JaxprValue]:
        """Evaluate the loop condition, without the solver state carry."""
        consts = list(args[:cond_nconsts])
        carry = list(args[cond_nconsts : cond_nconsts + num_carry])
        (condition,) = jax.core.eval_jaxpr(
            cond_jaxpr.jaxpr, cond_jaxpr.consts, *consts, *carry
        )
        if start_condition is not None:
            condition = jnp.logical_and(condition, args[-1])
        return [condition]

    def new_body(*args: JaxprValue) -> list[JaxprValue]:
        """Interpret the loop body for one step, with the solver state from the
        additional carry."""
        nonlocal body_out_treedef
        offset = body_nconsts
        consts = list(args[:offset])
        carry = list(args[offset : offset + num_carry])
        offset += num_carry
        carried_state = list(args[offset : offset + num_state])
        outputs, out_leaves, body_out_treedef = interpreter.interpret_nested_body(
            body_jaxpr.jaxpr,
            body_jaxpr.consts,
            [*consts, *carry],
            carried_state,
            seed_treedef,
        )
        return [*outputs, *out_leaves, *start_condition_carry]

    traced_cond = prune_dead_equations(
        make_jaxpr(new_cond)(
            *cond_consts, *carry_values, *seed_leaves, *start_condition_carry
        )
    )
    traced_body = prune_dead_equations(
        make_jaxpr(new_body)(
            *body_consts, *carry_values, *seed_leaves, *start_condition_carry
        )
    )
    _check_loop_state_structure("while_loop", seed_treedef, body_out_treedef)
    cond_closed, cond_hoisted = separate_constants(traced_cond)
    body_closed, body_hoisted = separate_constants(traced_body)
    bind_params = dict(eqn.primitive.get_bind_params(eqn.params))
    bind_params["cond_jaxpr"] = match_jaxpr_type(cond_closed, original_cond)
    bind_params["body_jaxpr"] = match_jaxpr_type(body_closed, original_body)
    bind_params["cond_nconsts"] = cond_nconsts + len(cond_hoisted)
    bind_params["body_nconsts"] = body_nconsts + len(body_hoisted)
    results = eqn.primitive.bind(
        *cond_hoisted,
        *cond_consts,
        *body_hoisted,
        *body_consts,
        *carry_values,
        *seed_leaves,
        *start_condition_carry,
        **bind_params,
    )
    carry_final = list(results[:num_carry])
    state_final = list(results[num_carry : num_carry + num_state])
    return carry_final, state_final


def thread_while(
    interpreter: NestedInterpreter, eqn: JaxprEqn, operands: JaxprArgs
) -> JaxprReturn:
    """Thread the solver state through a `while` whose body contains a selected solve.

    The solver state leaves are additional carries. If there is a solver state before
    the loop, the loop is bound again with this carry. Otherwise the first iteration is
    unrolled to create the solver state. If the loop condition is false at the start,
    the result is the original carry.
    """
    cond_nconsts = eqn.params["cond_nconsts"]
    body_nconsts = eqn.params["body_nconsts"]
    cond_consts = operands[:cond_nconsts]
    body_consts = operands[cond_nconsts : cond_nconsts + body_nconsts]
    carry_values = operands[cond_nconsts + body_nconsts :]

    if not isinstance(interpreter.threaded_state.solver_state, NoSolverState):
        seed_leaves, seed_treedef = jax.tree_util.tree_flatten(
            interpreter.threaded_state.solver_state
        )
        carry_final, state_final = _bind_while_with_solver_state(
            interpreter,
            eqn,
            cond_consts,
            body_consts,
            carry_values,
            seed_leaves,
            seed_treedef,
        )
        interpreter.threaded_state.solver_state = jax.tree_util.tree_unflatten(
            seed_treedef, state_final
        )
        return carry_final

    cond_jaxpr = as_closed_jaxpr(cast(Jaxpr | ClosedJaxpr, eqn.params["cond_jaxpr"]))
    body_jaxpr = as_closed_jaxpr(cast(Jaxpr | ClosedJaxpr, eqn.params["body_jaxpr"]))
    _, no_state_treedef = jax.tree_util.tree_flatten(NoSolverState())
    first_carry, first_state_leaves, first_state_treedef = (
        interpreter.interpret_nested_body(
            body_jaxpr.jaxpr,
            body_jaxpr.consts,
            [*body_consts, *carry_values],
            [],
            no_state_treedef,
        )
    )
    predicate = jax.core.eval_jaxpr(
        cond_jaxpr.jaxpr, cond_jaxpr.consts, *cond_consts, *carry_values
    )[0]

    # The loop after the first iteration runs only if the condition was true at the
    # start. If it was false, `jnp.where` selects the original carry. A `jax.lax.cond`
    # is not used, because a batched `jax.lax.cond` cannot contain the profile callbacks
    # in the solves.
    carry_final, state_final = _bind_while_with_solver_state(
        interpreter,
        eqn,
        cond_consts,
        body_consts,
        list(first_carry),
        first_state_leaves,
        first_state_treedef,
        start_condition=predicate,
    )
    interpreter.threaded_state.solver_state = jax.tree_util.tree_unflatten(
        first_state_treedef, state_final
    )
    return [
        jax.lax.select(predicate, final_leaf, original_leaf)
        for final_leaf, original_leaf in zip(carry_final, carry_values)
    ]
