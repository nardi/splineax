"""The handlers for the control flow primitives `cond`, `scan` and `while`.

JAX traces the body of a control flow primitive once, and the body can run any number of
times. So a solve in the body cannot write the solver state to the interpreter. These
handlers add the leaves of the solver state to the operands and the outputs of the body,
and bind the primitive again.
"""

from typing import Any, cast

import jax
import jax.core
import jax.numpy as jnp
from jax import make_jaxpr
from jax.extend.core import ClosedJaxpr, JaxprEqn
from jaxtyping import Array, Bool

from splineax.transform._jaxprs import prune_dead_equations, separate_constants
from splineax.transform._protocols import NestedInterpreter
from splineax.transform._solver_state import NoSolverState


def thread_cond(
    interpreter: NestedInterpreter, eqn: JaxprEqn, operands: list[Any]
) -> list[Any]:
    """Thread the state through a `cond` whose branches hold a matched solve.

    Each branch is rewritten to take the state's leaves as extra operands and return the
    threaded state's leaves as extra outputs, so every branch has the same signature no
    matter how many times it solves. The `cond` is rebound with the state leaves added to
    its operands, and the trailing outputs become the new state. Requires a state to
    already exist, since a branch cannot build one the untaken branch would not match.
    """
    interpreter.threaded_state.require_prior_solver_state("cond")
    branches = cast(tuple[ClosedJaxpr, ...], eqn.params["branches"])
    index, branch_operands = operands[0], operands[1:]
    num_operands = len(branch_operands)
    state_leaves, state_treedef = jax.tree_util.tree_flatten(
        interpreter.threaded_state.solver_state
    )

    def rewrite_branch(branch: ClosedJaxpr) -> ClosedJaxpr:
        """Trace one branch into a jaxpr that also threads the state."""

        def threaded(*args: Any) -> list[Any]:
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


def _rebind_unchanged(eqn: JaxprEqn, operands: list[Any]) -> list[Any]:
    """Rebind a primitive with its operands unchanged, threading no state."""
    bind_params = dict(eqn.primitive.get_bind_params(eqn.params))
    result = eqn.primitive.bind(*operands, **bind_params)
    return list(result) if eqn.primitive.multiple_results else [result]


def _check_loop_state_structure(
    region: str,
    seed_treedef: jax.tree_util.PyTreeDef,
    body_out_treedef: jax.tree_util.PyTreeDef,
) -> None:
    """Raise if the body returns a state whose structure differs from the carried one.

    A loop carry has one fixed structure, so a solver whose `update` changes the state's
    pytree cannot be carried. This turns the raw carry-mismatch into a clear message.
    """
    if seed_treedef != body_out_treedef:
        raise ValueError(
            f"A solve threaded through `{region}` produced a state whose structure "
            "changed between iterations. A solver's states must share one pytree "
            "structure across `init`, `update`, and `track` to be carried through a "
            "loop. A state from `init_symbolic` differs, so `update` it before the loop."
        )


def _bind_scan_with_solver_state(
    interpreter: NestedInterpreter,
    eqn: JaxprEqn,
    num_consts: int,
    num_carry: int,
    length: int,
    consts_values: list[Any],
    carry_values: list[Any],
    stacked_xs: list[Any],
) -> tuple[list[Any], list[Any]]:
    """Rebind a `scan` that also carries the solver state of `interpreter`.

    The solver state of `interpreter` must exist and have the structure of a loop carry.
    Returns the final carry leaves and the stacked output leaves of each iteration, and
    updates the solver state of `interpreter`.
    """
    body = cast(ClosedJaxpr, eqn.params["jaxpr"])
    per_iteration_xs = [leaf[0] for leaf in stacked_xs]
    state_leaves, state_treedef = jax.tree_util.tree_flatten(
        interpreter.threaded_state.solver_state
    )
    num_state = len(state_leaves)
    body_out_treedef = state_treedef

    def new_body(*args: Any) -> list[Any]:
        """Run one scan step, threading the state carried alongside the loop carry."""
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
    bind_params = dict(eqn.primitive.get_bind_params(eqn.params))
    bind_params["jaxpr"] = hoisted_body
    bind_params["num_consts"] = num_consts + len(hoisted_consts)
    bind_params["num_carry"] = num_carry + num_state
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
    interpreter: NestedInterpreter, eqn: JaxprEqn, operands: list[Any]
) -> list[Any]:
    """Thread the state through a `scan` whose body holds a matched solve.

    The state's leaves become extra carries, placed after the existing carries, so each
    iteration reuses the factorization from the last and the final carry holds the state
    after the loop. With no prior state the first iteration is unrolled to
    create it, since `None` cannot be threaded as a carry.
    """
    num_consts = eqn.params["num_consts"]
    num_carry = eqn.params["num_carry"]
    length = eqn.params["length"]
    consts_values = operands[:num_consts]
    carry_values = operands[num_consts : num_consts + num_carry]
    stacked_xs = operands[num_consts + num_carry :]

    if length == 0:
        # The body never runs, so no solve happens and there is nothing to thread.
        return _rebind_unchanged(eqn, operands)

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

    # Unroll iteration zero to create the state, then scan the remaining iterations.
    body = cast(ClosedJaxpr, eqn.params["jaxpr"])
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
    cond_consts: list[Any],
    body_consts: list[Any],
    carry_values: list[Any],
    seed_leaves: list[Any],
    seed_treedef: jax.tree_util.PyTreeDef,
    start_condition: Bool[Array, ""] | None = None,
) -> tuple[list[Any], list[Any]]:
    """Rebind a `while` that also carries a state, seeded from `seed_leaves`.

    The condition takes the state leaves and ignores them, the body threads them. When
    `start_condition` is given, the loop also carries it unchanged and only runs while
    it is true. Returns the final carry leaves and the final state leaves.
    """
    cond_jaxpr = cast(ClosedJaxpr, eqn.params["cond_jaxpr"])
    body_jaxpr = cast(ClosedJaxpr, eqn.params["body_jaxpr"])
    cond_nconsts = eqn.params["cond_nconsts"]
    body_nconsts = eqn.params["body_nconsts"]
    num_carry = len(carry_values)
    num_state = len(seed_leaves)
    body_out_treedef = seed_treedef
    start_condition_carry = [] if start_condition is None else [start_condition]

    def new_cond(*args: Any) -> list[Any]:
        """Evaluate the loop condition, ignoring the extra state carry."""
        consts = list(args[:cond_nconsts])
        carry = list(args[cond_nconsts : cond_nconsts + num_carry])
        (condition,) = jax.core.eval_jaxpr(
            cond_jaxpr.jaxpr, cond_jaxpr.consts, *consts, *carry
        )
        if start_condition is not None:
            condition = jnp.logical_and(condition, args[-1])
        return [condition]

    def new_body(*args: Any) -> list[Any]:
        """Run one loop step, threading the state carried alongside the loop carry."""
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
    bind_params["cond_jaxpr"] = cond_closed
    bind_params["body_jaxpr"] = body_closed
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
    interpreter: NestedInterpreter, eqn: JaxprEqn, operands: list[Any]
) -> list[Any]:
    """Thread the state through a `while_loop` whose body holds a matched solve.

    The state's leaves become extra carries. With a prior state the loop is rebound to
    carry it. With no prior state the first iteration is unrolled and run once to create
    the state, guarded by the loop condition so a loop that would run zero times keeps its
    original carry.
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

    cond_jaxpr = cast(ClosedJaxpr, eqn.params["cond_jaxpr"])
    body_jaxpr = cast(ClosedJaxpr, eqn.params["body_jaxpr"])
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

    # The loop after the first iteration only runs when the condition held at the start.
    # A zero-trip loop keeps its original carry, chosen by a select, since a `cond`
    # could not hold the solves' callbacks when it is batched.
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
