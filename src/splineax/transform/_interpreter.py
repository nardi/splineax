"""The interpreter that threads a solver state through the solves of a jaxpr."""

from collections.abc import Callable, Sequence
from typing import Any, cast

import jax
import jax.core
import jax.numpy as jnp
import numpy as np
from jax import make_jaxpr
from jax._src.interpreters.partial_eval import convert_constvars_jaxpr
from jax.custom_derivatives import CustomVJPPrimal, SymbolicZero
from jax.extend.core import ClosedJaxpr, Jaxpr, JaxprEqn, Primitive
from jax.interpreters.ad import Zero
from jaxtyping import Array, Bool, PyTree
from lineax import Solution
from lineax._solution import RESULTS
from lineax._solve import linear_solve_p

from splineax.solvers._linear_solve import linear_solve as splineax_linear_solve
from splineax.solvers._prepared_solve import solve_factorization, solve_prepared_tangent
from splineax.solvers._protocols import StatefulSolver, TrackableState
from splineax.transform._environment import JaxprEnvironment
from splineax.transform._equations import (
    SolveArguments,
    bind_linear_solve,
    collect_runtime_values,
    find_linear_solve_equation,
    find_state_substitutions,
    is_selected_linear_solve,
    operator_depends_on_tangent,
    reconstruct_solve_arguments,
)
from splineax.transform._jaxprs import (
    contains_selected_linear_solve,
    find_nested_jaxprs,
    prune_dead_equations,
    separate_constants,
)
from splineax.transform._solver_state import NoSolverState, ThreadedSolverState

_INLINE_PRIMITIVES = frozenset({"pjit", "jit", "closed_call", "core_call"})
"""The higher-order primitives whose body we inline by interpreting it.

Each is a pure staging boundary, so running its body in place computes the same values.
`lineax` wraps every solve in one of these, so inlining is required, not an optimisation.
"""


def _instantiate_zero(zero: SymbolicZero) -> Array | np.ndarray:
    """The array of zeros that a symbolic zero tangent stands for."""
    if zero.dtype == jax.dtypes.float0:
        return np.zeros(zero.shape, dtype=jax.dtypes.float0)
    return jnp.zeros(zero.shape, zero.dtype)


class _BatchAxis:
    """The axis along which one operand of a batched solve is batched, or None."""

    def __init__(self, axis: int | None) -> None:
        self.axis = axis
        """The batch axis of the operand, or None if the operand is not batched."""


class StateThreadingInterpreter:
    """Walks a jaxpr like `eval_jaxpr`, threading one solver state through the solves."""

    threaded_state: ThreadedSolverState
    """The solve filter and the solver state threaded so far."""

    def __init__(self, threaded_state: ThreadedSolverState) -> None:
        self.threaded_state = threaded_state

    def create_child(
        self, solver_state: NoSolverState | PyTree
    ) -> "StateThreadingInterpreter":
        """Return an interpreter for a nested body that starts from `solver_state`.

        The child has the same solve filter. Its solver state is separate, so the parent
        does not see what the child threads until it adopts the solver state of the child.
        """
        return StateThreadingInterpreter(
            ThreadedSolverState(self.threaded_state.solver_filter, solver_state)
        )

    def interpret(
        self,
        jaxpr: Jaxpr,
        consts: Sequence[Any],
        args: Sequence[Any],
        tangent_args: Sequence[bool] = (),
    ) -> list[Any]:
        """Evaluate the jaxpr against these argument values, returning its output values.

        `tangent_args` flags the arguments that carry tangents. A solve that depends on
        one of them runs with the threaded state, and the state stays a function of the
        primal values alone, see `_thread_solve`.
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
        operands: list[Any],
        environment: JaxprEnvironment,
        operand_is_tangent: Sequence[bool] = (),
    ) -> list[Any]:
        """Produce one equation's output values, threading the state through a matched solve.

        A matched `linear_solve_p` is threaded, and so is a matched solve that `jax.vmap`
        batched if only its vector is batched. An inline primitive has its body interpreted
        in place, a higher-order primitive that nests a matched solve raises, and everything
        else is rebound as `jax.core.eval_jaxpr` would. A threaded solve may rewrite
        `environment`, see `_thread_solve`.
        """
        primitive: Primitive = eqn.primitive
        solver_filter = self.threaded_state.solver_filter
        if primitive is linear_solve_p:
            arguments = reconstruct_solve_arguments(eqn, operands)
            if self.threaded_state.selects_solver(arguments[4]):
                return self._thread_solve(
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
            threaded = self._thread_batched_solve(eqn, solve_eqn, operands, environment)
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
            if primitive.name == "cond":
                return self._thread_cond(eqn, operands)
            if primitive.name == "scan":
                return self._thread_scan(eqn, operands)
            if primitive.name == "while":
                return self._thread_while(eqn, operands)
            if primitive.name == "remat2":
                return self._thread_remat(eqn, operands)
            if primitive.name == "custom_jvp_call":
                return self._thread_custom_jvp(eqn, operands)
            if primitive.name == "custom_vjp_call":
                return self._thread_custom_vjp(eqn, operands)
            raise NotImplementedError(
                "`stateful_solve_transform` cannot thread a solver state through a "
                f"solve inside `{primitive.name}`. Move the solve out of it, or drop "
                "the transform for this function."
            )

        bind_params = primitive.get_bind_params(eqn.params)
        result = primitive.bind(*operands, **bind_params)
        return list(result) if primitive.multiple_results else [result]

    def interpret_nested_body(
        self,
        jaxpr: Jaxpr,
        consts: Sequence[Any],
        operands: Sequence[Any],
        state_leaves: list[Any],
        state_treedef: jax.tree_util.PyTreeDef,
        tangent_args: Sequence[bool] = (),
    ) -> tuple[list[Any], list[Any], jax.tree_util.PyTreeDef]:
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

    def _thread_solve(
        self,
        eqn: JaxprEqn,
        arguments: SolveArguments,
        environment: JaxprEnvironment,
        depends_on_tangent: bool = False,
        operator_depends_on_tangent: bool = False,
    ) -> list[Any]:
        """Solve through `splineax.linear_solve`, threading the state in and out.

        The solve is staged exactly as a hand-written `splineax.linear_solve` call would
        stage it, with the same `init` or `update`, `track`, differentiation rule, and
        profile order. The vars that held the old state then point at the state this solve
        used, see `_state_substitutions`. Returns the solve's output values.

        The threaded state must depend on the primal values only. A tracked state
        depends on the solution, so a solve that depends on a tangent does not store its
        tracked state. If only the vector depends on a tangent, the solve stores the
        state from before `track`, which contains the factorization of the primal
        operator. The final `release` then frees that factorization. If the operator
        depends on a tangent, the threaded state stays as it was before the solve.
        """
        operator, _old_state, vector, options, solver, throw = arguments
        if (
            depends_on_tangent
            and not operator_depends_on_tangent
            and not isinstance(self.threaded_state.solver_state, NoSolverState)
            and isinstance(solver, StatefulSolver)
        ):
            # A solve of a tangent is linear in its vector, so it goes to `lineax` directly.
            # `lineax` transposes it with `solver.transpose`, which never differentiates
            # the checks and selects inside an iterative solver. Another `custom_jvp` around
            # the solve would differentiate them, see `solve_prepared_tangent`.
            solution = solve_prepared_tangent(
                operator,
                vector,
                solver,
                dict(options),
                self.threaded_state.solver_state,
            )
            self.threaded_state.solver_state = solution.state
            environment.substitute_values(find_state_substitutions(eqn, solution.state))
            return collect_runtime_values(
                (solution.value, solution.result, solution.stats)
            )
        state_before = self.threaded_state.solver_state
        match state_before:
            case NoSolverState():
                # `splineax.linear_solve` runs `init` for a missing state.
                initial_state = None
            case _:
                initial_state = state_before
        solution, self.threaded_state.solver_state = splineax_linear_solve(
            operator,
            vector,
            solver,
            options=dict(options),
            state=initial_state,
            # A solve of a tangent has no error check, which could not be transposed.
            # The primal solve it follows has been checked already.
            throw=throw and not depends_on_tangent,
        )
        if operator_depends_on_tangent:
            self.threaded_state.solver_state = state_before
        elif depends_on_tangent:
            self.threaded_state.solver_state = solution.state
        environment.substitute_values(find_state_substitutions(eqn, solution.state))
        return collect_runtime_values((solution.value, solution.result, solution.stats))

    def _thread_batched_solve(
        self,
        eqn: JaxprEqn,
        solve_eqn: JaxprEqn,
        operands: list[Any],
        environment: JaxprEnvironment,
    ) -> list[Any] | None:
        """Thread the state through a solve that `jax.vmap` batched, if only its vector is.

        The solve runs against the factorization in the threaded state, under `jax.vmap`
        with the batch axes of the equation. It binds the same batched primitive, with the
        threaded state as an operand. The state after `update` is then tracked onto the
        batched solution, outside the `jax.vmap`. For this reason the state stays unbatched.

        Returns None if no state exists yet or if the solver has no stateful API. It also
        returns None if the operator, the state or the options are batched. The equation
        then runs unchanged.
        """
        operator, _old_state, vector, options, solver, throw = (
            reconstruct_solve_arguments(solve_eqn, operands)
        )
        if isinstance(
            self.threaded_state.solver_state, NoSolverState
        ) or not isinstance(solver, StatefulSolver):
            return None
        axes = reconstruct_solve_arguments(
            solve_eqn, [_BatchAxis(axis) for axis in eqn.params["__batch_axes"]]
        )

        def batch_axis(leaf: object) -> int | None:
            return leaf.axis if isinstance(leaf, _BatchAxis) else None

        for unbatched_part in (axes[0], axes[1], axes[3]):
            if any(
                batch_axis(leaf) is not None
                for leaf in jax.tree_util.tree_leaves(unbatched_part)
            ):
                return None
        vector_axes = jax.tree_util.tree_map(batch_axis, axes[2])

        # The solver is a `StatefulSolver` of any state type, which the state type of this
        # interpreter does not name.
        updated_state: Any = cast(Any, solver).update(
            self.threaded_state.solver_state, operator, dict(options)
        )

        def solve_vector(
            one_vector: PyTree[Array],
        ) -> tuple[PyTree[Array], RESULTS, dict[str, Any]]:
            solution = solve_factorization(
                operator, one_vector, solver, dict(options), updated_state, throw
            )
            return solution.value, solution.result, solution.stats

        value, result, stats = jax.vmap(
            solve_vector,
            in_axes=(vector_axes,),
            axis_size=eqn.params["__axis_size"],
            axis_name=eqn.params["__axis_name"],
        )(vector)
        if isinstance(updated_state, TrackableState):
            solution = Solution(
                value=value, result=result, state=updated_state, stats=stats
            )
            self.threaded_state.solver_state = updated_state.track(solution)
        else:
            self.threaded_state.solver_state = updated_state
        environment.substitute_values(
            find_state_substitutions(solve_eqn, updated_state)
        )
        return collect_runtime_values((value, result, stats))

    def _thread_cond(self, eqn: JaxprEqn, operands: list[Any]) -> list[Any]:
        """Thread the state through a `cond` whose branches hold a matched solve.

        Each branch is rewritten to take the state's leaves as extra operands and return the
        threaded state's leaves as extra outputs, so every branch has the same signature no
        matter how many times it solves. The `cond` is rebound with the state leaves added to
        its operands, and the trailing outputs become the new state. Requires a state to
        already exist, since a branch cannot build one the untaken branch would not match.
        """
        self.threaded_state.require_prior_solver_state("cond")
        branches = cast(tuple[ClosedJaxpr, ...], eqn.params["branches"])
        index, branch_operands = operands[0], operands[1:]
        num_operands = len(branch_operands)
        state_leaves, state_treedef = jax.tree_util.tree_flatten(
            self.threaded_state.solver_state
        )

        def rewrite_branch(branch: ClosedJaxpr) -> ClosedJaxpr:
            """Trace one branch into a jaxpr that also threads the state."""

            def threaded(*args: Any) -> list[Any]:
                outputs, out_leaves, _ = self.interpret_nested_body(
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
        results = eqn.primitive.bind(
            index, *branch_operands, *state_leaves, **bind_params
        )
        num_outputs = len(eqn.outvars)
        self.threaded_state.solver_state = jax.tree_util.tree_unflatten(
            state_treedef, list(results[num_outputs:])
        )
        return list(results[:num_outputs])

    def _rebind_unchanged(self, eqn: JaxprEqn, operands: list[Any]) -> list[Any]:
        """Rebind a primitive with its operands unchanged, threading no state."""
        bind_params = dict(eqn.primitive.get_bind_params(eqn.params))
        result = eqn.primitive.bind(*operands, **bind_params)
        return list(result) if eqn.primitive.multiple_results else [result]

    def _check_loop_state_structure(
        self,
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

    def _augmented_scan(
        self,
        eqn: JaxprEqn,
        num_consts: int,
        num_carry: int,
        length: int,
        consts_values: list[Any],
        carry_values: list[Any],
        stacked_xs: list[Any],
    ) -> tuple[list[Any], list[Any]]:
        """Rebind a `scan` that also carries `self.threaded_state.solver_state`, seeded from it.

        Requires `self.threaded_state.solver_state` to already hold a loop-carry-shaped state. Returns the final
        carry leaves and the stacked per-iteration output leaves, and updates `self.threaded_state.solver_state`.
        """
        body = cast(ClosedJaxpr, eqn.params["jaxpr"])
        per_iteration_xs = [leaf[0] for leaf in stacked_xs]
        state_leaves, state_treedef = jax.tree_util.tree_flatten(
            self.threaded_state.solver_state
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
            outputs, out_leaves, body_out_treedef = self.interpret_nested_body(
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
        self._check_loop_state_structure("scan", state_treedef, body_out_treedef)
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
        self.threaded_state.solver_state = jax.tree_util.tree_unflatten(
            state_treedef, list(results[num_carry : num_carry + num_state])
        )
        carry_final = list(results[:num_carry])
        stacked_ys = list(results[num_carry + num_state :])
        return carry_final, stacked_ys

    def _thread_scan(self, eqn: JaxprEqn, operands: list[Any]) -> list[Any]:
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
            return self._rebind_unchanged(eqn, operands)

        if not isinstance(self.threaded_state.solver_state, NoSolverState):
            carry_final, stacked_ys = self._augmented_scan(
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
        outputs, first_state_leaves, first_state_treedef = self.interpret_nested_body(
            body.jaxpr,
            body.consts,
            [*consts_values, *carry_values, *first_xs],
            [],
            no_state_treedef,
        )
        first_carry = list(outputs[:num_carry])
        first_ys = list(outputs[num_carry:])
        self.threaded_state.solver_state = jax.tree_util.tree_unflatten(
            first_state_treedef, first_state_leaves
        )
        if length == 1:
            return [*first_carry, *[leaf[None] for leaf in first_ys]]
        tail_xs = [leaf[1:] for leaf in stacked_xs]
        carry_final, tail_ys = self._augmented_scan(
            eqn, num_consts, num_carry, length - 1, consts_values, first_carry, tail_xs
        )
        stacked_ys = [
            jnp.concatenate([first[None], rest], axis=0)
            for first, rest in zip(first_ys, tail_ys)
        ]
        return [*carry_final, *stacked_ys]

    def _augmented_while(
        self,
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
            outputs, out_leaves, body_out_treedef = self.interpret_nested_body(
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
        self._check_loop_state_structure("while_loop", seed_treedef, body_out_treedef)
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

    def _thread_while(self, eqn: JaxprEqn, operands: list[Any]) -> list[Any]:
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

        if not isinstance(self.threaded_state.solver_state, NoSolverState):
            seed_leaves, seed_treedef = jax.tree_util.tree_flatten(
                self.threaded_state.solver_state
            )
            carry_final, state_final = self._augmented_while(
                eqn, cond_consts, body_consts, carry_values, seed_leaves, seed_treedef
            )
            self.threaded_state.solver_state = jax.tree_util.tree_unflatten(
                seed_treedef, state_final
            )
            return carry_final

        cond_jaxpr = cast(ClosedJaxpr, eqn.params["cond_jaxpr"])
        body_jaxpr = cast(ClosedJaxpr, eqn.params["body_jaxpr"])
        _, no_state_treedef = jax.tree_util.tree_flatten(NoSolverState())
        first_carry, first_state_leaves, first_state_treedef = (
            self.interpret_nested_body(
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
        carry_final, state_final = self._augmented_while(
            eqn,
            cond_consts,
            body_consts,
            list(first_carry),
            first_state_leaves,
            first_state_treedef,
            start_condition=predicate,
        )
        self.threaded_state.solver_state = jax.tree_util.tree_unflatten(
            first_state_treedef, state_final
        )
        return [
            jax.lax.select(predicate, final_leaf, original_leaf)
            for final_leaf, original_leaf in zip(carry_final, carry_values)
        ]

    def _thread_remat(self, eqn: JaxprEqn, operands: list[Any]) -> list[Any]:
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
            self.threaded_state.solver_state
        )
        num_operands = len(operands)
        output_state_treedef = state_treedef

        def new_body(*args: Any) -> list[Any]:
            """Run the checkpointed body, threading the state alongside its operands."""
            nonlocal output_state_treedef
            incoming = jax.tree_util.tree_unflatten(
                state_treedef, list(args[num_operands:])
            )
            inner = self.create_child(incoming)
            outputs = inner.interpret(body, [], list(args[:num_operands]))
            self.threaded_state.adopt_nested_solver_state(inner.threaded_state)
            out_leaves, output_state_treedef = jax.tree_util.tree_flatten(
                self.threaded_state.solver_state
            )
            return [*outputs, *out_leaves]

        traced = prune_dead_equations(make_jaxpr(new_body)(*operands, *state_leaves))
        bind_params = dict(eqn.primitive.get_bind_params(eqn.params))
        bind_params["jaxpr"] = convert_constvars_jaxpr(traced.jaxpr)
        results = eqn.primitive.bind(
            *traced.consts, *operands, *state_leaves, **bind_params
        )
        num_outputs = len(eqn.outvars)
        self.threaded_state.solver_state = jax.tree_util.tree_unflatten(
            output_state_treedef, list(results[num_outputs:])
        )
        return list(results[:num_outputs])

    def _thread_custom_jvp(self, eqn: JaxprEqn, operands: list[Array]) -> list[Array]:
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
            self.threaded_state.solver_state
        )
        output_state_treedef = state_treedef

        def threaded_primal(*arguments: Array) -> list[Array]:
            """Interpret the original function, threading the state alongside its arguments."""
            nonlocal output_state_treedef
            outputs, out_leaves, output_state_treedef = self.interpret_nested_body(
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
                    _instantiate_zero(tangent)
                    if type(tangent) is SymbolicZero
                    else tangent
                    for tangent in operand_tangents
                ]
            # The rule takes the primals after the constants, and only the nonzero tangents.
            tangent_is_zero = [
                type(tangent) is SymbolicZero for tangent in operand_tangents
            ]
            rule_jaxpr, rule_consts, output_tangent_is_zero = (
                jvp_jaxpr_fun.call_wrapped(*tangent_is_zero)
            )
            nonzero_tangents = [
                tangent
                for tangent in operand_tangents
                if type(tangent) is not SymbolicZero
            ]
            num_primals = len(operand_primals) - num_consts
            num_rule_arguments = num_primals + len(nonzero_tangents)

            def interpret_rule(*flat_arguments: Array) -> list[Array]:
                """Interpret the rule's jaxpr, returning its outputs then the state leaves."""
                outputs, out_leaves, _ = self.interpret_nested_body(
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
        self.threaded_state.solver_state = jax.tree_util.tree_unflatten(
            output_state_treedef, list(threaded_results[num_outputs:])
        )
        return list(threaded_results[:num_outputs])

    def _thread_custom_vjp(self, eqn: JaxprEqn, operands: list[Array]) -> list[Array]:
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
            self.threaded_state.solver_state
        )
        output_state_treedef = state_treedef
        num_original_residuals = 0

        def threaded_primal(*arguments: Array) -> list[Array]:
            """Interpret the original function, threading the state alongside its arguments."""
            nonlocal output_state_treedef
            outputs, out_leaves, output_state_treedef = self.interpret_nested_body(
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
            results, out_leaves, output_state_treedef = self.interpret_nested_body(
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
                    for residual, is_traced in zip(
                        original_residuals, residual_is_traced
                    )
                ]
                restored_cotangents = [
                    cotangent
                    if type(cotangent) is SymbolicZero
                    else next(dynamic_values)
                    for cotangent in output_cotangents
                ]
                backward_results = original_backward.call_wrapped(
                    *full_residuals, *restored_cotangents
                )
                result_is_zero[:] = [
                    type(result) is Zero for result in backward_results
                ]
                return [
                    result for result in backward_results if type(result) is not Zero
                ]

            dynamic_residuals = [
                residual
                for residual, is_traced in zip(original_residuals, residual_is_traced)
                if is_traced
            ]
            backward_arguments = [*dynamic_residuals, *live_cotangents]
            traced_backward = make_jaxpr(call_backward)(*backward_arguments)
            if contains_selected_linear_solve(
                traced_backward.jaxpr, self.threaded_state.solver_filter
            ):
                num_arguments = len(backward_arguments)

                def interpret_backward(*flat_arguments: Array) -> list[Array]:
                    """Interpret the traced backward function with the state seeded."""
                    # The parent does not adopt the solver state of this child, since a
                    # solve of a cotangent reads the forward state without replacing it.
                    interpreter = self.create_child(
                        jax.tree_util.tree_unflatten(
                            output_state_treedef,
                            list(flat_arguments[num_arguments:]),
                        )
                    )
                    return interpreter.interpret(
                        traced_backward.jaxpr,
                        traced_backward.consts,
                        list(flat_arguments[:num_arguments]),
                        tangent_args=[False] * len(dynamic_residuals)
                        + [True] * len(live_cotangents),
                    )

                # Staging the interpreted function lets the `init` that `lineax` built for
                # each solve, which the threaded state replaces, be pruned as dead.
                staged_backward = prune_dead_equations(
                    make_jaxpr(interpret_backward)(
                        *backward_arguments, *state_residuals
                    )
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
        self.threaded_state.solver_state = jax.tree_util.tree_unflatten(
            output_state_treedef,
            [jax.lax.stop_gradient(leaf) for leaf in threaded_results[num_outputs:]],
        )
        return list(threaded_results[:num_outputs])
