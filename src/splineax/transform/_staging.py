"""Contains `StagingCache`, the cache of the staged jaxprs of a transformed function,
with one entry for each call signature.

`thread_solver_state` traces and interprets the wrapped function once for each call
signature. The signature contains the pytree structures, shapes and dtypes of the
dynamic arguments and of the initial solver state. It also contains the static
arguments, whether the final state is returned and whether a profile is active. A later
call with the same signature evaluates the cached jaxpr.
"""

from collections.abc import Callable, Hashable
from typing import Generic, NamedTuple, TypeVar

import equinox as eqx
import jax
from jax import make_jaxpr
from jax.extend.core import Jaxpr
from jaxtyping import PyTree

from splineax.profiling._context import profiling_active
from splineax.transform._equations import JaxprValue, SolverFilter
from splineax.transform._interpreter import StateThreadingInterpreter
from splineax.transform._jaxprs import prune_dead_equations
from splineax.transform._solver_state import NoSolverState, ThreadedSolverState

OutputT = TypeVar("OutputT")
"""The return type of the transformed function."""


class StagedComputation(NamedTuple):
    """The pruned jaxpr and the output structures for one call signature."""

    jaxpr: Jaxpr
    """The transformed jaxpr, without the dead `init` equations that `lineax` created.
    """

    consts: list[JaxprValue]
    """The values of the constants of the jaxpr."""

    output_treedef: jax.tree_util.PyTreeDef
    """The pytree structure of the output of the function."""

    state_treedef: jax.tree_util.PyTreeDef
    """The pytree structure of the final solver state."""

    num_output_leaves: int
    """The number of leaves of the output. The leaves of the final solver state follow
    them in the results of the jaxpr."""


class _StaticLeafIdentity:
    """A cache key for a static argument leaf that is not hashable.

    Two keys are equal if they contain the same object. The key has a reference to the
    leaf, so the `id` of the leaf cannot be reused while the key is in the cache.
    """

    leaf: object
    """The static leaf that this key identifies."""

    def __init__(self, leaf: object) -> None:
        self.leaf = leaf

    def __hash__(self) -> int:
        return id(self.leaf)

    def __eq__(self, other: object) -> bool:
        return isinstance(other, _StaticLeafIdentity) and other.leaf is self.leaf


def _create_static_leaf_key(leaf: object) -> object:
    """Return the cache key of a static argument leaf.

    A hashable leaf is its own key, so two equal leaves share one staged jaxpr. A leaf
    that is not hashable is compared by identity.
    """
    try:
        hash(leaf)
    except TypeError:
        return _StaticLeafIdentity(leaf)
    return leaf


class StagingCache(Generic[OutputT]):
    """The staged computations of one transformed function, one per call signature."""

    function: Callable[..., OutputT]
    """The function that calls `lineax.linear_solve`."""

    solver_filter: SolverFilter
    """The selection of the solves to thread, see `SolverFilter`."""

    staged_by_signature: dict[Hashable, StagedComputation]
    """The staged computation of each call signature seen so far."""

    def __init__(
        self, function: Callable[..., OutputT], solver_filter: SolverFilter
    ) -> None:
        self.function = function
        self.solver_filter = solver_filter
        self.staged_by_signature = {}

    def find_staged_computation(
        self,
        dynamic_call: PyTree,
        static_call: PyTree,
        solver_state: NoSolverState | PyTree,
        keep_state: bool,
    ) -> StagedComputation:
        """Return the staged computation for the call signature, and stage it if the
        cache has no entry for it."""
        call_leaves, call_treedef = jax.tree_util.tree_flatten(dynamic_call)
        static_leaves, static_treedef = jax.tree_util.tree_flatten(static_call)
        state_leaves, state_treedef = jax.tree_util.tree_flatten(solver_state)
        signature = (
            call_treedef,
            tuple(jax.typeof(leaf) for leaf in call_leaves),
            static_treedef,
            tuple(_create_static_leaf_key(leaf) for leaf in static_leaves),
            state_treedef,
            tuple(jax.typeof(leaf) for leaf in state_leaves),
            keep_state,
            # A jaxpr that was staged without a profile contains no record callbacks.
            profiling_active(),
        )
        computation = self.staged_by_signature.get(signature)
        if computation is None:
            computation = self._stage(dynamic_call, static_call, solver_state)
            self.staged_by_signature[signature] = computation
        return computation

    def _stage(
        self,
        dynamic_call: PyTree,
        static_call: PyTree,
        solver_state: NoSolverState | PyTree,
    ) -> StagedComputation:
        """Trace the function with the arguments of the call and the solver state,
        interpret the jaxpr and prune the result.

        The interpreter creates the transformed jaxpr, and `prune_dead_equations`
        removes the dead `init` equations. The structures of the output and of the final
        solver state are known only after the interpretation, so they are stored in the
        `StagedComputation`. Only the leaves of `dynamic_call` are inputs of the jaxpr.
        The leaves of `static_call` are constants of the trace.
        """
        call_leaves, call_treedef = jax.tree_util.tree_flatten(dynamic_call)
        state_leaves, state_treedef = jax.tree_util.tree_flatten(solver_state)
        num_call_leaves = len(call_leaves)

        output_treedef: jax.tree_util.PyTreeDef | None = None
        state_out_treedef: jax.tree_util.PyTreeDef | None = None
        num_output_leaves = 0

        def call_flat(*flat: JaxprValue) -> OutputT:
            """Call the function with the leaves of the dynamic arguments as a flat
            list."""
            these_args, these_kwargs = eqx.combine(
                jax.tree_util.tree_unflatten(call_treedef, list(flat)), static_call
            )
            return self.function(*these_args, **these_kwargs)

        def stage_body(*flat: JaxprValue) -> list[JaxprValue]:
            """Trace and interpret the function, and return the leaves of the output and
            then the leaves of the solver state.

            The structures of the output and of the final solver state and the number of
            output leaves are stored in variables of `_stage`, which reads them
            afterwards.
            """
            nonlocal output_treedef, state_out_treedef
            nonlocal num_output_leaves
            call_flat_leaves = list(flat[:num_call_leaves])
            state_flat_leaves = list(flat[num_call_leaves:])
            initial_state = jax.tree_util.tree_unflatten(
                state_treedef, state_flat_leaves
            )
            closed, output_shapes = make_jaxpr(call_flat, return_shape=True)(
                *call_flat_leaves
            )
            interpreter = StateThreadingInterpreter(
                ThreadedSolverState(self.solver_filter, initial_state)
            )
            outputs = interpreter.interpret(
                closed.jaxpr, closed.consts, call_flat_leaves
            )
            final_leaves, state_out_treedef = jax.tree_util.tree_flatten(
                interpreter.threaded_state.solver_state
            )
            output_treedef = jax.tree_util.tree_structure(output_shapes)
            num_output_leaves = len(outputs)
            return [*outputs, *final_leaves]

        # The pruned jaxpr keeps each input, so that `jax.core.eval_jaxpr` accepts all
        # the arguments.
        staged = prune_dead_equations(
            make_jaxpr(stage_body)(*call_leaves, *state_leaves)
        )
        assert output_treedef is not None and state_out_treedef is not None
        return StagedComputation(
            jaxpr=staged.jaxpr,
            consts=staged.consts,
            output_treedef=output_treedef,
            state_treedef=state_out_treedef,
            num_output_leaves=num_output_leaves,
        )
