"""Contains `StagingCache`, the cache that stores the staged jaxprs from a transformed
function, with one entry for each call signature.

`thread_solver_state` traces and interprets the wrapped function once for each call
signature. The signature contains the pytree structures, shapes and dtypes that the
dynamic arguments and the initial solver state have. It also contains the static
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

from splineax._profiling import profiling_active
from splineax._transform._equations import JaxprValue, SolverFilter
from splineax._transform._interpreter import StateThreadingInterpreter
from splineax._transform._jaxprs import prune_dead_equations
from splineax._transform._solver_state import NoSolverState, ThreadedSolverState

__all__ = ["StagingCache"]

OutputT = TypeVar("OutputT")
"""The type that the transformed function returns."""


class StagedComputation(NamedTuple):
    """The pruned jaxpr and the output structures for one call signature."""

    jaxpr: Jaxpr
    """The transformed jaxpr, without the dead `init` equations that `lineax` created."""

    consts: list[JaxprValue]
    """The values that the jaxpr constants have."""

    output_treedef: jax.tree_util.PyTreeDef
    """The pytree structure that the function output has."""

    state_treedef: jax.tree_util.PyTreeDef
    """The pytree structure that the final solver state has."""

    num_output_leaves: int
    """The number of leaves in the output. The final solver state leaves follow the
    output leaves in the results that the jaxpr returns."""


class _StaticLeafIdentity:
    """A cache key for a static argument leaf that is not hashable.

    Two keys are equal if they contain the same object. The key has a reference to the
    leaf, so the leaf `id` cannot be reused while the key is in the cache.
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
    """Return the cache key for a static argument leaf.

    A hashable leaf is its own key, so two equal leaves share one staged jaxpr. A leaf
    that is not hashable is compared by identity.
    """
    try:
        hash(leaf)
    except TypeError:
        return _StaticLeafIdentity(leaf)
    return leaf


class StagingCache(Generic[OutputT]):
    """The staged computations for one transformed function, one per call signature."""

    function: Callable[..., OutputT]
    """The function that calls `lineax.linear_solve`."""

    solver_filter: SolverFilter
    """The filter that selects the solves to thread, see `SolverFilter`."""

    staged_by_signature: dict[Hashable, StagedComputation]
    """The staged computation for each call signature seen so far."""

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
        """Trace the function with the call arguments and the solver state, interpret
        the jaxpr and prune the result.

        The interpreter creates the transformed jaxpr, and `prune_dead_equations`
        removes the dead `init` equations. The output structure and the final solver
        state structure are known only after the interpretation, so they are stored in
        the `StagedComputation`. Only the leaves in `dynamic_call` are inputs to the
        jaxpr. The leaves in `static_call` are constants in the trace.
        """
        call_leaves, call_treedef = jax.tree_util.tree_flatten(dynamic_call)
        state_leaves, state_treedef = jax.tree_util.tree_flatten(solver_state)
        num_call_leaves = len(call_leaves)

        output_treedef: jax.tree_util.PyTreeDef | None = None
        state_out_treedef: jax.tree_util.PyTreeDef | None = None
        num_output_leaves = 0

        def call_flat(*flat: JaxprValue) -> OutputT:
            """Call the function with the dynamic argument leaves as a flat list."""
            these_args, these_kwargs = eqx.combine(
                jax.tree_util.tree_unflatten(call_treedef, list(flat)), static_call
            )
            return self.function(*these_args, **these_kwargs)

        def stage_body(*flat: JaxprValue) -> list[JaxprValue]:
            """Trace and interpret the function, and return the output leaves and then
            the solver state leaves.

            The output structure, the final solver state structure and the number of
            output leaves are stored in variables that `_stage` defines, and `_stage`
            reads them afterwards.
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
