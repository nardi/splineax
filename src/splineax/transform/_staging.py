"""The staged jaxprs of a transformed function, cached for each call signature."""

from collections.abc import Callable, Hashable
from typing import Any, Generic, NamedTuple, TypeVar

import equinox as eqx
import jax
from jax import make_jaxpr
from jax._src.interpreters.partial_eval import dce_jaxpr
from jax.extend.core import Jaxpr
from jaxtyping import PyTree

from splineax._profile import profiling_active
from splineax.transform._equations import SolverFilter
from splineax.transform._interpreter import StateThreadingInterpreter
from splineax.transform._solver_state import NoSolverState, ThreadedSolverState

OutputT = TypeVar("OutputT")
"""The return type of the transformed function."""


class StagedComputation(NamedTuple):
    """The pruned jaxpr and metadata cached for one call signature."""

    jaxpr: Jaxpr
    """The transformed jaxpr, pruned of the dead init `lineax` built."""

    consts: list[Any]
    """The jaxpr's constants, whose leaf types are jaxpr-defined."""

    output_treedef: jax.tree_util.PyTreeDef
    """The structure that rebuilds the function's output from its leaves."""

    state_treedef: jax.tree_util.PyTreeDef
    """The structure that rebuilds the final state from its leaves."""

    num_output_leaves: int
    """How many leading result leaves belong to the output, the rest being the state."""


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
    """Chooses which solves to thread."""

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
        """Return the staged computation for this call, and stage it on the first call."""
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
        """Trace the function under this call and state, interpret it, and prune the result.

        Runs the state-threading interpreter once to build the transformed jaxpr, then drops
        the dead init with `dce_jaxpr`. The output and state structures the interpreter
        discovers are captured here so the caller can rebuild both from the evaluated leaves.
        Only the leaves of `dynamic_call` are inputs of the jaxpr. The leaves of
        `static_call` are constants of the trace.
        """
        call_leaves, call_treedef = jax.tree_util.tree_flatten(dynamic_call)
        state_leaves, state_treedef = jax.tree_util.tree_flatten(solver_state)
        num_call_leaves = len(call_leaves)

        output_treedef: jax.tree_util.PyTreeDef | None = None
        state_out_treedef: jax.tree_util.PyTreeDef | None = None
        num_output_leaves = 0

        def call_flat(*flat: Any) -> OutputT:
            """Call the function from a flat list of the dynamic argument leaves."""
            these_args, these_kwargs = eqx.combine(
                jax.tree_util.tree_unflatten(call_treedef, list(flat)), static_call
            )
            return self.function(*these_args, **these_kwargs)

        def stage_body(*flat: Any) -> list[Any]:
            """Trace and interpret the function, returning the output then the state leaves.

            Records the output structure, the final state structure, and the output leaf
            count in the enclosing scope, so `_stage` can read them after.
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

        staged = make_jaxpr(stage_body)(*call_leaves, *state_leaves)
        # Prune the dead init `lineax` built, keeping every input so `eval_jaxpr` can be
        # handed all the arguments. `instantiate=True` keeps the signature and drops only
        # dead internal equations.
        pruned, _ = dce_jaxpr(
            staged.jaxpr, [True] * len(staged.jaxpr.outvars), instantiate=True
        )
        assert output_treedef is not None and state_out_treedef is not None
        return StagedComputation(
            jaxpr=pruned,
            consts=staged.consts,
            output_treedef=output_treedef,
            state_treedef=state_out_treedef,
            num_output_leaves=num_output_leaves,
        )
