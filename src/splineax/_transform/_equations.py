"""Contains helpers that find a `linear_solve_p` equation in a jaxpr, read its arguments,
and bind `linear_solve_p` with the threaded solver state.

The interpreter and the handlers find a solve, read its arguments, and bind
`linear_solve_p` with the threaded state. These functions do not interpret a jaxpr, so
each other module in the transform can import them. The module also contains the type
aliases that the transform uses.
"""

from collections.abc import Callable, Sequence
from typing import Any, cast

import equinox.internal as eqxi
import jax
import jax.core
from jax.extend.core import JaxprEqn, Literal, Var
from jaxtyping import Array, PyTree
from lineax import AbstractLinearOperator, AbstractLinearSolver
from lineax._solution import RESULTS
from lineax._solve import linear_solve_p

from splineax._typing import SolverOptions, SolveStatistics

__all__ = [
    "SolverFilter",
    "JaxprValue",
    "JaxprArgs",
    "JaxprReturn",
    "SolveArguments",
    "matches_solver_filter",
    "collect_runtime_values",
    "find_linear_solve_equation",
    "reconstruct_solve_arguments",
    "operator_depends_on_tangent",
    "bind_linear_solve",
    "is_selected_linear_solve",
    "find_state_substitutions",
]

SolverFilter = type | Callable[[AbstractLinearSolver], bool]
"""The filter that selects the solves to thread.

It is a solver class or protocol, which is matched with `isinstance`, or a predicate
that takes the solver and returns a boolean.
"""

JaxprValue = Any
"""The value that a variable in a jaxpr has while the interpreter evaluates the jaxpr.

It is an array, a tracer, a Python scalar from a literal, or a `jax.Ref`. The
interpreter only binds these values and reads them as pytree leaves. JAX has no public
type that contains all of them, so the type is `Any`.
"""

JaxprArgs = list[JaxprValue]
"""The operand values that a handler receives for one equation."""

JaxprReturn = list[JaxprValue]
"""The output values that a handler returns for one equation."""

SolverState = PyTree
"""The solver state that a solve threads. It is an arbitrary pytree, so the type is
`PyTree`."""

RightHandSide = PyTree[Array]
"""The right-hand side `b` of a solve."""

ThrowFlag = bool
"""The `throw` argument of `lineax.linear_solve`, which selects whether a failed solve
raises."""

SolveArguments = tuple[
    AbstractLinearOperator,
    SolverState,
    RightHandSide,
    SolverOptions,
    AbstractLinearSolver,
    ThrowFlag,
]
"""The six pytree arguments with which `lineax.linear_solve` binds `linear_solve_p`.

In order, they are the operator, the state, the vector, the options, the solver and the
`throw` flag.
"""

SolveResult = tuple[PyTree[Array], RESULTS, SolveStatistics]
"""The outputs that `linear_solve_p` returns, which are the solution, the result code
and the stats."""


def matches_solver_filter(
    solver: AbstractLinearSolver, solver_filter: SolverFilter
) -> bool:
    """Return whether `solver_filter` selects `solver`."""
    if isinstance(solver_filter, type):
        return isinstance(solver, solver_filter)
    return solver_filter(solver)


def _is_runtime_value(leaf: object) -> bool:
    """Return whether `leaf` is a value that the interpreter writes to a variable.

    A tracer is a `jax.Array`, so the check is true for a concrete array and for a
    tracer.
    """
    return isinstance(leaf, jax.Array)


def collect_runtime_values(tree: PyTree) -> list[Array]:
    """Return the array leaves in `tree`, which are the values that the output variables
    in an equation have."""
    return [leaf for leaf in jax.tree_util.tree_leaves(tree) if _is_runtime_value(leaf)]


class _TangentFlag:
    """A placeholder for an operand in an equation, which says whether the operand
    depends on a tangent.

    This is a plain class and not a `NamedTuple`, so that it is a pytree leaf.
    """

    def __init__(self, is_tangent: bool) -> None:
        self.is_tangent = is_tangent
        """True if the operand depends on a tangent."""


def find_linear_solve_equation(eqn: JaxprEqn) -> JaxprEqn | None:
    """Return the `linear_solve_p` equation in `eqn`, which is `eqn` itself or the
    unbatched solve in a batched `eqn`.

    `lineax` creates `linear_solve_p` with `equinox.internal.create_vprim`. Under
    `jax.vmap` a solve with a batched operand becomes a `vprim` equation. Its `prim`
    param is `linear_solve_p` and its `params` param contains the params that the
    unbatched solve has. Returns an equation for the unbatched solve with the same
    invars, or None for each other equation.
    """
    if eqn.primitive is linear_solve_p:
        return eqn
    if eqn.primitive.name == "vprim" and eqn.params.get("prim") is linear_solve_p:
        return eqn.replace(primitive=linear_solve_p, params=dict(eqn.params["params"]))
    return None


def reconstruct_solve_arguments(
    eqn: JaxprEqn, operands: list[JaxprValue]
) -> SolveArguments:
    """Return the arguments with which `lineax.linear_solve` bound the equation `eqn`.

    `equinox.internal._primitive.filter_primitive_bind` splits the pytree arguments into
    the array operands, which are the equation invars, and a static part. The static
    part contains the treedef, the leaves that are not arrays and a `_missing_dynamic`
    placeholder for each operand. The private `_combine` puts the operand values into
    the static part, and the treedef creates the original pytree. A test checks this
    private Equinox encoding.
    """
    from equinox.internal._primitive import _combine  # noqa: PLC2701

    static = cast(tuple[object, ...], eqn.params["static"])
    treedef = cast(jax.tree_util.PyTreeDef, eqn.params["treedef"])
    flat = _combine(list(operands), static)
    return cast(SolveArguments, jax.tree_util.tree_unflatten(treedef, flat))


def operator_depends_on_tangent(
    eqn: JaxprEqn, operand_is_tangent: Sequence[bool]
) -> bool:
    """Return whether the operator in the `linear_solve_p` equation `eqn` has an operand
    that depends on a tangent.

    The flags replace the operand values when the arguments are reconstructed. Each flag
    is a `_TangentFlag`, so that a static boolean leaf in the operator is not read as a
    flag.
    """
    if not any(operand_is_tangent):
        return False
    flags = [_TangentFlag(is_tangent) for is_tangent in operand_is_tangent]
    operator = reconstruct_solve_arguments(eqn, flags)[0]
    return any(
        isinstance(leaf, _TangentFlag) and leaf.is_tangent
        for leaf in jax.tree_util.tree_leaves(operator)
    )


def bind_linear_solve(arguments: SolveArguments) -> SolveResult:
    """Bind `linear_solve_p` with `arguments`, and return the solution, the result code
    and the stats."""
    return cast(
        SolveResult,
        eqxi.filter_primitive_bind(linear_solve_p, *arguments),
    )


def is_selected_linear_solve(eqn: JaxprEqn, solver_filter: SolverFilter) -> bool:
    """Return whether `eqn` binds `linear_solve_p` with a solver that `solver_filter`
    selects.

    The solver is a static param, so it is read from the arguments that are
    reconstructed with placeholder operands.
    """
    solve_eqn = find_linear_solve_equation(eqn)
    if solve_eqn is None:
        return False
    arguments = reconstruct_solve_arguments(solve_eqn, [None] * len(solve_eqn.invars))
    return matches_solver_filter(arguments[4], solver_filter)


def find_state_substitutions(eqn: JaxprEqn, new_state: PyTree) -> dict[Var, JaxprValue]:
    """Return a map from each state invar in `eqn` to the leaf in `new_state` at the
    same place.

    `lineax.linear_solve` returns its state argument in the `Solution`, so later
    equations can read these invars. If the invars have the values from the threaded
    state, the state that `lineax` created is not read, and dead code elimination
    removes it. To find the state invars, each operand is replaced with a unique marker
    and the arguments are reconstructed.

    If the two states have different structures or leaf types, the map is empty, and the
    state that `lineax` created is kept. An invar that the solve also reads outside its
    state is not in the map, so the other equations that read it get its original value.
    """
    markers = [object() for _ in eqn.invars]
    index_by_marker = {id(marker): index for index, marker in enumerate(markers)}
    marked_state = reconstruct_solve_arguments(eqn, markers)[1]
    marked_leaves, marked_treedef = jax.tree_util.tree_flatten(marked_state)
    new_leaves, new_treedef = jax.tree_util.tree_flatten(new_state)
    if marked_treedef != new_treedef:
        return {}

    substitutions: dict[Var, JaxprValue] = {}
    for marked, new in zip(marked_leaves, new_leaves):
        index = index_by_marker.get(id(marked))
        if index is None:
            # The leaf is static, so it is not an operand.
            continue
        var = eqn.invars[index]
        if not _is_runtime_value(new):
            return {}
        # A solve operand is always an array, so its aval is a `ShapedArray`.
        aval = cast(jax.core.ShapedArray, var.aval)
        if new.shape != aval.shape or new.dtype != aval.dtype:
            return {}
        if isinstance(var, Literal) or eqn.invars.count(var) > 1:
            continue
        substitutions[var] = new
    return substitutions
