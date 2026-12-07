"""Inspection and rebinding of the `linear_solve_p` equations in a jaxpr."""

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

SolverFilter = type | Callable[[AbstractLinearSolver], bool]
"""A rule for choosing which solves to thread.

Either a solver class or protocol matched by `isinstance`, or a boolean predicate on the
solver.
"""

JaxprValue = Any
"""A value that a variable of a jaxpr holds while the interpreter evaluates it.

It is an array, a tracer, a Python scalar from a literal, or a `jax.Ref`. The interpreter
only binds these values and reads them as pytree leaves. JAX has no public type that
contains all of them, so the type is `Any`.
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
"""The six pytree arguments `lineax.linear_solve` binds.

In order: operator, state, vector, options, solver, and the throw flag.
"""

SolveResult = tuple[PyTree[Array], RESULTS, SolveStatistics]
"""What binding `linear_solve_p` returns: the solution, the result code, and the stats."""


def matches_solver_filter(
    solver: AbstractLinearSolver, solver_filter: SolverFilter
) -> bool:
    """Return whether the filter selects this solver, as a class or a predicate."""
    if isinstance(solver_filter, type):
        return isinstance(solver, solver_filter)
    return solver_filter(solver)


def _is_runtime_value(leaf: object) -> bool:
    """Return whether a leaf is a runtime value that the interpreter writes to a variable.

    Tracers are `jax.Array` instances, so this one check covers both concrete arrays and the
    tracers that stand in for them while staging.
    """
    return isinstance(leaf, jax.Array)


def collect_runtime_values(tree: PyTree) -> list[Array]:
    """Return the array leaves of a pytree, which match the output variables of an equation."""
    return [leaf for leaf in jax.tree_util.tree_leaves(tree) if _is_runtime_value(leaf)]


class _TangentFlag:
    """A mark on one operand of an equation, which says if the operand depends on a tangent.

    This is a plain class and not a `NamedTuple`, so that a pytree flatten keeps it as a
    leaf.
    """

    def __init__(self, is_tangent: bool) -> None:
        self.is_tangent = is_tangent
        """True if the operand depends on a tangent."""


def find_linear_solve_equation(eqn: JaxprEqn) -> JaxprEqn | None:
    """Return the `linear_solve_p` equation that this equation binds, directly or batched.

    `lineax` creates `linear_solve_p` with `equinox.internal.create_vprim`. Under `jax.vmap`
    a solve with a batched operand becomes a `vprim` equation. Its `prim` param is
    `linear_solve_p` and its `params` param holds the params of the unbatched solve. Returns
    an equation for the unbatched solve with the same invars, or None for any other
    equation.
    """
    if eqn.primitive is linear_solve_p:
        return eqn
    if eqn.primitive.name == "vprim" and eqn.params.get("prim") is linear_solve_p:
        return eqn.replace(primitive=linear_solve_p, params=dict(eqn.params["params"]))
    return None


def reconstruct_solve_arguments(
    eqn: JaxprEqn, operands: list[JaxprValue]
) -> SolveArguments:
    """Rebuild the arguments `lineax.linear_solve` bound in this equation.

    `equinox.internal._primitive.filter_primitive_bind` splits the pytree arguments into
    array operands, an equation's invars, and a static half carrying the treedef plus the
    non-array leaves, with a `_missing_dynamic` sentinel where each operand goes. The private
    `_combine` splices the operand values back into that static half, and the treedef
    restores the original pytree. This inverts that encoding, the one private-internals
    dependency, and the round-trip is guarded by a test.
    """
    from equinox.internal._primitive import _combine  # noqa: PLC2701

    static = cast(tuple[object, ...], eqn.params["static"])
    treedef = cast(jax.tree_util.PyTreeDef, eqn.params["treedef"])
    flat = _combine(list(operands), static)
    return cast(SolveArguments, jax.tree_util.tree_unflatten(treedef, flat))


def operator_depends_on_tangent(
    eqn: JaxprEqn, operand_is_tangent: Sequence[bool]
) -> bool:
    """Return whether an operand in the operator of this `linear_solve_p` equation is a tangent.

    The flags take the places of the operand values in the reconstruction of the
    arguments. Each flag is a `_TangentFlag`, so that a static boolean leaf of the
    operator does not count as a flag.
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
    """Bind `linear_solve_p` with these arguments, returning `(solution, result, stats)`."""
    return cast(
        SolveResult,
        eqxi.filter_primitive_bind(linear_solve_p, *arguments),
    )


def is_selected_linear_solve(eqn: JaxprEqn, solver_filter: SolverFilter) -> bool:
    """Return whether an equation binds `linear_solve_p` with a solver the filter selects.

    The solver is a static param, so it reads out without running anything, by
    reconstructing with placeholder operands.
    """
    solve_eqn = find_linear_solve_equation(eqn)
    if solve_eqn is None:
        return False
    arguments = reconstruct_solve_arguments(solve_eqn, [None] * len(solve_eqn.invars))
    return matches_solver_filter(arguments[4], solver_filter)


def find_state_substitutions(eqn: JaxprEqn, new_state: PyTree) -> dict[Var, JaxprValue]:
    """Map the invars carrying a solve's own state to the matching leaves of `new_state`.

    `lineax.linear_solve` returns the state it bound on the `Solution`, so its outputs read
    these invars. Pointing them at the threaded state leaves the state `lineax` built dead,
    which lets DCE drop it. Each operand is swapped for a unique marker and the arguments
    are rebuilt, so the state's leaves say which invars they came from.

    Returns no substitutions when the two states differ in structure or leaf type, which
    keeps the state `lineax` built. A var the solve also reads outside its state is skipped,
    so its other readers keep their value.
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
            # A static leaf, which is no operand.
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
