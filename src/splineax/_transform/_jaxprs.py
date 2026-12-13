"""Contains helpers that search a jaxpr for a selected solve, bind an equation's primitive
with new operands, and prune dead equations.

These functions do not read the solver state. Two of them call the private JAX functions
`dce_jaxpr` and `separate_consts`. This module is the only module in the transform that
imports from `jax._src`.
"""

from collections.abc import Sequence

from jax._src.interpreters.partial_eval import dce_jaxpr, separate_consts
from jax.extend.core import ClosedJaxpr, Jaxpr, JaxprEqn

from splineax._transform._equations import (
    JaxprValue,
    SolverFilter,
    is_selected_linear_solve,
)

__all__ = [
    "find_nested_jaxprs",
    "contains_selected_linear_solve",
    "bind_equation",
    "prune_dead_equations",
    "separate_constants",
]


def find_nested_jaxprs(eqn: JaxprEqn) -> list[Jaxpr]:
    """Return each jaxpr in `eqn.params`."""
    found: list[Jaxpr] = []
    for value in eqn.params.values():
        match value:
            case Jaxpr():
                found.append(value)
            case ClosedJaxpr():
                found.append(value.jaxpr)
            case tuple() | list():
                for item in value:
                    match item:
                        case ClosedJaxpr():
                            found.append(item.jaxpr)
                        case Jaxpr():
                            found.append(item)
    return found


def contains_selected_linear_solve(jaxpr: Jaxpr, solver_filter: SolverFilter) -> bool:
    """Return whether `jaxpr` or a nested jaxpr contains a solve that `solver_filter`
    selects."""
    for eqn in jaxpr.eqns:
        if is_selected_linear_solve(eqn, solver_filter):
            return True
        if any(
            contains_selected_linear_solve(inner, solver_filter)
            for inner in find_nested_jaxprs(eqn)
        ):
            return True
    return False


def bind_equation(eqn: JaxprEqn, operands: Sequence[JaxprValue]) -> list[JaxprValue]:
    """Bind `eqn.primitive` to `operands` with `eqn.params`, as in
    `jax.core.eval_jaxpr`."""
    bind_params = eqn.primitive.get_bind_params(eqn.params)
    result = eqn.primitive.bind(*operands, **bind_params)
    return list(result) if eqn.primitive.multiple_results else [result]


def prune_dead_equations(traced: ClosedJaxpr) -> ClosedJaxpr:
    """Remove the equations whose outputs are not read, and keep each input.

    The transform replaces the solver state that `lineax` creates for each solve, so the
    `init` equations that create that state are dead code. The dead code elimination in
    JAX removes a dead `init` inside a `scan`, but not inside a `while`. Thus the
    transform prunes each body that it changes, and the staged jaxpr from the function.
    """
    pruned, _ = dce_jaxpr(
        traced.jaxpr, [True] * len(traced.jaxpr.outvars), instantiate=True
    )
    return ClosedJaxpr(pruned, traced.consts)


def separate_constants(traced: ClosedJaxpr) -> tuple[ClosedJaxpr, list[JaxprValue]]:
    """Return `traced` with its constants as the first invars, and the values that the
    constants have.

    `scan` and `while` raise an error for a body with constants, so the constants are
    passed to the loop as operands.
    """
    separated, consts = separate_consts(traced)
    return separated, list(consts)
