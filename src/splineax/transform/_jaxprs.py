"""Search and cleanup of jaxprs that the transform reads or traces."""

from typing import Any

from jax._src.interpreters.partial_eval import convert_constvars_jaxpr, dce_jaxpr
from jax.extend.core import ClosedJaxpr, Jaxpr, JaxprEqn

from splineax.transform._equations import SolverFilter, is_selected_linear_solve


def find_nested_jaxprs(eqn: JaxprEqn) -> list[Jaxpr]:
    """Return every jaxpr nested in the params of an equation."""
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
    """Return whether a jaxpr, or a jaxpr it nests, holds a solve the filter selects."""
    for eqn in jaxpr.eqns:
        if is_selected_linear_solve(eqn, solver_filter):
            return True
        if any(
            contains_selected_linear_solve(inner, solver_filter)
            for inner in find_nested_jaxprs(eqn)
        ):
            return True
    return False


def prune_dead_equations(traced: ClosedJaxpr) -> ClosedJaxpr:
    """Drop equations left dead by state substitution, keeping the signature.

    Rewriting a body rebinds `lineax`'s own init, whose result the substituted state then
    replaces, leaving it dead. Outer DCE reaches a dead init inside a `scan` but not one
    inside a `while`, so each rewritten body is pruned here for a uniform result.
    """
    pruned, _ = dce_jaxpr(
        traced.jaxpr, [True] * len(traced.jaxpr.outvars), instantiate=True
    )
    return ClosedJaxpr(pruned, traced.consts)


def separate_constants(traced: ClosedJaxpr) -> tuple[ClosedJaxpr, list[Any]]:
    """Move a traced jaxpr's constants to leading invars, returning it and the consts.

    `scan` and `while` reject a body that closes over constants, so the constants become
    extra const operands the loop passes in.
    """
    return ClosedJaxpr(convert_constvars_jaxpr(traced.jaxpr), ()), list(traced.consts)
