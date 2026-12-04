"""Search, rebinding and cleanup of jaxprs that the transform reads or traces.

These functions do not depend on the solver state. Two of them call the private JAX
functions `dce_jaxpr` and `separate_consts`, so this module is the only module of the
transform that imports from `jax._src`.
"""

from collections.abc import Sequence

from jax._src.interpreters.partial_eval import dce_jaxpr, separate_consts
from jax.extend.core import ClosedJaxpr, Jaxpr, JaxprEqn

from splineax.transform._equations import (
    JaxprValue,
    SolverFilter,
    is_selected_linear_solve,
)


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


def bind_equation(eqn: JaxprEqn, operands: Sequence[JaxprValue]) -> list[JaxprValue]:
    """Bind the primitive of `eqn` to `operands` with its params, as `eval_jaxpr`
    does."""
    bind_params = eqn.primitive.get_bind_params(eqn.params)
    result = eqn.primitive.bind(*operands, **bind_params)
    return list(result) if eqn.primitive.multiple_results else [result]


def prune_dead_equations(traced: ClosedJaxpr) -> ClosedJaxpr:
    """Drop the equations that no output reads, and keep every input.

    The transform replaces the solver state that `lineax` creates for each solve, so the
    `init` equations of that state are dead. The dead code elimination of JAX removes a
    dead `init` inside a `scan`, but not inside a `while`. So the transform prunes each
    body that it rewrites, and the staged jaxpr of the function.
    """
    pruned, _ = dce_jaxpr(
        traced.jaxpr, [True] * len(traced.jaxpr.outvars), instantiate=True
    )
    return ClosedJaxpr(pruned, traced.consts)


def separate_constants(traced: ClosedJaxpr) -> tuple[ClosedJaxpr, list[JaxprValue]]:
    """Move a traced jaxpr's constants to leading invars, returning it and the consts.

    `scan` and `while` reject a body that closes over constants, so the constants become
    extra const operands the loop passes in.
    """
    separated, consts = separate_consts(traced)
    return separated, list(consts)
