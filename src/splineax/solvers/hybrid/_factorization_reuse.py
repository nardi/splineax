"""The decisions of `HybridDirectIterative` about the reuse of a stale factorization.

A solve with a new operator can first try the factorization of an earlier operator. This
module decides when to try it, and how the reuse counters of the state change after the
solve. The decisions are separate from the solver, so that they can be tested without an
iterative solve.
"""

import dataclasses

import equinox as eqx
import jax.numpy as jnp
from jaxtyping import Array, Bool, Integer
from lineax import AbstractLinearOperator

from splineax._singleton import Singleton
from splineax.operators._sparsity_pattern_tags import find_sparsity_pattern_tag
from splineax.solvers.direct._symbolic_analysis import (
    SymbolicAnalysisReusable,
    check_symbolic_analysis_reuse,
)
from splineax.solvers.hybrid._state import DirectStateT, HybridState


class FactorizationReuseOptions(eqx.Module):
    """Options for when `HybridDirectIterative` keeps a factorization for a new operator."""

    max_reuses: int | None = eqx.field(default=None, static=True)
    """How many solves in a row may use the same factorization before it is made again.
    `None` sets no limit."""
    slow_fraction: float | None = eqx.field(default=0.5, static=True)
    """The fraction of `max_steps_stale` that a solve with an old factorization may use
    before the next solve makes a new one. `None` never makes one for this reason."""


class FactorizationReuseDisabled(Singleton):
    """The reuse setting of a hybrid solver that factorizes every new operator."""


def select_reuse_options(
    reuse_direct: bool | FactorizationReuseOptions,
) -> FactorizationReuseDisabled | FactorizationReuseOptions:
    """Read the `reuse_direct` field of `HybridDirectIterative`."""
    match reuse_direct:
        case True:
            return FactorizationReuseOptions()
        case False:
            return FactorizationReuseDisabled()
        case FactorizationReuseOptions():
            return reuse_direct
        case _:
            raise TypeError(
                "`reuse_direct` must be a boolean or `FactorizationReuseOptions`."
            )


def is_factorization_reusable(
    reuse_options: FactorizationReuseDisabled | FactorizationReuseOptions,
    previous: AbstractLinearOperator | None,
    operator: AbstractLinearOperator,
) -> bool:
    """Check if the factorization of `previous` can be tried for `operator`.

    This is true when reuse is on, and the two operators have the same sparsity pattern
    tag. A symbolic-only state has no `previous` operator and no factorization.
    """
    if reuse_options == FactorizationReuseDisabled() or previous is None:
        return False
    reuse = check_symbolic_analysis_reuse(
        find_sparsity_pattern_tag(previous), find_sparsity_pattern_tag(operator)
    )
    return isinstance(reuse, SymbolicAnalysisReusable)


def should_try_stale_factorization(
    state: HybridState[DirectStateT], reuse_options: FactorizationReuseOptions
) -> Bool[Array, ""]:
    """Check if a solve tries the stale factorization of `state` first.

    The attempt is skipped when the factorization is current, when the previous solve
    asked for a new factorization, or when `max_reuses` solves have used it already.
    """
    attempt = state.stale & ~state.refactor_next
    if reuse_options.max_reuses is not None:
        attempt = attempt & (state.reuses < reuse_options.max_reuses)
    return attempt


def update_reuse_counters(
    state: HybridState[DirectStateT],
    inner_state: DirectStateT,
    refactorized: Bool[Array, ""],
    accepted_stale: Bool[Array, ""],
    steps_stale: Integer[Array, ""],
    reuse_options: FactorizationReuseOptions,
    max_steps_stale: int,
) -> HybridState[DirectStateT]:
    """Return `state` with `inner_state` and the reuse counters after a solve.

    `refactorized` is true when the solve made a new factorization. `accepted_stale` is
    true when the stale factorization reached the tolerance in `steps_stale` steps. A
    stale solve that used more than `slow_fraction` of `max_steps_stale` steps asks for
    a new factorization in the next solve.
    """
    slow_steps = (
        jnp.inf
        if reuse_options.slow_fraction is None
        else reuse_options.slow_fraction * max_steps_stale
    )
    return dataclasses.replace(
        state,
        inner_state=inner_state,
        stale=state.stale & ~refactorized,
        reuses=jnp.where(
            refactorized,
            0,
            jnp.where(state.stale, state.reuses + 1, state.reuses),
        ),
        refactor_next=accepted_stale & (steps_stale > slow_steps),
    )
