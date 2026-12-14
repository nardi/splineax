"""Contains rules on reuse of stale factorizations for `HybridDirectIterative`.

A solve with a new operator can first try the factorization for an earlier operator,
which is a stale factorization. The functions in this module decide when a solve tries
it, and how the reuse counters in the solver state change after the solve. The functions
do not call a solver, so they can be tested without an iterative solve.
"""

import dataclasses

import equinox as eqx
import jax.numpy as jnp
from jaxtyping import Array, Bool, Integer
from lineax import AbstractLinearOperator

from splineax._operators import find_sparsity_pattern_tag
from splineax._singleton import Singleton
from splineax._solvers.direct import (
    SymbolicAnalysisOnly,
    SymbolicAnalysisReusable,
    check_symbolic_analysis_reuse,
)
from splineax._solvers.hybrid._state import DirectStateT, HybridState

__all__ = [
    "FactorizationReuseOptions",
    "FactorizationReuseDisabled",
    "select_reuse_options",
    "is_factorization_reusable",
    "should_try_stale_factorization",
    "update_reuse_counters",
]


class FactorizationReuseOptions(eqx.Module):
    """The options that control when `HybridDirectIterative` keeps a factorization for a
    new operator."""

    max_reuses: int | None = eqx.field(default=None, static=True)
    """The maximum number of consecutive solves with the same stale factorization.
    `None` sets no limit."""
    refactor_next_step_fraction: float | None = eqx.field(default=0.5, static=True)
    """If a solve with a stale factorization uses more than this fraction of
    `max_steps_stale`, the next solve makes a new factorization. With `None`, the number
    of steps does not cause a new factorization."""


class FactorizationReuseDisabled(Singleton):
    """The reuse setting for a `HybridDirectIterative` that factorizes each new
    operator."""


def select_reuse_options(
    reuse_direct: bool | FactorizationReuseOptions,
) -> FactorizationReuseDisabled | FactorizationReuseOptions:
    """Return the reuse setting for `HybridDirectIterative.reuse_direct`."""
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
    previous: SymbolicAnalysisOnly | AbstractLinearOperator,
    operator: AbstractLinearOperator,
) -> bool:
    """Return whether a solve with `operator` can try the factorization for `previous`.

    This is true if reuse is enabled and the two operators have the same sparsity
    pattern tag. A state from `init_symbolic` has no `previous` operator and no
    factorization.
    """
    if reuse_options == FactorizationReuseDisabled() or isinstance(
        previous, SymbolicAnalysisOnly
    ):
        return False
    reuse = check_symbolic_analysis_reuse(
        find_sparsity_pattern_tag(previous), find_sparsity_pattern_tag(operator)
    )
    return isinstance(reuse, SymbolicAnalysisReusable)


def should_try_stale_factorization(
    state: HybridState[DirectStateT], reuse_options: FactorizationReuseOptions
) -> Bool[Array, ""]:
    """Return whether a solve tries the stale factorization that `state` contains first.

    The solve does not try it if the factorization is for the current operator, if the
    previous solve set `refactor_next`, or if `max_reuses` solves have used it already.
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
    """Return `state` with `inner_state` and the reuse counters for after a solve.

    `refactorized` is true when the solve made a new factorization. `accepted_stale` is
    true if the solve with the stale factorization reached the tolerance in
    `steps_stale` steps. If that solve used more than `refactor_next_step_fraction` of
    `max_steps_stale` steps, `refactor_next` is set.
    """
    refactor_next_threshold = (
        jnp.inf
        if reuse_options.refactor_next_step_fraction is None
        else reuse_options.refactor_next_step_fraction * max_steps_stale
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
        refactor_next=accepted_stale & (steps_stale > refactor_next_threshold),
    )
