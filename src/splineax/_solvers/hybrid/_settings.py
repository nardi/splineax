"""Contains the `HybridDirectIterative` settings that do not include a direct solver,
and the functions that combine them with a direct solver.

`AutoSparseLinearSolver` selects its direct solver when it solves, so it accepts
settings without a direct solver. `IterativeRefinement` returns a
`HybridDirectIterative` with `Richardson` and without factorization reuse.
"""

from typing import assert_never

import equinox as eqx

from splineax._solvers._protocols import SparseLinearSolver
from splineax._solvers.hybrid._factorization_reuse import FactorizationReuseOptions
from splineax._solvers.hybrid._solver import HybridDirectIterative
from splineax._solvers.hybrid._state import DirectStateT
from splineax._solvers.iterative import (
    GMRESOptions,
    RichardsonOptions,
    SupportedIterativeOptions,
)

__all__ = [
    "IterativeRefinementSettings",
    "HybridSettings",
    "IterativeRefinement",
    "create_hybrid_from_settings",
]


class IterativeRefinementSettings(eqx.Module):
    """The `tol` and `max_steps` arguments that `IterativeRefinement` accepts, without a
    direct solver.

    A solver with iterative refinement as an option, such as `AutoSparseLinearSolver`,
    accepts these settings in place of separate arguments. See `IterativeRefinement` for
    what each field means.
    """

    tol: float = eqx.field(default=1e-10, static=True)
    """Target relative residual, `||b - A x|| <= tol * ||b||`."""
    max_steps: int = eqx.field(default=10, static=True)
    """The maximum number of correction steps. If the tolerance is not reached in this
    number of steps, the solution is NaN."""


class HybridSettings(eqx.Module):
    """The options for a `HybridDirectIterative`, without a direct solver."""

    iterative: SupportedIterativeOptions = GMRESOptions()
    """The iterative solver and its options."""
    reuse_direct: bool | FactorizationReuseOptions = True
    """Whether to try the factorization for the previous operator first."""
    tol: float = eqx.field(default=1e-10, static=True)
    """Target relative residual, `||b - A x|| <= tol * ||b||`."""


def IterativeRefinement(
    solver: SparseLinearSolver[DirectStateT], tol: float = 1e-10, max_steps: int = 10
) -> HybridDirectIterative[DirectStateT]:
    """Return a solver that refines each solution that `solver` computes with iterative
    refinement.

    `solver` computes the factorization. Each solve starts with one solve with the
    factorization, and corrects the solution with the residual until `||b - A x|| <= tol
    * ||b||`. After `max_steps` corrections without convergence, the solution is NaN.
    Each new operator is factorized, so the solver is a `HybridDirectIterative` with
    `RichardsonOptions` and `reuse_direct=False`.

    **Arguments:**

    - `solver`: the `SparseLinearSolver` that computes the factorization. The operator
        must be square and nonsingular.
    - `tol`: the target relative residual. Defaults to `1e-10`.
    - `max_steps`: the maximum number of correction steps. Defaults to `10`.
    """
    return HybridDirectIterative(
        solver,
        RichardsonOptions(max_steps=max_steps),
        reuse_direct=False,
        tol=tol,
    )


def create_hybrid_from_settings(
    solver: SparseLinearSolver[DirectStateT],
    settings: HybridSettings | IterativeRefinementSettings,
) -> HybridDirectIterative[DirectStateT]:
    """Return the solver for `settings` with `direct` as its direct solver."""
    match settings:
        case HybridSettings(iterative, reuse_direct, tol):
            return HybridDirectIterative(solver, iterative, reuse_direct, tol)
        case IterativeRefinementSettings(tol, max_steps):
            return IterativeRefinement(solver, tol, max_steps)
        case _:
            assert_never(settings)
