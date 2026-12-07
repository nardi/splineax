"""Settings of a hybrid solver without a direct solver, and the functions that bind one.

`AutoSparseLinearSolver` selects its direct solver at run time, so it takes the settings
of the hybrid solver without a direct solver. `IterativeRefinement` is the hybrid solver
with Richardson iteration and no factorization reuse.
"""

from typing import assert_never

import equinox as eqx

from splineax.solvers._protocols import SparseLinearSolver
from splineax.solvers.hybrid._factorization_reuse import FactorizationReuseOptions
from splineax.solvers.hybrid._solver import HybridDirectIterative
from splineax.solvers.hybrid._state import DirectStateT
from splineax.solvers.iterative._options import (
    GMRESOptions,
    RichardsonOptions,
    SupportedIterativeOptions,
)


class IterativeRefinementSettings(eqx.Module):
    """The `tol` and `max_steps` of an iterative refinement, without a solver bound yet.

    A solver that offers refinement as an option, such as `AutoSparseLinearSolver`, takes
    one of these instead of separate tolerance and step-cap arguments. See
    `IterativeRefinement` for what each does.
    """

    tol: float = eqx.field(default=1e-10, static=True)
    """Target relative residual, `||b - A x|| <= tol * ||b||`."""
    max_steps: int = eqx.field(default=10, static=True)
    """Maximum correction steps before returning NaN."""


class HybridSettings(eqx.Module):
    """The options of a `HybridDirectIterative`, without a direct solver bound yet."""

    iterative: SupportedIterativeOptions = GMRESOptions()
    """The iterative solver and its options."""
    reuse_direct: bool | FactorizationReuseOptions = True
    """Whether to try the factorization of the previous operator first."""
    tol: float = eqx.field(default=1e-10, static=True)
    """Target relative residual, `||b - A x|| <= tol * ||b||`."""


def IterativeRefinement(
    solver: SparseLinearSolver[DirectStateT], tol: float = 1e-10, max_steps: int = 10
) -> HybridDirectIterative[DirectStateT]:
    """Wrap a stateful solver so that each solve is refined with iterative refinement.

    The wrapped `solver` supplies the factorization. Each solve starts from one direct
    solve and then corrects it with the residual until `||b - A x|| <= tol * ||b||`, or
    returns NaN after `max_steps` corrections. Every new operator is factored, so this is
    a `HybridDirectIterative` with `RichardsonOptions` and `reuse_direct=False`.

    **Arguments:**

    - `solver`: the stateful solver to wrap. It must be square and nonsingular.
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
    """Bind a direct solver to settings."""
    match settings:
        case HybridSettings(iterative, reuse_direct, tol):
            return HybridDirectIterative(solver, iterative, reuse_direct, tol)
        case IterativeRefinementSettings(tol, max_steps):
            return IterativeRefinement(solver, tol, max_steps)
        case _:
            assert_never(settings)
