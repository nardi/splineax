"""Contains iterative solver option classes, used to select which Lineax iterative solver
`HybridDirectIterative` runs and with which settings.

The `build` method of each option class creates one Lineax solver, with the tolerance
and the maximum number of steps that `HybridDirectIterative` passes. The classes do not
depend on `HybridDirectIterative`, so they are in the `iterative` package.
"""

from typing import Protocol, runtime_checkable

import equinox as eqx
from jaxtyping import PyTree
from lineax import CG, GMRES, BiCGStab
from lineax._solve import AbstractLinearSolver

from splineax._solvers.iterative._richardson import Richardson

__all__ = [
    "IterativeOptions",
    "RichardsonOptions",
    "GMRESOptions",
    "CGOptions",
    "BiCGStabOptions",
    "SupportedIterativeOptions",
]


@runtime_checkable
class IterativeOptions(Protocol):
    """The fields and the `build` method that each iterative solver option class has."""

    max_steps: int
    """The maximum number of steps if the factorization is for the current operator."""
    max_steps_stale: int
    """The maximum number of steps if the factorization is for an earlier operator."""
    max_restarts: int
    """The maximum number of additional passes that the iterative solver runs. A pass
    starts from the current solution, and runs if the true residual is above the
    tolerance. Zero means one pass."""

    def build(
        self, relative_tolerance: float, max_steps: int
    ) -> AbstractLinearSolver[PyTree]:
        """Return the Lineax solver with `relative_tolerance` and `max_steps`."""
        ...


class RichardsonOptions(eqx.Module):
    """The options for iterative refinement (`Richardson`) with the factorization as the
    preconditioner.

    Each step costs one solve with the factorization and one matrix-vector product. The
    iteration converges if the preconditioned operator is close to the identity. Thus
    with the factorization for an earlier operator, the iteration needs few steps only
    if the operator changed a little.
    """

    max_steps: int = eqx.field(default=10, static=True)
    """The maximum number of steps if the factorization is for the current operator."""
    max_steps_stale: int = eqx.field(default=3, static=True)
    """The maximum number of steps if the factorization is for an earlier operator."""
    max_restarts: int = eqx.field(default=0, static=True)
    """The number of passes after the first. `Richardson` checks the true residual, so
    it is zero."""

    def build(
        self, relative_tolerance: float, max_steps: int
    ) -> AbstractLinearSolver[PyTree]:
        return Richardson(rtol=relative_tolerance, max_steps=max_steps)


class GMRESOptions(eqx.Module):
    """The options for GMRES with the factorization as the preconditioner.

    GMRES computes the correction with the smallest residual in a Krylov space. Thus it
    can converge with the factorization for an earlier operator for which `Richardson`
    does not converge.
    """

    restart: int = eqx.field(default=20, static=True)
    """The Krylov space dimension before a restart."""
    stagnation_iters: int = eqx.field(default=20, static=True)
    """The number of restarts without a residual decrease after which the solve stops."""
    max_steps: int = eqx.field(default=100, static=True)
    """The maximum number of steps if the factorization is for the current operator."""
    max_steps_stale: int = eqx.field(default=10, static=True)
    """The maximum number of steps if the factorization is for an earlier operator."""
    max_restarts: int = eqx.field(default=2, static=True)
    """The number of passes after the first. GMRES stops when the preconditioned
    residual is below the tolerance, so the true residual can be above it. Then a new
    pass from the current solution can reduce it."""

    def build(
        self, relative_tolerance: float, max_steps: int
    ) -> AbstractLinearSolver[PyTree]:
        return GMRES(
            rtol=relative_tolerance,
            atol=0.0,
            max_steps=max_steps,
            restart=self.restart,
            stagnation_iters=self.stagnation_iters,
        )


class CGOptions(eqx.Module):
    """The options for conjugate gradients with the factorization as the preconditioner.

    The operator must be symmetric and positive definite, and have
    `lineax.positive_semidefinite_tag`. Then the factorization for an earlier matrix
    with these properties is a positive definite preconditioner. Each step needs one
    matrix-vector product and one solve. Unlike GMRES between restarts, its memory does
    not increase with the number of steps.
    """

    max_steps: int = eqx.field(default=100, static=True)
    """The maximum number of steps if the factorization is for the current operator."""
    max_steps_stale: int = eqx.field(default=10, static=True)
    """The maximum number of steps if the factorization is for an earlier operator."""
    max_restarts: int = eqx.field(default=2, static=True)
    """The number of passes after the first. CG stops when the preconditioned residual
    is below the tolerance, so the true residual can be above it. Then a new pass from
    the current solution can reduce it."""

    def build(
        self, relative_tolerance: float, max_steps: int
    ) -> AbstractLinearSolver[PyTree]:
        return CG(rtol=relative_tolerance, atol=0.0, max_steps=max_steps)


class BiCGStabOptions(eqx.Module):
    """The options for BiCGStab with the factorization as the preconditioner.

    BiCGStab solves with a nonsymmetric operator, and its memory does not increase with
    the number of steps. Each step needs two matrix-vector products and two solves.
    """

    max_steps: int = eqx.field(default=100, static=True)
    """The maximum number of steps if the factorization is for the current operator."""
    max_steps_stale: int = eqx.field(default=10, static=True)
    """The maximum number of steps if the factorization is for an earlier operator."""
    max_restarts: int = eqx.field(default=2, static=True)
    """The number of passes after the first. BiCGStab stops when the preconditioned
    residual is below the tolerance, so the true residual can be above it. Then a new
    pass from the current solution can reduce it."""

    def build(
        self, relative_tolerance: float, max_steps: int
    ) -> AbstractLinearSolver[PyTree]:
        return BiCGStab(rtol=relative_tolerance, atol=0.0, max_steps=max_steps)


SupportedIterativeOptions = (
    RichardsonOptions | GMRESOptions | CGOptions | BiCGStabOptions
)
"""The iterative solver options that `HybridDirectIterative` accepts."""
