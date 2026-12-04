"""The options that select the iterative solver of `HybridDirectIterative`.

Each option class builds one Lineax solver with the tolerance and step cap that the
hybrid solver selects. The classes are separate from the hybrid solver, so that a user
can create them without the hybrid solver.
"""

from typing import Protocol, runtime_checkable

import equinox as eqx
from jaxtyping import PyTree
from lineax import CG, GMRES, BiCGStab
from lineax._solve import AbstractLinearSolver

from splineax.solvers.iterative._richardson import Richardson


@runtime_checkable
class IterativeOptions(Protocol):
    """The fields and builder that every iterative solver option type has."""

    max_steps: int
    """The step cap when the factorization was made for the current operator."""
    max_steps_stale: int
    """The step cap when the factorization was made for an earlier operator."""
    max_restarts: int
    """How many more passes to run from the current solution when a pass ends above the
    tolerance of the true residual. Zero means one pass."""

    def build(
        self, relative_tolerance: float, max_steps: int
    ) -> AbstractLinearSolver[PyTree]:
        """Build the solver, with a relative tolerance and a step cap."""
        ...


class RichardsonOptions(eqx.Module):
    """Options for iterative refinement with the factorization as the preconditioner.

    Each step costs one back-substitution and one matrix-vector product. It converges
    when the preconditioned operator is close enough to the identity, so a stale
    factorization needs few steps only when the operator has changed a little.
    """

    max_steps: int = eqx.field(default=10, static=True)
    """The step cap when the factorization was made for the current operator."""
    max_steps_stale: int = eqx.field(default=3, static=True)
    """The step cap when the factorization was made for an earlier operator."""
    max_restarts: int = eqx.field(default=0, static=True)
    """Passes after the first. Richardson checks the true residual itself, so zero."""

    def build(
        self, relative_tolerance: float, max_steps: int
    ) -> AbstractLinearSolver[PyTree]:
        return Richardson(rtol=relative_tolerance, max_steps=max_steps)


class GMRESOptions(eqx.Module):
    """Options for GMRES with the factorization as the preconditioner.

    GMRES finds the best correction in a Krylov space, so it can converge when the
    factorization is too stale for Richardson iteration.
    """

    restart: int = eqx.field(default=20, static=True)
    """The size of the Krylov space built before a restart."""
    stagnation_iters: int = eqx.field(default=20, static=True)
    """How many restarts without a decrease of the residual end the solve."""
    max_steps: int = eqx.field(default=100, static=True)
    """The step cap when the factorization was made for the current operator."""
    max_steps_stale: int = eqx.field(default=10, static=True)
    """The step cap when the factorization was made for an earlier operator."""
    max_restarts: int = eqx.field(default=2, static=True)
    """Passes after the first. GMRES stops on a preconditioned residual, so the true
    residual can end above the target and a pass from the current solution fixes it."""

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
    """Options for conjugate gradients with the factorization as the preconditioner.

    The operator must be symmetric and positive definite, and carry
    `lineax.positive_semidefinite_tag`. The factorization of an earlier matrix of that
    kind is a positive definite preconditioner. Each step needs one matrix-vector
    product and one solve, with short recurrences and no growing Krylov space.
    """

    max_steps: int = eqx.field(default=100, static=True)
    """The step cap when the factorization was made for the current operator."""
    max_steps_stale: int = eqx.field(default=10, static=True)
    """The step cap when the factorization was made for an earlier operator."""
    max_restarts: int = eqx.field(default=2, static=True)
    """Passes after the first. CG stops on a preconditioned residual, so the true
    residual can end above the target and a pass from the current solution fixes it."""

    def build(
        self, relative_tolerance: float, max_steps: int
    ) -> AbstractLinearSolver[PyTree]:
        return CG(rtol=relative_tolerance, atol=0.0, max_steps=max_steps)


class BiCGStabOptions(eqx.Module):
    """Options for BiCGStab with the factorization as the preconditioner.

    BiCGStab handles a nonsymmetric operator with short recurrences. Each step needs two
    matrix-vector products and two solves.
    """

    max_steps: int = eqx.field(default=100, static=True)
    """The step cap when the factorization was made for the current operator."""
    max_steps_stale: int = eqx.field(default=10, static=True)
    """The step cap when the factorization was made for an earlier operator."""
    max_restarts: int = eqx.field(default=2, static=True)
    """Passes after the first. BiCGStab stops on a preconditioned residual, so the true
    residual can end above the target and a pass from the current solution fixes it."""

    def build(
        self, relative_tolerance: float, max_steps: int
    ) -> AbstractLinearSolver[PyTree]:
        return BiCGStab(rtol=relative_tolerance, atol=0.0, max_steps=max_steps)


SupportedIterativeOptions = (
    RichardsonOptions | GMRESOptions | CGOptions | BiCGStabOptions
)
"""The iterative solver options that `HybridDirectIterative` accepts."""
