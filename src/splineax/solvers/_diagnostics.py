"""Contains `SolverDiagnostics`, the values that a solver reports about the
factorization in its solver state.

The class is in a separate module, because `_protocols.py`, the direct solvers and
`HybridDirectIterative` import it.
"""

import equinox as eqx
from jaxtyping import Array, Bool, Integer


class SolverDiagnostics(eqx.Module):
    """The values that a solver reports about the factorization in its solver state.

    Every field is `None` when the solver does not report it, and an array otherwise. A
    `None` field is part of the pytree structure, so the diagnostics of one state keep
    the same structure inside a `jax.lax.while_loop`, `jax.lax.cond` or `jax.lax.scan`.
    A solver that reports nothing has `SolverDiagnostics()`.

    The diagnostics of a state are `state.diagnostics`. A solve also returns them as
    `solution.stats["diagnostics"]`. Inside `splineax.thread_solver_state`, the stats
    are the only way to read them, because the transformed function returns the final
    state only at its end.
    """

    positive_definite: Bool[Array, ""] | None = None
    """Whether the matrix is positive definite, which means every pivot is positive and
    none was perturbed. A singular matrix whose zero pivot was replaced by a small
    number is not reported as definite."""

    positive: Integer[Array, ""] | None = None
    """The number of positive eigenvalues of the factored matrix."""

    negative: Integer[Array, ""] | None = None
    """The number of negative eigenvalues of the factored matrix."""

    perturbed_pivots: Integer[Array, ""] | None = None
    """The number of pivots the solver replaced by a small number, which is nonzero for
    a singular or nearly singular matrix."""
