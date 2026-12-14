"""Contains `SolverDiagnostics`, the values that a solver reports about the
factorization in its solver state.

The class is in a separate module, because `_protocols.py`, the direct solvers and
`HybridDirectIterative` import it.
"""

import equinox as eqx
from jaxtyping import Array, Bool, Integer

from splineax._singleton import Singleton

__all__ = ["NotReported", "SolverDiagnostics"]


class NotReported(Singleton):
    """The value that a `SolverDiagnostics` field has if it is not reported.

    The class has no fields, so it has no pytree leaves. If you use it as a
    boolean, it raises `TypeError`, because a check such as
    `if diagnostics.positive_definite:` has no answer for a field that the solver does
    not report.
    """

    def __bool__(self) -> bool:
        """Raise `TypeError`, because the solver does not report this value."""
        raise TypeError(
            "The solver does not report this diagnostics field. Check it with "
            "`isinstance(field, NotReported)` first."
        )


class SolverDiagnostics(eqx.Module):
    """The values that a solver reports about the factorization in its solver state.

    Every field is `NotReported()` when the solver does not report it, and an array
    otherwise. `NotReported` has no pytree leaves, so the diagnostics that one state has
    keep the same structure inside a `jax.lax.while_loop`, `jax.lax.cond` or
    `jax.lax.scan`. A solver that reports nothing has `SolverDiagnostics()`.

    A state contains its diagnostics as `state.diagnostics`. A solve also returns the
    diagnostics as `solution.stats["diagnostics"]`. Inside
    `splineax.thread_solver_state`, the stats are the only way to read them, because the
    transformed function returns the final state only at its end.
    """

    positive_definite: Bool[Array, ""] | NotReported = NotReported()
    """Whether the matrix is positive definite, which means every pivot is positive and
    none was perturbed. A singular matrix whose zero pivot was replaced by a small
    number is not reported as definite."""

    positive: Integer[Array, ""] | NotReported = NotReported()
    """The number of positive eigenvalues that the factored matrix has."""

    negative: Integer[Array, ""] | NotReported = NotReported()
    """The number of negative eigenvalues that the factored matrix has."""

    perturbed_pivots: Integer[Array, ""] | NotReported = NotReported()
    """The number of pivots the solver replaced by a small number, which is nonzero for
    a singular or nearly singular matrix."""
