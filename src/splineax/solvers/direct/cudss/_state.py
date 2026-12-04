"""The state of the `CuDSS` solver and the diagnostics that a factorization reports.

The state contains the cuDSS factorization token. Its `track` and `release` use the
functions of `_ordering.py`, so that the native memory is freed after each tracked
solve.
"""

import dataclasses
from types import ModuleType
from typing import TYPE_CHECKING

import equinox as eqx
import jax
import jax.core
import jax.tree_util as jtu
from entangle_jax import entangle
from jaxtyping import Array, PyTree
from lineax import AbstractLinearOperator
from lineax._solver.misc import PackedStructures

from splineax._dtypes import is_complex_dtype
from splineax.profiling._recording import EventRecord, record_event
from splineax.solvers._diagnostics import SolverDiagnostics
from splineax.solvers.direct._factorization_tokens import create_solution_witness
from splineax.solvers.direct._symbolic_analysis import SymbolicAnalysisOnly
from splineax.solvers.direct.cudss import _binding
from splineax.solvers.direct.cudss._ordering import (
    create_ordering_witness,
    record_operation_keeping_structure,
    select_ordered_leaves,
)

if TYPE_CHECKING:
    from spineax.cudss import FactorToken


def read_diagnostics(
    cudss: ModuleType, token: "FactorToken", mtype_id: int
) -> SolverDiagnostics:
    """Read what a factorized `token` reports about its matrix, by the matrix type.

    - Type `1` (symmetric, LDL^T): the inertia and the perturbed pivots, both from
      `query`. A perturbed pivot is counted as positive in the inertia, so a singular
      matrix has `perturbed_pivots > 0` and is not definite. cuDSS factors a batch as
      one block-diagonal matrix, so under `vmap` the counts and the pivots are those of
      the whole batch, which is why the definiteness test asks for at least `n` positive
      eigenvalues rather than exactly `n`.
    - Any other type, or any complex matrix: nothing. Cholesky (type `3`) reports no
      counts and hides a perturbed pivot, and the inertia of a complex symmetric matrix
      is not defined.
    """
    if mtype_id != 1 or is_complex_dtype(token.dtype):
        return SolverDiagnostics()
    data = cudss.query(token)
    positive, negative = data["inertia"][0], data["inertia"][1]
    perturbed_pivots = data["npivots"][0]
    return SolverDiagnostics(
        positive_definite=(negative == 0)
        & (positive >= token.n)
        & (perturbed_pivots == 0),
        positive=positive,
        negative=negative,
        perturbed_pivots=perturbed_pivots,
    )


class CuDSSNumericFactorization(eqx.Module):
    """The operator and structures of a solvable cuDSS state."""

    operator: AbstractLinearOperator
    """The sparse operator of the factorization, so that the state holds only arrays. A
    tagged lineax operator is stored as the sparse matrix it materializes to."""
    packed_structures: PackedStructures
    """The lineax structure for ravel and unravel."""


class CuDSSState(eqx.Module):
    """A cuDSS solver state, carrying its factorization token.

    A state from `init_symbolic` holds an analyzed-only token, so it is not solvable
    until `update` folds in an operator. After `init` or `update` it holds a factorized
    token and a `CuDSSNumericFactorization`.

    Unlike `KLU`, there is no separate symbolic handle to keep alive. cuDSS's numeric
    phases thread the analysis forward through one token: `factorize` renames the
    registry entry rather than dropping the analysis, so `update` reuses the analysis by
    handing the stored token straight back to `factorize`. That rename is why `track`
    matters here. A solve still holding the old token id must run before the `factorize`
    that renames it, or the solve rebuilds the factorization from the token's arrays.
    """

    factorization: SymbolicAnalysisOnly | CuDSSNumericFactorization
    """The operator of the factorization, or `SymbolicAnalysisOnly` before any values
    are known."""
    token: "FactorToken"
    """The cuDSS token, analyzed-only or factorized. Also carries the CSR arrays and the
    analyze parameters, which `transpose` reads back."""
    shape: tuple[int, ...] = eqx.field(static=True)
    conjugate_solve: bool = eqx.field(static=True, default=False)
    sparsity_tag: object | None = eqx.field(static=True, default=None)
    diagnostics: SolverDiagnostics = eqx.field(default_factory=SolverDiagnostics)
    """What the factorization reports about its matrix, see `read_diagnostics`. Empty
    for a symbolic-only state and for the matrix types that report nothing."""

    def track(self, solution: PyTree[Array]) -> "CuDSSState":
        """Return a copy of the state dependent on `solution`.

        Accepts the lineax `Solution` or a bare value pytree. The state becomes
        dependent on the solution values, so that further operations on it, like the
        `factorize` in a later `update`, will be ordered after this call.
        """
        value = create_solution_witness(solution, record_operation_keeping_structure)
        # Each leaf of the witness becomes a scalar that `jax.vmap` does not batch, see
        # `create_ordering_witness`.
        witness = jtu.tree_map(create_ordering_witness, value)
        # The structure arrays keep their buffers, see `select_ordered_leaves`.
        ordered, structure = eqx.partition(
            self.token, select_ordered_leaves(self.token)
        )
        return dataclasses.replace(
            self, token=eqx.combine(entangle(ordered, witness), structure)
        )

    def release(self) -> None:
        """Release the state's cache entry, unless the token id is traced."""
        # `spineax.cudss.release` calls `jax.device_get` on the token id, so it cannot
        # run under `jit`. cuDSS has no traced release primitive, unlike the handles of
        # klujax and Pardiso. A skipped release does not give wrong results. The cache
        # has a size limit and removes old factorizations. If a solve needs a
        # factorization that was removed, cuDSS computes it again, which
        # `spineax.cudss.rebuild_count()` counts. Under `jit` the records are events
        # that state this. Outside `jit` they follow the token like the records of any
        # other operation.
        if isinstance(self.token.id, jax.core.Tracer):
            record_event(
                EventRecord("release"),
                EventRecord("release", "CuDSS", outputs={"note": "skipped under jit"}),
            )
            return
        token = record_operation_keeping_structure(self.token, "release")
        token = record_operation_keeping_structure(token, "release", "CuDSS")
        _binding.import_spineax_cudss().release(token)
