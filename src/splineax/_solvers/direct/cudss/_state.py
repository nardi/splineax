"""Contains the solver state that `CuDSS` uses and the diagnostics that a factorization
reports.

The solver state contains the cuDSS token. Its `track` and `release` methods use the
functions in `_ordering.py`, so that the native memory is freed after each tracked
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
from splineax._profiling import EventRecord, record_event
from splineax._solvers._diagnostics import SolverDiagnostics
from splineax._solvers.direct._factorization_tokens import create_solution_witness
from splineax._solvers.direct._symbolic_analysis import SymbolicAnalysisOnly
from splineax._solvers.direct.cudss import _binding
from splineax._solvers.direct.cudss._ordering import (
    create_ordering_witness,
    record_operation_keeping_structure,
    select_ordered_leaves,
)

__all__ = ["CuDSSState", "CuDSSNumericFactorization", "read_diagnostics"]

if TYPE_CHECKING:
    from spineax.cudss import FactorToken


def read_diagnostics(
    cudss: ModuleType, token: "FactorToken", mtype_id: int
) -> SolverDiagnostics:
    """Return the diagnostics that cuDSS reports for a factorized `token`.

    The diagnostics depend on the matrix type.

    - Type `1` (symmetric, LDL^T): the numbers of positive and negative eigenvalues and
        the number of perturbed pivots, from `query`. cuDSS counts a perturbed pivot as
        positive, so a singular matrix has `perturbed_pivots > 0` and is not definite.
        cuDSS factorizes a batch as one block-diagonal matrix, so under `jax.vmap` the
        counts cover the whole batch. Thus the test for a definite matrix requires at
        least `n` positive eigenvalues, and not exactly `n`.
    - Each other type and each complex matrix: no diagnostics. Cholesky (type `3`)
        reports no counts and does not count a perturbed pivot. The numbers of positive
        and negative eigenvalues are not defined for a complex symmetric matrix.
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
    """The operator and its structures in a cuDSS solver state with matrix values."""

    operator: AbstractLinearOperator
    """The sparse operator that was factorized. A tagged Lineax operator is stored as
    the sparse operator that it materializes to, so that the state contains only arrays
    and no functions."""
    packed_structures: PackedStructures
    """The input and output structures that the operator has, which `ravel_vector` and
    `unravel_solution` use to ravel and unravel vectors."""


class CuDSSState(eqx.Module):
    """The solver state that `CuDSS` uses.

    A state from `init_symbolic` has a token with only an analysis, so a solve needs an
    `update` with an operator first. A state from `init` or `update` has a factorized
    token and a `CuDSSNumericFactorization`.

    Unlike `KLU`, the state has one token for the analysis and the factorization.
    `factorize` renames the token cache entry and keeps the analysis, so `update`
    passes the token in the state to `factorize`. Thus `track` is needed. A solve with
    the old token id must run before the `factorize` that renames the entry. Otherwise
    the solve computes the factorization again from the arrays in the token.
    """

    factorization: SymbolicAnalysisOnly | CuDSSNumericFactorization
    """The `CuDSSNumericFactorization` that contains the operator, or
    `SymbolicAnalysisOnly` if the state has no matrix values."""
    token: "FactorToken"
    """The cuDSS token, with an analysis or a factorization. It also contains the CSR
    arrays and the analysis parameters, which `transpose` reads."""
    shape: tuple[int, ...] = eqx.field(static=True)
    conjugate_solve: bool = eqx.field(static=True, default=False)
    sparsity_tag: object | None = eqx.field(static=True, default=None)
    diagnostics: SolverDiagnostics = eqx.field(default_factory=SolverDiagnostics)
    """The values that cuDSS reports about the factorization, see `read_diagnostics`.
    They are empty for a state without matrix values and for the matrix types that
    report nothing."""

    def track(self, solution: PyTree[Array]) -> "CuDSSState":
        """Return a copy of the state with a data dependency on `solution`.

        `solution` is a Lineax `Solution` or a pytree that contains solution values.
        Each later operation that reads the returned state, such as the `factorize` call
        in a later `update`, is ordered after the computation that creates `solution`.
        """
        value = create_solution_witness(solution, record_operation_keeping_structure)
        # Each leaf in the witness is reduced to a scalar without a batch dimension, see
        # `create_ordering_witness`.
        witness = jtu.tree_map(create_ordering_witness, value)
        # The CSR structure arrays are not passed to `entangle`, see
        # `select_ordered_leaves`.
        ordered, structure = eqx.partition(
            self.token, select_ordered_leaves(self.token)
        )
        return dataclasses.replace(
            self, token=eqx.combine(entangle(ordered, witness), structure)
        )

    def release(self) -> None:
        """Remove the token cache entry, unless the token id is traced."""
        # `spineax.cudss.release` calls `jax.device_get` on the token id, so it cannot
        # run under `jax.jit`. Unlike `klujax` and `pardiso_mkl_jax`, cuDSS has no
        # release primitive that can be traced. A skipped release does not give wrong
        # results. The cache has a size limit and removes old factorizations. If a solve
        # needs a factorization that was removed, cuDSS computes it again, which
        # `spineax.cudss.rebuild_count()` counts. Under `jax.jit`, the records are
        # events that state that the release was skipped. Outside `jax.jit`, the records
        # are ordered with the token, like the record that each other operation creates.
        if isinstance(self.token.id, jax.core.Tracer):
            record_event(
                EventRecord("release"),
                EventRecord("release", "CuDSS", outputs={"note": "skipped under jit"}),
            )
            return
        token = record_operation_keeping_structure(self.token, "release")
        token = record_operation_keeping_structure(token, "release", "CuDSS")
        _binding.import_spineax_cudss().release(token)
