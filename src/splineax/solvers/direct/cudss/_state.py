"""The state of the `CuDSS` solver and the diagnostics that a factorization reports."""

from typing import TYPE_CHECKING, Any

import equinox as eqx
import jax
import jax.core
import jax.tree_util as jtu
from entangle_jax import entangle
from lineax import AbstractLinearOperator
from lineax._solution import Solution
from lineax._solver.misc import PackedStructures

from splineax.profiling._recording import EventRecord, record_event
from splineax.solvers._diagnostics import SolverDiagnostics
from splineax.solvers.direct._klu import COMPLEX_DTYPES
from splineax.solvers.direct.cudss import _binding
from splineax.solvers.direct.cudss._ordering import (
    create_ordering_witness,
    record_operation_keeping_structure,
    select_ordered_leaves,
)

if TYPE_CHECKING:
    from spineax.cudss import FactorToken


def read_diagnostics(
    cudss: Any, token: "FactorToken", mtype_id: int
) -> SolverDiagnostics:
    """Read what a factorized `token` reports about its matrix, by the matrix type.

    - Type `1` (symmetric, LDL^T): the inertia and the perturbed pivots, both from `query`.
      A perturbed pivot is counted as positive in the inertia, so a singular matrix has
      `perturbed_pivots > 0` and is not definite. cuDSS factors a batch as one
      block-diagonal matrix, so under `vmap` the counts and the pivots are those of the
      whole batch, which is why the definiteness test asks for at least `n` positive
      eigenvalues rather than exactly `n`.
    - Any other type, or any complex matrix: nothing. Cholesky (type `3`) reports no
      counts and hides a perturbed pivot, and the inertia of a complex symmetric matrix
      is not defined.
    """
    if mtype_id != 1 or token.dtype in COMPLEX_DTYPES:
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


class CuDSSState(eqx.Module):
    """A cuDSS solver state, carrying its factorization token.

    The state has two shapes. Straight from `init_symbolic` it holds an analyzed-only
    token and no `packed_structures`, so it is not solvable until `update` folds in an
    operator. After `init` or `update` it holds a factorized token and the structures a
    solve needs.

    Unlike `KLU`, there is no separate symbolic handle to keep alive. cuDSS's numeric
    phases thread the analysis forward through one token: `factorize` renames the
    registry entry rather than dropping the analysis, so `update` reuses the analysis by
    handing the stored token straight back to `factorize`. That rename is why `track`
    matters here. A solve still holding the old token id must run before the `factorize`
    that renames it, or the solve rebuilds the factorization from the token's arrays.
    """

    operator: AbstractLinearOperator | None
    """The sparse operator this state was built on, so that the state holds only arrays. A
    tagged lineax operator is stored as the sparse matrix it materialises to. Compared by
    identity in `update`."""
    token: "FactorToken"
    """The cuDSS token, analyzed-only or factorized. Also carries the CSR arrays and the
    analyze parameters, which `transpose` reads back."""
    packed_structures: PackedStructures | None
    """The lineax structure for ravel and unravel, None for a symbolic-only state."""
    shape: tuple[int, ...] = eqx.field(static=True)
    conjugate_solve: bool = eqx.field(static=True, default=False)
    sparsity_tag: object | None = eqx.field(static=True, default=None)
    diagnostics: SolverDiagnostics = eqx.field(default_factory=SolverDiagnostics)
    """What the factorization reports about its matrix, see `read_diagnostics`. Empty for
    a symbolic-only state and for the matrix types that report nothing."""

    def track(self, solution: Any) -> "CuDSSState":
        """Return a copy of the state dependent on `solution`.

        Accepts the lineax `Solution` or a bare value pytree. The state becomes dependent
        on the solution values, so that further operations on it, like the `factorize`
        in a later `update`, will be ordered after this call.
        """
        value = solution.value if isinstance(solution, Solution) else solution
        value = record_operation_keeping_structure(value, "track")
        # The witness only establishes an execution-order dependency, so stop its
        # gradient: a tracked state must stay usable inside `grad` of the solve. It is
        # also a scalar that `jax.vmap` does not batch, see `create_ordering_witness`.
        witness = jtu.tree_map(create_ordering_witness, jax.lax.stop_gradient(value))
        # The structure arrays keep their buffers, see `select_ordered_leaves`.
        ordered, structure = eqx.partition(
            self.token, select_ordered_leaves(self.token)
        )
        return CuDSSState(
            self.operator,
            eqx.combine(entangle(ordered, witness), structure),
            self.packed_structures,
            self.shape,
            self.conjugate_solve,
            self.sparsity_tag,
            self.diagnostics,
        )

    def release(self) -> None:
        """Release the state's cache entry, unless traced (see `release_unless_traced`)."""
        # Under `jit` the release does not run, so the records are events that state this.
        # Outside `jit` they follow the token like the records of any other operation.
        if isinstance(self.token.id, jax.core.Tracer):
            record_event(
                EventRecord("release"),
                EventRecord("release", "CuDSS", outputs={"note": "skipped under jit"}),
            )
            return
        token = record_operation_keeping_structure(self.token, "release")
        token = record_operation_keeping_structure(token, "release", "CuDSS")
        _binding.release_unless_traced(_binding.import_spineax_cudss(), token)
