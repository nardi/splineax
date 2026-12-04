"""The `Spsolve` solver, which wraps `jax.experimental.sparse.linalg.spsolve`.

`spsolve` needs no other library and runs on each backend, but it has no separate
factorization phase. The state contains the sorted CSR matrix, and each solve factorizes
the matrix again.
"""

import dataclasses
from collections.abc import Callable
from enum import IntEnum
from typing import assert_never

import equinox as eqx
from jax import custom_batching
from jax.experimental.sparse import BCSR
from jax.experimental.sparse.linalg import spsolve
from jaxtyping import Array, Inexact, Integer, PyTree
from lineax import AbstractLinearOperator
from lineax._solution import RESULTS
from lineax._solve import AbstractLinearSolver
from lineax._solver.misc import (
    PackedStructures,
    pack_structures,
    ravel_vector,
    transpose_packed_structures,
    unravel_solution,
)

from splineax._typing import SolverOptions, SolveStatistics
from splineax.operators._coercion import convert_to_sparse_operator
from splineax.operators._sparse_formats import sort_to_bcsr, transpose_bcsr
from splineax.operators._sparsity_pattern_tags import find_sparsity_pattern_tag
from splineax.operators._sparsity_patterns import SparsityPatternLike
from splineax.profiling._recording import (
    EventRecord,
    compute_scope,
    record_event,
    record_operation,
)
from splineax.solvers._diagnostics import SolverDiagnostics
from splineax.solvers._prepared_solve import update_then_compute
from splineax.solvers.direct._operation_records import (
    record_init,
    record_rebuilt_update,
    record_unchanged_update,
)
from splineax.solvers.direct._symbolic_analysis import (
    SymbolicAnalysisOnly,
    is_factorized_operator,
)
from splineax.solvers.direct._validation import (
    check_numeric_factorization,
    check_square_operator,
)


class SpsolveMatrix(eqx.Module):
    """The matrix of a solvable Spsolve state."""

    operator: AbstractLinearOperator
    """The sparse operator of the state, so that the state holds only arrays. A tagged
    lineax operator is stored as the sparse matrix it materializes to."""
    matrix: BCSR
    """The sorted CSR matrix to solve."""
    packed_structures: PackedStructures
    """The lineax structure for ravel and unravel."""


class SpsolveState(eqx.Module):
    """A Spsolve state.

    `spsolve` has no separate factorization phase, so the stateful API is a set of
    no-ops. A state from `init_symbolic` has no matrix, so it is not solvable until
    `update` gives it an operator.
    """

    factorization: SymbolicAnalysisOnly | SpsolveMatrix
    """The matrix to solve, or `SymbolicAnalysisOnly` before any values are known."""
    diagnostics: SolverDiagnostics = eqx.field(default_factory=SolverDiagnostics)
    """Always empty, since `spsolve` reports nothing about its factorization."""

    def track(self, solution: PyTree[Array]) -> "SpsolveState":
        """No-op, since a Spsolve state owns no memory to order a release after."""
        del solution
        return self

    def release(self) -> None:
        """No-op, since a Spsolve state owns nothing to free."""


class SpsolveReordering(IntEnum):
    """The fill-reducing reordering that `spsolve` applies before its QR factorization.

    The values are the `reorder` codes of `jax.experimental.sparse.linalg.spsolve`. Only
    the CUDA implementation reads the reordering. On CPU, `spsolve` calls SciPy, which
    ignores it.
    """

    NO_REORDERING = 0
    """No reordering."""
    SYMRCM = 1
    """The symmetric reverse Cuthill-McKee ordering."""
    SYMAMD = 2
    """The symmetric approximate minimum degree ordering."""
    CSRMETISND = 3
    """The METIS nested dissection ordering."""


def _spsolve(
    data: Inexact[Array, " nse"],
    indices: Integer[Array, " nse"],
    indptr: Integer[Array, " rows_plus_one"],
    b: Inexact[Array, " size"],
    tol: float,
    reorder: "SpsolveReordering",
) -> Inexact[Array, " size"]:
    """`spsolve` augmented with the sequential `vmap` rule it does not provide natively.

    `jax.experimental.sparse.linalg.spsolve` has no batching rule, so `jax.vmap` over it
    (and hence `jax.jacfwd`/`jax.jacrev`) would otherwise raise. `sequential_vmap` adds
    a rule that loops over the batch via `lax.map`. `tol`/`reorder` are closed over
    rather than passed through the `custom_vmap` boundary, where they would become
    tracers that `spsolve` rejects as non-static parameters.
    """

    @custom_batching.sequential_vmap
    def spsolve_with_sequential_vmap(
        data: Inexact[Array, " nse"],
        indices: Integer[Array, " nse"],
        indptr: Integer[Array, " rows_plus_one"],
        b: Inexact[Array, " size"],
    ) -> Inexact[Array, " size"]:
        return spsolve(data, indices, indptr, b, tol=tol, reorder=reorder)

    return spsolve_with_sequential_vmap(data, indices, indptr, b)


class Spsolve(AbstractLinearSolver[SpsolveState]):
    """A sparse direct solver that calls `jax.experimental.sparse.linalg.spsolve`.

    The solver keeps the operator in CSR storage and does not convert it to a dense
    matrix. It is for the sparse operators of this package, `BCOOLinearOperator` and
    `BCSRLinearOperator`. On CUDA, `spsolve` computes a sparse QR factorization. On CPU,
    it calls `scipy.sparse.linalg.spsolve` through a host callback.

    `spsolve` has no separate factorization step, so each solve factorizes the matrix
    again. The stateful API (`init_symbolic`, `update` and the `release` of the state)
    exists so that `Spsolve` can replace `KLU` or `Pardiso`, but it does not save work.

    This solver can only handle square nonsingular operators.
    """

    tol: float = eqx.field(default=1e-6, static=True)
    reorder: SpsolveReordering = eqx.field(
        default=SpsolveReordering.SYMRCM, static=True
    )

    def init(
        self, operator: AbstractLinearOperator, options: SolverOptions = {}
    ) -> SpsolveState:
        return self._build(
            operator,
            options,
            lambda matrix: record_init(matrix, operator),
        )

    def _build(
        self,
        operator: AbstractLinearOperator,
        options: SolverOptions,
        record_boundary: Callable[[BCSR], BCSR],
    ) -> SpsolveState:
        """Sort `operator` into a solvable CSR state, no factorization.

        Shared by `init` and `update`'s rebuild path. Each of them passes the function
        that records its own generic operation, so a rebuild does not record an `init`
        boundary. `Spsolve` factors and solves in one fused call, so there is no analyze
        or factor to record here.
        """
        check_square_operator(operator, "Spsolve")

        # `spsolve` reads a CSR triple whose column indices are sorted within each
        # row. The matrix must have no duplicate indices, and only the sort is done
        # here. An operator with the `sparse_indices_sorted` tag is not sorted.
        sparse = convert_to_sparse_operator(operator, "Spsolve")
        matrix_bcsr = sort_to_bcsr(sparse, "Spsolve")

        return SpsolveState(
            SpsolveMatrix(
                sparse, record_boundary(matrix_bcsr), pack_structures(operator)
            )
        )

    def init_symbolic(
        self, sparsity: SparsityPatternLike, options: SolverOptions = {}
    ) -> SpsolveState:
        """No-op symbolic init, for parity with `KLU`.

        `Spsolve` cannot pre-analyze a sparsity pattern, so this returns an empty state
        that `update` fills with the first real operator.
        """
        del sparsity, options
        record_event(EventRecord("init_symbolic", outputs={"note": "no-op"}))
        return SpsolveState(SymbolicAnalysisOnly())

    def update(
        self,
        state: SpsolveState,
        operator: AbstractLinearOperator,
        options: SolverOptions = {},
    ) -> SpsolveState:
        """Rebuild the state from `operator`, since `Spsolve` reuses no factorization.

        Repeated calls with the same operator object are a no-op.
        """
        match state.factorization:
            case SymbolicAnalysisOnly():
                shape = None
            case SpsolveMatrix(matrix=matrix):
                shape = matrix.shape
            case _:
                assert_never(state.factorization)
        if is_factorized_operator(state.factorization, operator):
            return record_unchanged_update(state, operator, shape)
        # `Spsolve` reuses nothing, so every changed operator is a full rebuild.
        return self._build(
            operator,
            options,
            lambda matrix: record_rebuilt_update(
                matrix,
                operator,
                find_sparsity_pattern_tag(operator),
                shape,
                "No factorization to reuse",
            ),
        )

    def update_and_compute(
        self,
        state: SpsolveState,
        operator: AbstractLinearOperator,
        vector: PyTree[Array],
        options: SolverOptions,
    ) -> tuple[PyTree[Array], RESULTS, SolveStatistics, SpsolveState]:
        """Update `state` for `operator`, then solve. See `update_then_compute`."""
        return update_then_compute(self, state, operator, vector, options)

    def compute(
        self, state: SpsolveState, vector: PyTree[Array], options: SolverOptions
    ) -> tuple[PyTree[Array], RESULTS, SolveStatistics]:
        del options
        factorization = check_numeric_factorization(state.factorization, "Spsolve")
        with compute_scope(vector, after=state) as vector:
            matrix = factorization.matrix
            packed_structures = factorization.packed_structures
            vector = ravel_vector(vector, packed_structures)
            # `spsolve` requires the right-hand side to share the matrix dtype.
            vector = vector.astype(matrix.dtype)
            # Fused analyze+factor+solve, so no separate factorization is reused.
            data, indices, indptr, vector = record_operation(
                (matrix.data, matrix.indices, matrix.indptr, vector),
                "spsolve",
                "Spsolve",
                outputs={"note": "fused"},
            )
            solution = _spsolve(
                data,
                indices,
                indptr,
                vector,
                tol=self.tol,
                reorder=self.reorder,
            )
            solution = unravel_solution(solution, packed_structures)
            return solution, RESULTS.successful, {"diagnostics": state.diagnostics}

    def transpose(
        self, state: SpsolveState, options: SolverOptions
    ) -> tuple[SpsolveState, SolverOptions]:
        del options
        factorization = check_numeric_factorization(state.factorization, "Spsolve")
        transposed_matrix = SpsolveMatrix(
            factorization.operator,
            transpose_bcsr(factorization.matrix),
            transpose_packed_structures(factorization.packed_structures),
        )
        return SpsolveState(transposed_matrix), {}

    def conj(
        self, state: SpsolveState, options: SolverOptions
    ) -> tuple[SpsolveState, SolverOptions]:
        del options
        factorization = check_numeric_factorization(state.factorization, "Spsolve")
        matrix = factorization.matrix
        matrix_conj = BCSR(
            (matrix.data.conj(), matrix.indices, matrix.indptr), shape=matrix.shape
        )
        conjugated_matrix = dataclasses.replace(factorization, matrix=matrix_conj)
        return SpsolveState(conjugated_matrix), {}

    def assume_full_rank(self) -> bool:
        return True


Spsolve.__init__.__doc__ = """**Arguments:**

- `tol`: tolerance passed to `spsolve` for deciding whether the system is singular.
    Defaults to `1e-6`.
- `reorder`: the fill-reducing reordering scheme passed to `spsolve`. `0` for no
    reordering, otherwise `1`, `2`, or `3` for symrcm, symamd, or csrmetisnd
    respectively. Defaults to `1` (symrcm).
"""
