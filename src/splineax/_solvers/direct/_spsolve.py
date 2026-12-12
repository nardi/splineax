"""Contains the `Spsolve` solver, which calls `jax.experimental.sparse.linalg.spsolve`.

`spsolve` is part of JAX and runs on each platform, but it has no separate factorization
step. The solver state contains the CSR matrix with sorted indices, and each solve
factorizes the matrix again.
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

from splineax._operators._coercion import convert_to_sparse_operator
from splineax._operators._sparse_formats import sort_to_bcsr, transpose_bcsr
from splineax._operators._sparsity_pattern_tags import find_sparsity_pattern_tag
from splineax._operators._sparsity_patterns import SparsityPatternLike
from splineax._profiling._recording import (
    EventRecord,
    compute_scope,
    record_event,
    record_operation,
)
from splineax._solvers._diagnostics import SolverDiagnostics
from splineax._solvers._prepared_solve import update_then_compute
from splineax._solvers.direct._operation_records import (
    record_init,
    record_rebuilt_update,
    record_unchanged_update,
)
from splineax._solvers.direct._symbolic_analysis import (
    SymbolicAnalysisOnly,
    is_factorized_operator,
)
from splineax._solvers.direct._validation import (
    check_numeric_factorization,
    check_square_operator,
)
from splineax._typing import SolverOptions, SolveStatistics


class SpsolveMatrix(eqx.Module):
    """The matrix that a `Spsolve` solver state has."""

    operator: AbstractLinearOperator
    """The sparse operator that the state has. A tagged Lineax operator is stored as the
    sparse operator that it materializes to, so that the state contains only arrays and
    no functions."""
    matrix: BCSR
    """The matrix in CSR format with sorted indices."""
    packed_structures: PackedStructures
    """The input and output structures that the operator has, for raveling and
    unraveling vectors."""


class SpsolveState(eqx.Module):
    """The solver state that `Spsolve` uses.

    `spsolve` has no separate factorization step, so the state contains only the matrix.
    A state from `init_symbolic` has no matrix, so a solve needs an `update` with an
    operator first.
    """

    factorization: SymbolicAnalysisOnly | SpsolveMatrix
    """The matrix, or `SymbolicAnalysisOnly` if the state has no matrix values."""
    diagnostics: SolverDiagnostics = eqx.field(default_factory=SolverDiagnostics)
    """Always empty, because `spsolve` reports nothing about its factorization."""

    def track(self, solution: PyTree[Array]) -> "SpsolveState":
        """Return the state unchanged, because it has no memory to release."""
        del solution
        return self

    def release(self) -> None:
        """Do nothing, because the state has no memory to release."""


class SpsolveReordering(IntEnum):
    """The fill-reducing reordering that `spsolve` applies before its QR factorization.

    The values are the `reorder` codes that `jax.experimental.sparse.linalg.spsolve`
    accepts. Only the CUDA implementation reads the reordering. On CPU, `spsolve` calls
    SciPy, which ignores it.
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
    """Call `spsolve` with a batching rule that solves each batch index in a loop.

    `jax.experimental.sparse.linalg.spsolve` has no batching rule, so `jax.vmap`,
    `jax.jacfwd` and `jax.jacrev` raise an error if you apply them to `spsolve`.
    `sequential_vmap` adds a batching rule that calls `jax.lax.map`. `tol` and `reorder`
    are not arguments to the function that has the batching rule, because its arguments
    are traced and `spsolve` requires static values for them.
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

    The solver reads the operator in CSR format and does not convert it to a dense
    matrix. It is for the sparse operators in this package, `BCOOLinearOperator` and
    `BCSRLinearOperator`. On CUDA, `spsolve` computes a sparse QR factorization. On CPU,
    it calls `scipy.sparse.linalg.spsolve` through a host callback.

    `spsolve` has no separate factorization step, so each solve factorizes the matrix
    again. The stateful API (`init_symbolic`, `update` and the `release` method that the
    state has) exists so that `Spsolve` can replace `KLU` or `Pardiso`, but it does not
    save work.

    This solver can only solve with square nonsingular operators.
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
        """Return a solver state with the `operator` matrix in CSR format with sorted
        indices.

        `init` and `update` call this method. Each of them passes the function that
        records its own operation, so a new state in `update` is not recorded as an
        `init`.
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
        """Return a solver state without a matrix, which `update` fills.

        `spsolve` cannot analyze a sparsity pattern before the solve. The method is in
        the `Spsolve` API, so that `Spsolve` can replace the other direct solvers.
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
        """Return a new solver state for `operator`.

        If `operator` is the operator object that `state` has, `state` is returned
        unchanged.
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
        # `Spsolve` keeps no factorization, so each other operator gets a new state.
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
            # `spsolve` requires the right-hand side to have the matrix dtype.
            vector = vector.astype(matrix.dtype)
            # `spsolve` analyzes, factorizes and solves in one call.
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
