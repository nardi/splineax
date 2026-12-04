"""Contains the `CuDSS` solver class.

The solver reads the operator as a CSR matrix with sorted indices, and calls the
cuDSS analysis, factorization and solve phases. The functions that select the matrix
type are in `_options.py`, and the functions that order the phases are in
`_ordering.py`.
"""

import dataclasses
from collections.abc import Callable
from types import ModuleType
from typing import TYPE_CHECKING, assert_never

import equinox as eqx
import jax.numpy as jnp
from jax.experimental.sparse import BCOO, BCSR
from jaxtyping import Array, Inexact, PyTree
from lineax import AbstractLinearOperator
from lineax._solution import RESULTS
from lineax._solve import AbstractLinearSolver
from lineax._solver.misc import (
    pack_structures,
    ravel_vector,
    transpose_packed_structures,
    unravel_solution,
)

from splineax._devices import ensure_device_platform
from splineax._dtypes import is_complex_dtype
from splineax._typing import SolverOptions, SolveStatistics
from splineax.operators._bcoo import BCOOLinearOperator
from splineax.operators._bcsr import BCSRLinearOperator
from splineax.operators._coercion import convert_to_sparse_operator
from splineax.operators._sparse_formats import (
    CSRArrays,
    convert_sparsity_pattern_to_csr,
    extract_csr_arrays,
    transpose_bcsr,
)
from splineax.operators._sparsity_pattern_tags import find_sparsity_pattern_tag
from splineax.operators._sparsity_patterns import (
    SparsityPatternLike,
    create_sparsity_pattern_tag,
)
from splineax.profiling._recording import compute_scope
from splineax.solvers._diagnostics import SolverDiagnostics
from splineax.solvers._prepared_solve import update_then_compute
from splineax.solvers.direct._operation_records import (
    collect_profile_inputs,
    record_init,
    record_rebuilt_update,
    record_reused_update,
    record_unchanged_update,
)
from splineax.solvers.direct._refactorization import refactorize_or_factorize
from splineax.solvers.direct._symbolic_analysis import (
    SymbolicAnalysisNotReusable,
    SymbolicAnalysisOnly,
    SymbolicAnalysisReusable,
    check_symbolic_analysis_reuse,
    is_factorized_operator,
)
from splineax.solvers.direct._validation import (
    check_numeric_factorization,
    check_square_operator,
    check_square_sparsity_pattern,
)
from splineax.solvers.direct.cudss import _binding
from splineax.solvers.direct.cudss._options import (
    MVIEW_FULL,
    REFACTORIZING_REORDERINGS,
    CuDSSMatrixType,
    CuDSSMemory,
    CuDSSReordering,
    select_matrix_type_id,
    select_matrix_type_id_for_sparsity_pattern,
)
from splineax.solvers.direct.cudss._ordering import record_operation_keeping_structure
from splineax.solvers.direct.cudss._state import (
    CuDSSNumericFactorization,
    CuDSSState,
    read_diagnostics,
)

if TYPE_CHECKING:
    # The import is only for type annotations. The import at run time is in
    # `import_spineax_cudss`.
    from spineax.cudss import FactorToken


def _convert_to_sorted_bcsr(operator: AbstractLinearOperator) -> BCSR:
    """Convert `operator` to a `BCSR` matrix with row-major sorted indices.

    A sorted `BCSR` is returned as it is. Any other matrix is converted through `BCOO`,
    which sorts the indices.
    """
    match convert_to_sparse_operator(operator, "CuDSS"):
        case BCSRLinearOperator(matrix=BCSR() as matrix):
            if matrix.indices_sorted:
                return matrix
            return BCSR.from_bcoo(matrix.to_bcoo())
        case BCOOLinearOperator(matrix=BCOO() as matrix):
            return BCSR.from_bcoo(matrix)


def _extract_csr(operator: AbstractLinearOperator) -> tuple[CSRArrays, tuple[int, ...]]:
    """Return the CSR arrays with sorted indices and the shape that `operator` has.

    The dtype is not changed, because cuDSS supports `float32`, `float64`, `complex64`
    and `complex128`.
    """
    bcsr = _convert_to_sorted_bcsr(operator)
    return extract_csr_arrays(bcsr), tuple(bcsr.shape)


def _refactorize_or_factorize(
    cudss: ModuleType, token: "FactorToken", values: Inexact[Array, " nse"]
) -> "FactorToken":
    """Refactorize with the previous pivots, or factorize again if they are unstable.

    The factor diagonal from `query` gives the same estimate as `klu_rcond` in
    `KLU`. A pivot that cuDSS replaced by its epsilon also makes the ratio small. See
    `refactorize_or_factorize`.
    """
    refreshed = cudss.refactorize(token, values)
    pivots = jnp.abs(cudss.query(refreshed)["diag"])
    # If the largest pivot is zero, the ratio is NaN, so the comparison is false and the
    # matrix is factorized again.
    reciprocal_condition = jnp.min(pivots) / jnp.max(pivots)
    return refactorize_or_factorize(
        refreshed,
        reciprocal_condition,
        lambda: cudss.factorize(refreshed, values),
        record_operation_keeping_structure,
        "refactorize",
        "CuDSS",
    )


def _cudss_solve(
    cudss: ModuleType,
    token: "FactorToken",
    b: Inexact[Array, " n"],
    ir_nsteps: int | None,
    conjugate_solve: bool,
) -> Inexact[Array, " n"]:
    """Call `spineax.cudss.solve`, and conjugate the right-hand side and the solution if
    `conjugate_solve` is true.

    cuDSS has no transpose solve. For a Hermitian matrix, `A^T x = b` is the same system
    as `A conj(x) = conj(b)`. Thus the state that `CuDSS.transpose` returns for a
    Hermitian matrix keeps the factors computed for `A` and sets `conjugate_solve`.
    """
    if conjugate_solve:
        b = jnp.conj(b)
    x = cudss.solve(token, b, ir_nsteps=ir_nsteps)
    return jnp.conj(x) if conjugate_solve else x


class CuDSS(AbstractLinearSolver[CuDSSState]):
    """A sparse direct solver that calls the NVIDIA cuDSS library on a CUDA GPU.

    `CuDSS` is the GPU solver in this package that keeps a factorization between solves
    through the stateful API (`init`, `init_symbolic` and `update`). `KLU` and `Pardiso`
    run only on the CPU, and `Spsolve` does not keep a factorization. The solver reads
    the operator in CSR format and does not convert it to a dense matrix. It supports
    `float32`, `float64`, `complex64` and `complex128` without an upcast.

    The matrix type follows the Lineax tags that the operator has. It is general (LU),
    symmetric (LDL^T) or symmetric positive semidefinite (Cholesky). The `matrix_type`
    argument overrides the tags. It also applies to `init_symbolic` with a sparsity
    pattern that has no tags.

    With `diagnostics=True`, a real symmetric operator reports its matrix inertia
    in `state.diagnostics` and in `stats["diagnostics"]`. Cholesky reports no inertia,
    so a positive semidefinite operator is then factored as LDL^T. Each factorization
    then costs one more cuDSS `query`, so the diagnostics are off by default.
    `AutoSparseLinearSolver` selects `CuDSS()` without diagnostics.

    This solver can only solve with square nonsingular operators. It runs only on a CUDA
    GPU, and on other platforms it raises an error when it is traced.

    cuDSS keeps each factorization in a cache with a size limit, and not behind a handle
    that the caller frees. Thus a `release` inside `jax.jit` is skipped. The cache
    removes old factorizations itself. If a solve needs a factorization that the cache
    removed, the solve computes it again from the arrays in the state. See
    [Stateful solves](../guide/stateful.md).

    If the sparsity pattern is the same, `update` keeps the analysis and runs only the
    numeric phase. Under `CuDSSReordering.COLAMD` and `CuDSSReordering.BTF_COLAMD` it
    refactorizes with the previous pivots. If the refactorization is unstable, it
    factorizes again, like `KLU`. Under the other reorderings cuDSS has no cheaper
    refactorization, so `update` always factorizes.

    The solver needs the optional dependency `splineax[cudss]`, which needs CUDA 13,
    Python 3.12 or newer and x86_64 Linux. `CuDSS()` raises `ImportError` if the
    dependency is not installed.

    A solve without a state, such as `lx.linear_solve(operator, b, solver=CuDSS())`,
    runs the analysis again on each call and adds a cache entry each time. Use
    `splineax.linear_solve` with a state for an operator that you solve more than once.
    """

    reordering: CuDSSReordering = eqx.field(static=True)
    memory: CuDSSMemory = eqx.field(static=True)
    device_id: int = eqx.field(static=True)
    diagnostics: bool = eqx.field(static=True)
    matrix_type: CuDSSMatrixType | None = eqx.field(static=True)

    def __init__(
        self,
        reordering: CuDSSReordering = CuDSSReordering.DEFAULT,
        memory: CuDSSMemory = CuDSSMemory.DEVICE,
        device_id: int = 0,
        diagnostics: bool = False,
        matrix_type: CuDSSMatrixType | None = None,
    ) -> None:
        if not _binding.is_cudss_available():
            raise ImportError(
                "`CuDSS` requires the optional cuDSS dependency, which is not "
                "installed. Install it with `pip install splineax[cudss]`."
            )
        self.reordering = reordering
        self.memory = memory
        self.device_id = device_id
        self.diagnostics = diagnostics
        self.matrix_type = matrix_type

    def _read_diagnostics(
        self, cudss: ModuleType, token: "FactorToken"
    ) -> SolverDiagnostics:
        """Return the diagnostics that cuDSS reports for `token`, or empty diagnostics
        if `diagnostics` is false."""
        if not self.diagnostics:
            return SolverDiagnostics()
        return read_diagnostics(cudss, token, token.mtype_id)

    def _analyze(self, csr: CSRArrays, mtype_id: int) -> "FactorToken":
        """Run the cuDSS analysis phase for the CSR arrays, and return the analyzed
        token."""
        offsets, columns, values = csr
        offsets, columns, values = record_operation_keeping_structure(
            (offsets, columns, values), "analyze", "CuDSS"
        )
        return _binding.import_spineax_cudss().analyze(
            values,
            offsets,
            columns,
            mtype_id=mtype_id,
            mview_id=MVIEW_FULL,
            device_id=self.device_id,
            reordering=int(self.reordering),
            memory=int(self.memory),
        )

    def init(
        self, operator: AbstractLinearOperator, options: SolverOptions = {}
    ) -> CuDSSState:
        return self._analyze_and_factor(
            operator,
            options,
            lambda csr: record_init(csr, operator, record_operation_keeping_structure),
        )

    def _analyze_and_factor(
        self,
        operator: AbstractLinearOperator,
        options: SolverOptions,
        record_boundary: Callable[[CSRArrays], CSRArrays],
    ) -> CuDSSState:
        """Analyze and factorize `operator`, and return the solver state.

        `init` and `update` call this method. Each of them passes the function that
        records its own operation, so a new analysis in `update` is not recorded as an
        `init`.
        """
        del options
        check_square_operator(operator, "CuDSS")
        sparse = convert_to_sparse_operator(operator, "CuDSS")
        csr, shape = _extract_csr(sparse)
        csr = record_boundary(csr)
        # The returned state has a factorization, so a solve can use it directly.
        cudss = _binding.import_spineax_cudss()
        mtype_id = select_matrix_type_id(operator, self.diagnostics, self.matrix_type)
        token = self._analyze(csr, mtype_id)
        token, values = record_operation_keeping_structure(
            (token, csr[2]), "factorize", "CuDSS"
        )
        token = cudss.factorize(token, values)
        return CuDSSState(
            CuDSSNumericFactorization(sparse, pack_structures(operator)),
            token,
            shape,
            False,
            find_sparsity_pattern_tag(operator),
            self._read_diagnostics(cudss, token),
        )

    def init_symbolic(
        self, sparsity: SparsityPatternLike, options: SolverOptions = {}
    ) -> CuDSSState:
        """Return a solver state with the analysis that cuDSS computed from `sparsity`,
        and no matrix values.

        `sparsity` is a `BCOO`, `BCSR`, `BCOOLinearOperator`, `BCSRLinearOperator`, a
        sparsity pattern tag, a tagged `lineax.JacobianLinearOperator` or
        `lineax.FunctionLinearOperator`, or an `asdex.ColoredPattern`. A later `update`
        with an operator that has the same sparsity pattern tag uses this analysis. The
        sparsity pattern indices must be concrete, not traced.
        """
        del options
        csr, shape = convert_sparsity_pattern_to_csr(sparsity, "CuDSS")
        check_square_sparsity_pattern(shape, "CuDSS")
        csr = record_operation_keeping_structure(
            csr,
            "init_symbolic",
            inputs=lambda: collect_profile_inputs(
                sparsity, create_sparsity_pattern_tag(sparsity), shape
            ),
        )
        token = self._analyze(
            csr,
            select_matrix_type_id_for_sparsity_pattern(
                sparsity, self.diagnostics, self.matrix_type
            ),
        )
        return CuDSSState(
            SymbolicAnalysisOnly(),
            token,
            shape,
            False,
            create_sparsity_pattern_tag(sparsity),
        )

    def update_and_compute(
        self,
        state: CuDSSState,
        operator: AbstractLinearOperator,
        vector: PyTree[Array],
        options: SolverOptions,
    ) -> tuple[PyTree[Array], RESULTS, SolveStatistics, CuDSSState]:
        """Update `state` for `operator`, then solve. See `update_then_compute`."""
        return update_then_compute(self, state, operator, vector, options)

    def update(
        self,
        state: CuDSSState,
        operator: AbstractLinearOperator,
        options: SolverOptions = {},
    ) -> CuDSSState:
        """Return `state` updated for `operator`.

        If `operator` is the operator object that `state` factorized, `state` is
        returned unchanged. If `operator` has the same sparsity pattern tag as `state`,
        the analysis in the token is kept and the matrix is factorized again. Otherwise
        `operator` is analyzed again.
        """
        if is_factorized_operator(state.factorization, operator):
            # The operator is the operator that the state factorized, so the state is
            # returned unchanged.
            return record_unchanged_update(
                state, operator, state.shape, record_operation_keeping_structure
            )
        tag = find_sparsity_pattern_tag(operator)
        match check_symbolic_analysis_reuse(state.sparsity_tag, tag):
            case SymbolicAnalysisReusable():
                # The sparsity pattern is the same, so the analysis in the token is
                # kept.
                state = record_reused_update(
                    state,
                    operator,
                    tag,
                    state.shape,
                    record_operation_keeping_structure,
                )
                return self._refactor(state, operator, tag)
            case SymbolicAnalysisNotReusable(reason=reason):
                # The analysis cannot be kept, so the operator is analyzed again. The
                # update record has the reason.
                return self._analyze_and_factor(
                    operator,
                    options,
                    lambda csr: record_rebuilt_update(
                        csr,
                        operator,
                        tag,
                        state.shape,
                        reason,
                        record_operation_keeping_structure,
                    ),
                )
            case unmatched:
                assert_never(unmatched)

    def _refactor(
        self, state: CuDSSState, operator: AbstractLinearOperator, tag: object
    ) -> CuDSSState:
        """Factorize the `operator` values with the analysis in `state.token`.

        The token keeps its analysis, because cuDSS renames the token cache entry and
        does not remove it. cuDSS has a separate refactorization only under the COLAMD
        reorderings, where it keeps the previous pivots. Thus only these reorderings use
        `_refactorize_or_factorize`. Under each other reordering, `factorize` costs the
        same as a refactorization.
        """
        sparse = convert_to_sparse_operator(operator, "CuDSS")
        (_, _, values), shape = _extract_csr(sparse)
        values = values.astype(state.token.dtype)
        cudss = _binding.import_spineax_cudss()
        if state.token.phase != "factorized":
            # A state from `init_symbolic` has no pivots to keep.
            state_token, values = record_operation_keeping_structure(
                (state.token, values),
                "factorize",
                "CuDSS",
                outputs={"reason": "No prior factorization"},
            )
            token = cudss.factorize(state_token, values)
        elif self.reordering in REFACTORIZING_REORDERINGS:
            token = _refactorize_or_factorize(cudss, state.token, values)
        else:
            state_token, values = record_operation_keeping_structure(
                (state.token, values),
                "factorize",
                "CuDSS",
                outputs={"reason": "Reused analysis"},
            )
            token = cudss.factorize(state_token, values)
        return CuDSSState(
            CuDSSNumericFactorization(sparse, pack_structures(operator)),
            token,
            shape,
            False,
            tag,
            self._read_diagnostics(cudss, token),
        )

    def compute(
        self,
        state: CuDSSState,
        vector: PyTree[Array],
        options: SolverOptions,
    ) -> tuple[PyTree[Array], RESULTS, SolveStatistics]:
        factorization = check_numeric_factorization(state.factorization, "CuDSS")
        with compute_scope(vector, after=state) as vector:
            cudss = _binding.import_spineax_cudss()
            b = ravel_vector(vector, factorization.packed_structures)
            b = ensure_device_platform(
                b,
                "cuda",
                "`CuDSS` can only solve on a CUDA GPU, because it calls the CUDA-only "
                "NVIDIA cuDSS library.",
            )
            b = b.astype(state.token.dtype)
            x = _cudss_solve(
                cudss, state.token, b, options.get("ir_nsteps"), state.conjugate_solve
            )
            # Unlike `klujax` and `pardiso_mkl_jax`, cuDSS does not report for each
            # solve whether it computed the factorization again. Only the global
            # `spineax.cudss.rebuild_count()` counts these factorizations.
            x = record_operation_keeping_structure(
                x,
                "solve",
                "CuDSS",
                inputs={"conjugated": True} if state.conjugate_solve else None,
            )
            solution = unravel_solution(x, factorization.packed_structures)
            return solution, RESULTS.successful, {"diagnostics": state.diagnostics}

    def transpose(
        self, state: CuDSSState, options: SolverOptions
    ) -> tuple[CuDSSState, SolverOptions]:
        del options
        factorization = state.factorization
        match factorization:
            case SymbolicAnalysisOnly():
                pass
            case CuDSSNumericFactorization():
                factorization = dataclasses.replace(
                    factorization,
                    packed_structures=transpose_packed_structures(
                        factorization.packed_structures
                    ),
                )
            case _:
                assert_never(factorization)
        token = state.token
        if token.mtype_id == 0:
            # cuDSS has no transpose solve, so the transposed general matrix is
            # analyzed and factorized with a new token.
            cudss = _binding.import_spineax_cudss()
            csr_T = extract_csr_arrays(
                transpose_bcsr(
                    BCSR(
                        (token.values, token.columns, token.offsets), shape=state.shape
                    )
                )
            )
            csr_T = record_operation_keeping_structure(
                csr_T,
                "analyze",
                "CuDSS",
                outputs={"reason": "Transposed general matrix"},
            )
            new_token = cudss.analyze(
                csr_T[2],
                csr_T[0],
                csr_T[1],
                mtype_id=token.mtype_id,
                mview_id=token.mview_id,
                device_id=token.device_id,
                reordering=token.reordering_id,
                memory=token.memory_id,
            )
            if isinstance(factorization, CuDSSNumericFactorization):
                new_token, values_T = record_operation_keeping_structure(
                    (new_token, csr_T[2]), "factorize", "CuDSS"
                )
                new_token = cudss.factorize(new_token, values_T)
            return CuDSSState(
                factorization,
                new_token,
                state.shape[::-1],
                False,
                state.sparsity_tag,
            ), {}
        # A transposed symmetric or Hermitian matrix has the same factors. The
        # Hermitian ids `2` and `4` need the conjugation in `_cudss_solve`.
        # `select_matrix_type_id` does not return them, see its docstring.
        conjugate_solve = token.mtype_id in (2, 4)
        return CuDSSState(
            factorization,
            token,
            state.shape[::-1],
            conjugate_solve,
            state.sparsity_tag,
            state.diagnostics,
        ), {}

    def conj(
        self, state: CuDSSState, options: SolverOptions
    ) -> tuple[CuDSSState, SolverOptions]:
        del options
        if isinstance(
            state.factorization, SymbolicAnalysisOnly
        ) or not is_complex_dtype(state.token.dtype):
            # A conjugated real matrix is the same matrix. A state from
            # `init_symbolic` has no values, and the `update` with an operator gives it
            # the values.
            return state, {}
        # The conjugation does not change the value magnitudes, so the previous
        # pivots stay stable. Thus `refactorize` keeps the pivots, which is faster than
        # `factorize`.
        cudss = _binding.import_spineax_cudss()
        token, values = record_operation_keeping_structure(
            (state.token, state.token.values),
            "refactorize",
            "CuDSS",
            outputs={"reason": "Conjugated values"},
        )
        new_token = cudss.refactorize(token, jnp.conj(values))
        return dataclasses.replace(state, token=new_token, conjugate_solve=False), {}

    def assume_full_rank(self) -> bool:
        return True


CuDSS.__init__.__doc__ = """**Arguments:**

- `reordering`: fill-reducing reordering scheme passed to `analyze`. Defaults to
    `CuDSSReordering.DEFAULT`.
- `memory`: where cuDSS keeps the numeric factors. Defaults to `CuDSSMemory.DEVICE`.
- `device_id`: CUDA device index to run on. Defaults to `0`.
- `diagnostics`: whether to read the factorization diagnostics, at the cost of one extra
    cuDSS query per factorization. Defaults to `False`.
- `matrix_type`: a `CuDSSMatrixType` to force the factorization, for example `SYMMETRIC`
    for an operator without lineax tags. `None`, the default, follows the lineax tags,
    and factors a symmetric operator as LDL^T when `diagnostics` is on. A forced
    symmetric type is not checked against the matrix. `POSITIVE_DEFINITE` reports no
    diagnostics.
"""
