"""Contains the `Pardiso` solver, which calls Intel oneMKL Pardiso through
`pardiso_mkl_jax`.

Pardiso runs on the CPU in double precision, for real matrices only. `pardiso-mkl-jax`
is an optional dependency, so `is_pardiso_available` checks for it without an import. A
symmetric operator with a sparsity pattern tag is factorized from its upper triangle.
Each other operator is factorized as a nonsymmetric matrix.
"""

import dataclasses
import importlib.util
from collections.abc import Callable, Mapping
from types import ModuleType
from typing import TYPE_CHECKING, assert_never

import equinox as eqx
import equinox.internal as eqxi
import jax
import jax.numpy as jnp
import lineax as lx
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

from splineax._devices import ensure_device_platform
from splineax._dtypes import is_complex_dtype
from splineax._operators._coercion import convert_to_sparse_operator
from splineax._operators._sparse_formats import (
    CSRArrays,
    extract_csr_arrays,
    gather_upper_triangle,
    sort_to_bcsr,
)
from splineax._operators._sparsity_pattern_tags import (
    ContentSparsityPatternTag,
    find_sparsity_pattern_tag,
)
from splineax._operators._sparsity_patterns import (
    AlignedTranspose,
    NotTransposed,
    ReorderedTranspose,
    SparsityPatternLike,
    compare_transposed_patterns,
    create_sparsity_pattern_tag,
    read_sparsity_pattern,
    select_upper_triangle,
)
from splineax._profiling._record import ProfileFields
from splineax._profiling._recording import (
    EventRecord,
    compute_scope,
    record_event,
    record_operation,
)
from splineax._singleton import Singleton
from splineax._solvers._diagnostics import SolverDiagnostics
from splineax._solvers._prepared_solve import update_then_compute
from splineax._solvers.direct._factorization_tokens import (
    add_solution_dependency,
    create_solution_witness,
)
from splineax._solvers.direct._operation_records import (
    collect_profile_inputs,
    record_init,
    record_rebuilt_update,
    record_reused_update,
    record_unchanged_update,
)
from splineax._solvers.direct._symbolic_analysis import (
    SymbolicAnalysisNotReusable,
    SymbolicAnalysisOnly,
    SymbolicAnalysisReusable,
    check_symbolic_analysis_reuse,
    is_factorized_operator,
    update_state_for_transposed_operator,
)
from splineax._solvers.direct._validation import (
    check_numeric_factorization,
    check_square_operator,
    check_square_sparsity_pattern,
)
from splineax._typing import SolverOptions, SolveStatistics

if TYPE_CHECKING:
    from pardiso_mkl_jax import MatrixType
    from pardiso_mkl_jax.primitive import FactorizationToken


def is_pardiso_available() -> bool:
    """Return whether `pardiso_mkl_jax` can be imported, without the import.

    `importlib.util.find_spec` does not run the module, so the check does not load the
    MKL runtime. If the package is missing, `Pardiso()` raises `ImportError` and
    `AutoSparseLinearSolver` selects `KLU`.
    """
    return importlib.util.find_spec("pardiso_mkl_jax") is not None


def import_pardiso_mkl_jax() -> ModuleType:
    # The import waits until a `Pardiso` solve runs. Thus `import splineax` and a new
    # `Pardiso` instance do not load the MKL runtime.
    import pardiso_mkl_jax

    return pardiso_mkl_jax


def _name_rebuild_reason(fields: ProfileFields) -> ProfileFields:
    """Return the `rebuild` field in a record, with the `RebuildReason` name for its
    code.

    A code that is not in the map below stays an integer in the profile.
    """
    reason = import_pardiso_mkl_jax().RebuildReason
    names: Mapping[int, str] = {
        reason.NONE: "none",
        reason.EVICTED: "evicted",
        reason.FREED: "freed",
        reason.SUPERSEDED: "superseded",
        reason.DTYPE: "dtype",
        reason.UNKNOWN: "unknown",
        reason.STALE: "stale",
    }
    code = fields["rebuild"]
    assert isinstance(code, int)
    return {"rebuild": names.get(code, code)}


def _reject_complex(dtype: jnp.dtype) -> None:
    """Raise `TypeError` if `dtype` is complex, because `pardiso_mkl_jax` supports only
    real matrices."""
    if is_complex_dtype(dtype):
        raise TypeError(
            "`Pardiso` only supports real-valued matrices, because `pardiso_mkl_jax` "
            f"does not support complex matrix types. Got dtype {dtype}."
        )


def _extract_csr(
    operator: AbstractLinearOperator,
) -> tuple[CSRArrays, tuple[int, ...]]:
    """Return the `operator` CSR arrays with sorted `int32` indices and `float64`
    values.

    A tagged `lineax.JacobianLinearOperator` or `lineax.FunctionLinearOperator` is
    materialized as a `BCOO` first. The operator indices are not sorted again if the
    operator has the `sparse_indices_sorted` tag.
    """
    operator = convert_to_sparse_operator(operator, "Pardiso")
    _reject_complex(operator.matrix.dtype)
    matrix_bcsr = sort_to_bcsr(operator, "Pardiso")
    indptr, indices, values = extract_csr_arrays(matrix_bcsr)
    return (indptr, indices, values.astype(jnp.float64)), matrix_bcsr.shape


class _FullMatrix(Singleton):
    """Factor all entries in the matrix as a nonsymmetric matrix."""


class _UpperTriangle(eqx.Module):
    """Factor the matrix upper triangle as a symmetric matrix."""

    tag: ContentSparsityPatternTag
    """The full matrix tag, which selects the entries in the upper triangle."""


class _InferSymmetryFromTags(Singleton):
    """Select the factored triangle from the tags that the operator has."""


def _select_factored_triangle(
    operator: AbstractLinearOperator, tag: object | None, nse: int
) -> _FullMatrix | _UpperTriangle:
    """Return which part of `operator` is factorized.

    The symmetric matrix types need the sparsity pattern indices on the host. Thus a
    symmetric operator is factorized as a nonsymmetric matrix if its sparsity pattern
    tag has no concrete indices, or if the tag does not have `nse` entries.
    """
    if not lx.is_symmetric(operator):
        return _FullMatrix()
    if not isinstance(tag, ContentSparsityPatternTag) or tag.indices.shape[0] != nse:
        return _FullMatrix()
    if tag.shape[0] != tag.shape[1]:
        return _FullMatrix()
    return _UpperTriangle(tag)


def _select_matrix_type(pmj: ModuleType, symmetric: bool) -> "MatrixType":
    """Return the Pardiso matrix type, which is symmetric indefinite for each symmetric
    matrix.

    The indefinite type is also used for a positive semidefinite matrix, because only
    the indefinite type reports the numbers of positive and negative eigenvalues.
    """
    if symmetric:
        return pmj.MatrixType.REAL_SYMMETRIC_INDEFINITE
    return pmj.MatrixType.REAL_NONSYMMETRIC


def _read_factorization_inputs(
    operator: AbstractLinearOperator,
    tag: object | None,
    symmetry: bool | _InferSymmetryFromTags,
) -> tuple[AbstractLinearOperator, CSRArrays, tuple[int, ...], bool]:
    """Return the sparse operator, together with the CSR arrays, the shape and the
    symmetry that the matrix to factorize has.

    The CSR arrays that represent a symmetric matrix contain only its upper triangle. To
    factorize the same part of the matrix as an existing state, pass the `symmetric`
    field in that state as `symmetry`.
    """
    sparse = convert_to_sparse_operator(operator, "Pardiso")
    (indptr, indices, values), shape = _extract_csr(sparse)
    csr = (indptr, indices, values)
    match symmetry:
        case _InferSymmetryFromTags():
            triangle = _select_factored_triangle(operator, tag, values.shape[0])
        case True:
            # The symbolic analysis that a symmetric state has used a sparsity pattern
            # tag with indices, and the operator has the same tag.
            assert isinstance(tag, ContentSparsityPatternTag)
            triangle = _UpperTriangle(tag)
        case False:
            triangle = _FullMatrix()
        case _:
            assert_never(symmetry)
    match triangle:
        case _FullMatrix():
            return sparse, csr, shape, False
        case _UpperTriangle(tag=pattern_tag):
            upper_triangle = select_upper_triangle(pattern_tag)
            return sparse, gather_upper_triangle(csr, upper_triangle), shape, True
        case _:
            assert_never(triangle)


def _read_diagnostics(
    iparm: Integer[Array, " 64"], size: int, symmetric: bool
) -> SolverDiagnostics:
    """Return the diagnostics that a factorization reports in its final `iparm` array.

    Only the symmetric indefinite type reports the numbers of positive and negative
    eigenvalues, in entries 21 and 22. Entry 13 is the number of perturbed pivots.
    """
    if not symmetric:
        return SolverDiagnostics()
    positive = iparm[21].astype(jnp.int32)
    negative = iparm[22].astype(jnp.int32)
    perturbed_pivots = iparm[13].astype(jnp.int32)
    return SolverDiagnostics(
        positive_definite=(positive == size) & (perturbed_pivots == 0),
        positive=positive,
        negative=negative,
        perturbed_pivots=perturbed_pivots,
    )


def _reanalyze_if_unstable(
    pmj: ModuleType,
    token: "FactorizationToken",
    iparm: Integer[Array, " 64"],
    indptr: Integer[Array, " rows_plus_one"],
    indices: Integer[Array, " nse"],
    values: Inexact[Array, " nse"],
) -> tuple["FactorizationToken", Integer[Array, " 64"]]:
    """Analyze and factorize the matrix again if the factorization with the previous
    weighted matching is unstable.

    The weighted matching in the analysis depends on the values in the previous matrix.
    With new values, `factor` can perturb small pivots or find a zero pivot. The
    returned `iparm` array has the number of perturbed pivots at index 13 and the zero
    pivot position at index 29. In these cases, `reanalyze` analyzes the new values and
    the matrix is factorized again, which has the same result as a new `init`.

    Returns the token and the `iparm` array that belong to the kept factorization. Only
    the analysis that runs for a nonsymmetric matrix uses a weighted matching, so this
    function is not called for a symmetric state.
    """
    primitive = pmj.primitive
    # The flag is reduced over the `jax.vmap` batch dimension, as in
    # `refactorize_or_factorize`.
    unstable = eqxi.unvmap_any((iparm[13] > 0) | (iparm[29] != 0))

    def refresh() -> tuple["FactorizationToken", Integer[Array, " 64"]]:
        reanalyzed, _ = primitive.reanalyze(
            token,
            indptr,
            indices,
            values,
            matrix_type=pmj.MatrixType.REAL_NONSYMMETRIC,
        )
        return primitive.factor(
            reanalyzed,
            indptr,
            indices,
            values,
            matrix_type=pmj.MatrixType.REAL_NONSYMMETRIC,
        )

    # Under `jax.vmap` with a batched predicate, `jax.lax.cond` runs both branches, so a
    # record in a branch would be made for both. Thus the caller records the
    # `perturbed_pivots` and `zero_pivot` flags, and the reason is created on the host.
    return jax.lax.cond(unstable, refresh, lambda: (token, iparm))


class PardisoNumericFactorization(eqx.Module):
    """The matrix and the factorization token that a `Pardiso` solver state has."""

    operator: AbstractLinearOperator
    """The sparse operator that was factorized. A tagged Lineax operator is stored as
    the sparse operator that it materializes to, so that the state contains only arrays
    and no functions."""
    csr: CSRArrays
    """The CSR arrays with sorted indices."""
    token: "FactorizationToken"
    """The `FactorizationToken` from `pardiso_mkl_jax`."""
    packed_structures: PackedStructures
    """The input and output structures that the operator has, for raveling and
    unraveling vectors."""


class PardisoState(eqx.Module):
    """The solver state that `Pardiso` uses.

    A state from `init_symbolic` has only the shape and the sparsity pattern tag,
    because the Pardiso analysis depends on the matrix values (see
    `Pardiso.init_symbolic`). A state from `init` or `update` also has a
    `PardisoNumericFactorization`.
    """

    factorization: SymbolicAnalysisOnly | PardisoNumericFactorization
    """The factorization, or `SymbolicAnalysisOnly` if the state has no matrix values."""
    shape: tuple[int, ...] = eqx.field(static=True)
    transposed: bool = eqx.field(static=True, default=False)
    sparsity_tag: object | None = eqx.field(static=True, default=None)
    symmetric: bool = eqx.field(static=True, default=False)
    """Whether the matrix is factorized as a symmetric matrix. Then `csr` contains only
    its upper triangle."""
    diagnostics: SolverDiagnostics = eqx.field(default_factory=SolverDiagnostics)
    """The values that Pardiso reports about the factorization. They are empty unless
    the matrix is factorized as a symmetric matrix."""

    def track(self, solution: PyTree[Array]) -> "PardisoState":
        """Return a copy of the state with a data dependency on `solution`.

        `solution` is a Lineax `Solution` or a pytree of solution values. Each later
        operation that reads the returned state runs after `solution` is computed. A
        state without a factorization is returned unchanged.
        """
        match self.factorization:
            case SymbolicAnalysisOnly():
                return self
            case PardisoNumericFactorization(token=token):
                token = add_solution_dependency(
                    token, create_solution_witness(solution)
                )
                factorization = dataclasses.replace(self.factorization, token=token)
                return dataclasses.replace(self, factorization=factorization)
            case _:
                assert_never(self.factorization)

    def release(self) -> None:
        """Free the native factorization, after the tracked solves."""
        match self.factorization:
            case SymbolicAnalysisOnly():
                return
            case PardisoNumericFactorization(token=token):
                pass
            case _:
                assert_never(self.factorization)
        token = record_operation(token, "release")
        token = record_operation(token, "release", "Pardiso")
        import_pardiso_mkl_jax().primitive.release(token)


class Pardiso(AbstractLinearSolver[PardisoState]):
    """A sparse direct solver that calls Intel oneMKL Pardiso through `pardiso_mkl_jax`.

    The solver reads the operator in CSR format and does not convert it to a dense
    matrix. It is for the sparse operators in this package, `BCOOLinearOperator` and
    `BCSRLinearOperator`.

    `pardiso_mkl_jax` runs only on the CPU, only in double precision and only for real
    matrices. Values in `float32` are converted to `float64`, and a complex operator
    raises `TypeError`. `import pardiso_mkl_jax` does not enable x64 in JAX, so
    `jax_enable_x64` must be enabled before a solve.

    The Lineax tags that the operator has select the matrix type. An operator with
    `lineax.symmetric_tag` and a tag from `create_sparsity_pattern_tag` is factorized as
    a real symmetric indefinite matrix, from its upper triangle. Then
    `state.diagnostics` and `stats["diagnostics"]` contain the numbers of positive and
    negative eigenvalues. Each other operator is factorized as a nonsymmetric matrix,
    without diagnostics.

    This solver can only solve with square nonsingular operators.

    The solver requires the optional `pardiso-mkl-jax` dependency (`pip install
    splineax[pardiso]`). If it is not installed, `Pardiso()` raises `ImportError`, and
    `AutoSparseLinearSolver` selects `KLU`.
    """

    def __init__(self) -> None:
        """**Arguments:**

        Nothing.
        """
        if not is_pardiso_available():
            raise ImportError(
                "`Pardiso` requires the optional `pardiso-mkl-jax` dependency, which "
                "is not installed. Install it with `pip install splineax[pardiso]` "
                "(or `pip install pardiso-mkl-jax` directly)."
            )

    def _analyze_and_factor(
        self,
        operator: AbstractLinearOperator,
        tag: object | None,
        record_boundary: Callable[[CSRArrays], CSRArrays],
    ) -> PardisoState:
        """Analyze and factorize `operator`, and return the solver state.

        `init` and `update` call this method. Each of them passes the function that
        records its own operation, so a new analysis in `update` is not recorded as an
        `init`.
        """
        sparse, csr, shape, symmetric = _read_factorization_inputs(
            operator, tag, _InferSymmetryFromTags()
        )
        csr = record_boundary(csr)
        indptr, indices, values = csr
        pmj = import_pardiso_mkl_jax()
        primitive = pmj.primitive
        matrix_type = _select_matrix_type(pmj, symmetric)
        # `analyze` and `factor` return a token and the final `iparm` array. The `iparm`
        # array that `factor` returns contains the diagnostics.
        indptr, indices, values = record_operation(
            (indptr, indices, values), "analyze", "Pardiso"
        )
        token, _ = primitive.analyze(indptr, indices, values, matrix_type=matrix_type)
        token, indptr, indices, values = record_operation(
            (token, indptr, indices, values), "factor", "Pardiso"
        )
        token, iparm = primitive.factor(
            token, indptr, indices, values, matrix_type=matrix_type
        )
        return PardisoState(
            PardisoNumericFactorization(sparse, csr, token, pack_structures(operator)),
            shape,
            False,
            tag,
            symmetric,
            _read_diagnostics(iparm, shape[0], symmetric),
        )

    def init(
        self, operator: AbstractLinearOperator, options: SolverOptions = {}
    ) -> PardisoState:
        del options
        check_square_operator(operator, "Pardiso")
        return self._analyze_and_factor(
            operator,
            find_sparsity_pattern_tag(operator),
            lambda csr: record_init(csr, operator),
        )

    def init_symbolic(
        self, sparsity: SparsityPatternLike, options: SolverOptions = {}
    ) -> PardisoState:
        """Return a solver state with the shape and the sparsity pattern tag from
        `sparsity`, and no analysis.

        The default Pardiso weighted matching makes the analysis depend on the matrix
        values. Thus an analysis without values can be wrong, and the first `update`
        analyzes and factorizes the matrix.
        """
        del options
        shape = read_sparsity_pattern(sparsity, "Pardiso").shape
        check_square_sparsity_pattern(shape, "Pardiso")
        # The state contains no arrays that `record_operation` can pass to `entangle`,
        # so the record is an event.
        record_event(
            EventRecord(
                "init_symbolic",
                inputs=lambda: collect_profile_inputs(
                    sparsity, create_sparsity_pattern_tag(sparsity), shape
                ),
                outputs={"note": "deferred"},
            )
        )
        return PardisoState(
            SymbolicAnalysisOnly(),
            shape,
            False,
            create_sparsity_pattern_tag(sparsity),
        )

    def update_and_compute(
        self,
        state: PardisoState,
        operator: AbstractLinearOperator,
        vector: PyTree[Array],
        options: SolverOptions,
    ) -> tuple[PyTree[Array], RESULTS, SolveStatistics, PardisoState]:
        """Update `state` for `operator`, then solve. See `update_then_compute`."""
        return update_then_compute(self, state, operator, vector, options)

    def update(
        self,
        state: PardisoState,
        operator: AbstractLinearOperator,
        options: SolverOptions = {},
    ) -> PardisoState:
        """Return `state` updated for `operator`.

        If `operator` is the operator object that `state` has, `state` is returned
        unchanged. If the state has an analysis and `operator` has the same sparsity
        pattern tag as `state`, the analysis is kept and the matrix is factorized again.
        Otherwise `operator` is analyzed again.
        """
        if is_factorized_operator(state.factorization, operator):
            # The operator is the operator that the state has, so the state is returned
            # unchanged.
            return record_unchanged_update(state, operator, state.shape)
        tag = find_sparsity_pattern_tag(operator)
        match state.factorization:
            case SymbolicAnalysisOnly():
                # A state from `init_symbolic` has no analysis, so the first update
                # analyzes the matrix for each tag.
                reuse: SymbolicAnalysisReusable | SymbolicAnalysisNotReusable = (
                    SymbolicAnalysisNotReusable("Symbolic-only state")
                )
            case PardisoNumericFactorization():
                reuse = check_symbolic_analysis_reuse(state.sparsity_tag, tag)
            case _:
                assert_never(state.factorization)
        match reuse:
            case SymbolicAnalysisReusable():
                # The sparsity pattern is the same, so the analysis is kept.
                state = record_reused_update(state, operator, tag, state.shape)
                return self._refactor(state, operator, tag)
            case SymbolicAnalysisNotReusable(reason=reason):
                pass
            case _:
                assert_never(reuse)
        match compare_transposed_patterns(state.sparsity_tag, tag):
            case AlignedTranspose() | ReorderedTranspose() as transpose:
                return update_state_for_transposed_operator(
                    self, state, operator, tag, transpose, options, "Pardiso"
                )
            case NotTransposed():
                pass
            case unmatched:
                assert_never(unmatched)
        # The analysis cannot be kept, so the operator is analyzed again. The update
        # record has the reason.
        return self._analyze_and_factor(
            operator,
            tag,
            lambda csr: record_rebuilt_update(csr, operator, tag, state.shape, reason),
        )

    def _refactor(
        self,
        state: PardisoState,
        operator: AbstractLinearOperator,
        tag: object,
    ) -> PardisoState:
        factorization = check_numeric_factorization(state.factorization, "Pardiso")
        sparse, csr, shape, symmetric = _read_factorization_inputs(
            operator, tag, state.symmetric
        )
        indptr, indices, values = csr
        pmj = import_pardiso_mkl_jax()
        matrix_type = _select_matrix_type(pmj, symmetric)
        # `factor` uses the analysis in the token, which includes the weighted matching,
        # and returns a new token for the new values. The weighted matching depends on
        # the previous values, so the factorization can be unstable for the new values.
        token, iparm = pmj.primitive.factor(
            factorization.token, indptr, indices, values, matrix_type=matrix_type
        )
        # `_reanalyze_if_unstable` reads `perturbed_pivots` and `zero_pivot` (entries 13
        # and 29 in `iparm`) to decide whether the matrix is analyzed again. `reused` is
        # true if the factorization with the previous weighted matching is stable, and
        # `reanalyzed` is true if the matrix was analyzed again. A symmetric matrix has
        # no weighted matching in its analysis, so the analysis is not done again.
        unstable = (iparm[13] > 0) | (iparm[29] != 0)
        reanalyzed = jnp.zeros((), bool) if symmetric else unstable
        token, iparm = record_operation(
            (token, iparm),
            "refactor",
            "Pardiso",
            dynamic={
                "reused": ~reanalyzed,
                "reanalyzed": reanalyzed,
                "perturbed_pivots": iparm[13],
                "zero_pivot": iparm[29] != 0,
            },
            outputs=lambda values: {
                "reason": (
                    "Reused matching"
                    if values["reused"]
                    else "Unstable pivots: reanalyzed for these values"
                )
            },
        )
        if not symmetric:
            token, iparm = _reanalyze_if_unstable(
                pmj, token, iparm, indptr, indices, values
            )
        return PardisoState(
            PardisoNumericFactorization(sparse, csr, token, pack_structures(operator)),
            shape,
            False,
            tag,
            symmetric,
            _read_diagnostics(iparm, shape[0], symmetric),
        )

    def compute(
        self,
        state: PardisoState,
        vector: PyTree[Array],
        options: SolverOptions,
    ) -> tuple[PyTree[Array], RESULTS, SolveStatistics]:
        del options
        factorization = check_numeric_factorization(state.factorization, "Pardiso")
        with compute_scope(vector, after=state) as vector:
            b = ravel_vector(vector, factorization.packed_structures)
            b = ensure_device_platform(
                b,
                "cpu",
                "`Pardiso` can only solve on CPU, because it calls the CPU-only Intel "
                "oneMKL Pardiso solver.",
            )
            b = b.astype(jnp.float64)
            pmj = import_pardiso_mkl_jax()
            primitive = pmj.primitive
            indptr, indices, values = factorization.csr
            # `solve_stateful` solves with the factorization that the state has, and
            # with its transpose if `transposed` is true. The third return value is a
            # `RebuildReason`, which says whether the native factorization was created
            # again from the arrays in the token. The solution is correct in both cases,
            # so the profile shows the reason and the solve does not depend on it. The
            # second return value is the final `iparm` array, which is not used here.
            solution, _, rebuild = primitive.solve_stateful(
                factorization.token,
                indptr,
                indices,
                values,
                b[None, :],
                matrix_type=_select_matrix_type(pmj, state.symmetric),
                # A symmetric matrix is its own transpose.
                transpose=state.transposed and not state.symmetric,
            )
            solution = record_operation(
                solution,
                "solve_stateful",
                "Pardiso",
                inputs={"transposed": state.transposed} if state.transposed else None,
                dynamic={"rebuild": rebuild},
                outputs=_name_rebuild_reason,
            )
            solution = unravel_solution(solution[0], factorization.packed_structures)
            return solution, RESULTS.successful, {"diagnostics": state.diagnostics}

    def transposes_cheaply(self, state: PardisoState) -> bool:
        """Return whether `transpose` keeps the factorization, which is always true for
        `Pardiso`."""
        del state
        return True

    def transpose(
        self, state: PardisoState, options: SolverOptions
    ) -> tuple[PardisoState, SolverOptions]:
        del options
        # `pardiso_mkl_jax` can solve with the transposed factorized matrix. Thus the
        # transpose changes only `transposed`, the packed structures and `shape`, and
        # the token is kept.
        factorization = state.factorization
        match factorization:
            case SymbolicAnalysisOnly():
                pass
            case PardisoNumericFactorization():
                factorization = dataclasses.replace(
                    factorization,
                    packed_structures=transpose_packed_structures(
                        factorization.packed_structures
                    ),
                )
            case _:
                assert_never(factorization)
        transposed_state = dataclasses.replace(
            state,
            factorization=factorization,
            shape=state.shape[::-1],
            transposed=not state.transposed,
        )
        return transposed_state, {}

    def conj(
        self, state: PardisoState, options: SolverOptions
    ) -> tuple[PardisoState, SolverOptions]:
        del options
        # `Pardiso` supports only real matrices, and a real matrix is equal to its
        # conjugate.
        return state, {}

    def assume_full_rank(self) -> bool:
        return True
