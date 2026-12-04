"""The `Pardiso` solver, which wraps Intel oneMKL Pardiso through `pardiso_mkl_jax`.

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
from splineax._typing import SolverOptions, SolveStatistics
from splineax.operators._coercion import convert_to_sparse_operator
from splineax.operators._sparse_formats import (
    CSRArrays,
    extract_csr_arrays,
    gather_upper_triangle,
    sort_to_bcsr,
)
from splineax.operators._sparsity_pattern_tags import (
    ContentSparsityPatternTag,
    find_sparsity_pattern_tag,
)
from splineax.operators._sparsity_patterns import (
    AlignedTranspose,
    NotTransposed,
    ReorderedTranspose,
    SparsityPatternLike,
    compare_transposed_patterns,
    create_sparsity_pattern_tag,
    read_sparsity_pattern,
    select_upper_triangle,
)
from splineax.profiling._record import ProfileFields
from splineax.profiling._recording import (
    EventRecord,
    compute_scope,
    record_event,
    record_operation,
)
from splineax.solvers._diagnostics import SolverDiagnostics
from splineax.solvers._prepared_solve import update_then_compute
from splineax.solvers.direct._factorization_tokens import (
    add_solution_dependency,
    create_solution_witness,
)
from splineax.solvers.direct._operation_records import (
    collect_profile_inputs,
    record_init,
    record_rebuilt_update,
    record_reused_update,
    record_unchanged_update,
)
from splineax.solvers.direct._symbolic_analysis import (
    SymbolicAnalysisNotReusable,
    SymbolicAnalysisOnly,
    SymbolicAnalysisReusable,
    check_symbolic_analysis_reuse,
    is_factorized_operator,
    update_state_for_transposed_operator,
)
from splineax.solvers.direct._validation import (
    check_numeric_factorization,
    check_square_operator,
    check_square_sparsity_pattern,
)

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
    # The import waits until a `Pardiso` solve runs. Thus an import of splineax or a new
    # `Pardiso` instance does not load the MKL runtime.
    import pardiso_mkl_jax

    return pardiso_mkl_jax


def _name_rebuild_reason(fields: ProfileFields) -> ProfileFields:
    """Return the `rebuild` field of a record with the name of its `RebuildReason`.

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
    """Raise if `dtype` is complex, since `pardiso_mkl_jax` is real-only."""
    if is_complex_dtype(dtype):
        raise TypeError(
            "`Pardiso` only supports real-valued matrices, because `pardiso_mkl_jax` "
            f"does not support complex matrix types. Got dtype {dtype}."
        )


def _extract_csr(
    operator: AbstractLinearOperator,
) -> tuple[CSRArrays, tuple[int, ...]]:
    """Read an operator as a sorted CSR triple with int32 indices and float64 values.

    A tagged `lineax.JacobianLinearOperator` or `lineax.FunctionLinearOperator` is
    materialized as a `BCOO` first. An operator tagged `sparse_indices_sorted` asserts
    its indices need no sort.
    """
    operator = convert_to_sparse_operator(operator, "Pardiso")
    _reject_complex(operator.matrix.dtype)
    matrix_bcsr = sort_to_bcsr(operator, "Pardiso")
    indptr, indices, values = extract_csr_arrays(matrix_bcsr)
    return (indptr, indices, values.astype(jnp.float64)), matrix_bcsr.shape


class _FullMatrix(eqx.Module):
    """Factor all entries of the matrix as a nonsymmetric matrix."""


class _UpperTriangle(eqx.Module):
    """Factor the upper triangle of the matrix as a symmetric matrix."""

    tag: ContentSparsityPatternTag
    """The tag of the full matrix, which selects the entries of the upper triangle."""


class _InferSymmetryFromTags(eqx.Module):
    """Select the factored triangle from the tags of the operator."""


def _select_factored_triangle(
    operator: AbstractLinearOperator, tag: object | None, nse: int
) -> _FullMatrix | _UpperTriangle:
    """Select the part of `operator` to factor.

    The symmetric matrix types need the pattern on the host. An operator that is tagged
    symmetric but has no tag with concrete indices, or whose tag does not describe a
    matrix with `nse` stored entries, is factored as a nonsymmetric matrix instead.
    """
    if not lx.is_symmetric(operator):
        return _FullMatrix()
    if not isinstance(tag, ContentSparsityPatternTag) or tag.indices.shape[0] != nse:
        return _FullMatrix()
    if tag.shape[0] != tag.shape[1]:
        return _FullMatrix()
    return _UpperTriangle(tag)


def _select_matrix_type(pmj: ModuleType, symmetric: bool) -> "MatrixType":
    """Select the Pardiso matrix type for a state, indefinite for every symmetric
    matrix.

    The indefinite type is also used for a positive semidefinite matrix, since only it
    reports the eigenvalue counts.
    """
    if symmetric:
        return pmj.MatrixType.REAL_SYMMETRIC_INDEFINITE
    return pmj.MatrixType.REAL_NONSYMMETRIC


def _read_factorization_inputs(
    operator: AbstractLinearOperator,
    tag: object | None,
    symmetry: bool | _InferSymmetryFromTags,
) -> tuple[AbstractLinearOperator, CSRArrays, tuple[int, ...], bool]:
    """Read `operator` as the CSR matrix to factor.

    Returns the sparse operator, the CSR triple, the shape and whether the matrix is
    symmetric. A symmetric matrix is reduced to its upper triangle. Pass the `symmetric`
    field of an existing state as `symmetry` to factor the same triangle as that state.
    """
    sparse = convert_to_sparse_operator(operator, "Pardiso")
    (indptr, indices, values), shape = _extract_csr(sparse)
    csr = (indptr, indices, values)
    match symmetry:
        case _InferSymmetryFromTags():
            triangle = _select_factored_triangle(operator, tag, values.shape[0])
        case True:
            # A symmetric state was analyzed with a tag that has indices, and the
            # operator has the same tag.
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
    """Decode the diagnostics of a factorization from its final `iparm`.

    Only the symmetric indefinite type reports the eigenvalue counts, in entries 21 and
    22. Entry 13 counts the pivots that were perturbed.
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
    """Redo the analysis for these values if the reused matching factored badly.

    A `factor` that reuses a matching tuned for older values can perturb tiny pivots or
    hit a zero pivot, which the returned iparm records (`perturbed_pivot_count` at index
    13, `zero_or_negative_pivot_position` at index 29). When it does, `reanalyze`
    rebuilds the analysis and matching for these values in place, then factor again.
    Falling back is always correct, only slower, and equivalent to a fresh `init`.

    Returns the token and the `iparm` of the factorization that is kept. Only a
    nonsymmetric matrix is matched on its values, so a symmetric state does not call
    this.
    """
    primitive = pmj.primitive
    # Reduced across a `vmap` batch so the `cond` below stays a branch (see
    # `refactorize_or_factorize`).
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

    # Under `vmap` the cond becomes a select that runs both branches, so a record inside
    # a branch would fire for both. The caller records the outcome through the
    # `perturbed_pivots` and `zero_pivot` flags, and builds the reason on the host.
    return jax.lax.cond(unstable, refresh, lambda: (token, iparm))


class PardisoNumericFactorization(eqx.Module):
    """The matrix values and factorization token of a solvable Pardiso state."""

    operator: AbstractLinearOperator
    """The sparse operator of the factorization, so that the state holds only arrays. A
    tagged lineax operator is stored as the sparse matrix it materializes to."""
    csr: CSRArrays
    """The sorted CSR triple."""
    token: "FactorizationToken"
    """The `pardiso_mkl_jax` FactorizationToken."""
    packed_structures: PackedStructures
    """The lineax structure for ravel and unravel."""


class PardisoState(eqx.Module):
    """A Pardiso solver state, carrying its factorization token.

    A state from `init_symbolic` holds only the shape and tag, because Pardiso defers
    the analysis under weighted matching (see `Pardiso.init_symbolic`). After `init` or
    `update` it holds a `PardisoNumericFactorization`, ready to solve.
    """

    factorization: SymbolicAnalysisOnly | PardisoNumericFactorization
    """The factorization, or `SymbolicAnalysisOnly` before any analysis."""
    shape: tuple[int, ...] = eqx.field(static=True)
    transposed: bool = eqx.field(static=True, default=False)
    sparsity_tag: object | None = eqx.field(static=True, default=None)
    symmetric: bool = eqx.field(static=True, default=False)
    """Whether the matrix is factored as symmetric, which stores only its upper triangle
    in `csr`."""
    diagnostics: SolverDiagnostics = eqx.field(default_factory=SolverDiagnostics)
    """What the factorization reports, empty unless the matrix is factored as
    symmetric."""

    def track(self, solution: PyTree[Array]) -> "PardisoState":
        """Return a copy of the state dependent on `solution`.

        Accepts the lineax `Solution` or a bare value pytree. A no-op when no analysis
        has run yet. The state becomes dependent on the solution values, so that further
        operations on it will be ordered after this call.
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
        """Free the native factorization, ordered after any tracked solves."""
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
    """Sparse direct solver wrapping `pardiso_mkl_jax` (Intel oneMKL Pardiso).

    This solver keeps the operator in its native sparse (CSR) storage rather than
    densifying it, and so is intended for use with the sparse operators in this package
    (`BCOOLinearOperator` and `BCSRLinearOperator`).

    `pardiso_mkl_jax` is **CPU, real-valued, and double-precision only**: `float32`
    inputs are upcast to `float64`, and complex operators raise `TypeError` (Pardiso's
    complex matrix types are not supported by `pardiso_mkl_jax` yet). It does not enable
    JAX's x64 mode or force the CPU platform on import, so `jax_enable_x64` must already
    be on before this solver runs.

    The matrix type follows the operator's lineax tags. An operator tagged
    `lineax.symmetric_tag` that carries a tag from `create_sparsity_pattern_tag` is
    factored as real symmetric indefinite, from its upper triangle, and the state
    reports the inertia of the matrix in `state.diagnostics` and in
    `stats["diagnostics"]`. Any other operator is factored as a general matrix and
    reports nothing.

    This solver can only handle square nonsingular operators.

    Requires the optional `pardiso-mkl-jax` dependency (`pip install
    splineax[pardiso]`). Constructing `Pardiso()` raises `ImportError` if it is not
    installed. `AutoSparseLinearSolver` prefers `Pardiso` over `KLU` on CPU with x64
    enabled, falling back to `KLU` automatically when `pardiso-mkl-jax` is missing.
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
        """Analyze and factor `operator` into a ready-to-solve state.

        Shared by `init` and by `update`'s rebuild path. Each of them passes the
        function that records its own generic operation, so a rebuild does not record an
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
        # `analyze` and `factor` return `(token, final_iparm)`. The iparm of `factor`
        # holds the diagnostics.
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
        """Record the pattern for reuse, deferring analysis to the first `update`.

        Under Pardiso's default weighted matching the analysis depends on the matrix
        values, so a values-independent symbolic phase is not sound. This keeps only the
        shape and a pattern tag. The first `update` with real values runs analyze and
        factor.
        """
        del options
        shape = read_sparsity_pattern(sparsity, "Pardiso").shape
        check_square_sparsity_pattern(shape, "Pardiso")
        # Deferred: no analyze runs here (see the docstring). The state contains no JAX
        # arrays for `record_operation` to entangle with, so the record is an event.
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
        """Fold a new operator into `state`, reusing the analysis where the pattern
        holds.

        Repeated calls with the same operator object are a no-op. When the operator
        shares the state's pattern and an analysis already exists, only the numeric
        factorization is redone. Otherwise the operator is analyzed from scratch.
        """
        if is_factorized_operator(state.factorization, operator):
            # Nothing changed, so this is a no-op.
            return record_unchanged_update(state, operator, state.shape)
        tag = find_sparsity_pattern_tag(operator)
        match state.factorization:
            case SymbolicAnalysisOnly():
                # A symbolic-only state from `init_symbolic` deferred the analysis, so
                # the first update must analyze from scratch regardless of the tag.
                reuse: SymbolicAnalysisReusable | SymbolicAnalysisNotReusable = (
                    SymbolicAnalysisNotReusable("Symbolic-only state")
                )
            case PardisoNumericFactorization():
                reuse = check_symbolic_analysis_reuse(state.sparsity_tag, tag)
            case _:
                assert_never(state.factorization)
        match reuse:
            case SymbolicAnalysisReusable():
                # Same pattern, new values. Refactor against the stored analysis.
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
        # Cannot reuse the analysis, so analyze from scratch. Recorded as a rebuild,
        # with the reason, so the analyze below is attributed to it rather than read as
        # a first init.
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
        # `factor` reuses the analysis stored under the token's id, including the
        # weighted matching, and returns a fresh token for the new values. That matching
        # was tuned for the previous values, so it can be a poor fit for these ones.
        token, iparm = pmj.primitive.factor(
            factorization.token, indptr, indices, values, matrix_type=matrix_type
        )
        # `perturbed_pivots`/`zero_pivot` (iparm[13]/iparm[29]) are used to decide
        # whether the factorization is still usable, or whether it needs to be rebuilt.
        # `reused` is True when the reused matching factored stably, and `reanalyzed`
        # says the fallback rebuilt the analysis for these values. See
        # `_reanalyze_if_unstable` for the concrete logic. A symmetric matrix has no
        # matching to tune, so it is never reanalyzed.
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
                "`Pardiso` can only solve on CPU, because it wraps the CPU-only Intel "
                "oneMKL Pardiso solver.",
            )
            b = b.astype(jnp.float64)
            pmj = import_pardiso_mkl_jax()
            primitive = pmj.primitive
            indptr, indices, values = factorization.csr
            # `solve_stateful` reuses the stored factorization, solving A^T when
            # transposed. The third return value is the RebuildReason: whether the
            # factorization was a cache hit or rebuilt from the token's carried arrays.
            # A rebuild is still correct, only slower, so the profile reports it rather
            # than the solve branching on it. The middle value is the final iparm,
            # already decoded into the `perturbed_pivots`/`zero_pivot` flags the
            # refactor path records.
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
        """Whether `transpose` reuses the factorization. It always does, natively."""
        del state
        return True

    def transpose(
        self, state: PardisoState, options: SolverOptions
    ) -> tuple[PardisoState, SolverOptions]:
        del options
        # `pardiso_mkl_jax` solves against A^T natively with the same factorization, so
        # transposing is pure metadata: flip `transposed`, transpose the packed
        # structures, and swap `shape`. The token carries over unchanged.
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
        # Real-only solver (see the class docstring), so conjugation is a no-op.
        return state, {}

    def assume_full_rank(self) -> bool:
        return True
