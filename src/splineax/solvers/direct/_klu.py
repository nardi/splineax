"""The `KLU` solver, which wraps SuiteSparse KLU through `klujax`.

KLU runs on the CPU in double precision, for real and complex matrices. The state
contains the symbolic analysis and the numeric factorization as native handles. `update`
refactorizes with the pivot order of the previous factorization, and factorizes again if
the pivots are unstable.
"""

import dataclasses
from collections.abc import Callable, Mapping
from types import ModuleType
from typing import assert_never

import equinox as eqx
import jax.numpy as jnp
from entangle_jax import entangle
from jaxtyping import Array, Inexact, Integer, PyTree
from klujax import NumericToken, SymbolToken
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
from splineax.operators._sparse_formats import COOArrays, extract_coo_arrays
from splineax.operators._sparsity_pattern_tags import find_sparsity_pattern_tag
from splineax.operators._sparsity_patterns import (
    AlignedTranspose,
    NotTransposed,
    ReorderedTranspose,
    SparsityPatternLike,
    compare_transposed_patterns,
    create_sparsity_pattern_tag,
    read_sparsity_pattern,
)
from splineax.profiling._record import ProfileFields
from splineax.profiling._recording import compute_scope, record_operation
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
from splineax.solvers.direct._refactorization import refactorize_or_factorize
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


def import_klujax() -> ModuleType:
    # The import waits until a `KLU` solve runs. Thus an import of splineax does not
    # load the compiled extension of klujax.
    import klujax

    return klujax


def _name_rebuild_reason(fields: ProfileFields) -> ProfileFields:
    """Return the `rebuild` field of a record with the name of its `RebuildReason`.

    A code that is not in the map below stays an integer in the profile.
    """
    reason = import_klujax().RebuildReason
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


def _upcast(values: Inexact[Array, " nse"]) -> Inexact[Array, " nse"]:
    """Upcast values to the double precision klujax needs, complex or real."""
    if is_complex_dtype(values.dtype):
        return values.astype(jnp.complex128)
    return values.astype(jnp.float64)


def _extract_coo(
    operator: AbstractLinearOperator,
) -> tuple[COOArrays, tuple[int, ...]]:
    """Read an operator's COO triple and shape, upcasting the values.

    A tagged `lineax.JacobianLinearOperator` or `lineax.FunctionLinearOperator` is
    materialized as a `BCOO` first.
    """
    (rows, columns, values), shape = extract_coo_arrays(
        convert_to_sparse_operator(operator, "KLU")
    )
    return (rows, columns, _upcast(values)), shape


class KLUNumericFactorization(eqx.Module):
    """The matrix values and numeric factorization of a solvable KLU state."""

    operator: AbstractLinearOperator
    """The sparse operator of the factorization, so that the state holds only arrays. A
    tagged lineax operator is stored as the sparse matrix it materializes to."""
    coo: COOArrays
    """The extracted (Ai, Aj, Ax) triple."""
    numeric: NumericToken
    """The numeric factorization token."""
    packed_structures: PackedStructures
    """The lineax structure for ravel and unravel."""


class KLUState(eqx.Module):
    """A KLU solver state, carrying its factorization tokens.

    A state from `init_symbolic` holds only the symbolic token, so it is not solvable
    until `update` gives it an operator. After `init` or `update` it also holds a
    `KLUNumericFactorization`, ready to solve.
    """

    factorization: SymbolicAnalysisOnly | KLUNumericFactorization
    """The numeric factorization, or `SymbolicAnalysisOnly` before any values are
    known."""
    symbol: SymbolToken
    """The symbolic analysis token, always present."""
    shape: tuple[int, ...] = eqx.field(static=True)
    transposed: bool = eqx.field(static=True, default=False)
    sparsity_tag: object | None = eqx.field(static=True, default=None)
    diagnostics: SolverDiagnostics = eqx.field(default_factory=SolverDiagnostics)
    """Always empty, since KLU reports nothing about its factorization."""

    def track(self, solution: PyTree[Array]) -> "KLUState":
        """Return a copy of the state dependent on `solution`.

        Accepts the lineax `Solution` or a bare value pytree. The state becomes
        dependent on the solution values, so that further operations on it will be
        ordered after this call.
        """
        witness = create_solution_witness(solution)
        symbol = add_solution_dependency(self.symbol, witness)
        factorization = self.factorization
        match factorization:
            case SymbolicAnalysisOnly():
                pass
            case KLUNumericFactorization():
                numeric = add_solution_dependency(factorization.numeric, witness)
                factorization = dataclasses.replace(factorization, numeric=numeric)
            case _:
                assert_never(factorization)
        return dataclasses.replace(self, factorization=factorization, symbol=symbol)

    def release(self) -> None:
        """Free the cache slots this state owns, ordered after any tracked solves."""
        klujax = import_klujax()
        factorization, symbol = record_operation(
            (self.factorization, self.symbol), "release"
        )
        match factorization:
            case SymbolicAnalysisOnly():
                pass
            case KLUNumericFactorization():
                numeric, symbol = record_operation(
                    (factorization.numeric, symbol), "free_numeric", "KLU"
                )
                klujax.free_numeric(numeric)
            case _:
                assert_never(factorization)
        symbol = record_operation(symbol, "free_symbolic", "KLU")
        klujax.free_symbolic(symbol)


def _refactor_or_factor(
    klujax: ModuleType,
    row: Integer[Array, " nse"],
    col: Integer[Array, " nse"],
    values: Inexact[Array, " nse"],
    symbol: SymbolToken,
    numeric: NumericToken,
) -> NumericToken:
    """Refactorize with the previous pivots, or factorize again if they are unstable.

    `refactor_with_status` catches a failure without an exception, and `rcond` catches
    pivots that leave `U` close to singular. See `refactorize_or_factorize`.
    """
    # The third return value is the RebuildReason per left-hand side: it says whether
    # the numeric handle was rebuilt from the token's carried arrays rather than reused
    # from the cache. It does not change the reuse decision, but the profile reports it.
    refreshed, status, rebuild = klujax.refactor_with_status(
        row, col, values, numeric, symbol
    )
    dtype = jnp.complex128 if is_complex_dtype(values.dtype) else jnp.float64
    reciprocal_condition = klujax.rcond(symbol, refreshed, dtype=dtype)

    def factor_fresh() -> NumericToken:
        # The symbol is batched when a solve it is ordered after is. The batching rule
        # of `factor` then needs the values batched too, and entangling them carries the
        # batch axis over. Outside `vmap` this changes nothing.
        return klujax.factor(row, col, entangle(values, symbol), symbol)

    return refactorize_or_factorize(
        refreshed,
        reciprocal_condition,
        factor_fresh,
        record_operation,
        "refactor",
        "KLU",
        refactorization_succeeded=status == klujax.KLUStatus.OK,
        dynamic={"rebuild": rebuild},
        convert_dynamic_fields=_name_rebuild_reason,
    )


class KLU(AbstractLinearSolver[KLUState]):
    """Sparse direct solver wrapping the `klujax` (SuiteSparse KLU) library.

    This solver keeps the operator in its native sparse (COO) storage rather than
    densifying it, and so is intended for use with the sparse operators in this package
    (`BCOOLinearOperator` and `BCSRLinearOperator`).

    `klujax` is **CPU and double-precision only**: `float32`/`complex64` inputs are
    upcast to `float64`/`complex128`. It does not enable JAX's x64 mode or force the CPU
    platform on import, so `jax_enable_x64` must already be on before this solver runs.
    `klujax` raises a clear error otherwise.

    This solver can only handle square nonsingular operators.
    """

    def init(
        self, operator: AbstractLinearOperator, options: SolverOptions = {}
    ) -> KLUState:
        return self._analyze_and_factor(
            operator,
            options,
            lambda coordinates: record_init(coordinates, operator),
        )

    def _analyze_and_factor(
        self,
        operator: AbstractLinearOperator,
        options: SolverOptions,
        record_boundary: Callable[[COOArrays], COOArrays],
    ) -> KLUState:
        """Analyze and factor `operator` into a ready-to-solve state.

        Shared by `init` and by `update`'s rebuild path. Each of them passes the
        function that records its own generic operation, so the profile records the
        analyze and factor without a second `init` boundary when a changed pattern
        forces a rebuild.
        """
        del options
        check_square_operator(operator, "KLU")
        sparse = convert_to_sparse_operator(operator, "KLU")
        (row, col, values), shape = _extract_coo(sparse)
        row, col, values = record_boundary((row, col, values))
        klujax = import_klujax()
        # This analyzes and factorizes right away, so the state is ready to solve and
        # reusable across right-hand sides. `factor` needs the real `SymbolToken`, which
        # `analyze` returns and the state then carries.
        row, col = record_operation((row, col), "analyze", "KLU")
        symbol = klujax.analyze(row, col, shape[1])
        row, col, values, symbol = record_operation(
            (row, col, values, symbol), "factor", "KLU"
        )
        numeric = klujax.factor(row, col, values, symbol)
        return KLUState(
            KLUNumericFactorization(
                sparse, (row, col, values), numeric, pack_structures(operator)
            ),
            symbol,
            shape,
            False,
            find_sparsity_pattern_tag(operator),
        )

    def init_symbolic(
        self, sparsity: SparsityPatternLike, options: SolverOptions = {}
    ) -> KLUState:
        """Analyze a sparsity pattern into a symbolic-only state, no values yet.

        Accepts a `BCOO`, `BCSR`, `BCOOLinearOperator`, `BCSRLinearOperator`, a
        sparsity-pattern tag, a tagged `lineax.JacobianLinearOperator` or
        `lineax.FunctionLinearOperator`, or an `asdex.ColoredPattern`. `update`
        then folds in an operator sharing the pattern and reuses this analysis. The
        pattern must be concrete here, not a traced value.
        """
        del options
        coordinates = read_sparsity_pattern(sparsity, "KLU")
        row, col, shape = coordinates.rows, coordinates.columns, coordinates.shape
        check_square_sparsity_pattern(shape, "KLU")
        row, col = record_operation(
            (row, col),
            "init_symbolic",
            inputs=lambda: collect_profile_inputs(
                sparsity, create_sparsity_pattern_tag(sparsity), shape
            ),
        )
        row, col = record_operation((row, col), "analyze", "KLU")
        symbol = import_klujax().analyze(row, col, shape[1])
        return KLUState(
            SymbolicAnalysisOnly(),
            symbol,
            shape,
            False,
            create_sparsity_pattern_tag(sparsity),
        )

    def update_and_compute(
        self,
        state: KLUState,
        operator: AbstractLinearOperator,
        vector: PyTree[Array],
        options: SolverOptions,
    ) -> tuple[PyTree[Array], RESULTS, SolveStatistics, KLUState]:
        """Update `state` for `operator`, then solve. See `update_then_compute`."""
        return update_then_compute(self, state, operator, vector, options)

    def update(
        self,
        state: KLUState,
        operator: AbstractLinearOperator,
        options: SolverOptions = {},
    ) -> KLUState:
        """Fold a new operator into `state`, reusing the analysis where the pattern
        holds.

        Repeated calls with the same operator object are a no-op. When the operator
        shares the state's sparsity tag, the symbolic analysis is reused and only the
        numeric factorization is redone. Otherwise the operator is analyzed from
        scratch.
        """
        if is_factorized_operator(state.factorization, operator):
            # Nothing changed, so this is a no-op.
            return record_unchanged_update(state, operator, state.shape)
        tag = find_sparsity_pattern_tag(operator)
        match check_symbolic_analysis_reuse(state.sparsity_tag, tag):
            case SymbolicAnalysisReusable():
                # Same pattern, new values. Reuse the symbolic analysis.
                state = record_reused_update(state, operator, tag, state.shape)
                return self._refactor(state, operator, tag, options)
            case SymbolicAnalysisNotReusable(reason=reason):
                pass
            case unmatched:
                assert_never(unmatched)
        match compare_transposed_patterns(state.sparsity_tag, tag):
            case AlignedTranspose() | ReorderedTranspose() as transpose:
                return update_state_for_transposed_operator(
                    self, state, operator, tag, transpose, options, "KLU"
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
            options,
            lambda coordinates: record_rebuilt_update(
                coordinates, operator, tag, state.shape, reason
            ),
        )

    def _refactor(
        self,
        state: KLUState,
        operator: AbstractLinearOperator,
        tag: object,
        options: SolverOptions,
    ) -> KLUState:
        del options
        sparse = convert_to_sparse_operator(operator, "KLU")
        (row, col, values), shape = _extract_coo(sparse)
        klujax = import_klujax()
        # Reuse the stored symbolic analysis. The tag asserts the indices match the ones
        # `symbol` was analyzed with.
        match state.factorization:
            case SymbolicAnalysisOnly():
                # No previous numeric factorization to reuse, so build one against the
                # reused analysis.
                row, col, values, symbol = record_operation(
                    (row, col, values, state.symbol),
                    "factor",
                    "KLU",
                    outputs={"reason": "No prior factorization"},
                )
                numeric = klujax.factor(row, col, values, symbol)
            case KLUNumericFactorization(numeric=previous_numeric):
                numeric = _refactor_or_factor(
                    klujax, row, col, values, state.symbol, previous_numeric
                )
            case _:
                assert_never(state.factorization)
        return KLUState(
            KLUNumericFactorization(
                sparse, (row, col, values), numeric, pack_structures(operator)
            ),
            state.symbol,
            shape,
            False,
            tag,
        )

    def compute(
        self,
        state: KLUState,
        vector: PyTree[Array],
        options: SolverOptions,
    ) -> tuple[PyTree[Array], RESULTS, SolveStatistics]:
        del options
        factorization = check_numeric_factorization(state.factorization, "KLU")
        with compute_scope(vector, after=state) as vector:
            row, col, values = factorization.coo
            b = ravel_vector(vector, factorization.packed_structures)
            row, col, values, b = ensure_device_platform(
                (row, col, values, b),
                "cpu",
                "`KLU` can only solve on CPU, because klujax wraps the CPU-only "
                "SuiteSparse KLU library.",
            )
            klujax = import_klujax()
            b = _upcast(b)
            numeric = factorization.numeric
            # The `_with_status` variants also report the RebuildReason per numeric
            # handle: whether the resident factorization was reused or rebuilt from the
            # token's carried arrays. A rebuild is still correct, only slower, so the
            # profile reports it rather than the solve branching on it.
            if state.transposed:
                operation, solve = (
                    "tsolve_with_numeric",
                    klujax.tsolve_with_numeric_with_status,
                )
            else:
                operation, solve = (
                    "solve_with_numeric",
                    klujax.solve_with_numeric_with_status,
                )
            x, rebuild = solve(numeric, b, state.symbol)
            x = record_operation(
                x,
                operation,
                "KLU",
                dynamic={"rebuild": rebuild},
                outputs=_name_rebuild_reason,
            )
            solution = unravel_solution(x, factorization.packed_structures)
            return solution, RESULTS.successful, {"diagnostics": state.diagnostics}

    def transposes_cheaply(self, state: KLUState) -> bool:
        """Whether `transpose` reuses the factorization. It always does, through
        `tsolve`."""
        del state
        return True

    def transpose(
        self, state: KLUState, options: SolverOptions
    ) -> tuple[KLUState, SolverOptions]:
        del options
        # Reuse the factorization unchanged and let `tsolve` handle the transposed
        # direction. `coo` stays A's own arrays, which `tsolve` needs.
        factorization = state.factorization
        match factorization:
            case SymbolicAnalysisOnly():
                pass
            case KLUNumericFactorization():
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
        self, state: KLUState, options: SolverOptions
    ) -> tuple[KLUState, SolverOptions]:
        del options
        factorization = state.factorization
        match factorization:
            case SymbolicAnalysisOnly():
                return state, {}
            case KLUNumericFactorization():
                pass
            case _:
                assert_never(factorization)
        row, col, values = factorization.coo
        if not is_complex_dtype(values.dtype):
            # Real values, so conj is a no-op.
            return state, {}
        # Complex: conjugate the values and factor again, with the symbolic analysis,
        # because the sparsity is unchanged.
        row, col, conjugated, symbol = record_operation(
            (row, col, values.conj(), state.symbol),
            "factor",
            "KLU",
            outputs={"reason": "Conjugated values"},
        )
        numeric = import_klujax().factor(row, col, conjugated, symbol)
        conjugated_factorization = dataclasses.replace(
            factorization, coo=(row, col, conjugated), numeric=numeric
        )
        return dataclasses.replace(state, factorization=conjugated_factorization), {}

    def assume_full_rank(self) -> bool:
        return True


KLU.__init__.__doc__ = """**Arguments:**

Nothing.
"""
