"""Contains the `KLU` solver, which calls SuiteSparse KLU through `klujax`.

KLU runs on the CPU in double precision, for real and complex matrices. The solver state
contains tokens for the symbolic analysis and the numeric factorization. `update`
refactorizes with the pivot order from the previous factorization, and factorizes again
if the pivots are unstable.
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
from splineax._operators._coercion import convert_to_sparse_operator
from splineax._operators._sparse_formats import COOArrays, extract_coo_arrays
from splineax._operators._sparsity_pattern_tags import find_sparsity_pattern_tag
from splineax._operators._sparsity_patterns import (
    AlignedTranspose,
    NotTransposed,
    ReorderedTranspose,
    SparsityPatternLike,
    compare_transposed_patterns,
    create_sparsity_pattern_tag,
    read_sparsity_pattern,
)
from splineax._profiling._record import ProfileFields
from splineax._profiling._recording import compute_scope, record_operation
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
from splineax._solvers.direct._refactorization import refactorize_or_factorize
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


def import_klujax() -> ModuleType:
    # The import waits until a `KLU` solve runs. Thus `import splineax` does not load
    # the compiled `klujax` extension.
    import klujax

    return klujax


def _name_rebuild_reason(fields: ProfileFields) -> ProfileFields:
    """Return the `rebuild` field in a record, with the `RebuildReason` name for its
    code.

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
    """Convert `values` to double precision, which `klujax` requires."""
    if is_complex_dtype(values.dtype):
        return values.astype(jnp.complex128)
    return values.astype(jnp.float64)


def _extract_coo(
    operator: AbstractLinearOperator,
) -> tuple[COOArrays, tuple[int, ...]]:
    """Return the `operator` COO arrays and shape, with the values in double precision.

    A tagged `lineax.JacobianLinearOperator` or `lineax.FunctionLinearOperator` is
    materialized as a `BCOO` first.
    """
    (rows, columns, values), shape = extract_coo_arrays(
        convert_to_sparse_operator(operator, "KLU")
    )
    return (rows, columns, _upcast(values)), shape


class KLUNumericFactorization(eqx.Module):
    """The matrix and the numeric factorization that a `KLU` solver state has."""

    operator: AbstractLinearOperator
    """The sparse operator that was factorized. A tagged Lineax operator is stored as
    the sparse operator that it materializes to, so that the state contains only arrays
    and no functions."""
    coo: COOArrays
    """The row indices, the column indices and the matrix values."""
    numeric: NumericToken
    """The token that represents the numeric factorization."""
    packed_structures: PackedStructures
    """The input and output structures that the operator has, for raveling and
    unraveling vectors."""


class KLUState(eqx.Module):
    """The solver state that `KLU` uses.

    A state from `init_symbolic` has only the token that represents the symbolic
    analysis, so a solve needs an `update` with an operator first. A state from `init`
    or `update` also has a `KLUNumericFactorization`.
    """

    factorization: SymbolicAnalysisOnly | KLUNumericFactorization
    """The numeric factorization, or `SymbolicAnalysisOnly` if the state has no matrix
    values."""
    symbol: SymbolToken
    """The token that represents the symbolic analysis."""
    shape: tuple[int, ...] = eqx.field(static=True)
    transposed: bool = eqx.field(static=True, default=False)
    sparsity_tag: object | None = eqx.field(static=True, default=None)
    diagnostics: SolverDiagnostics = eqx.field(default_factory=SolverDiagnostics)
    """Always empty, because KLU reports nothing about its factorization."""

    def track(self, solution: PyTree[Array]) -> "KLUState":
        """Return a copy of the state with a data dependency on `solution`.

        `solution` is a Lineax `Solution` or a pytree of solution values. Each later
        operation that reads the returned state runs after `solution` is computed.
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
        """Free the native symbolic analysis and numeric factorization, after the
        tracked solves."""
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
    # The third return value is a `RebuildReason` for each matrix. It says whether the
    # native factorization was not in the cache, and was created again from the arrays
    # in the token. The profile shows it, but it does not change the choice between a
    # refactorization and a new factorization.
    refreshed, status, rebuild = klujax.refactor_with_status(
        row, col, values, numeric, symbol
    )
    dtype = jnp.complex128 if is_complex_dtype(values.dtype) else jnp.float64
    reciprocal_condition = klujax.rcond(symbol, refreshed, dtype=dtype)

    def factor_fresh() -> NumericToken:
        # Under `jax.vmap`, the symbolic analysis token has a batch dimension if a solve
        # with a batch dimension was tracked onto it. The `factor` batching rule then
        # requires a batch dimension on the values too, and `entangle` adds it. Outside
        # `jax.vmap`, `entangle` has no effect on the values.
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
    """A sparse direct solver that calls SuiteSparse KLU through `klujax`.

    The solver reads the operator in COO format and does not convert it to a dense
    matrix. It is for the sparse operators in this package, `BCOOLinearOperator` and
    `BCSRLinearOperator`.

    `klujax` runs only on the CPU and only in double precision. Values in `float32` or
    `complex64` are converted to `float64` or `complex128`. `import klujax` does not
    enable x64 in JAX, so `jax_enable_x64` must be enabled before a solve. Otherwise
    `klujax` raises an error.

    This solver can only solve with square nonsingular operators.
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
        """Analyze and factorize `operator`, and return the solver state.

        `init` and `update` call this method. Each of them passes the function that
        records its own operation, so a new analysis in `update` is not recorded as an
        `init`.
        """
        del options
        check_square_operator(operator, "KLU")
        sparse = convert_to_sparse_operator(operator, "KLU")
        (row, col, values), shape = _extract_coo(sparse)
        row, col, values = record_boundary((row, col, values))
        klujax = import_klujax()
        # `factor` needs the `SymbolToken` that `analyze` returns, so both run here. The
        # state contains both tokens.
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
        """Return a solver state with the symbolic analysis that was computed from
        `sparsity` and no matrix values.

        `sparsity` is a `BCOO`, `BCSR`, `BCOOLinearOperator`, `BCSRLinearOperator`, a
        sparsity pattern tag, a tagged `lineax.JacobianLinearOperator` or
        `lineax.FunctionLinearOperator`, or an `asdex.ColoredPattern`. A later `update`
        with an operator that has the same sparsity pattern tag uses this analysis. The
        sparsity pattern indices must be concrete, not traced.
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
        """Return `state` updated for `operator`.

        If `operator` is the operator object that `state` has, `state` is returned
        unchanged. If `operator` has the same sparsity pattern tag as `state`, the
        symbolic analysis is kept and the matrix is refactorized. Otherwise `operator`
        is analyzed again.
        """
        if is_factorized_operator(state.factorization, operator):
            # The operator is the operator that the state has, so the state is returned
            # unchanged.
            return record_unchanged_update(state, operator, state.shape)
        tag = find_sparsity_pattern_tag(operator)
        match check_symbolic_analysis_reuse(state.sparsity_tag, tag):
            case SymbolicAnalysisReusable():
                # The sparsity pattern is the same, so the symbolic analysis is kept.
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
        # The analysis cannot be kept, so the operator is analyzed again. The update
        # record has the reason.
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
        # The sparsity pattern tag asserts that the indices are the indices that the
        # symbolic analysis used.
        match state.factorization:
            case SymbolicAnalysisOnly():
                # The state has no numeric factorization, so the matrix is factorized
                # with the symbolic analysis that the state has.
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
                "`KLU` can only solve on CPU, because klujax calls the CPU-only "
                "SuiteSparse KLU library.",
            )
            klujax = import_klujax()
            b = _upcast(b)
            numeric = factorization.numeric
            # The `_with_status` functions also return a `RebuildReason`, which says
            # whether the native factorization was created again from the arrays in the
            # token. The solution is correct in both cases, so the profile shows the
            # reason and the solve does not depend on it.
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
        """Return whether `transpose` keeps the factorization, which is always true for
        `KLU`."""
        del state
        return True

    def transpose(
        self, state: KLUState, options: SolverOptions
    ) -> tuple[KLUState, SolverOptions]:
        del options
        # `tsolve` solves with the transposed factorized matrix, so the factorization is
        # kept. `coo` keeps the factorized matrix arrays, which `tsolve` needs.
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
            # A real matrix is equal to its conjugate.
            return state, {}
        # The conjugate has the same sparsity pattern, so the conjugated values are
        # factorized with the symbolic analysis that the state has.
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
