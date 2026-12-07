from collections.abc import Callable
from typing import Any, TypeVar

import equinox as eqx
import equinox.internal as eqxi
import jax
import jax.numpy as jnp
import numpy as np
from entangle_jax import entangle
from jax.experimental.sparse import BCOO, BCSR
from jaxtyping import Array, Inexact, Integer, PyTree
from klujax import NumericToken, SymbolToken
from lineax import AbstractLinearOperator
from lineax._solution import RESULTS, Solution
from lineax._solve import AbstractLinearSolver
from lineax._solver.misc import (
    PackedStructures,
    pack_structures,
    ravel_vector,
    transpose_packed_structures,
    unravel_solution,
)

from splineax.operators._bcoo import BCOOLinearOperator
from splineax.operators._bcsr import BCSRLinearOperator
from splineax.profiling._recording import compute_scope, record_operation
from splineax.solvers._diagnostics import SolverDiagnostics
from splineax.solvers._linear_solve import (
    _Sparsity,
    operator_pattern_tag,
    pattern_coordinates,
    profile_inputs,
    sparse_operator,
    sparsity_pattern_tag,
    sparsity_reuse_block,
    update_for_transposed_pattern,
    update_then_compute,
)

# `Ai` (row indices), `Aj` (column indices), `Ax` (values): the matrix in COO form.
_COO = tuple[Integer[Array, " a"], Integer[Array, " b"], Inexact[Array, " nse"]]

COMPLEX_DTYPES = (
    np.complex64,
    np.complex128,
    jnp.complex64,
    jnp.complex128,
)


def _klujax():
    # Lazy import: deferred until a KLU solve actually runs, so importing splineax never
    # pays for loading klujax's compiled extension unless the solver is used.
    import klujax

    return klujax


def _upcast(values: Array) -> Array:
    """Upcast values to the double precision klujax needs, complex or real."""
    if values.dtype in COMPLEX_DTYPES:
        return values.astype(jnp.complex128)
    return values.astype(jnp.float64)


def _extract_coo(
    operator: AbstractLinearOperator,
) -> tuple[Array, Array, Array, tuple[int, ...]]:
    """Read an operator's COO triple and shape, upcasting the values.

    A tagged `lineax.JacobianLinearOperator` or `lineax.FunctionLinearOperator` is
    materialised as a `BCOO` first.
    """
    match sparse_operator(operator, "KLU"):
        case BCSRLinearOperator(matrix=BCSR() as matrix):
            bcoo = matrix.to_bcoo()
        case BCOOLinearOperator(matrix=BCOO() as matrix):
            bcoo = matrix
    row = bcoo.indices[:, 0].astype(jnp.int32)
    col = bcoo.indices[:, 1].astype(jnp.int32)
    # Stop gradients on the values before they reach `analyze`/`factor`, which have no
    # differentiation rule. The gradient with respect to the matrix flows through the
    # operator lineax carries, not through the factorization, which is a constant.
    values = _upcast(jax.lax.stop_gradient(bcoo.data))
    return row, col, values, bcoo.shape


def _extract_pattern(sparsity: _Sparsity) -> tuple[Array, Array, tuple[int, ...]]:
    """Read a sparsity pattern's COO indices and shape, without any values."""
    coordinates = pattern_coordinates(sparsity, "KLU")
    return coordinates.rows, coordinates.columns, coordinates.shape


class _KLUState(eqx.Module):
    """A KLU solver state, carrying its factorization tokens.

    The state has three shapes. Straight from `init_symbolic` it holds only the symbolic
    token, with no values yet, so it is not solvable until `update` gives it an operator.
    After `init` or `update` it also holds the values and a numeric token, ready to solve.
    """

    operator: AbstractLinearOperator | None
    """The sparse operator this state was built on, so that the state holds only arrays. A
    tagged lineax operator is stored as the sparse matrix it materialises to. Compared by
    identity in `update`."""
    coo: _COO | None
    """The extracted (Ai, Aj, Ax) triple, or None for a symbolic-only state."""
    symbol: SymbolToken
    """The symbolic analysis token, always present."""
    numeric: NumericToken | None
    """The numeric factorization token, None before any values are known."""
    packed_structures: PackedStructures | None
    """The lineax structure for ravel and unravel, None for a symbolic-only state."""
    shape: tuple[int, ...] = eqx.field(static=True)
    transposed: bool = eqx.field(static=True, default=False)
    sparsity_tag: object | None = eqx.field(static=True, default=None)
    diagnostics: SolverDiagnostics = eqx.field(default_factory=SolverDiagnostics)
    """Always empty, since KLU reports nothing about its factorization."""

    def track(self, solution: Any) -> "_KLUState":
        """Return a copy of the state dependent on `solution`.

        Accepts the lineax `Solution` or a bare value pytree. The state becomes dependent
        on the solution values, so that further operations on it will be ordered after
        this call.
        """
        value = solution.value if isinstance(solution, Solution) else solution
        value = record_operation(value, "track")
        # The witness only establishes an execution-order dependency, so stop its
        # gradient: a tracked state must stay usable inside `grad` of the solve.
        witness = jax.lax.stop_gradient(value)
        counted = self.symbol.n_dependent_solutions + jnp.int32(1)
        symbol = eqx.tree_at(
            lambda token: token.n_dependent_solutions, self.symbol, counted
        )
        symbol = entangle(symbol, witness)
        numeric = None
        if self.numeric is not None:
            counted = self.numeric.n_dependent_solutions + jnp.int32(1)
            numeric = eqx.tree_at(
                lambda token: token.n_dependent_solutions, self.numeric, counted
            )
            numeric = entangle(numeric, witness)
        return _KLUState(
            self.operator,
            self.coo,
            symbol,
            numeric,
            self.packed_structures,
            self.shape,
            self.transposed,
            self.sparsity_tag,
        )

    def release(self) -> None:
        """Free the cache slots this state owns, ordered after any tracked solves."""
        klujax = _klujax()
        numeric, symbol = record_operation((self.numeric, self.symbol), "release")
        if numeric is not None:
            numeric, symbol = record_operation((numeric, symbol), "free_numeric", "KLU")
            klujax.free_numeric(numeric)
        symbol = record_operation(symbol, "free_symbolic", "KLU")
        klujax.free_symbolic(symbol)


T = TypeVar("T")


def _ensure_cpu(args: T) -> T:
    """Return `args` unchanged, raising if the current platform is not CPU.

    Uses `jax.lax.platform_dependent` to produce a traced boolean and `equinox.error_if`
    to raise.
    """
    on_cpu = jax.lax.platform_dependent(
        args,
        default=lambda _: jnp.bool_(False),
        cpu=lambda _: jnp.bool_(True),
    )
    return eqx.error_if(
        args,
        ~on_cpu,
        "`KLU` can only solve on CPU; klujax wraps the CPU-only SuiteSparse KLU library.",
    )


_REFACTOR_RCOND_FLOOR = 1e-8
"""Reciprocal condition estimate below which a reused factorization is refreshed.

`klujax.rcond` returns `min|Uii| / max|Uii|`, the ratio of the smallest to
largest diagonal entry of `U` (`klu_rcond`). It is a cheap lower bound on the
reciprocal condition number of `U`. `refactor` keeps the pivots the previous
`factor` chose, so shifted values can leave `U` badly scaled, which shows up as
a small ratio here. The floor is roughly the square root of double-precision
machine epsilon. A solve loses about `-log10(rcond)` decimal digits, so `1e-8`
means about 8/16 digits for a double-precision solve are meaningful. Below this
rcond value we factor afresh, which is always correct, just slower.

The estimate only reads the diagonal of `U`, so it can miss growth in the
off-diagonal entries, and an ill-conditioned matrix gives a large residual even
from a fresh factor. This floor is a conservative guard against reused-pivot
degradation, not a residual guarantee. A caller that needs a tight residual
should check it rather than rely on this floor alone."""


def _reuse_or_refresh_numeric(
    klujax: Any,
    row: Array,
    col: Array,
    values: Array,
    symbol: SymbolToken,
    numeric: NumericToken,
) -> NumericToken:
    """Refactor reusing the previous pivot order, falling back to a fresh factor.

    `refactor` is cheaper than `factor` because it reuses the pivots the last
    factorization chose, but those pivots can be a poor fit for new values.
    `refactor_with_status` catches an outright failure without raising, and `rcond` catches
    pivots that survived but left `U` close to singular (see `_REFACTOR_RCOND_FLOOR`). On
    either, `factor` from the symbolic analysis instead. Falling back is always correct,
    only slower.
    """
    # The third return value is the RebuildReason per left-hand side: it says whether the
    # numeric handle was rebuilt from the token's carried arrays rather than reused from
    # the cache. It does not change the reuse decision, but the profile reports it.
    refreshed, status, rebuild = klujax.refactor_with_status(
        row, col, values, numeric, symbol
    )
    dtype = jnp.complex128 if values.dtype in COMPLEX_DTYPES else jnp.float64
    reciprocal_condition = klujax.rcond(symbol, refreshed, dtype=dtype)
    # Under `vmap` the status and condition are batched. Reducing the predicate across the
    # batch dimension keeps the `cond` below a real branch, since a batched predicate
    # would turn it into a select that runs `factor_fresh` at every index. One unstable
    # index sends the whole batch to a fresh factor, which is correct and no slower than
    # that select.
    reuse_is_safe = eqxi.unvmap_all(
        jnp.all(status == klujax.KLUStatus.OK)
        & jnp.all(reciprocal_condition > _REFACTOR_RCOND_FLOOR)
    )
    floor = _REFACTOR_RCOND_FLOOR

    def reuse() -> NumericToken:
        return refreshed

    def factor_fresh() -> NumericToken:
        # The symbol is batched when a solve it is ordered after is. The batching rule of
        # `factor` then needs the values batched too, and entangling them carries the
        # batch axis over. Outside `vmap` this changes nothing.
        return klujax.factor(row, col, entangle(values, symbol), symbol)

    # Under `vmap` the cond becomes a select that runs both branches, so a record inside a
    # branch would fire for both. The flag of the chosen branch is a dynamic value of one
    # record outside the cond, and the host callback picks the reason below.
    chosen = jax.lax.cond(reuse_is_safe, reuse, factor_fresh)
    return record_operation(
        chosen,
        "refactor",
        "KLU",
        dynamic={
            "reused": reuse_is_safe,
            "rcond": reciprocal_condition,
            "rebuild": rebuild,
        },
        outputs=lambda values: {
            "reason": (
                f"Pivots stable: no error and rcond > {floor:g}"
                if values["reused"]
                else f"Pivots unstable: error or rcond <= {floor:g}, factored fresh"
            )
        },
    )


class KLU(AbstractLinearSolver[_KLUState]):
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
        self, operator: AbstractLinearOperator, options: dict[str, Any] = {}
    ) -> _KLUState:
        return self._analyze_and_factor(
            operator,
            options,
            lambda coordinates: record_operation(
                coordinates,
                "init",
                inputs=lambda: profile_inputs(
                    operator,
                    operator_pattern_tag(operator),
                    (operator.out_size(), operator.in_size()),
                ),
            ),
        )

    def _analyze_and_factor(
        self,
        operator: AbstractLinearOperator,
        options: dict[str, Any],
        record_boundary: Callable[[_COO], _COO],
    ) -> _KLUState:
        """Analyze and factor `operator` into a ready-to-solve state.

        Shared by `init` and by `update`'s rebuild path. Each of them passes the function
        that records its own generic operation, so the profile records the analyze and
        factor without a second `init` boundary when a changed pattern forces a rebuild.
        """
        del options
        if operator.in_size() != operator.out_size():
            raise ValueError(
                "`KLU` may only be used for linear solves with square matrices"
            )
        sparse = sparse_operator(operator, "KLU")
        row, col, values, shape = _extract_coo(sparse)
        row, col, values = record_boundary((row, col, values))
        klujax = _klujax()
        # This analyzes and factorizes right away, so the state is ready to solve and
        # reusable across right-hand sides. `factor` needs the real `SymbolToken`, which
        # `analyze` returns and the state then carries.
        row, col = record_operation((row, col), "analyze", "KLU")
        symbol = klujax.analyze(row, col, shape[1])
        row, col, values, symbol = record_operation(
            (row, col, values, symbol), "factor", "KLU"
        )
        numeric = klujax.factor(row, col, values, symbol)
        return _KLUState(
            sparse,
            (row, col, values),
            symbol,
            numeric,
            pack_structures(operator),
            shape,
            False,
            operator_pattern_tag(operator),
        )

    def init_symbolic(
        self, sparsity: _Sparsity, options: dict[str, Any] = {}
    ) -> _KLUState:
        """Analyze a sparsity pattern into a symbolic-only state, no values yet.

        Accepts a `BCOO`, `BCSR`, `BCOOLinearOperator`, `BCSRLinearOperator`, a
        sparsity-pattern tag, a tagged `lineax.JacobianLinearOperator` or
        `lineax.FunctionLinearOperator`, or an `asdex.ColoredPattern`. `update`
        then folds in an operator sharing the pattern and reuses this analysis. The
        pattern must be concrete here, not a traced value.
        """
        del options
        row, col, shape = _extract_pattern(sparsity)
        if shape[0] != shape[1]:
            raise ValueError(
                f"`KLU.init_symbolic` requires a square matrix; got shape {shape}."
            )
        row, col = record_operation(
            (row, col),
            "init_symbolic",
            inputs=lambda: profile_inputs(
                sparsity, sparsity_pattern_tag(sparsity), shape
            ),
        )
        row, col = record_operation((row, col), "analyze", "KLU")
        symbol = _klujax().analyze(row, col, shape[1])
        return _KLUState(
            None,
            None,
            symbol,
            None,
            None,
            shape,
            False,
            sparsity_pattern_tag(sparsity),
        )

    def update_and_compute(
        self,
        state: _KLUState,
        operator: AbstractLinearOperator,
        vector: PyTree[Array],
        options: dict[str, Any],
    ) -> tuple[PyTree[Array], RESULTS, dict[str, Any], _KLUState]:
        """Update `state` for `operator`, then solve. See `update_then_compute`."""
        return update_then_compute(self, state, operator, vector, options)

    def update(
        self,
        state: _KLUState,
        operator: AbstractLinearOperator,
        options: dict[str, Any] = {},
    ) -> _KLUState:
        """Fold a new operator into `state`, reusing the analysis where the pattern holds.

        Repeated calls with the same operator object are a no-op. When the operator shares
        the state's sparsity tag, the symbolic analysis is reused and only the numeric
        factorization is redone. Otherwise the operator is analyzed from scratch.
        """
        if operator is state.operator:
            # Nothing changed, so this is a no-op.
            return record_operation(
                state,
                "update",
                inputs=lambda: profile_inputs(
                    operator, operator_pattern_tag(operator), state.shape
                ),
                outputs={"outcome": "noop", "reason": "Same operator"},
            )
        tag = operator_pattern_tag(operator)
        reuse_block = sparsity_reuse_block(state.sparsity_tag, tag)
        if reuse_block is not None:
            transposed_state = update_for_transposed_pattern(
                self, state, operator, tag, options, "KLU"
            )
            if transposed_state is not None:
                return transposed_state
        if reuse_block is None:
            # Same pattern, new values. Reuse the symbolic analysis.
            state = record_operation(
                state,
                "update",
                inputs=lambda: profile_inputs(operator, tag, state.shape),
                outputs={"outcome": "reused", "reason": "Identical sparsity tag"},
            )
            return self._refactor(state, operator, tag, options)
        # Cannot reuse the analysis, so analyze from scratch. Recorded as a rebuild, with the
        # reason, so the analyze below is attributed to it rather than read as a first init.
        return self._analyze_and_factor(
            operator,
            options,
            lambda coordinates: record_operation(
                coordinates,
                "update",
                inputs=lambda: profile_inputs(operator, tag, state.shape),
                outputs={"outcome": "rebuilt", "reason": reuse_block},
            ),
        )

    def _refactor(
        self,
        state: _KLUState,
        operator: AbstractLinearOperator,
        tag: object,
        options: dict[str, Any],
    ) -> _KLUState:
        del options
        sparse = sparse_operator(operator, "KLU")
        row, col, values, shape = _extract_coo(sparse)
        klujax = _klujax()
        # Reuse the stored symbolic analysis. The tag asserts the indices match the ones
        # `symbol` was analyzed with.
        if state.numeric is None:
            # No previous numeric factorization to reuse (a symbolic-only state from
            # `init_symbolic`), so build one fresh against the reused analysis.
            row, col, values, symbol = record_operation(
                (row, col, values, state.symbol),
                "factor",
                "KLU",
                outputs={"reason": "No prior factorization"},
            )
            numeric = klujax.factor(row, col, values, symbol)
        else:
            numeric = _reuse_or_refresh_numeric(
                klujax, row, col, values, state.symbol, state.numeric
            )
        return _KLUState(
            sparse,
            (row, col, values),
            state.symbol,
            numeric,
            pack_structures(operator),
            shape,
            False,
            tag,
        )

    def compute(
        self,
        state: _KLUState,
        vector: PyTree[Array],
        options: dict[str, Any],
    ) -> tuple[PyTree[Array], RESULTS, dict[str, Any]]:
        del options
        if state.coo is None or state.packed_structures is None:
            raise ValueError(
                "`KLU` cannot solve with a symbolic-only state; call `update` with an "
                "operator first."
            )
        with compute_scope(vector, after=state) as vector:
            row, col, values = state.coo
            b = ravel_vector(vector, state.packed_structures)
            row, col, values, b = _ensure_cpu((row, col, values, b))
            klujax = _klujax()
            b = _upcast(b)
            # A symbolic-only tier is possible if `update` reused an analysis but the numeric
            # token was dropped, so factor here as a fallback. Normally `numeric` is present.
            numeric = state.numeric
            if numeric is None:
                row, col, values, symbol = record_operation(
                    (row, col, values, state.symbol),
                    "factor",
                    "KLU",
                    outputs={"reason": "No prior factorization"},
                )
                numeric = klujax.factor(row, col, values, symbol)
            # The `_with_status` variants also report the RebuildReason per numeric handle:
            # whether the resident factorization was reused or rebuilt from the token's
            # carried arrays. A rebuild is still correct, only slower, so the profile reports
            # it rather than the solve branching on it.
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
            x = record_operation(x, operation, "KLU", dynamic={"rebuild": rebuild})
            solution = unravel_solution(x, state.packed_structures)
            return solution, RESULTS.successful, {"diagnostics": state.diagnostics}

    def transposes_cheaply(self, state: _KLUState) -> bool:
        """Whether `transpose` reuses the factorization. It always does, through `tsolve`."""
        del state
        return True

    def transpose(
        self, state: _KLUState, options: dict[str, Any]
    ) -> tuple[_KLUState, dict[str, Any]]:
        del options
        # Reuse the factorization unchanged and let `tsolve` handle the transposed
        # direction. `coo` stays A's own arrays, which `tsolve` needs.
        transposed_state = _KLUState(
            state.operator,
            state.coo,
            state.symbol,
            state.numeric,
            transpose_packed_structures(state.packed_structures)
            if state.packed_structures is not None
            else None,
            state.shape[::-1],
            not state.transposed,
            state.sparsity_tag,
        )
        return transposed_state, {}

    def conj(
        self, state: _KLUState, options: dict[str, Any]
    ) -> tuple[_KLUState, dict[str, Any]]:
        del options
        if state.coo is None:
            return state, {}
        row, col, values = state.coo
        if values.dtype not in COMPLEX_DTYPES:
            # Real values, so conj is a no-op.
            return state, {}
        # Complex: conjugate the values and refactor, reusing the symbolic analysis since
        # the sparsity is unchanged.
        conjugated = values.conj()
        numeric = None
        if state.numeric is not None:
            row, col, conjugated, symbol = record_operation(
                (row, col, conjugated, state.symbol),
                "factor",
                "KLU",
                outputs={"reason": "Conjugated values"},
            )
            numeric = _klujax().factor(row, col, conjugated, symbol)
        conjugated_state = _KLUState(
            state.operator,
            (row, col, conjugated),
            state.symbol,
            numeric,
            state.packed_structures,
            state.shape,
            state.transposed,
            state.sparsity_tag,
        )
        return conjugated_state, {}

    def assume_full_rank(self) -> bool:
        return True


KLU.__init__.__doc__ = """**Arguments:**

Nothing.
"""
