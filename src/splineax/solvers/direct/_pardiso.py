import functools
import importlib.util
from collections.abc import Callable
from typing import Any, NamedTuple

import equinox as eqx
import equinox.internal as eqxi
import jax
import jax.numpy as jnp
import lineax as lx
import numpy as np
from entangle_jax import entangle
from jax.experimental.sparse import BCOO, BCSR
from jaxtyping import Array, Inexact, Integer, PyTree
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
from splineax.operators._sparsity_pattern_tags import _ContentPatternTag
from splineax.profiling._recording import (
    EventRecord,
    compute_scope,
    record_event,
    record_operation,
)
from splineax.solvers._diagnostics import SolverDiagnostics
from splineax.solvers._linear_solve import (
    _Sparsity,
    operator_pattern_tag,
    profile_inputs,
    sparse_indices_sorted,
    sparse_operator,
    sparsity_pattern_tag,
    sparsity_reuse_block,
    update_for_transposed_pattern,
    update_then_compute,
    warn_if_unsorted,
)
from splineax.solvers.direct._klu import COMPLEX_DTYPES, _extract_pattern

# `indptr`, `indices`, `values`: the matrix in CSR form.
_CSR = tuple[Integer[Array, " n+1"], Integer[Array, " nse"], Inexact[Array, " nse"]]


def _pardiso_available() -> bool:
    """Whether `pardiso_mkl_jax` is importable, without actually importing it.

    Checked with `importlib.util.find_spec` (no execution) rather than a real import.
    That way, probing availability from `Pardiso.__init__` and `AutoSparseLinearSolver`
    never pays for `pardiso_mkl_jax`'s import-time MKL runtime load. Unlike `klujax`,
    `pardiso-mkl-jax` is an optional dependency, so this check is what makes `Pardiso`
    unconstructible, and `AutoSparseLinearSolver` fall back to `KLU`, when it is missing.
    """
    return importlib.util.find_spec("pardiso_mkl_jax") is not None


def _pardiso_mkl_jax():
    # Lazy import: deferred until a Pardiso solve actually runs. Importing splineax, or
    # even constructing a `Pardiso`, never loads the MKL runtime unless the solver is
    # used (mirrors `_klu.py`'s `_klujax()`).
    import pardiso_mkl_jax

    return pardiso_mkl_jax


T = Any


def _ensure_cpu(args: T) -> T:
    """Return `args` unchanged, raising if the current platform is not CPU.

    A local copy of `_klu.py`'s helper of the same name, with a Pardiso-specific message:
    the two solvers wrap different CPU-only native libraries.
    """
    on_cpu = jax.lax.platform_dependent(
        args,
        default=lambda _: jnp.bool_(False),
        cpu=lambda _: jnp.bool_(True),
    )
    return eqx.error_if(
        args,
        ~on_cpu,
        "`Pardiso` can only solve on CPU; it wraps the CPU-only Intel oneMKL Pardiso "
        "solver.",
    )


def _reject_complex(dtype: jnp.dtype) -> None:
    """Raise if `dtype` is complex, since `pardiso_mkl_jax` is real-only."""
    if dtype in COMPLEX_DTYPES:
        raise TypeError(
            "`Pardiso` only supports real-valued matrices; `pardiso_mkl_jax` does "
            f"not support complex matrix types yet. Got dtype {dtype}."
        )


def _extract_csr(
    operator: AbstractLinearOperator,
) -> tuple[Array, Array, Array, tuple[int, ...]]:
    """Read an operator as a sorted CSR triple with int32 indices and float64 values.

    A tagged `lineax.JacobianLinearOperator` or `lineax.FunctionLinearOperator` is
    materialised as a `BCOO` first. An operator tagged `sparse_indices_sorted` asserts
    its indices need no sort.
    """
    operator = sparse_operator(operator, "Pardiso")
    sorted_asserted = sparse_indices_sorted in operator.tags
    match operator:
        case BCSRLinearOperator(matrix=BCSR() as matrix):
            _reject_complex(matrix.dtype)
            if matrix.indices_sorted or sorted_asserted:
                matrix_bcsr = matrix
            else:
                warn_if_unsorted(matrix, "Pardiso")
                matrix_bcsr = BCSR.from_bcoo(matrix.to_bcoo())
        case BCOOLinearOperator(matrix=BCOO() as matrix):
            _reject_complex(matrix.dtype)
            if not sorted_asserted:
                warn_if_unsorted(matrix, "Pardiso")
            matrix_bcsr = BCSR.from_bcoo(matrix)
    indptr = matrix_bcsr.indptr.astype(jnp.int32)
    indices = matrix_bcsr.indices.astype(jnp.int32)
    # Stop gradients on the values before they reach `analyze`/`factor`, which have no
    # differentiation rule. The gradient with respect to the matrix flows through the
    # operator lineax carries, not through the factorization, which is a constant.
    values = jax.lax.stop_gradient(matrix_bcsr.data.astype(jnp.float64))
    return indptr, indices, values, matrix_bcsr.shape


class _UpperTriangle(NamedTuple):
    """Where the upper triangle of a sorted CSR matrix comes from, as host-side constants."""

    indptr: np.ndarray
    """The int32 row pointer of the upper triangle."""

    indices: np.ndarray
    """The int32 column indices of the upper triangle."""

    gather: np.ndarray
    """For each entry of the upper triangle, its position in the values of the full matrix.
    The position `nse` is a structural zero that stands in for a missing diagonal entry."""


@functools.lru_cache(maxsize=32)
def upper_triangle_selection(tag: _ContentPatternTag) -> _UpperTriangle:
    """Select the upper triangle, diagonal included, of the matrix a tag describes.

    The symmetric Pardiso matrix types read only the upper triangle in CSR form, and they
    need every diagonal entry stored, even a zero one. A matrix is first sorted into CSR
    order, which is row-major with sorted columns, so the selection is made in that order. A
    diagonal entry that the pattern does not hold is added and points at a zero value.

    This reads the tag on the host, so it costs nothing per solve, and it is cached per tag.
    """
    size = int(tag.shape[0])
    entries = tag.indices
    nse = entries.shape[0]
    order = np.lexsort((entries[:, 1], entries[:, 0]))
    rows, columns = entries[order, 0], entries[order, 1]
    positions = np.arange(nse)
    upper = columns >= rows
    has_diagonal = np.zeros(size, dtype=bool)
    has_diagonal[rows[columns == rows]] = True
    missing = np.flatnonzero(~has_diagonal)
    selected_rows = np.concatenate([rows[upper], missing])
    selected_columns = np.concatenate([columns[upper], missing])
    selected_positions = np.concatenate(
        [positions[upper], np.full(missing.shape, nse, dtype=positions.dtype)]
    )
    final_order = np.lexsort((selected_columns, selected_rows))
    indptr = np.zeros(size + 1, dtype=np.int32)
    np.cumsum(np.bincount(selected_rows, minlength=size), out=indptr[1:])
    selection = _UpperTriangle(
        indptr,
        selected_columns[final_order].astype(np.int32),
        selected_positions[final_order],
    )
    for array in selection:
        array.flags.writeable = False
    return selection


def _symmetric_tag(
    operator: AbstractLinearOperator, tag: object | None, nse: int
) -> _ContentPatternTag | None:
    """The tag to select the upper triangle with, or None if `operator` is factored as is.

    The symmetric matrix types need the pattern on the host. An operator that is tagged
    symmetric but has no tag with concrete indices, or whose tag does not describe a matrix
    with `nse` stored entries, is factored as a nonsymmetric matrix instead.
    """
    if not lx.is_symmetric(operator):
        return None
    if not isinstance(tag, _ContentPatternTag) or tag.indices.shape[0] != nse:
        return None
    if tag.shape[0] != tag.shape[1]:
        return None
    return tag


def _upper_triangle_csr(csr: "_CSR", tag: _ContentPatternTag) -> "_CSR":
    """The upper triangle of a sorted CSR matrix, gathering its values on the device."""
    selection = upper_triangle_selection(tag)
    _, _, values = csr
    padded = jnp.concatenate([values, jnp.zeros((1,), values.dtype)])
    return (
        jnp.asarray(selection.indptr),
        jnp.asarray(selection.indices),
        padded[jnp.asarray(selection.gather)],
    )


def _matrix_type(pmj: Any, symmetric: bool) -> Any:
    """The Pardiso matrix type for a state, indefinite for every symmetric matrix.

    The indefinite type is also used for a positive semidefinite matrix, since only it
    reports the eigenvalue counts.
    """
    if symmetric:
        return pmj.MatrixType.REAL_SYMMETRIC_INDEFINITE
    return pmj.MatrixType.REAL_NONSYMMETRIC


def _factorization_inputs(
    operator: AbstractLinearOperator,
    tag: object | None,
    symmetric: bool | None,
) -> tuple[AbstractLinearOperator, _CSR, tuple[int, ...], bool]:
    """Read `operator` as the CSR matrix to factor.

    Returns the sparse operator, the CSR triple, the shape and whether the matrix is
    symmetric. A symmetric matrix is reduced to its upper triangle. Pass `symmetric` to
    follow an existing state, and None to decide from the operator's tags.
    """
    sparse = sparse_operator(operator, "Pardiso")
    indptr, indices, values, shape = _extract_csr(sparse)
    csr = (indptr, indices, values)
    pattern_tag = tag if symmetric else None
    if symmetric is None:
        pattern_tag = _symmetric_tag(operator, tag, values.shape[0])
    if pattern_tag is None:
        return sparse, csr, shape, False
    assert isinstance(pattern_tag, _ContentPatternTag)
    return sparse, _upper_triangle_csr(csr, pattern_tag), shape, True


def _read_diagnostics(iparm: Array, size: int, symmetric: bool) -> SolverDiagnostics:
    """Decode the diagnostics of a factorization from its final `iparm`.

    Only the symmetric indefinite type reports the eigenvalue counts, in entries 21 and 22.
    Entry 13 counts the pivots that were perturbed.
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
    pmj: Any,
    token: Any,
    iparm: Array,
    indptr: Array,
    indices: Array,
    values: Array,
) -> tuple[Any, Array]:
    """Redo the analysis for these values if the reused matching factored badly.

    A `factor` that reuses a matching tuned for older values can perturb tiny pivots or
    hit a zero pivot, which the returned iparm records (`perturbed_pivot_count` at index
    13, `zero_or_negative_pivot_position` at index 29). When it does, `reanalyze` rebuilds
    the analysis and matching for these values in place, then factor again. Falling back is
    always correct, only slower, and equivalent to a fresh `init`.

    Returns the token and the `iparm` of the factorization that is kept. Only a nonsymmetric
    matrix is matched on its values, so a symmetric state does not call this.
    """
    primitive = pmj.primitive
    # Reduced across a `vmap` batch so the `cond` below stays a branch (see
    # `_reuse_or_refresh_numeric`).
    unstable = eqxi.unvmap_any((iparm[13] > 0) | (iparm[29] != 0))

    def refresh() -> tuple[Any, Array]:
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

    # Under `vmap` the cond becomes a select that runs both branches, so a record inside a
    # branch would fire for both. The caller records the outcome through the
    # `perturbed_pivots` and `zero_pivot` flags, and builds the reason on the host.
    return jax.lax.cond(unstable, refresh, lambda: (token, iparm))


class _PardisoState(eqx.Module):
    """A Pardiso solver state, carrying its factorization token.

    A state from `init_symbolic` holds only the shape and tag, with `token` None, since
    Pardiso defers analysis under weighted matching (see `Pardiso.init_symbolic`). After
    `init` or `update` it holds the CSR matrix and a factorized token, ready to solve.
    """

    operator: AbstractLinearOperator | None
    """The sparse operator this state was built on, so that the state holds only arrays. A
    tagged lineax operator is stored as the sparse matrix it materialises to. Compared by
    identity in `update`."""
    csr: _CSR | None
    """The sorted CSR triple, or None for a symbolic-only state."""
    token: Any
    """The `pardiso_mkl_jax` FactorizationToken, or None before any analysis."""
    packed_structures: PackedStructures | None
    """The lineax structure for ravel and unravel, None for a symbolic-only state."""
    shape: tuple[int, ...] = eqx.field(static=True)
    transposed: bool = eqx.field(static=True, default=False)
    sparsity_tag: object | None = eqx.field(static=True, default=None)
    symmetric: bool = eqx.field(static=True, default=False)
    """Whether the matrix is factored as symmetric, which stores only its upper triangle
    in `csr`."""
    diagnostics: SolverDiagnostics = eqx.field(default_factory=SolverDiagnostics)
    """What the factorization reports, empty unless the matrix is factored as symmetric."""

    def track(self, solution: Any) -> "_PardisoState":
        """Return a copy of the state dependent on `solution`.

        Accepts the lineax `Solution` or a bare value pytree. A no-op when no analysis
        has run yet. The state becomes dependent on the solution values, so that further
        operations on it will be ordered after this call.
        """
        if self.token is None:
            return self
        value = solution.value if isinstance(solution, Solution) else solution
        value = record_operation(value, "track")
        # The witness only establishes an execution-order dependency, so stop its
        # gradient: a tracked state must stay usable inside `grad` of the solve.
        witness = jax.lax.stop_gradient(value)
        counted = self.token.n_dependent_solutions + jnp.int32(1)
        token = eqx.tree_at(
            lambda token: token.n_dependent_solutions, self.token, counted
        )
        return _PardisoState(
            self.operator,
            self.csr,
            entangle(token, witness),
            self.packed_structures,
            self.shape,
            self.transposed,
            self.sparsity_tag,
            self.symmetric,
            self.diagnostics,
        )

    def release(self) -> None:
        """Free the native factorization, ordered after any tracked solves."""
        if self.token is None:
            return
        token = record_operation(self.token, "release")
        token = record_operation(token, "release", "Pardiso")
        _pardiso_mkl_jax().primitive.release(token)


class Pardiso(AbstractLinearSolver[_PardisoState]):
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
    `lineax.symmetric_tag` that carries a `sparsity_pattern_tag` is factored as real
    symmetric indefinite, from its upper triangle, and the state reports the inertia of the
    matrix in `state.diagnostics` and in `stats["diagnostics"]`. Any other operator is
    factored as a general matrix and reports nothing.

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
        if not _pardiso_available():
            raise ImportError(
                "`Pardiso` requires the optional `pardiso-mkl-jax` dependency, which "
                "is not installed. Install it with `pip install splineax[pardiso]` "
                "(or `pip install pardiso-mkl-jax` directly)."
            )

    def _analyze_and_factor(
        self,
        operator: AbstractLinearOperator,
        tag: object | None,
        record_boundary: Callable[[_CSR], _CSR],
    ) -> _PardisoState:
        """Analyze and factor `operator` into a ready-to-solve state.

        Shared by `init` and by `update`'s rebuild path. Each of them passes the function
        that records its own generic operation, so a rebuild does not record an `init`.
        """
        sparse, csr, shape, symmetric = _factorization_inputs(operator, tag, None)
        csr = record_boundary(csr)
        indptr, indices, values = csr
        pmj = _pardiso_mkl_jax()
        primitive = pmj.primitive
        matrix_type = _matrix_type(pmj, symmetric)
        # `analyze` and `factor` return `(token, final_iparm)`. The iparm of `factor` holds
        # the diagnostics.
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
        return _PardisoState(
            sparse,
            csr,
            token,
            pack_structures(operator),
            shape,
            False,
            tag,
            symmetric,
            _read_diagnostics(iparm, shape[0], symmetric),
        )

    def init(
        self, operator: AbstractLinearOperator, options: dict[str, Any] = {}
    ) -> _PardisoState:
        del options
        if operator.in_size() != operator.out_size():
            raise ValueError(
                "`Pardiso` may only be used for linear solves with square matrices"
            )
        return self._analyze_and_factor(
            operator,
            operator_pattern_tag(operator),
            lambda csr: record_operation(
                csr,
                "init",
                inputs=lambda: profile_inputs(
                    operator,
                    operator_pattern_tag(operator),
                    (operator.out_size(), operator.in_size()),
                ),
            ),
        )

    def init_symbolic(
        self, sparsity: _Sparsity, options: dict[str, Any] = {}
    ) -> _PardisoState:
        """Record the pattern for reuse, deferring analysis to the first `update`.

        Under Pardiso's default weighted matching the analysis depends on the matrix
        values, so a values-independent symbolic phase is not sound. This keeps only the
        shape and a pattern tag. The first `update` with real values runs analyze and
        factor.
        """
        del options
        _, _, shape = _extract_pattern(sparsity)
        if shape[0] != shape[1]:
            raise ValueError(
                f"`Pardiso.init_symbolic` requires a square matrix; got shape {shape}."
            )
        # Deferred: no analyze runs here (see the docstring). The state contains no JAX
        # arrays for `record_operation` to entangle with, so the record is an event.
        record_event(
            EventRecord(
                "init_symbolic",
                inputs=lambda: profile_inputs(
                    sparsity, sparsity_pattern_tag(sparsity), shape
                ),
                outputs={"note": "deferred"},
            )
        )
        return _PardisoState(
            None,
            None,
            None,
            None,
            shape,
            False,
            sparsity_pattern_tag(sparsity),
        )

    def update_and_compute(
        self,
        state: _PardisoState,
        operator: AbstractLinearOperator,
        vector: PyTree[Array],
        options: dict[str, Any],
    ) -> tuple[PyTree[Array], RESULTS, dict[str, Any], _PardisoState]:
        """Update `state` for `operator`, then solve. See `update_then_compute`."""
        return update_then_compute(self, state, operator, vector, options)

    def update(
        self,
        state: _PardisoState,
        operator: AbstractLinearOperator,
        options: dict[str, Any] = {},
    ) -> _PardisoState:
        """Fold a new operator into `state`, reusing the analysis where the pattern holds.

        Repeated calls with the same operator object are a no-op. When the operator shares
        the state's pattern and an analysis already exists, only the numeric factorization
        is redone. Otherwise the operator is analyzed from scratch.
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
        if state.token is None:
            # A symbolic-only state from `init_symbolic` deferred the analysis, so the first
            # update must analyze from scratch regardless of the tag.
            reuse_block: str | None = "Symbolic-only state"
        else:
            reuse_block = sparsity_reuse_block(state.sparsity_tag, tag)
        if reuse_block is not None:
            transposed_state = update_for_transposed_pattern(
                self, state, operator, tag, options, "Pardiso"
            )
            if transposed_state is not None:
                return transposed_state
        if reuse_block is None:
            # Same pattern, new values. Refactor against the stored analysis.
            state = record_operation(
                state,
                "update",
                inputs=lambda: profile_inputs(operator, tag, state.shape),
                outputs={"outcome": "reused", "reason": "Identical sparsity tag"},
            )
            return self._refactor(state, operator, tag)
        # Cannot reuse the analysis, so analyze from scratch. Recorded as a rebuild, with the
        # reason, so the analyze below is attributed to it rather than read as a first init.
        return self._analyze_and_factor(
            operator,
            tag,
            lambda csr: record_operation(
                csr,
                "update",
                inputs=lambda: profile_inputs(operator, tag, state.shape),
                outputs={"outcome": "rebuilt", "reason": reuse_block},
            ),
        )

    def _refactor(
        self,
        state: _PardisoState,
        operator: AbstractLinearOperator,
        tag: object,
    ) -> _PardisoState:
        sparse, csr, shape, symmetric = _factorization_inputs(
            operator, tag, state.symmetric
        )
        indptr, indices, values = csr
        pmj = _pardiso_mkl_jax()
        matrix_type = _matrix_type(pmj, symmetric)
        # `factor` reuses the analysis stored under the token's id, including the weighted
        # matching, and returns a fresh token for the new values. That matching was tuned
        # for the previous values, so it can be a poor fit for these ones.
        token, iparm = pmj.primitive.factor(
            state.token, indptr, indices, values, matrix_type=matrix_type
        )
        # `perturbed_pivots`/`zero_pivot` (iparm[13]/iparm[29]) are used to decide whether
        # the factorization is still usable, or whether it needs to be rebuilt. `reused` is True
        # when the reused matching factored stably, and `reanalyzed` says the fallback
        # rebuilt the analysis for these values. See `_reanalyze_if_unstable` for the concrete logic.
        # A symmetric matrix has no matching to tune, so it is never reanalyzed.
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
        return _PardisoState(
            sparse,
            csr,
            token,
            pack_structures(operator),
            shape,
            False,
            tag,
            symmetric,
            _read_diagnostics(iparm, shape[0], symmetric),
        )

    def compute(
        self,
        state: _PardisoState,
        vector: PyTree[Array],
        options: dict[str, Any],
    ) -> tuple[PyTree[Array], RESULTS, dict[str, Any]]:
        del options
        if state.csr is None or state.token is None or state.packed_structures is None:
            raise ValueError(
                "`Pardiso` cannot solve with a symbolic-only state; call `update` with "
                "an operator first."
            )
        with compute_scope(vector, after=state) as vector:
            b = ravel_vector(vector, state.packed_structures)
            b = _ensure_cpu(b)
            b = b.astype(jnp.float64)
            pmj = _pardiso_mkl_jax()
            primitive = pmj.primitive
            indptr, indices, values = state.csr
            # `solve_stateful` reuses the stored factorization, solving A^T when transposed.
            # The third return value is the RebuildReason: whether the factorization was a
            # cache hit or rebuilt from the token's carried arrays. A rebuild is still
            # correct, only slower, so the profile reports it rather than the solve branching
            # on it. The middle value is the final iparm, already decoded into the
            # `perturbed_pivots`/`zero_pivot` flags the refactor path records.
            solution, _, rebuild = primitive.solve_stateful(
                state.token,
                indptr,
                indices,
                values,
                b[None, :],
                matrix_type=_matrix_type(pmj, state.symmetric),
                # A symmetric matrix is its own transpose.
                transpose=state.transposed and not state.symmetric,
            )
            solution = record_operation(
                solution,
                "solve_stateful",
                "Pardiso",
                inputs={"transposed": state.transposed} if state.transposed else None,
                dynamic={"rebuild": rebuild},
            )
            solution = unravel_solution(solution[0], state.packed_structures)
            return solution, RESULTS.successful, {"diagnostics": state.diagnostics}

    def transposes_cheaply(self, state: _PardisoState) -> bool:
        """Whether `transpose` reuses the factorization. It always does, natively."""
        del state
        return True

    def transpose(
        self, state: _PardisoState, options: dict[str, Any]
    ) -> tuple[_PardisoState, dict[str, Any]]:
        del options
        # `pardiso_mkl_jax` solves against A^T natively with the same factorization, so
        # transposing is pure metadata: flip `transposed`, transpose the packed
        # structures, and swap `shape`. The token carries over unchanged.
        transposed_state = _PardisoState(
            state.operator,
            state.csr,
            state.token,
            transpose_packed_structures(state.packed_structures)
            if state.packed_structures is not None
            else None,
            state.shape[::-1],
            not state.transposed,
            state.sparsity_tag,
            state.symmetric,
            state.diagnostics,
        )
        return transposed_state, {}

    def conj(
        self, state: _PardisoState, options: dict[str, Any]
    ) -> tuple[_PardisoState, dict[str, Any]]:
        del options
        # Real-only solver (see the class docstring), so conjugation is a no-op.
        return state, {}

    def assume_full_rank(self) -> bool:
        return True
