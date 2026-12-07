"""The `CuDSS` solver, which runs the cuDSS phases on a CUDA GPU."""

from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import equinox as eqx
import equinox.internal as eqxi
import jax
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
from splineax.operators._bcoo import BCOOLinearOperator
from splineax.operators._bcsr import BCSRLinearOperator
from splineax.operators._coercion import convert_to_sparse_operator
from splineax.operators._sparse_formats import (
    CSRArrays,
    convert_sparsity_pattern_to_csr,
    extract_csr_arrays,
    transpose_bcsr,
)
from splineax.operators._sparsity_pattern_tags import operator_pattern_tag
from splineax.operators._sparsity_patterns import (
    SparsityPatternLike,
    sparsity_pattern_tag,
)
from splineax.profiling._recording import compute_scope
from splineax.solvers._diagnostics import SolverDiagnostics
from splineax.solvers._prepared_solve import update_then_compute
from splineax.solvers.direct._klu import _REFACTOR_RCOND_FLOOR, COMPLEX_DTYPES
from splineax.solvers.direct._operation_records import collect_profile_inputs
from splineax.solvers.direct._symbolic_analysis import check_symbolic_analysis_reuse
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
from splineax.solvers.direct.cudss._state import CuDSSState, read_diagnostics

if TYPE_CHECKING:
    # Only for type annotations. The real import is lazy, see `import_spineax_cudss`.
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
    """Read an operator's sorted CSR triple and shape.

    The dtype is left as the operator's own: cuDSS supports `float32`, `float64`,
    `complex64`, and `complex128` directly, so there is no upcast, unlike `KLU`/`Pardiso`.
    """
    bcsr = _convert_to_sorted_bcsr(operator)
    return extract_csr_arrays(bcsr), tuple(bcsr.shape)


def _refactorize_or_factorize(
    cudss: Any, token: "FactorToken", values: Inexact[Array, " nse"]
) -> "FactorToken":
    """Refactorize reusing the previous pivots, falling back to a fresh factorize.

    `refactorize` is cheaper than `factorize` under the COLAMD reorderings because it
    reuses the pivots the last factorization chose, but those pivots can be a poor fit for
    new values. The factor's diagonal from `query` gives the same cheap estimate as
    `klu_rcond`, the ratio of the smallest to the largest pivot magnitude. A pivot that
    cuDSS had to perturb to its epsilon also drives the ratio down. Below
    `_REFACTOR_RCOND_FLOOR`, a fresh `factorize` keeps the analysis and picks new pivots.
    Falling back is always correct, only slower.
    """
    refreshed = cudss.refactorize(token, values)
    pivots = jnp.abs(cudss.query(refreshed)["diag"])
    # A zero largest pivot gives NaN, which fails the comparison and so falls back.
    reciprocal_condition = jnp.min(pivots) / jnp.max(pivots)
    # Reduced across a `vmap` batch so the `cond` below stays a branch (see
    # `_reuse_or_refresh_numeric`).
    reuse_is_safe = eqxi.unvmap_all(reciprocal_condition > _REFACTOR_RCOND_FLOOR)
    floor = _REFACTOR_RCOND_FLOOR

    # Under `vmap` the cond becomes a select that runs both branches, so a record inside a
    # branch would fire for both. The flag of the chosen branch is a dynamic value of one
    # record outside the cond, and the host callback picks the reason below.
    chosen = jax.lax.cond(
        reuse_is_safe,
        lambda: refreshed,
        lambda: cudss.factorize(refreshed, values),
    )
    return record_operation_keeping_structure(
        chosen,
        "refactorize",
        "CuDSS",
        dynamic={"reused": reuse_is_safe, "rcond": reciprocal_condition},
        outputs=lambda values: {
            "reason": (
                f"Pivots stable: rcond > {floor:g}"
                if values["reused"]
                else f"Pivots unstable: rcond <= {floor:g}, factorized fresh"
            )
        },
    )


def _cudss_solve(
    cudss: Any,
    token: "FactorToken",
    b: Inexact[Array, " n"],
    ir_nsteps: int | None,
    conjugate_solve: bool,
) -> Inexact[Array, " n"]:
    """Run `spineax.cudss.solve`, conjugating in and out for the Hermitian case.

    cuDSS has no native transpose solve. A Hermitian-family state instead reuses A's own
    factors and solves `conj(A) conj(x) = conj(b)` in place of `A^T x = b` (see
    `CuDSS.transpose`), which only needs the right-hand side conjugated going in and the
    solution conjugated coming out. `conjugate_solve` is `False` everywhere else, where
    this is a no-op.
    """
    if conjugate_solve:
        b = jnp.conj(b)
    x = cudss.solve(token, b, ir_nsteps=ir_nsteps)
    return jnp.conj(x) if conjugate_solve else x


class CuDSS(AbstractLinearSolver[CuDSSState]):
    """Sparse direct solver wrapping NVIDIA's cuDSS library.

    Unlike `KLU`/`Pardiso` (CPU-only) or `Spsolve` (no factorization reuse), this solver
    runs on a CUDA GPU and reuses factorizations through the stateful solve API
    (`init`, `init_symbolic`, `update`). It keeps the operator in its native sparse (CSR)
    storage rather than densifying it, and so is intended for use with the sparse
    operators in this package (`BCOOLinearOperator` and `BCSRLinearOperator`).

    Supports `float32`, `float64`, `complex64`, and `complex128` directly, with no
    upcasting, unlike `KLU`/`Pardiso`.

    The matrix type follows the operator's lineax tags: general (LU), symmetric (LDL^T), or
    symmetric positive semidefinite (Cholesky). Pass `matrix_type` to force one instead,
    which also applies to `init_symbolic` on a bare sparsity pattern that has no tags. With `diagnostics=True`, a real symmetric
    operator reports the inertia of its matrix in `state.diagnostics` and in
    `stats["diagnostics"]`. Cholesky reports nothing usable, so a positive semidefinite
    operator is then factored as LDL^T like any other symmetric one. Reading them costs one
    extra cuDSS `query` per factorization, so they are off by default and the diagnostics
    are empty. `AutoSparseLinearSolver` picks `CuDSS()` without them, so construct
    `CuDSS(diagnostics=True)` to get them.

    This solver can only handle square nonsingular operators, and only runs on a CUDA GPU
    (not ROCm, not CPU, not TPU): an error is raised at trace time otherwise.

    Every factorization lives in a size-bounded cache rather than behind an explicit
    handle, so a `release` traced inside `jax.jit` is skipped: the cache evicts old
    factorizations on its own, transparently (and correctly, if more slowly) rebuilding
    one that is still referenced but was evicted. See [Stateful solves](../guide/stateful.md)
    for details.

    `update` on a shared sparsity pattern keeps the analysis and redoes only the numeric
    phase. Under `CuDSSReordering.COLAMD` and `CuDSSReordering.BTF_COLAMD` it refactorizes
    with the previous pivots, and factorizes fresh if the refactorized pivots come out
    badly scaled, the same way `KLU` does. Under every other reordering cuDSS has no
    cheaper refactorization, so `update` always factorizes.

    Requires the optional cuDSS dependency, `pip install splineax[cudss]`, which needs
    CUDA 13, Python >=3.12, and x86_64 Linux. Constructing `CuDSS()` raises `ImportError`
    if it isn't installed. `AutoSparseLinearSolver` prefers `CuDSS` on a CUDA GPU when it
    is.

    A plain, stateless solve (`lx.linear_solve(op, b, solver=CuDSS())` with no `state=`)
    re-runs the analysis on every call, minting a fresh cache entry each time. That is
    correct but wasteful: thread a state through `splineax.linear_solve` for anything
    solved more than once, exactly as recommended for `KLU`.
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

    def _read_diagnostics(self, cudss: Any, token: "FactorToken") -> SolverDiagnostics:
        """The diagnostics of `token`, or empty ones when `diagnostics` is off."""
        if not self.diagnostics:
            return SolverDiagnostics()
        return read_diagnostics(cudss, token, token.mtype_id)

    def _analyze(self, csr: CSRArrays, mtype_id: int) -> "FactorToken":
        """Run cuDSS's analysis phase for a CSR pattern, returning an analyzed token."""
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
        self, operator: AbstractLinearOperator, options: dict[str, Any] = {}
    ) -> CuDSSState:
        return self._analyze_and_factor(
            operator,
            options,
            lambda csr: record_operation_keeping_structure(
                csr,
                "init",
                inputs=lambda: collect_profile_inputs(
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
        record_boundary: Callable[[CSRArrays], CSRArrays],
    ) -> CuDSSState:
        """Analyze and factorize `operator` into a ready-to-solve state.

        Shared by `init` and by `update`'s rebuild path. Each of them passes the function
        that records its own generic operation, so a rebuild does not record an `init`.
        """
        del options
        if operator.in_size() != operator.out_size():
            raise ValueError(
                "`CuDSS` may only be used for linear solves with square matrices"
            )
        sparse = convert_to_sparse_operator(operator, "CuDSS")
        csr, shape = _extract_csr(sparse)
        csr = record_boundary(csr)
        # Analyze then factorize right away, so the state is ready to solve and reusable
        # across right-hand sides.
        cudss = _binding.import_spineax_cudss()
        mtype_id = select_matrix_type_id(operator, self.diagnostics, self.matrix_type)
        token = self._analyze(csr, mtype_id)
        token, values = record_operation_keeping_structure(
            (token, csr[2]), "factorize", "CuDSS"
        )
        token = cudss.factorize(token, values)
        return CuDSSState(
            sparse,
            token,
            pack_structures(operator),
            shape,
            False,
            operator_pattern_tag(operator),
            self._read_diagnostics(cudss, token),
        )

    def init_symbolic(
        self, sparsity: SparsityPatternLike, options: dict[str, Any] = {}
    ) -> CuDSSState:
        """Analyze a sparsity pattern into an analyzed-only state, no values folded in.

        Accepts a `BCOO`, `BCSR`, `BCOOLinearOperator`, `BCSRLinearOperator`, a
        sparsity-pattern tag, a tagged `lineax.JacobianLinearOperator` or
        `lineax.FunctionLinearOperator`, or an `asdex.ColoredPattern`. A later `update`
        folds in an operator sharing the pattern and reuses this analysis. The pattern
        must be concrete here, not a traced value.
        """
        del options
        csr, shape = convert_sparsity_pattern_to_csr(sparsity, "CuDSS")
        if shape[0] != shape[1]:
            raise ValueError(
                f"`CuDSS.init_symbolic` requires a square matrix; got shape {shape}."
            )
        csr = record_operation_keeping_structure(
            csr,
            "init_symbolic",
            inputs=lambda: collect_profile_inputs(
                sparsity, sparsity_pattern_tag(sparsity), shape
            ),
        )
        token = self._analyze(
            csr,
            select_matrix_type_id_for_sparsity_pattern(
                sparsity, self.diagnostics, self.matrix_type
            ),
        )
        return CuDSSState(
            None, token, None, shape, False, sparsity_pattern_tag(sparsity)
        )

    def update_and_compute(
        self,
        state: CuDSSState,
        operator: AbstractLinearOperator,
        vector: PyTree[Array],
        options: dict[str, Any],
    ) -> tuple[PyTree[Array], RESULTS, dict[str, Any], CuDSSState]:
        """Update `state` for `operator`, then solve. See `update_then_compute`."""
        return update_then_compute(self, state, operator, vector, options)

    def update(
        self,
        state: CuDSSState,
        operator: AbstractLinearOperator,
        options: dict[str, Any] = {},
    ) -> CuDSSState:
        """Fold a new operator into `state`, reusing the analysis where the pattern holds.

        Repeated calls with the same operator object are a no-op. When the operator
        shares the state's sparsity tag, the stored token's analysis is reused and only
        the numeric factorization is redone. Otherwise the operator is analyzed afresh.
        """
        if operator is state.operator:
            # Nothing changed, so this is a no-op.
            return record_operation_keeping_structure(
                state,
                "update",
                inputs=lambda: collect_profile_inputs(
                    operator, operator_pattern_tag(operator), state.shape
                ),
                outputs={"outcome": "noop", "reason": "Same operator"},
            )
        tag = operator_pattern_tag(operator)
        reuse_block = check_symbolic_analysis_reuse(state.sparsity_tag, tag)
        if reuse_block is None:
            # Same pattern, new values. Reuse the analysis the stored token carries.
            state = record_operation_keeping_structure(
                state,
                "update",
                inputs=lambda: collect_profile_inputs(operator, tag, state.shape),
                outputs={"outcome": "reused", "reason": "Identical sparsity tag"},
            )
            return self._refactor(state, operator, tag)
        # Cannot reuse the analysis, so analyze from scratch. Recorded as a rebuild, with
        # the reason, so the analyze below is attributed to it rather than read as a
        # first init.
        return self._analyze_and_factor(
            operator,
            options,
            lambda csr: record_operation_keeping_structure(
                csr,
                "update",
                inputs=lambda: collect_profile_inputs(operator, tag, state.shape),
                outputs={"outcome": "rebuilt", "reason": reuse_block},
            ),
        )

    def _refactor(
        self, state: CuDSSState, operator: AbstractLinearOperator, tag: object
    ) -> CuDSSState:
        """Refactor `state` for `operator`'s values, keeping the stored analysis.

        Both numeric phases rerun from the stored token, which keeps its analysis (the
        registry entry is renamed, not dropped). cuDSS only has a distinct refactorization
        under the COLAMD reorderings, where it reuses the previous pivots, so those go
        through `_refactorize_or_factorize`. Under every other reordering cuDSS runs the
        same phase for both, so a plain `factorize` costs no more.
        """
        sparse = convert_to_sparse_operator(operator, "CuDSS")
        (_, _, values), shape = _extract_csr(sparse)
        values = values.astype(state.token.dtype)
        cudss = _binding.import_spineax_cudss()
        if state.token.phase != "factorized":
            # A symbolic-only state from `init_symbolic` has no pivots to reuse yet.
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
            sparse,
            token,
            pack_structures(operator),
            shape,
            False,
            tag,
            self._read_diagnostics(cudss, token),
        )

    def compute(
        self,
        state: CuDSSState,
        vector: PyTree[Array],
        options: dict[str, Any],
    ) -> tuple[PyTree[Array], RESULTS, dict[str, Any]]:
        if state.packed_structures is None:
            raise ValueError(
                "`CuDSS` cannot solve with a symbolic-only state; call `update` with an "
                "operator first."
            )
        with compute_scope(vector, after=state) as vector:
            cudss = _binding.import_spineax_cudss()
            b = ravel_vector(vector, state.packed_structures)
            b = ensure_device_platform(
                b,
                "cuda",
                "`CuDSS` can only solve on a CUDA GPU; it wraps NVIDIA's CUDA-only cuDSS "
                "library.",
            )
            b = b.astype(state.token.dtype)
            x = _cudss_solve(
                cudss, state.token, b, options.get("ir_nsteps"), state.conjugate_solve
            )
            # cuDSS reports no per-solve rebuild status, unlike klujax and
            # pardiso_mkl_jax. A rebuild of an evicted entry only shows in the global
            # `spineax.cudss.rebuild_count()`.
            x = record_operation_keeping_structure(
                x,
                "solve",
                "CuDSS",
                inputs={"conjugated": True} if state.conjugate_solve else None,
            )
            solution = unravel_solution(x, state.packed_structures)
            return solution, RESULTS.successful, {"diagnostics": state.diagnostics}

    def transpose(
        self, state: CuDSSState, options: dict[str, Any]
    ) -> tuple[CuDSSState, dict[str, Any]]:
        del options
        packed_structures = (
            None
            if state.packed_structures is None
            else transpose_packed_structures(state.packed_structures)
        )
        token = state.token
        if token.mtype_id == 0:
            # General matrix: A^T needs a genuinely re-analyzed, re-factorized token,
            # since cuDSS has no native transpose solve.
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
            if state.packed_structures is not None:
                new_token, values_T = record_operation_keeping_structure(
                    (new_token, csr_T[2]), "factorize", "CuDSS"
                )
                new_token = cudss.factorize(new_token, values_T)
            return CuDSSState(
                state.operator,
                new_token,
                packed_structures,
                state.shape[::-1],
                False,
                state.sparsity_tag,
            ), {}
        # Symmetric/Hermitian/SPD/HPD: A^T shares the same factors, no new factorization
        # needed. Mtype 2/4 (Hermitian) need `conj` around the solve, see `_cudss_solve`,
        # and the `select_matrix_type_id` docstring for why they are currently unreachable here.
        conjugate_solve = token.mtype_id in (2, 4)
        return CuDSSState(
            state.operator,
            token,
            packed_structures,
            state.shape[::-1],
            conjugate_solve,
            state.sparsity_tag,
            state.diagnostics,
        ), {}

    def conj(
        self, state: CuDSSState, options: dict[str, Any]
    ) -> tuple[CuDSSState, dict[str, Any]]:
        del options
        if state.packed_structures is None or state.token.dtype not in COMPLEX_DTYPES:
            # Symbolic-only, or real values, so conj is a no-op. A symbolic-only state is
            # never handed to lineax to solve, so its conjugation is deferred to the
            # `update` that folds in the operator's real values.
            return state, {}
        # Conjugating values does not change their magnitudes, so the existing pivots stay
        # numerically valid: `refactorize` (pivot reuse) is right here, and cheaper than a
        # fresh `factorize`.
        cudss = _binding.import_spineax_cudss()
        token, values = record_operation_keeping_structure(
            (state.token, state.token.values),
            "refactorize",
            "CuDSS",
            outputs={"reason": "Conjugated values"},
        )
        new_token = cudss.refactorize(token, jnp.conj(values))
        return CuDSSState(
            state.operator,
            new_token,
            state.packed_structures,
            state.shape,
            False,
            state.sparsity_tag,
            state.diagnostics,
        ), {}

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
    for an operator without lineax tags. `None`, the default, follows the lineax tags, and
    factors a symmetric operator as LDL^T when `diagnostics` is on. A forced symmetric
    type is not checked against the matrix. `POSITIVE_DEFINITE` reports no diagnostics.
"""
