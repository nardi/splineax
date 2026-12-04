"""Conversions between the sparse formats that the native solver libraries read.

klujax reads COO arrays, and pardiso_mkl_jax, spineax and `jax.experimental.sparse`
read sorted CSR arrays. The functions here read these arrays from a sparse operator,
sort them and transpose them. Each solver keeps its own dtype policy, so no function
here changes the dtype of the values.
"""

import warnings
from typing import assert_never

import jax
import jax.numpy as jnp
from jax.experimental.sparse import BCOO, BCSR
from jaxtyping import Array, Inexact, Integer

from ._protocols import SparseLinearOperator
from ._sparsity_pattern_tags import sparse_indices_sorted
from ._sparsity_patterns import (
    SparseMatrixCoordinates,
    SparsityPatternCoordinates,
    SparsityPatternLike,
    UpperTriangleSelection,
    read_sparsity_pattern,
)

CSRArrays = tuple[
    Integer[Array, " rows_plus_one"], Integer[Array, " nse"], Inexact[Array, " nse"]
]
"""A matrix in CSR form: the row pointer, the column indices and the values."""

COOArrays = tuple[
    Integer[Array, " nse"], Integer[Array, " nse"], Inexact[Array, " nse"]
]
"""A matrix in COO form: the row indices, the column indices and the values."""


class PerformanceWarning(UserWarning):
    """Raised when a sparse solver has to do work that a differently prepared input
    would have avoided.

    Currently only used by `Spsolve`, `Pardiso` and `CuDSS`, when their `init` sorts an
    unsorted `BCOO` or `BCSR` operator before solving. All three need row-major sorted
    indices and will silently sort them for you, but doing so on every `init` is
    wasted work if the same operator is solved more than once. Passing an
    already-sorted matrix (for a `BCOO`, call `.sort_indices()` once yourself)
    avoids the warning and the repeated cost.
    """


def warn_if_unsorted(matrix: BCOO | BCSR, solver_name: str) -> None:
    """Emit a `PerformanceWarning` if the indices of `matrix` are not sorted."""
    if not matrix.indices_sorted:
        warnings.warn(
            f"`{solver_name}` received a `{type(matrix).__name__}` matrix with "
            "unsorted indices, and must sort them before solving. Passing an "
            "already-sorted matrix avoids this overhead.",
            PerformanceWarning,
            stacklevel=2,
        )


def sort_to_bcsr(operator: SparseLinearOperator[BCOO | BCSR], solver_name: str) -> BCSR:
    """Return the matrix of `operator` as a `BCSR` with row-major sorted indices.

    A `BCSR` that is sorted, or whose operator has the `sparse_indices_sorted` tag, is
    returned as it is. Any other matrix is sorted, and a `PerformanceWarning` is emitted
    if the matrix does not have this tag.
    """
    sorted_asserted = sparse_indices_sorted in operator.tags
    match operator.matrix:
        case BCSR() as matrix:
            if matrix.indices_sorted or sorted_asserted:
                return matrix
            warn_if_unsorted(matrix, solver_name)
            # `BCSR.from_bcoo` sorts, and `BCSR` has no sort of its own.
            return BCSR.from_bcoo(matrix.to_bcoo())
        case BCOO() as matrix:
            if not sorted_asserted:
                warn_if_unsorted(matrix, solver_name)
            return BCSR.from_bcoo(matrix)
        case _:
            assert_never(operator.matrix)


def extract_csr_arrays(matrix: BCSR) -> CSRArrays:
    """Read the CSR arrays of `matrix`, with int32 indices.

    The gradient of the values is stopped, because the native analysis and factorization
    have no differentiation rule. The gradient with respect to the matrix goes through
    the operator that Lineax carries, and the factorization is a constant.
    """
    return (
        matrix.indptr.astype(jnp.int32),
        matrix.indices.astype(jnp.int32),
        jax.lax.stop_gradient(matrix.data),
    )


def extract_coo_arrays(
    operator: SparseLinearOperator[BCOO | BCSR],
) -> tuple[COOArrays, tuple[int, ...]]:
    """Read the COO arrays and the shape of `operator`, with int32 indices.

    The entries keep the order of the matrix. The gradient of the values is stopped, as
    in `extract_csr_arrays`.
    """
    match operator.matrix:
        case BCSR() as matrix:
            bcoo = matrix.to_bcoo()
        case BCOO() as matrix:
            bcoo = matrix
        case _:
            assert_never(operator.matrix)
    rows = bcoo.indices[:, 0].astype(jnp.int32)
    columns = bcoo.indices[:, 1].astype(jnp.int32)
    return (rows, columns, jax.lax.stop_gradient(bcoo.data)), bcoo.shape


def convert_coo_to_csr(
    rows: Integer[Array, " nse"],
    columns: Integer[Array, " nse"],
    values: Inexact[Array, " nse"],
    shape: tuple[int, ...],
) -> CSRArrays:
    """Convert COO arrays to sorted CSR arrays with int32 indices."""
    bcoo = BCOO((values, jnp.stack([rows, columns], axis=1)), shape=shape)
    bcsr = BCSR.from_bcoo(bcoo)
    return bcsr.indptr.astype(jnp.int32), bcsr.indices.astype(jnp.int32), bcsr.data


def convert_sparsity_pattern_to_csr(
    sparsity: SparsityPatternLike, solver_name: str
) -> tuple[CSRArrays, tuple[int, ...]]:
    """Read a sparsity pattern as sorted CSR arrays with int32 indices, and its shape.

    A `BCOO`, a `BCSR` and their operators keep their values, so a symbolic analysis can
    use representative values and the dtype of the matrix. A pattern without values gets
    float64 ones as its values.
    """
    match read_sparsity_pattern(sparsity, solver_name):
        case SparseMatrixCoordinates(
            rows=rows, columns=columns, shape=shape, values=values
        ):
            pass
        case SparsityPatternCoordinates(rows=rows, columns=columns, shape=shape):
            values = jnp.ones(rows.shape[0], dtype=jnp.float64)
        case unmatched:
            assert_never(unmatched)
    return convert_coo_to_csr(rows, columns, values, shape), shape


def transpose_bcsr(matrix: BCSR) -> BCSR:
    """Return the transpose of `matrix`, with row-major sorted indices.

    JAX does not implement `BCSR.transpose`, so the transpose goes through `BCOO`.
    """
    matrix_T = BCSR.from_bcoo(matrix.to_bcoo().T)
    # `BCSR.from_bcoo` sorts, but it does not set `indices_sorted` on the result. The
    # flag lets a solver skip a sort of the transposed matrix.
    return BCSR(
        (matrix_T.data, matrix_T.indices, matrix_T.indptr),
        shape=matrix_T.shape,
        indices_sorted=True,
    )


def gather_upper_triangle(
    csr: CSRArrays, selection: UpperTriangleSelection
) -> CSRArrays:
    """Return the upper triangle of a sorted CSR matrix, and gather its values on the
    device.

    `selection` is the result of `select_upper_triangle` for the pattern of the matrix.
    """
    _, _, values = csr
    padded_values = jnp.concatenate([values, jnp.zeros((1,), values.dtype)])
    return (
        jnp.asarray(selection.indptr),
        jnp.asarray(selection.indices),
        padded_values[jnp.asarray(selection.gather)],
    )
