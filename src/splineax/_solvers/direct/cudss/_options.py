"""Contains the options that `CuDSS` accepts and the functions that select the matrix
type.

The option enums are public. `_state.py` and `_solver.py` both read the matrix type, so
the options are in a separate module.
"""

from enum import IntEnum

import lineax as lx
from lineax import AbstractLinearOperator

from splineax._operators import SparsityPatternLike

__all__ = [
    "CuDSSReordering",
    "CuDSSMatrixType",
    "CuDSSMemory",
    "select_matrix_type_id",
    "select_matrix_type_id_for_sparsity_pattern",
    "REFACTORIZING_REORDERINGS",
    "MVIEW_FULL",
]

MVIEW_FULL = 0
"""The cuDSS matrix view that reads both triangles of the matrix.

cuDSS always uses this view, because `BCOO` and `BCSR` operators store both triangles.
See `select_matrix_type_id`."""


class CuDSSReordering(IntEnum):
    """The fill-reducing reordering that cuDSS applies in `analyze`.

    The values are the cuDSS codes. They are not related to `SpsolveReordering`.
    """

    DEFAULT = 0
    BTF_COLAMD = 1
    """Block triangular form plus COLAMD, with global pivoting that `update` can reuse."""
    COLAMD = 2
    """COLAMD, with global pivoting that `update` can reuse."""
    AMD = 3
    NESTED_DISSECTION = 4
    NONE = 5


REFACTORIZING_REORDERINGS = frozenset(
    {CuDSSReordering.BTF_COLAMD, CuDSSReordering.COLAMD}
)
"""The reorderings for which the cuDSS refactorization phase keeps the previous
pivots. For each other reordering, the refactorization phase is the same as a new
factorization."""


class CuDSSMatrixType(IntEnum):
    """The factorization that cuDSS computes, which `CuDSS(matrix_type=...)` selects."""

    GENERAL = 0
    """LU, for any square matrix."""
    SYMMETRIC = 1
    """LDL^T, for a symmetric matrix. With `diagnostics=True`, it reports the numbers of
    positive and negative eigenvalues."""
    POSITIVE_DEFINITE = 3
    """Cholesky, for a symmetric positive semidefinite matrix. It reports no
    diagnostics."""


class CuDSSMemory(IntEnum):
    """The memory that contains the numeric factors that cuDSS computes."""

    DEVICE = 0
    """The factors are in device memory only."""
    HYBRID = 1
    """The factors are in host and device memory, for factors that do not fit on the
    device."""


def select_matrix_type_id(
    operator: AbstractLinearOperator,
    diagnostics: bool = False,
    matrix_type: "CuDSSMatrixType | None" = None,
) -> int:
    """Return the cuDSS matrix type id for `operator`, from its Lineax tags.

    The ids are `0` for a general matrix (LU), `1` for a symmetric matrix (LDL^T) and
    `3` for a symmetric positive semidefinite matrix (Cholesky). cuDSS also has the
    Hermitian ids `2` and `4`. Lineax has no `is_hermitian` check, so this function does
    not return them. `CuDSS.transpose` supports them all the same.

    With `diagnostics`, a positive semidefinite operator is factorized as LDL^T.
    Cholesky reports no eigenvalue counts. It also replaces a zero pivot in a singular
    matrix without a count, so a singular matrix and a definite matrix give the same
    result.

    If `matrix_type` is given, it is returned. A symmetric `matrix_type` is not checked
    against the tags.
    """
    if matrix_type is not None:
        return int(matrix_type)
    if lx.is_symmetric(operator):
        if diagnostics:
            return 1
        return 3 if lx.is_positive_semidefinite(operator) else 1
    return 0


def select_matrix_type_id_for_sparsity_pattern(
    sparsity: SparsityPatternLike,
    diagnostics: bool = False,
    matrix_type: "CuDSSMatrixType | None" = None,
) -> int:
    """Return the cuDSS matrix type id for the `sparsity` argument that `init_symbolic`
    receives.

    Only the operators in `SparsityPatternLike` have Lineax tags. For a `BCOO`, a
    `BCSR`, a sparsity pattern tag or a coloring, the id is `0` (general), which is
    correct for each matrix. If `matrix_type` is given, it is returned.
    """
    match sparsity:
        case lx.AbstractLinearOperator():
            return select_matrix_type_id(sparsity, diagnostics, matrix_type)
        case _:
            return 0 if matrix_type is None else int(matrix_type)
