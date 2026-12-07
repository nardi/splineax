"""The options of `CuDSS` and the selection of the cuDSS matrix type.

The enums are public, and the solver and its tests read them without the solver
itself, so they are in a module of their own.
"""

from enum import IntEnum

import lineax as lx
from lineax import AbstractLinearOperator

from splineax.operators._sparsity_patterns import SparsityPatternLike

# cuDSS always sees the full stored matrix (both triangles), never just one, because
# `BCOO`/`BCSR` operators always store both: see `select_matrix_type_id`.
MVIEW_FULL = 0


class CuDSSReordering(IntEnum):
    """Fill-reducing reordering passed to `analyze`. Distinct from `SpsolveReordering`
    (`Spsolve`'s cuSOLVER reordering, an unrelated enum despite the similar name)."""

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
"""The reorderings under which cuDSS's refactorization phase reuses the previous pivots.
Under every other reordering it runs the same phase as a fresh factorization."""


class CuDSSMatrixType(IntEnum):
    """The factorization cuDSS runs, which `CuDSS(matrix_type=...)` can force."""

    GENERAL = 0
    """LU, for any square matrix."""
    SYMMETRIC = 1
    """LDL^T, for a symmetric matrix. Reports the inertia under `diagnostics=True`."""
    POSITIVE_DEFINITE = 3
    """Cholesky, for a symmetric positive (semi)definite matrix. Reports no diagnostics."""


class CuDSSMemory(IntEnum):
    """Where cuDSS keeps the numeric factors."""

    DEVICE = 0
    """Factors live entirely in device (GPU) memory."""
    HYBRID = 1
    """Host and device factors, for problems whose factors don't fit on the device."""


def select_matrix_type_id(
    operator: AbstractLinearOperator,
    diagnostics: bool = False,
    matrix_type: "CuDSSMatrixType | None" = None,
) -> int:
    """The cuDSS matrix-type id for `operator`, read off its lineax tags.

    `0` general (LU), `1` symmetric (LDL^T), `3` symmetric positive semidefinite
    (Cholesky). cuDSS also has Hermitian ids (`2`, `4`), but lineax has no
    `is_hermitian` check to drive them from here, so they never come out of this
    function. `CuDSS.transpose`'s Hermitian handling is written to support them anyway,
    for when that tag exists to select one.

    With `diagnostics`, a positive semidefinite operator is factored as LDL^T instead.
    Cholesky reports no counts, and it replaces the zero pivot of a singular matrix by a
    healthy-looking one without counting it, so it cannot tell a singular matrix from a
    definite one.

    An explicit `matrix_type` overrides all of this. It is the caller's word that the
    matrix has that structure, so a symmetric type is not checked against the tags.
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
    """The cuDSS matrix-type id for a bare `init_symbolic` sparsity pattern.

    Only the operator forms of `SparsityPatternLike` carry lineax tags. A bare `BCOO`/`BCSR`, tag
    or coloring carries none, so there is nothing to read and this falls back to `0`
    (general), the always-correct choice, unless the caller forces a `matrix_type`.
    """
    match sparsity:
        case lx.AbstractLinearOperator():
            return select_matrix_type_id(sparsity, diagnostics, matrix_type)
        case _:
            return 0 if matrix_type is None else int(matrix_type)
