"""Contains the format-independent behavior that the two sparse operators share.

`BCOOLinearOperator` and `BCSRLinearOperator` have no common base class other than
`lineax.AbstractLinearOperator`. Their methods `mv`, `as_matrix`, `in_structure` and
`out_structure` call the `sparse_*` functions in this module. Each operator calls
`register_sparse_operator` on its own class, which registers the Lineax `singledispatch`
functions. The methods that depend on the format, such as `transpose` and `_conj`, are
in the operator classes.
"""

import jax
import jax.numpy as jnp
import jax.tree_util as jtu
from jax.experimental.sparse import BCOO, BCSR
from jaxtyping import Array, Inexact
from lineax import (
    AbstractLinearOperator,
    conj,
    diagonal,
    has_unit_diagonal,
    is_diagonal,
    is_lower_triangular,
    is_negative_semidefinite,
    is_positive_semidefinite,
    is_symmetric,
    is_tridiagonal,
    is_upper_triangular,
    linearise,
    materialise,
    tridiagonal,
)
from lineax._tags import (
    diagonal_tag,
    lower_triangular_tag,
    negative_semidefinite_tag,
    positive_semidefinite_tag,
    symmetric_tag,
    tridiagonal_tag,
    unit_diagonal_tag,
    upper_triangular_tag,
)

from splineax._dtypes import is_complex_dtype
from splineax._operators._protocols import SparseLinearOperator

__all__ = [
    "register_sparse_operator",
    "sparse_mv",
    "sparse_as_matrix",
    "sparse_in_structure",
    "sparse_out_structure",
]


def _bcoo_band(matrix: BCOO, offset: int) -> Inexact[Array, " size"]:
    """Return the diagonal band at `offset` in a two-dimensional `BCOO`, without
    materializing the dense matrix.

    Entries on the band satisfy `col - row == offset`. They are scattered (and summed,
    in case of duplicate indices) into a vector with length
    `min(rows, cols) - |offset|`, indexed by the row for the main/lower bands and by
    the column for the upper bands. Off-band entries are dropped by assigning them an
    out-of-range segment id.
    """
    rows = matrix.indices[:, 0]
    cols = matrix.indices[:, 1]
    nrows, ncols = matrix.shape
    size = min(nrows, ncols) - abs(offset)
    # Index along the band by the smaller of the two coordinates.
    segment = rows if offset >= 0 else cols
    on_band = (cols - rows) == offset
    data = jnp.where(on_band, matrix.data, 0)
    segment = jnp.where(on_band, segment, size)
    return jax.ops.segment_sum(data, segment, num_segments=size)


# The operator methods that both operator classes call.


def sparse_mv(
    matrix: Inexact[BCOO | BCSR, "a b"], vector: Inexact[Array, " b"]
) -> Inexact[Array, " a"]:
    """Return the product of a sparse matrix and a vector."""
    return matrix @ vector


def sparse_as_matrix(matrix: Inexact[BCOO | BCSR, "a b"]) -> Inexact[Array, "a b"]:
    """Return a sparse matrix as a dense array."""
    return matrix.todense()


def sparse_in_structure(
    operator: SparseLinearOperator[BCOO | BCSR],
) -> jax.ShapeDtypeStruct:
    """Return the shape and dtype of the input vector of a sparse operator."""
    matrix = operator.matrix
    _, in_size = matrix.shape
    return jax.ShapeDtypeStruct(shape=(in_size,), dtype=matrix.dtype)


def sparse_out_structure(
    operator: SparseLinearOperator[BCOO | BCSR],
) -> jax.ShapeDtypeStruct:
    """Return the shape and dtype of the output vector of a sparse operator."""
    matrix = operator.matrix
    out_size, _ = matrix.shape
    return jax.ShapeDtypeStruct(shape=(out_size,), dtype=matrix.dtype)


# The `singledispatch` implementations for both operator classes. They return the same
# results as the implementations for `lineax.MatrixLinearOperator`.


def _has_real_dtype(operator: SparseLinearOperator[BCOO | BCSR]) -> bool:
    leaves = jtu.tree_leaves(
        (sparse_in_structure(operator), sparse_out_structure(operator))
    )
    dtype = jnp.result_type(*leaves)
    return not is_complex_dtype(dtype)


def _is_symmetric(operator: SparseLinearOperator[BCOO | BCSR]) -> bool:
    if symmetric_tag in operator.tags or diagonal_tag in operator.tags:
        return True
    if (
        positive_semidefinite_tag in operator.tags
        or negative_semidefinite_tag in operator.tags
    ):
        return _has_real_dtype(operator)
    return False


def _is_diagonal(operator: SparseLinearOperator[BCOO | BCSR]) -> bool:
    return diagonal_tag in operator.tags or (
        operator.in_size() == 1 and operator.out_size() == 1
    )


def _is_tridiagonal(operator: SparseLinearOperator[BCOO | BCSR]) -> bool:
    return tridiagonal_tag in operator.tags or diagonal_tag in operator.tags


def _has_unit_diagonal(operator: SparseLinearOperator[BCOO | BCSR]) -> bool:
    return unit_diagonal_tag in operator.tags


def _is_lower_triangular(operator: SparseLinearOperator[BCOO | BCSR]) -> bool:
    return lower_triangular_tag in operator.tags


def _is_upper_triangular(operator: SparseLinearOperator[BCOO | BCSR]) -> bool:
    return upper_triangular_tag in operator.tags


def _is_positive_semidefinite(operator: SparseLinearOperator[BCOO | BCSR]) -> bool:
    return positive_semidefinite_tag in operator.tags


def _is_negative_semidefinite(operator: SparseLinearOperator[BCOO | BCSR]) -> bool:
    return negative_semidefinite_tag in operator.tags


# Used for both `linearise` and `materialise`: keep the operator sparse.
def _identity(obj: AbstractLinearOperator) -> AbstractLinearOperator:
    return obj


def _as_bcoo(matrix: BCOO | BCSR) -> BCOO:
    if isinstance(matrix, BCSR):
        return matrix.to_bcoo()

    return matrix


def _diagonal(operator: SparseLinearOperator[BCOO | BCSR]) -> Inexact[Array, " size"]:
    matrix = _as_bcoo(operator.matrix)
    return _bcoo_band(matrix, 0)


def _tridiagonal(
    operator: SparseLinearOperator[BCOO | BCSR],
) -> tuple[
    Inexact[Array, " size"], Inexact[Array, " size-1"], Inexact[Array, " size-1"]
]:
    matrix = _as_bcoo(operator.matrix)
    return _bcoo_band(matrix, 0), _bcoo_band(matrix, -1), _bcoo_band(matrix, 1)


def _conj(operator: SparseLinearOperator[BCOO | BCSR]) -> AbstractLinearOperator:
    return operator._conj()


def register_sparse_operator(cls: type[SparseLinearOperator[BCOO | BCSR]]) -> None:
    """Register the Lineax `singledispatch` functions for the sparse operator class
    `cls`, so that the Lineax solvers accept it.

    Both operator classes call this function, because they have no common base class.
    """
    is_symmetric.register(cls, _is_symmetric)
    is_diagonal.register(cls, _is_diagonal)
    is_tridiagonal.register(cls, _is_tridiagonal)
    has_unit_diagonal.register(cls, _has_unit_diagonal)
    is_lower_triangular.register(cls, _is_lower_triangular)
    is_upper_triangular.register(cls, _is_upper_triangular)
    is_positive_semidefinite.register(cls, _is_positive_semidefinite)
    is_negative_semidefinite.register(cls, _is_negative_semidefinite)
    linearise.register(cls, _identity)
    materialise.register(cls, _identity)
    diagonal.register(cls, _diagonal)
    tridiagonal.register(cls, _tridiagonal)
    conj.register(cls, _conj)
