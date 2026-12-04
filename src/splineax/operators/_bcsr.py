"""The `BCSRLinearOperator`, a Lineax operator for a `jax.experimental.sparse.BCSR`
matrix.

The behavior that the operator has in common with `BCOOLinearOperator` is in
`_operations.py`. This module contains only the methods that depend on the CSR format.
"""

import equinox as eqx
import jax
import jax.numpy as jnp
from jax.experimental.sparse import BCSR
from jaxtyping import Array, Inexact
from lineax import AbstractLinearOperator, is_symmetric
from lineax._operator import _frozenset
from lineax._tags import transpose_tags

from ._operations import (
    register_sparse_operator,
    sparse_as_matrix,
    sparse_in_structure,
    sparse_mv,
    sparse_out_structure,
)
from ._sparse_formats import transpose_bcsr
from ._sparsity_pattern_tags import (
    ContentSparsityPatternTag,
    select_sparsity_pattern_tag,
    sparse_indices_sorted,
)


class BCSRLinearOperator(AbstractLinearOperator):
    """Wraps a `jax.experimental.sparse.BCSR` array into a linear operator.

    If the matrix has shape `(a, b)` then matrix-vector multiplication (`self.mv`) is
    defined in the usual way: as accepting a vector of shape `(b,)` and returning a
    vector of shape `(a,)`.
    """

    matrix: Inexact[BCSR, "a b"]
    tags: frozenset[object] = eqx.field(static=True)

    def __init__(
        self, matrix: Inexact[BCSR, "a b"], tags: object | frozenset[object] = ()
    ):
        """**Arguments:**

        - `matrix`: a two-dimensional `BCSR` array. For an array with shape `(a, b)`
            then this operator can perform matrix-vector products on a vector of shape
            `(b,)` to return a vector of shape `(a,)`.
        - `tags`: any tags indicating whether this matrix has any particular properties,
            like symmetry or positive-definite-ness. Note that these properties are
            unchecked and you may get incorrect values elsewhere if these tags are
            wrong. A matrix carrying `indices_sorted` adds the `sparse_indices_sorted`
            tag automatically, so a solver can skip its sort.
        """
        if matrix.ndim != 2:
            raise ValueError(
                "`BCSRLinearOperator(matrix=...)` should be 2-dimensional."
            )
        if not jnp.issubdtype(matrix.dtype, jnp.inexact):
            matrix = BCSR(
                (matrix.data.astype(jnp.float32), matrix.indices, matrix.indptr),
                shape=matrix.shape,
                indices_sorted=matrix.indices_sorted,
            )
        self.matrix = matrix
        tags = _frozenset(tags)
        # A sorted matrix lets a solver skip its sort, so record that through the tag.
        if matrix.indices_sorted:
            tags = tags | {sparse_indices_sorted}
        self.tags = tags

    def mv(self, vector: Inexact[Array, " b"]) -> Inexact[Array, " a"]:
        return sparse_mv(self.matrix, vector)

    def as_matrix(self) -> Inexact[Array, "a b"]:
        return sparse_as_matrix(self.matrix)

    def transpose(self) -> "BCSRLinearOperator":
        if is_symmetric(self):
            return self
        matrix_T = transpose_bcsr(self.matrix)
        return BCSRLinearOperator(matrix_T, _row_major_pattern_tags(self.tags))

    def in_structure(self) -> jax.ShapeDtypeStruct:
        return sparse_in_structure(self)

    def out_structure(self) -> jax.ShapeDtypeStruct:
        return sparse_out_structure(self)

    def _conj(self) -> "BCSRLinearOperator":
        matrix = BCSR(
            (self.matrix.data.conj(), self.matrix.indices, self.matrix.indptr),
            shape=self.matrix.shape,
            indices_sorted=self.matrix.indices_sorted,
            unique_indices=self.matrix.unique_indices,
        )
        return BCSRLinearOperator(matrix, self.tags)


def _row_major_pattern_tags(tags: frozenset[object]) -> frozenset[object]:
    """Transpose `tags` for a `BCSR` matrix, whose entries are always row-major sorted.

    The transposed pattern tag keeps the entry order of the original, which is
    column-major for the transposed matrix. A content tag is sorted to match the
    transposed `BCSR`. An identity tag carries no indices, so it needs no change.
    """
    transposed_tags = transpose_tags(tags)
    pattern_tag = select_sparsity_pattern_tag(transposed_tags)
    if not isinstance(pattern_tag, ContentSparsityPatternTag):
        return transposed_tags
    return (transposed_tags - {pattern_tag}) | {pattern_tag.sort_row_major()}


register_sparse_operator(BCSRLinearOperator)
