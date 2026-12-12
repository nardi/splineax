"""Defines `BCOOLinearOperator`, a Lineax operator that contains a
`jax.experimental.sparse.BCOO` matrix.

The behavior that the operator has in common with `BCSRLinearOperator` is in
`_operations.py`. This module contains only the methods that depend on the COO format.
"""

import equinox as eqx
import jax
import jax.numpy as jnp
from jax.experimental.sparse import BCOO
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
from ._sparsity_pattern_tags import sparse_indices_sorted

__all__ = ["BCOOLinearOperator"]


class BCOOLinearOperator(AbstractLinearOperator):
    """A linear operator that contains a two-dimensional `jax.experimental.sparse.BCOO`
    matrix.

    If the matrix has shape `(a, b)`, then `mv` takes a vector with shape `(b,)` and
    returns a vector with shape `(a,)`.
    """

    matrix: Inexact[BCOO, "a b"]
    tags: frozenset[object] = eqx.field(static=True)

    def __init__(
        self, matrix: Inexact[BCOO, "a b"], tags: object | frozenset[object] = ()
    ):
        """**Arguments:**

        - `matrix`: a two-dimensional `BCOO` matrix with shape `(a, b)`.
        - `tags`: tags that state properties that the matrix has, such as symmetry or
            positive definiteness. The properties are not checked, and an incorrect tag
            can give incorrect results elsewhere. If `matrix` has `indices_sorted`, the
            operator also gets the `sparse_indices_sorted` tag, so a solver can skip its
            sort.
        """
        if matrix.ndim != 2:
            raise ValueError(
                "`BCOOLinearOperator(matrix=...)` should be 2-dimensional."
            )
        if not jnp.issubdtype(matrix.dtype, jnp.inexact):
            matrix = BCOO(
                (matrix.data.astype(float), matrix.indices),
                shape=matrix.shape,
                indices_sorted=matrix.indices_sorted,
            )
        self.matrix = matrix
        tags = _frozenset(tags)
        # A solver can skip its sort for a sorted matrix, so the operator records the
        # order with a tag.
        if matrix.indices_sorted:
            tags = tags | {sparse_indices_sorted}
        self.tags = tags

    def mv(self, vector: Inexact[Array, " b"]) -> Inexact[Array, " a"]:
        return sparse_mv(self.matrix, vector)

    def as_matrix(self) -> Inexact[Array, "a b"]:
        return sparse_as_matrix(self.matrix)

    def transpose(self) -> "BCOOLinearOperator":
        if is_symmetric(self):
            return self
        matrix_T: BCOO = self.matrix.T
        return BCOOLinearOperator(matrix_T, transpose_tags(self.tags))

    def in_structure(self) -> jax.ShapeDtypeStruct:
        return sparse_in_structure(self)

    def out_structure(self) -> jax.ShapeDtypeStruct:
        return sparse_out_structure(self)

    def _conj(self) -> "BCOOLinearOperator":
        matrix = BCOO(
            (self.matrix.data.conj(), self.matrix.indices),
            shape=self.matrix.shape,
            indices_sorted=self.matrix.indices_sorted,
            unique_indices=self.matrix.unique_indices,
        )
        return BCOOLinearOperator(matrix, self.tags)


register_sparse_operator(BCOOLinearOperator)
