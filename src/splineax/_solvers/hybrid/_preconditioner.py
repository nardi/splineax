"""Contains `FactorizationInverse`, the linear operator that preconditions the iterative
solver that `HybridDirectIterative` uses.

Lineax requires a preconditioner to be an `AbstractLinearOperator`. Thus
`HybridDirectIterative` passes the factorization from its direct solver to a Lineax
iterative solver as a `FactorizationInverse`. The module also registers the Lineax tag
functions for `FactorizationInverse`, so that an iterative solver can use the properties
that the inverse has.
"""

from collections.abc import Callable
from typing import Generic

import equinox as eqx
import jax
import jax.tree_util as jtu
from jaxtyping import Array, Inexact, PyTree
from lineax import (
    AbstractLinearOperator,
    diagonal_tag,
    has_unit_diagonal,
    is_diagonal,
    is_lower_triangular,
    is_negative_semidefinite,
    is_positive_semidefinite,
    is_symmetric,
    is_tridiagonal,
    is_upper_triangular,
    linearise,
    lower_triangular_tag,
    negative_semidefinite_tag,
    positive_semidefinite_tag,
    symmetric_tag,
    tridiagonal_tag,
    unit_diagonal_tag,
    upper_triangular_tag,
)

from splineax._solvers._protocols import SparseLinearSolver
from splineax._solvers.hybrid._state import DirectStateT
from splineax._typing import SolverOptions

__all__ = ["find_inverse_tags", "FactorizationInverse"]


def find_inverse_tags(operator: AbstractLinearOperator) -> frozenset[object]:
    """Return the Lineax tags that the inverse of `operator` has.

    The inverse of an invertible matrix is symmetric, positive semidefinite, negative
    semidefinite, diagonal, lower triangular or upper triangular if the matrix is. The
    inverse of a triangular or diagonal matrix with a unit diagonal also has a unit
    diagonal. The inverse of a tridiagonal matrix is not tridiagonal in general, so the
    result never contains `lineax.tridiagonal_tag`.
    """
    candidates = (
        (is_symmetric, symmetric_tag),
        (is_positive_semidefinite, positive_semidefinite_tag),
        (is_negative_semidefinite, negative_semidefinite_tag),
        (is_diagonal, diagonal_tag),
        (is_lower_triangular, lower_triangular_tag),
        (is_upper_triangular, upper_triangular_tag),
    )
    tags = {tag for tag_function, tag in candidates if tag_function(operator)}
    triangular = tags & {diagonal_tag, lower_triangular_tag, upper_triangular_tag}
    if triangular and has_unit_diagonal(operator):
        tags.add(unit_diagonal_tag)
    return frozenset(tags)


class FactorizationInverse(AbstractLinearOperator, Generic[DirectStateT]):
    """A linear operator interface to the inverse of a matrix, as stored in a direct
    solver state.

    Applying it amounts to a solve using the stored factorization. It is used to
    precondition an iterative solver.
    """

    solver: SparseLinearSolver[DirectStateT] = eqx.field(static=True)
    """The direct solver."""
    state: DirectStateT
    """The solver state that the direct solver uses, which contains the factorization."""
    options: SolverOptions = eqx.field(static=True)
    """The options that the direct solver receives on each solve."""
    structure: PyTree[jax.ShapeDtypeStruct] = eqx.field(static=True)
    """The structure that the input and output vectors have, which is the same for a
    square matrix."""
    tags: frozenset[object] = eqx.field(default=frozenset(), static=True)
    """The Lineax tags that the inverse has. `find_inverse_tags` returns them for the
    factorized operator. The Lineax tag functions return them for the inverse."""

    def mv(self, vector: PyTree[Array]) -> PyTree[Array]:
        solution, _, _ = self.solver.compute(self.state, vector, self.options)
        # The solution that a direct solver returns can have a higher precision than the
        # vector.
        return jtu.tree_map(
            lambda leaf, reference: leaf.astype(reference.dtype),
            solution,
            self.structure,
        )

    def as_matrix(self) -> Inexact[Array, "size size"]:
        raise NotImplementedError(
            "The inverse of a factorization is only available as a matrix-vector "
            "product."
        )

    def transpose(self) -> "FactorizationInverse":
        state, options = self.solver.transpose(self.state, self.options)
        # A lower triangular matrix has an upper triangular transpose, and the other way
        # around. The other tags are the same for the transpose.
        swapped = {
            lower_triangular_tag: upper_triangular_tag,
            upper_triangular_tag: lower_triangular_tag,
        }
        tags = frozenset(swapped.get(tag, tag) for tag in self.tags)
        return FactorizationInverse(self.solver, state, options, self.structure, tags)

    def in_structure(self) -> PyTree[jax.ShapeDtypeStruct]:
        return self.structure

    def out_structure(self) -> PyTree[jax.ShapeDtypeStruct]:
        return self.structure


@linearise.register(FactorizationInverse)
def _linearise_factorization_inverse(
    operator: FactorizationInverse,
) -> FactorizationInverse:
    """Return `operator` unchanged, because its `mv` is a solve, which is linear
    already."""
    return operator


def _register_tag_function(
    tag_function: Callable[[AbstractLinearOperator], bool], tag: object
) -> None:
    """Register `tag_function` for `FactorizationInverse`, so that it returns whether
    `tag` is in `tags`.

    A Lineax tag function raises `NotImplementedError` for an operator type without a
    registration, so each tag function needs one.
    """

    def has_tag(operator: FactorizationInverse) -> bool:
        return tag in operator.tags

    # Each Lineax tag function is a `functools.singledispatch` function, but ty reads
    # a plain function from its annotations.
    tag_function.register(FactorizationInverse)(has_tag)  # ty: ignore[unresolved-attribute]


_register_tag_function(is_symmetric, symmetric_tag)
_register_tag_function(is_positive_semidefinite, positive_semidefinite_tag)
_register_tag_function(is_negative_semidefinite, negative_semidefinite_tag)
_register_tag_function(is_diagonal, diagonal_tag)
_register_tag_function(is_tridiagonal, tridiagonal_tag)
_register_tag_function(is_lower_triangular, lower_triangular_tag)
_register_tag_function(is_upper_triangular, upper_triangular_tag)
_register_tag_function(has_unit_diagonal, unit_diagonal_tag)
