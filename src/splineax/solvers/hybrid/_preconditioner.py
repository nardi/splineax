"""Contains `FactorizationInverse`, the linear operator that preconditions the iterative
solver of `HybridDirectIterative`.

Lineax requires a preconditioner to be an `AbstractLinearOperator`. Thus
`HybridDirectIterative` passes the factorization of its direct solver to a Lineax
iterative solver as a `FactorizationInverse`. The module also registers the Lineax tag
functions for `FactorizationInverse`.
"""

from typing import Generic

import equinox as eqx
import jax
import jax.tree_util as jtu
from jaxtyping import Array, Inexact, PyTree
from lineax import (
    AbstractLinearOperator,
    has_unit_diagonal,
    is_diagonal,
    is_lower_triangular,
    is_negative_semidefinite,
    is_positive_semidefinite,
    is_symmetric,
    is_tridiagonal,
    is_upper_triangular,
    linearise,
)

from splineax._typing import SolverOptions
from splineax.solvers._protocols import SparseLinearSolver
from splineax.solvers.hybrid._state import DirectStateT


class FactorizationInverse(AbstractLinearOperator, Generic[DirectStateT]):
    """A linear operator interface to the inverse of a matrix, as stored in a direct
    solver state.

    Applying it amounts to a solve using the stored factorization. It is used to
    precondition an iterative solver.
    """

    solver: SparseLinearSolver[DirectStateT] = eqx.field(static=True)
    """The direct solver."""
    state: DirectStateT
    """The solver state of the direct solver, which contains the factorization."""
    options: SolverOptions = eqx.field(static=True)
    """The options that the direct solver receives on each solve."""
    structure: PyTree[jax.ShapeDtypeStruct] = eqx.field(static=True)
    """The structure of the input and output vectors, which is the same for a square
    matrix."""
    positive_semidefinite: bool = eqx.field(default=False, static=True)
    """Whether the inverse is symmetric and positive semidefinite. The inverse has these
    properties if the factorized matrix has them. `CG` requires them of its
    preconditioner."""

    def mv(self, vector: PyTree[Array]) -> PyTree[Array]:
        solution, _, _ = self.solver.compute(self.state, vector, self.options)
        # The solution of a direct solver can have a higher precision than the vector.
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
        return FactorizationInverse(
            self.solver, state, options, self.structure, self.positive_semidefinite
        )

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


@is_symmetric.register(FactorizationInverse)
@is_positive_semidefinite.register(FactorizationInverse)
def _is_symmetric_factorization_inverse(operator: FactorizationInverse) -> bool:
    """Return `positive_semidefinite` for the symmetric and the positive semidefinite
    tags.

    The inverse of a symmetric indefinite matrix is also symmetric, but this function
    returns false for it. Each Lineax tag function can return false when a property is
    not known. Lineax reads only `is_positive_semidefinite` of a preconditioner, in
    `CG`.
    """
    return operator.positive_semidefinite


@is_negative_semidefinite.register(FactorizationInverse)
@is_diagonal.register(FactorizationInverse)
@is_tridiagonal.register(FactorizationInverse)
@is_lower_triangular.register(FactorizationInverse)
@is_upper_triangular.register(FactorizationInverse)
@has_unit_diagonal.register(FactorizationInverse)
def _has_no_tag_factorization_inverse(operator: FactorizationInverse) -> bool:
    """Return false for each other Lineax tag function.

    A Lineax tag function raises `NotImplementedError` for an operator type without a
    registration, so each tag function is registered. False means that a property is not
    known, which is correct for each matrix. Some properties can hold, for example the
    inverse of a triangular matrix is triangular, but Lineax does not read them for a
    preconditioner.
    """
    return False
