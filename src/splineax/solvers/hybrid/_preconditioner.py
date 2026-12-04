"""The inverse of a factorization, as the preconditioner of an iterative solver.

`HybridDirectIterative` passes the factorization of its direct solver to a Lineax
iterative solver. Lineax reads a preconditioner as an `AbstractLinearOperator`, so the
factorization is wrapped in one, together with the Lineax tag functions that it needs.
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
    """The inverse of the matrix in a direct solver state, as a linear operator.

    Applying it is a solve against the stored factorization. It is the preconditioner
    of the iterative solver.
    """

    solver: SparseLinearSolver[DirectStateT] = eqx.field(static=True)
    """The direct solver."""
    state: DirectStateT
    """The state of the direct solver."""
    options: SolverOptions = eqx.field(static=True)
    """The options that the direct solver receives on each solve."""
    structure: PyTree[jax.ShapeDtypeStruct] = eqx.field(static=True)
    """The structure of the vectors, which is the same on both sides for a square
    matrix."""
    positive_semidefinite: bool = eqx.field(default=False, static=True)
    """Whether the inverse is symmetric and positive semidefinite, which holds when the
    matrix is. A conjugate gradient solver needs this of its preconditioner."""

    def mv(self, vector: PyTree[Array]) -> PyTree[Array]:
        solution, _, _ = self.solver.compute(self.state, vector, self.options)
        # A direct solver may work in a higher precision than the vector.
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
    """The operator is applied through a solve, which is already linear and not
    traced."""
    return operator


@is_symmetric.register(FactorizationInverse)
@is_positive_semidefinite.register(FactorizationInverse)
def _is_symmetric_factorization_inverse(operator: FactorizationInverse) -> bool:
    return operator.positive_semidefinite


@is_negative_semidefinite.register(FactorizationInverse)
@is_diagonal.register(FactorizationInverse)
@is_tridiagonal.register(FactorizationInverse)
@is_lower_triangular.register(FactorizationInverse)
@is_upper_triangular.register(FactorizationInverse)
@has_unit_diagonal.register(FactorizationInverse)
def _has_no_tag_factorization_inverse(operator: FactorizationInverse) -> bool:
    return False
