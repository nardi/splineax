"""A weak stateful solver that does one Jacobi sweep per solve.

The tests of `IterativeRefinement` and Richardson iteration use this solver as the inner
solver. With it, the refinement loop is the Jacobi iteration, so the tests can count the
steps and reach the limit on the number of steps.
"""

from typing import cast

import equinox as eqx
import jax.numpy as jnp
import lineax as lx
from jaxtyping import Array, Inexact, PyTree
from lineax import AbstractLinearOperator
from lineax._solution import RESULTS

from splineax import IterativeRefinement
from splineax._operators._sparsity_patterns import SparsityPatternLike
from splineax._solvers._protocols import SparseLinearSolver
from splineax._solvers.hybrid._solver import HybridDirectIterative
from splineax._typing import SolverOptions, SolveStatistics


class JacobiState(eqx.Module):
    """The state of `JacobiSolver`."""

    diagonal: Inexact[Array, " size"]
    """The diagonal of the operator."""
    operator: AbstractLinearOperator
    """The operator, which `transpose` reads."""

    def release(self) -> None:
        """No-op, since a Jacobi state owns nothing to free."""


class JacobiSolver(lx.AbstractLinearSolver[JacobiState]):
    """A weak stateful solver that computes `x = b / diag(A)`.

    The result is close to `A^-1 b` only when `A` is strongly diagonally dominant.
    """

    def init(
        self, operator: AbstractLinearOperator, options: SolverOptions = {}
    ) -> JacobiState:
        del options
        return JacobiState(jnp.diag(operator.as_matrix()), operator)

    def init_symbolic(
        self, sparsity: SparsityPatternLike, options: SolverOptions = {}
    ) -> JacobiState:
        """Raise, because a Jacobi sweep needs the values of the diagonal.

        The method is present only because `SparseLinearSolver` requires it.
        """
        raise NotImplementedError("`JacobiSolver` has no symbolic phase.")

    def update(
        self,
        state: JacobiState,
        operator: AbstractLinearOperator,
        options: SolverOptions = {},
    ) -> JacobiState:
        return self.init(operator, options)

    def compute(
        self, state: JacobiState, vector: PyTree[Array], options: SolverOptions
    ) -> tuple[PyTree[Array], RESULTS, SolveStatistics]:
        del options
        return vector / state.diagonal, RESULTS.successful, {}

    def transpose(
        self, state: JacobiState, options: SolverOptions
    ) -> tuple[JacobiState, SolverOptions]:
        del options
        transposed = state.operator.transpose()
        return JacobiState(jnp.diag(transposed.as_matrix()), transposed), {}

    def conj(
        self, state: JacobiState, options: SolverOptions
    ) -> tuple[JacobiState, SolverOptions]:
        del options
        return state, {}

    def assume_full_rank(self) -> bool:
        return True


class UntrackedJacobiSolver(lx.AbstractLinearSolver[JacobiState]):
    """A Jacobi solver with the stateful API, whose state has no `track` method.

    The solvers of splineax all return trackable states. With this solver, the tests reach
    the code for a state that does not track solutions.
    """

    full_rank: bool = True
    """The value that `assume_full_rank` returns."""
    jacobi: JacobiSolver = JacobiSolver()
    """The solver that does the work of each method."""

    def init(
        self, operator: lx.AbstractLinearOperator, options: SolverOptions
    ) -> JacobiState:
        return self.jacobi.init(operator, options)

    def update(
        self,
        state: JacobiState,
        operator: lx.AbstractLinearOperator,
        options: SolverOptions,
    ) -> JacobiState:
        return self.jacobi.update(state, operator, options)

    def compute(
        self, state: JacobiState, vector: PyTree[Array], options: SolverOptions
    ) -> tuple[PyTree[Array], RESULTS, SolveStatistics]:
        return self.jacobi.compute(state, vector, options)

    def update_and_compute(
        self,
        state: JacobiState,
        operator: lx.AbstractLinearOperator,
        vector: PyTree[Array],
        options: SolverOptions,
    ) -> tuple[PyTree[Array], RESULTS, SolveStatistics, JacobiState]:
        """Update the state, then compute the solution."""
        updated = self.update(state, operator, options)
        value, result, stats = self.compute(updated, vector, options)
        return value, result, stats, updated

    def transpose(
        self, state: JacobiState, options: SolverOptions
    ) -> tuple[JacobiState, SolverOptions]:
        return self.jacobi.transpose(state, options)

    def conj(
        self, state: JacobiState, options: SolverOptions
    ) -> tuple[JacobiState, SolverOptions]:
        return self.jacobi.conj(state, options)

    def assume_full_rank(self) -> bool:
        return self.full_rank


def create_jacobi_refinement(
    tol: float, max_steps: int
) -> HybridDirectIterative[JacobiState]:
    """Wrap a `JacobiSolver` in `IterativeRefinement`."""
    # `JacobiSolver` implements only `AbstractLinearSolver`, so it does not satisfy the
    # `SparseLinearSolver` Protocol. `IterativeRefinement` calls only the methods that
    # `JacobiSolver` has.
    solver = cast(SparseLinearSolver[JacobiState], JacobiSolver())
    return IterativeRefinement(solver, tol=tol, max_steps=max_steps)
