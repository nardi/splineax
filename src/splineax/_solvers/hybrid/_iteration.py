"""Contains the iterative solve that `HybridDirectIterative` runs with a factorization
as the preconditioner.

`HybridDirectIterative` runs the same iteration with a stale factorization and with a
factorization for the current operator, with different maximum numbers of steps. The
iteration is in this module, so that `_solver.py` contains only the decisions between
the two.
"""

import jax
import jax.numpy as jnp
from jaxtyping import Array, Bool, Float, Integer, PyTree
from lineax import AbstractLinearOperator, is_negative_semidefinite
from lineax._solve import AbstractLinearSolver

from splineax._solvers._protocols import SparseLinearSolver
from splineax._solvers.hybrid._preconditioner import (
    FactorizationInverse,
    find_inverse_tags,
)
from splineax._solvers.hybrid._state import DirectStateT
from splineax._solvers.iterative import compute_residual_norm
from splineax._typing import SolverOptions

__all__ = ["iterate_with_factorization"]


def iterate_with_factorization(
    direct: SparseLinearSolver[DirectStateT],
    solver: AbstractLinearSolver[PyTree],
    operator: AbstractLinearOperator,
    vector: PyTree[Array],
    inner_state: PyTree[Array],
    options: SolverOptions,
    threshold: Float[Array, ""],
    max_restarts: int,
    needs_positive_semidefinite: bool,
) -> tuple[PyTree[Array], Integer[Array, ""]]:
    """Solve with the iterative solver, with the factorization that `inner_state`
    contains as the preconditioner.

    The initial guess is one solve with the factorization. Each iterative solver pass
    starts from the current solution, and runs only if the true residual is above
    `threshold`. The loop runs at most `1 + max_restarts` passes. If the initial guess
    is within the threshold, no pass runs. This also prevents a Krylov solver from a
    start with a residual that is exactly zero. Returns the solution and the number of
    steps.

    `direct` is the solver that created `inner_state`. Set `needs_positive_semidefinite`
    if the iterative solver needs a positive semidefinite preconditioner, such as `CG`.
    If the operator is negative semidefinite, `CG` negates the operator but not the
    preconditioner. Thus the preconditioner is the negated inverse in this case.
    """
    inverse = FactorizationInverse(
        direct,
        inner_state,
        options,
        operator.in_structure(),
        find_inverse_tags(operator),
    )
    preconditioner: AbstractLinearOperator = inverse
    if needs_positive_semidefinite and is_negative_semidefinite(inverse):
        preconditioner = -inverse

    def above_target(solution: PyTree[Array]) -> Bool[Array, ""]:
        return ~(compute_residual_norm(operator, solution, vector) <= threshold)

    def needs_pass(
        carry: tuple[PyTree[Array], Integer[Array, ""], Integer[Array, ""]],
    ) -> Bool[Array, ""]:
        solution, _, passes = carry
        return (passes < 1 + max_restarts) & above_target(solution)

    def run_pass(
        carry: tuple[PyTree[Array], Integer[Array, ""], Integer[Array, ""]],
    ) -> tuple[PyTree[Array], Integer[Array, ""], Integer[Array, ""]]:
        solution, steps, passes = carry
        iterative_state = solver.init(operator, {"preconditioner": preconditioner})
        new_solution, _, stats = solver.compute(
            iterative_state,
            vector,
            {"preconditioner": preconditioner, "y0": solution},
        )
        new_steps = jnp.asarray(stats["num_steps"], dtype=jnp.int32)
        return new_solution, steps + new_steps, passes + 1

    solution, steps, _ = jax.lax.while_loop(
        needs_pass,
        run_pass,
        (inverse.mv(vector), jnp.array(0, dtype=jnp.int32), jnp.array(0)),
    )
    return solution, steps
