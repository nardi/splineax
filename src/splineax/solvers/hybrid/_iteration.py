"""The iterative solve of `HybridDirectIterative` with a factorization as
preconditioner.

The hybrid solver runs the same iteration with a stale and with a current factorization,
with different step caps. This module contains that iteration, so that the solver module
contains only the decisions between the two.
"""

import jax
import jax.numpy as jnp
from jaxtyping import Array, Bool, Float, Integer, PyTree
from lineax import (
    AbstractLinearOperator,
)
from lineax._solve import AbstractLinearSolver

from splineax._typing import SolverOptions
from splineax.solvers._protocols import SparseLinearSolver
from splineax.solvers.hybrid._preconditioner import FactorizationInverse
from splineax.solvers.hybrid._state import DirectStateT
from splineax.solvers.iterative._residual import compute_residual_norm


def iterate_with_factorization(
    direct: SparseLinearSolver[DirectStateT],
    solver: AbstractLinearSolver[PyTree],
    operator: AbstractLinearOperator,
    vector: PyTree[Array],
    inner_state: PyTree[Array],
    options: SolverOptions,
    threshold: Float[Array, ""],
    max_restarts: int,
    positive_semidefinite: bool,
) -> tuple[PyTree[Array], Integer[Array, ""]]:
    """Solve with the iterative solver, preconditioned by the factorization.

    The start is one direct solve. Each pass of the iterative solver then starts from
    the current solution, and runs while the true residual is above `threshold`. The
    loop allows one pass and up to `max_restarts` more. A start that is already
    within the threshold runs no pass, which also keeps a Krylov method away from a
    residual of exactly zero. Returns the solution and the number of steps taken.

    `direct` is the solver of `inner_state`. Set `positive_semidefinite` when the
    iterative solver needs a positive semidefinite preconditioner, such as `CG`.
    """
    inverse = FactorizationInverse(
        direct,
        inner_state,
        options,
        operator.in_structure(),
        positive_semidefinite,
    )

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
        iterative_state = solver.init(operator, {"preconditioner": inverse})
        new_solution, _, stats = solver.compute(
            iterative_state,
            vector,
            {"preconditioner": inverse, "y0": solution},
        )
        new_steps = jnp.asarray(stats["num_steps"], dtype=jnp.int32)
        return new_solution, steps + new_steps, passes + 1

    solution, steps, _ = jax.lax.while_loop(
        needs_pass,
        run_pass,
        (inverse.mv(vector), jnp.array(0, dtype=jnp.int32), jnp.array(0)),
    )
    return solution, steps
