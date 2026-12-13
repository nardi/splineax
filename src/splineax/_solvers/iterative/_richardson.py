"""Contains the `Richardson` solver, which performs preconditioned iterative refinement.

Lineax has no Richardson iteration. `HybridDirectIterative` uses it to refine a solution
with a factorization as the preconditioner, and it is also exposed for use as a Lineax
solver.
"""

import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, Bool, Integer, PyTree
from lineax import AbstractLinearOperator, conj
from lineax._solution import RESULTS
from lineax._solve import AbstractLinearSolver
from lineax._solver.misc import preconditioner_and_y0

from splineax._operators import prepare_solver_state_operator
from splineax._profiling import record_operation
from splineax._solvers.iterative._residual import (
    add_trees,
    compute_convergence_threshold,
    compute_tree_norm,
    subtract_trees,
)
from splineax._typing import SolverOptions, SolveStatistics

__all__ = ["Richardson"]


class _RichardsonState(eqx.Module):
    """The solver state that `Richardson` uses, which contains only the operator."""

    operator: AbstractLinearOperator
    """The operator with which the residuals are computed."""


class Richardson(AbstractLinearSolver[_RichardsonState]):
    """Preconditioned Richardson iteration, also known as iterative refinement.

    Starting from `y0`, each step adds the preconditioner applied to the residual,
    `y = y + M (b - A y)`. With the inverse of a factorization as the preconditioner,
    each step is one solve with the factorization and one matrix-vector product.

    It accepts the same `options` as the Lineax Krylov solvers. The default
    `preconditioner` is the identity, and the default `y0` is zeros. The iteration stops
    when `||b - A y|| <= rtol * ||b|| + atol`, or after `max_steps` steps. The relative
    part has a floor that is 100 times the machine epsilon for the working precision.
    """

    rtol: float = eqx.field(static=True)
    atol: float = eqx.field(default=0.0, static=True)
    max_steps: int = eqx.field(default=10, static=True)

    def init(
        self, operator: AbstractLinearOperator, options: SolverOptions
    ) -> _RichardsonState:
        del options
        return _RichardsonState(prepare_solver_state_operator(operator))

    def compute(
        self,
        state: _RichardsonState,
        vector: PyTree[Array],
        options: SolverOptions,
    ) -> tuple[PyTree[Array], RESULTS, SolveStatistics]:
        operator = state.operator
        preconditioner, initial_guess = preconditioner_and_y0(operator, vector, options)
        initial_residual = subtract_trees(vector, operator.mv(initial_guess))
        threshold = (
            compute_convergence_threshold(operator, vector, self.rtol) + self.atol
        )

        # If the initial guess is within the tolerance, no step runs and nothing is
        # recorded, so the profile shows no refinement. The `condition` that
        # `record_operation` receives is a traced value and not a `jax.lax.cond`,
        # because a record in a branch would be made for both branches under `jax.vmap`.
        started = (compute_tree_norm(initial_residual) > threshold) & (
            self.max_steps > 0
        )
        initial_guess, initial_residual = record_operation(
            (initial_guess, initial_residual),
            "refine_start",
            "Richardson",
            dynamic={
                "residual_norm": compute_tree_norm(initial_residual),
                "threshold": threshold,
            },
            condition=started,
        )

        def keep_going(
            carry: tuple[PyTree[Array], PyTree[Array], Integer[Array, ""]],
        ) -> Bool[Array, ""]:
            _, residual, step = carry
            return (step < self.max_steps) & (compute_tree_norm(residual) > threshold)

        def refine(
            carry: tuple[PyTree[Array], PyTree[Array], Integer[Array, ""]],
        ) -> tuple[PyTree[Array], PyTree[Array], Integer[Array, ""]]:
            solution, residual, step = carry
            solution = add_trees(solution, preconditioner.mv(residual))
            residual = subtract_trees(vector, operator.mv(solution))
            solution, residual = record_operation(
                (solution, residual),
                "refine_step",
                "Richardson",
                dynamic={
                    "step": step + 1,
                    "residual_norm": compute_tree_norm(residual),
                },
            )
            return solution, residual, step + 1

        solution, residual, steps = jax.lax.while_loop(
            keep_going, refine, (initial_guess, initial_residual, jnp.array(0))
        )
        converged = compute_tree_norm(residual) <= threshold
        solution = record_operation(
            solution,
            "refine_result",
            "Richardson",
            dynamic={
                "step": steps,
                "residual_norm": compute_tree_norm(residual),
                "converged": converged,
            },
            condition=started,
        )
        result = RESULTS.where(converged, RESULTS.successful, RESULTS.max_steps_reached)
        stats = {"num_steps": steps, "max_steps": self.max_steps}
        return solution, result, stats

    def transpose(
        self, state: _RichardsonState, options: SolverOptions
    ) -> tuple[_RichardsonState, SolverOptions]:
        transposed_options = {}
        if "preconditioner" in options:
            transposed_options["preconditioner"] = options["preconditioner"].transpose()
        return _RichardsonState(state.operator.transpose()), transposed_options

    def conj(
        self, state: _RichardsonState, options: SolverOptions
    ) -> tuple[_RichardsonState, SolverOptions]:
        conjugated_options = {}
        if "preconditioner" in options:
            conjugated_options["preconditioner"] = conj(options["preconditioner"])
        return _RichardsonState(conj(state.operator)), conjugated_options

    def assume_full_rank(self) -> bool:
        return True


Richardson.__init__.__doc__ = """**Arguments:**

- `rtol`: the target relative residual, `||b - A y|| <= rtol * ||b||`.
- `atol`: an absolute residual added to the target. Defaults to `0`.
- `max_steps`: the maximum number of steps. Defaults to `10`.
"""
