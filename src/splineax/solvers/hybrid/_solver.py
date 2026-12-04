"""Hybrid direct and iterative solving for sparse systems.

A direct solver factors a matrix once and then solves cheaply, but a new matrix needs a
new factorization. When the matrix changes slowly, the factorization of an earlier
matrix is still a good approximation of the inverse. `HybridDirectIterative` uses that
factorization as the preconditioner of an iterative solver, and only factors again when
the iterative solve cannot reach the tolerance within a small number of steps.

The iterative solver is one of the options in `IterativeOptions`. `RichardsonOptions`
repeats the direct solve on the residual, which is iterative refinement. The Krylov
options (`GMRESOptions`) use the same factorization as their preconditioner.

Every result is checked against the true residual `||b - A x||`. A solution that passes
the check is returned as it is. One that fails, after a fresh factorization of the
current matrix, is returned as NaN with a failed result. So the hybrid reaches the
tolerance whenever a direct solve followed by refinement would.
"""

import dataclasses
from functools import cached_property

import equinox as eqx
import equinox.internal as eqxi
import jax.numpy as jnp
import jax.tree_util as jtu
from jaxtyping import Array, PyTree
from lineax import (
    AbstractLinearOperator,
    conj,
)
from lineax._misc import inexact_asarray
from lineax._solution import RESULTS
from lineax._solve import AbstractLinearSolver

from splineax._typing import SolverOptions, SolveStatistics
from splineax.operators._coercion import prepare_solver_state_operator
from splineax.operators._sparsity_patterns import SparsityPatternLike
from splineax.profiling._recording import compute_scope, record_operation
from splineax.solvers._control_flow import (
    conditional_update,
    select_pytree,
    skip_unless,
)
from splineax.solvers._protocols import SparseLinearSolver
from splineax.solvers.direct._validation import check_numeric_factorization
from splineax.solvers.hybrid._factorization_reuse import (
    FactorizationReuseDisabled,
    FactorizationReuseOptions,
    is_factorization_reusable,
    select_reuse_options,
    should_try_stale_factorization,
    update_reuse_counters,
)
from splineax.solvers.hybrid._iteration import iterate_with_factorization
from splineax.solvers.hybrid._state import (
    DirectStateT,
    HybridState,
    create_initial_hybrid_state,
)
from splineax.solvers.iterative._options import (
    CGOptions,
    GMRESOptions,
    SupportedIterativeOptions,
)
from splineax.solvers.iterative._residual import (
    check_vector_structure,
    compute_convergence_threshold,
    compute_residual_norm,
    replace_with_nan_unless_accepted,
)


class HybridDirectIterative(AbstractLinearSolver[HybridState[DirectStateT]]):
    """A direct solver and an iterative solver that share one factorization.

    The direct solver factors the matrix, and the iterative solver uses that
    factorization as its preconditioner. When a solve gets a new operator and
    `reuse_direct` is on, the factorization of the previous operator is tried first. The
    iterative solve runs with a low step cap (`max_steps_stale`). If its true residual
    reaches the tolerance, the old factorization stays. Otherwise the factorization is
    made again for the new operator, and the iterative solve runs with the high step cap
    (`max_steps`).

    The factorization is only reused when the operators share a sparsity pattern tag
    (see `find_sparsity_pattern_tag`), and only through `update_and_compute`, which
    `linear_solve` uses. Plain `update` always makes a new factorization. Reuse covers
    solves that are not differentiated. A derivative solve updates the factorization
    first.

    A solution that never reaches the tolerance is returned as NaN with the result
    `max_steps_reached`. Reuse never causes this, because the check after a new
    factorization is the same as without reuse.

    The wrapped solver must be square and nonsingular.
    """

    direct: SparseLinearSolver[DirectStateT]
    """The direct solver."""
    iterative: SupportedIterativeOptions = GMRESOptions()
    """The iterative solver, with the options that are specific to it."""
    reuse_direct: bool | FactorizationReuseOptions = True
    """Whether to try the factorization of the previous operator first. `False` makes a
    new factorization for each new operator."""
    tol: float = eqx.field(default=1e-10, static=True)
    """The target relative residual, `||b - A x|| <= tol * ||b||`."""

    @cached_property
    def _stale_solver(self) -> AbstractLinearSolver[PyTree]:
        """The iterative solver for a factorization of an earlier operator."""
        return self.iterative.build(self.tol, self.iterative.max_steps_stale)

    @cached_property
    def _fresh_solver(self) -> AbstractLinearSolver[PyTree]:
        """The iterative solver for a factorization of the current operator."""
        return self.iterative.build(self.tol, self.iterative.max_steps)

    @cached_property
    def _reuse_options(self) -> FactorizationReuseDisabled | FactorizationReuseOptions:
        """The options for reuse, read from `reuse_direct`."""
        return select_reuse_options(self.reuse_direct)

    def init(
        self, operator: AbstractLinearOperator, options: SolverOptions = {}
    ) -> HybridState[DirectStateT]:
        return create_initial_hybrid_state(
            self.direct.init(operator, options), operator
        )

    def init_symbolic(
        self, sparsity: SparsityPatternLike, options: SolverOptions = {}
    ) -> HybridState[DirectStateT]:
        """Analyze a sparsity pattern through the direct solver.

        The state has no operator, so `update` must give it one before a solve. This
        raises `AttributeError` if the direct solver has no symbolic phase.
        """
        return create_initial_hybrid_state(
            self.direct.init_symbolic(sparsity, options), None
        )

    def update(
        self,
        state: HybridState[DirectStateT],
        operator: AbstractLinearOperator,
        options: SolverOptions = {},
    ) -> HybridState[DirectStateT]:
        """Fold a new operator into `state` through the direct solver.

        This makes a new factorization, so the returned state is not stale. It returns
        the same state object when the direct solver did, so an unchanged operator is a
        no-op.
        """
        inner_state = self.direct.update(state.inner_state, operator, options)
        if inner_state is state.inner_state:
            return state
        return create_initial_hybrid_state(inner_state, operator)

    def update_and_compute(
        self,
        state: HybridState[DirectStateT],
        operator: AbstractLinearOperator,
        vector: PyTree[Array],
        options: SolverOptions,
    ) -> tuple[PyTree[Array], RESULTS, SolveStatistics, HybridState[DirectStateT]]:
        """Fold `operator` into `state` and solve, keeping the factorization if it
        suffices.

        When reuse applies, the factorization stays and the iterative solve decides
        whether it is good enough. Otherwise this is `update` followed by `compute`.
        """
        previous = state.operator
        # `update` makes a new factorization before the solve, which `_solve` does not
        # see.
        factored_by_update = False
        if operator is previous:
            updated_state = state
        elif not is_factorization_reusable(self._reuse_options, previous, operator):
            updated_state = self.update(state, operator, options)
            factored_by_update = True
        else:
            # The factorization stays as it is until the solve shows that it is too far
            # off, see `_solve`.
            updated_state = dataclasses.replace(
                state,
                operator=prepare_solver_state_operator(operator),
                stale=jnp.array(True),
            )
        with compute_scope(vector, after=updated_state) as vector:
            solution, result, stats, new_state = self._solve(
                updated_state, vector, options
            )
        if factored_by_update:
            stats = {**stats, "refactored": jnp.array(True)}
        return solution, result, stats, new_state

    def compute(
        self,
        state: HybridState[DirectStateT],
        vector: PyTree[Array],
        options: SolverOptions,
    ) -> tuple[PyTree[Array], RESULTS, SolveStatistics]:
        """Solve against `state`.

        A stale factorization that fails to reach the tolerance is made again for this
        solve only. Use `update_and_compute` to keep the new factorization.
        """
        with compute_scope(vector, after=state) as vector:
            solution, result, stats, _ = self._solve(state, vector, options)
        return solution, result, stats

    def _solve(
        self,
        state: HybridState[DirectStateT],
        vector: PyTree[Array],
        options: SolverOptions,
    ) -> tuple[PyTree[Array], RESULTS, SolveStatistics, HybridState[DirectStateT]]:
        """Solve against `state` and return the solution, result, statistics and new
        state.

        With reuse off, this is one iterative solve against the current factorization.
        With reuse on, it first tries the stale factorization with the low step cap, and
        then makes a new factorization wherever that attempt failed.
        """
        operator = check_numeric_factorization(state.operator, "HybridDirectIterative")
        # The solvers in `lineax` expect JAX arrays, as `lineax.linear_solve` converts
        # them.
        vector = jtu.tree_map(inexact_asarray, vector)
        check_vector_structure(operator, vector)
        threshold = compute_convergence_threshold(operator, vector, self.tol)
        reuse_options = self._reuse_options
        positive_semidefinite = isinstance(self.iterative, CGOptions)

        if isinstance(reuse_options, FactorizationReuseDisabled) or state.transposed:
            solution, steps = iterate_with_factorization(
                self.direct,
                self._fresh_solver,
                operator,
                vector,
                state.inner_state,
                options,
                threshold,
                self.iterative.max_restarts,
                positive_semidefinite,
            )
            accepted = compute_residual_norm(operator, solution, vector) <= threshold
            stats = {
                "num_steps": steps,
                "refactored": jnp.array(False),
                "reused": jnp.array(False),
                "diagnostics": state.diagnostics,
            }
            checked, result = replace_with_nan_unless_accepted(
                solution, accepted, vector
            )
            return checked, result, stats, state

        attempt = should_try_stale_factorization(state, reuse_options)

        solution_stale, steps_stale = skip_unless(
            attempt,
            lambda: iterate_with_factorization(
                self.direct,
                self._stale_solver,
                operator,
                vector,
                state.inner_state,
                options,
                threshold,
                0,
                positive_semidefinite,
            ),
        )
        accepted_stale = attempt & (
            compute_residual_norm(operator, solution_stale, vector) <= threshold
        )
        solution_stale = record_operation(
            solution_stale,
            "reuse_attempt",
            "HybridDirectIterative",
            dynamic={
                "steps": steps_stale,
                "residual_norm": compute_residual_norm(
                    operator, solution_stale, vector
                ),
                "accepted": accepted_stale,
            },
            condition=attempt,
        )

        # Reduced across the batch dimension under `vmap`, so the flags below describe
        # the refactor that `conditional_update` runs for the whole batch (see its
        # docstring).
        refactor = eqxi.unvmap_any(state.stale & ~accepted_stale)
        inner_state = conditional_update(
            self.direct.update, state.inner_state, operator, options, refactor
        )
        solution_fresh, steps_fresh = skip_unless(
            ~accepted_stale,
            lambda: iterate_with_factorization(
                self.direct,
                self._fresh_solver,
                operator,
                vector,
                inner_state,
                options,
                threshold,
                self.iterative.max_restarts,
                positive_semidefinite,
            ),
        )
        accepted_fresh = ~accepted_stale & (
            compute_residual_norm(operator, solution_fresh, vector) <= threshold
        )
        solution_fresh = record_operation(
            solution_fresh,
            "iterative_result",
            "HybridDirectIterative",
            dynamic={
                "steps": steps_fresh,
                "residual_norm": compute_residual_norm(
                    operator, solution_fresh, vector
                ),
                "accepted": accepted_fresh,
            },
            condition=~accepted_stale,
        )

        new_state = update_reuse_counters(
            state,
            inner_state,
            refactor,
            accepted_stale,
            steps_stale,
            reuse_options,
            self.iterative.max_steps_stale,
        )
        solution = select_pytree(accepted_stale, solution_stale, solution_fresh)
        stats = {
            "num_steps": steps_stale + steps_fresh,
            "refactored": refactor,
            "reused": accepted_stale,
            "diagnostics": new_state.diagnostics,
        }
        checked, result = replace_with_nan_unless_accepted(
            solution, accepted_stale | accepted_fresh, vector
        )
        return checked, result, stats, new_state

    def transpose(
        self, state: HybridState[DirectStateT], options: SolverOptions
    ) -> tuple[HybridState[DirectStateT], SolverOptions]:
        inner_state = state.inner_state
        operator = state.operator
        if operator is not None:
            # Transposing a state fixes its factorization to one orientation, so a stale
            # factorization is made again first, where it is stale.
            inner_state = conditional_update(
                self.direct.update, inner_state, operator, options, state.stale
            )
            operator = operator.transpose()
        inner_state, transposed_options = self.direct.transpose(inner_state, options)
        return (
            HybridState(
                inner_state,
                operator,
                jnp.array(False),
                jnp.array(0, dtype=jnp.int32),
                jnp.array(False),
                not state.transposed,
            ),
            transposed_options,
        )

    def conj(
        self, state: HybridState[DirectStateT], options: SolverOptions
    ) -> tuple[HybridState[DirectStateT], SolverOptions]:
        inner_state, conjugated_options = self.direct.conj(state.inner_state, options)
        operator = None if state.operator is None else conj(state.operator)
        return (
            dataclasses.replace(state, inner_state=inner_state, operator=operator),
            conjugated_options,
        )

    def assume_full_rank(self) -> bool:
        return self.direct.assume_full_rank()


HybridDirectIterative.__init__.__doc__ = """**Arguments:**

- `direct`: the stateful direct solver. It supplies the factorization and must be square
    and nonsingular.
- `iterative`: the iterative solver and its options (see `IterativeOptions`). Defaults
    to `GMRESOptions()`.
- `reuse_direct`: whether to try the factorization of the previous operator before
    making a new one. `True` uses the default `FactorizationReuseOptions`, `False`
    always makes a new factorization, and a `FactorizationReuseOptions` sets the limits.
    Defaults to `True`.
- `tol`: the target relative residual, `||b - A x|| <= tol * ||b||`. The threshold is
    floored at machine precision, so a tolerance tighter than the working precision can
    reach still succeeds. Defaults to `1e-10`.
"""
