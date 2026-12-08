"""Contains `HybridDirectIterative`, which combines a direct solver with an iterative
solver.

A direct solver factorizes a matrix once, and then each solve with the factorization is
fast. A new matrix needs a new factorization. If the matrix changes slowly, the
factorization for an earlier matrix approximates the inverse of the new matrix.
`HybridDirectIterative` uses that factorization as the preconditioner for an iterative
solver. It factorizes the new matrix only if the iterative solve does not reach the
tolerance in a small number of steps.

The iterative solver is selected by one of the classes in `IterativeOptions`. With
`RichardsonOptions`, each step solves with the factorization for the residual, which is
iterative refinement. The Krylov solvers, such as `GMRESOptions`, use the factorization
as their preconditioner.

Each result is checked with the true residual `||b - A x||`. A solution that passes the
check is returned unchanged. If a solution fails the check after a new factorization for
the current matrix, it is returned as NaN with a failed result code. Thus
`HybridDirectIterative` reaches the tolerance in each case in which a direct solve with
iterative refinement reaches it.
"""

import dataclasses
from functools import cached_property
from typing import assert_never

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
from splineax.solvers.direct._symbolic_analysis import SymbolicAnalysisOnly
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
    """A combination of a direct solver and an iterative solver, which uses the
    factorization from the direct solver as the preconditioner for the iterative solver.

    If a solve gets a new operator and `reuse_direct` is enabled, the solve first tries
    the factorization for the previous operator. The iterative solve then runs with a
    small maximum number of steps (`max_steps_stale`). If the true residual reaches the
    tolerance, the previous factorization is kept. Otherwise the new operator is
    factorized, and the iterative solve runs with a larger maximum number of steps
    (`max_steps`).

    The factorization is only kept if the operators have the same sparsity pattern tag
    (see `find_sparsity_pattern_tag`), and only in `update_and_compute`, which
    `linear_solve` calls. `update` always makes a new factorization. Only a solve that
    is not differentiated keeps a stale factorization. A derivative solve updates the
    factorization first.

    A solution that does not reach the tolerance is returned as NaN with the result
    `max_steps_reached`. Reuse does not cause this result, because the check after a new
    factorization is the same as without reuse.

    The operator must be square and nonsingular.
    """

    direct: SparseLinearSolver[DirectStateT]
    """The direct solver."""
    iterative: SupportedIterativeOptions = GMRESOptions()
    """The iterative solver, with the options that are specific to it."""
    reuse_direct: bool | FactorizationReuseOptions = True
    """Whether a solve tries the factorization for the previous operator first. With
    `False`, each new operator is factorized."""
    tol: float = eqx.field(default=1e-10, static=True)
    """The target relative residual, `||b - A x|| <= tol * ||b||`."""

    @cached_property
    def _stale_solver(self) -> AbstractLinearSolver[PyTree]:
        """The iterative solver that runs with the factorization for an earlier
        operator."""
        return self.iterative.build(self.tol, self.iterative.max_steps_stale)

    @cached_property
    def _fresh_solver(self) -> AbstractLinearSolver[PyTree]:
        """The iterative solver that runs with the factorization for the current
        operator."""
        return self.iterative.build(self.tol, self.iterative.max_steps)

    @cached_property
    def _reuse_options(self) -> FactorizationReuseDisabled | FactorizationReuseOptions:
        """The reuse setting for `reuse_direct`."""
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
        """Return a solver state with the analysis that the direct solver computes for
        `sparsity`.

        The operator that the state has is `SymbolicAnalysisOnly`, so a solve needs an
        `update` with an operator first. If the direct solver has no `init_symbolic`
        method, this method raises `AttributeError`.
        """
        return create_initial_hybrid_state(
            self.direct.init_symbolic(sparsity, options), SymbolicAnalysisOnly()
        )

    def update(
        self,
        state: HybridState[DirectStateT],
        operator: AbstractLinearOperator,
        options: SolverOptions = {},
    ) -> HybridState[DirectStateT]:
        """Return `state` updated for `operator` with the `update` method that the
        direct solver has.

        The returned state has a factorization for `operator`, so it is not stale. If
        the direct solver returns its state object unchanged, this method also returns
        `state` unchanged.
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
        """Update `state` for `operator` and solve for `vector`, and keep a stale
        factorization if the solve with it is accurate enough.

        If reuse applies, the iterative solve decides whether the stale factorization is
        kept. Otherwise this method calls `update` and then `compute`.
        """
        previous = state.operator
        # `_solve` does not know about a new factorization from `update`, so the stats
        # are set below.
        factored_by_update = False
        if operator is previous:
            updated_state = state
        elif not is_factorization_reusable(self._reuse_options, previous, operator):
            updated_state = self.update(state, operator, options)
            factored_by_update = True
        else:
            # The factorization is kept unless the solve with it fails, see `_solve`.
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
        """Solve for `vector` with `state`.

        If the solve with a stale factorization does not reach the tolerance, the matrix
        is factorized again for this solve only. To keep the new factorization, use
        `update_and_compute`.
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
        """Solve for `vector` with `state`, and return the solution, the result code,
        the statistics and the new state.

        If reuse is disabled, this is one iterative solve with the current
        factorization. If reuse is enabled, the solve first tries the stale
        factorization with `max_steps_stale`. If that solve fails, the matrix is
        factorized again and solved with `max_steps`.
        """
        operator = check_numeric_factorization(state.operator, "HybridDirectIterative")
        # The Lineax solvers expect JAX arrays, because `lineax.linear_solve` converts
        # the vector to arrays.
        vector = jtu.tree_map(inexact_asarray, vector)
        check_vector_structure(operator, vector)
        threshold = compute_convergence_threshold(operator, vector, self.tol)
        reuse_options = self._reuse_options
        needs_positive_semidefinite = isinstance(self.iterative, CGOptions)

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
                needs_positive_semidefinite,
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
                needs_positive_semidefinite,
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

        # The flag is reduced over the batch dimension that `jax.vmap` creates, so the
        # flags below describe the refactorization that `conditional_update` runs for
        # the whole batch.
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
                needs_positive_semidefinite,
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
        match operator:
            case SymbolicAnalysisOnly():
                pass
            case AbstractLinearOperator():
                # A transposed state solves only with the factorization for the
                # transposed operator. Thus a stale factorization is updated for the
                # current operator before the transpose.
                inner_state = conditional_update(
                    self.direct.update, inner_state, operator, options, state.stale
                )
                operator = operator.transpose()
            case _:
                assert_never(operator)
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
        operator = state.operator
        match operator:
            case SymbolicAnalysisOnly():
                pass
            case AbstractLinearOperator():
                operator = conj(operator)
            case _:
                assert_never(operator)
        return (
            dataclasses.replace(state, inner_state=inner_state, operator=operator),
            conjugated_options,
        )

    def assume_full_rank(self) -> bool:
        return self.direct.assume_full_rank()


HybridDirectIterative.__init__.__doc__ = """**Arguments:**

- `direct`: the direct solver, which computes the factorization. The operator must be
    square and nonsingular.
- `iterative`: the iterative solver and its options (see `IterativeOptions`). Defaults
    to `GMRESOptions()`.
- `reuse_direct`: whether a solve tries the factorization for the previous operator
    before it makes a new one. `True` uses the default `FactorizationReuseOptions`, and
    `False` makes a new factorization for each new operator. A
    `FactorizationReuseOptions` sets the limits. Defaults to `True`.
- `tol`: the target relative residual, `||b - A x|| <= tol * ||b||`. The tolerance has a
    lower limit that is a multiple of the machine epsilon, so a solve with a smaller
    tolerance than the precision allows can still succeed. Defaults to `1e-10`.
"""
