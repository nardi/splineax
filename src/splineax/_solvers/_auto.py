"""Contains `AutoSparseLinearSolver`, which selects a direct solver for the platform and
the installed packages.

`_AutoDispatch` selects the direct solver and forwards each stateful API method to the
selected solver. By default, `AutoSparseLinearSolver` combines `_AutoDispatch` with an
iterative solver through `create_hybrid_from_settings`. `_AutoDispatch` is a separate
class, so that a `HybridDirectIterative` can contain it as its direct solver.
"""

from functools import cached_property
from typing import cast

import jax
from jaxtyping import Array, PyTree
from lineax import AbstractLinearOperator
from lineax._solution import RESULTS
from lineax._solve import AbstractLinearSolver

from splineax import _devices
from splineax._operators._sparsity_patterns import SparsityPatternLike
from splineax._solvers._protocols import SolutionTrackingSolverState, SparseLinearSolver
from splineax._typing import SolverOptions, SolveStatistics

from .direct._klu import KLU, KLUState
from .direct._pardiso import Pardiso, PardisoState, is_pardiso_available
from .direct._spsolve import Spsolve, SpsolveState
from .direct.cudss._binding import is_cudss_available
from .direct.cudss._solver import CuDSS
from .direct.cudss._state import CuDSSState
from .hybrid._settings import (
    HybridSettings,
    IterativeRefinementSettings,
    create_hybrid_from_settings,
)

_State = KLUState | PardisoState | SpsolveState | CuDSSState
"""The solver state that each direct solver uses, for each direct solver that
`_AutoDispatch` can select."""


class _AutoDispatch(AbstractLinearSolver[_State]):
    """Selects a sparse direct solver from the JAX platform, the precision and the
    installed packages, and forwards each stateful API method to it.

    It does no iterative refinement. `AutoSparseLinearSolver` adds the iterative solver.
    """

    platform: str | None = None
    """The platform that the solver is selected for. If None, `jax.default_backend()` is
    used."""
    diagnostics: bool = False
    """Whether a selected `CuDSS` reads the factorization diagnostics. See
    `AutoSparseLinearSolver.diagnostics`."""

    @cached_property
    def _chosen_solver(self) -> Pardiso | KLU | CuDSS | Spsolve:
        """The direct solver for the platform, the x64 setting and the installed
        packages."""
        platform = self.platform if self.platform is not None else jax.default_backend()
        x64_enabled = jax.config.read("jax_enable_x64")
        # `Pardiso` and `KLU` solve only in double precision, so they are selected only
        # on CPU with x64 enabled. `Pardiso` is selected when its optional dependency is
        # installed. `KLU` is a required dependency, so it is always installed.
        if platform == "cpu" and x64_enabled:
            return Pardiso() if is_pardiso_available() else KLU()
        # `CuDSS` solves in single and double precision, so it does not need x64. The
        # platform "gpu" includes ROCm devices, on which cuDSS cannot run. Thus
        # `is_cuda_backend_available` also checks for a CUDA device.
        if (
            platform == "gpu"
            and is_cudss_available()
            and _devices.is_cuda_backend_available()
        ):
            return CuDSS(diagnostics=self.diagnostics)
        # `Spsolve` solves in single and double precision on each platform, so it is
        # selected in all other cases.
        return Spsolve()

    def select_solver(self, operator: AbstractLinearOperator) -> AbstractLinearSolver:
        """Return the direct solver that this dispatch selects.

        The selection does not depend on `operator`. The argument is in the
        `lineax.AutoLinearSolver.select_solver` signature.
        """
        del operator
        return self._chosen_solver

    def _solver_for_state(self, state: _State) -> SparseLinearSolver[_State]:
        """Return the direct solver that created `state`.

        This is `_chosen_solver`, except for a complex operator when `_chosen_solver` is
        `Pardiso`. Then `init` created the state with `KLU` (see
        `AutoSparseLinearSolver`), so the later calls with this state also use `KLU`.
        """
        chosen = self._chosen_solver
        if isinstance(chosen, Pardiso) and not isinstance(state, PardisoState):
            chosen = KLU()
        # The selected solver created `state`, so it accepts it. The state type that
        # each solver uses is narrower than `_State`, and the protocol cannot express
        # this, so the type is cast.
        return cast(SparseLinearSolver[_State], chosen)

    def init(
        self, operator: AbstractLinearOperator, options: SolverOptions = {}
    ) -> _State:
        chosen = self._chosen_solver
        if isinstance(chosen, Pardiso):
            try:
                return chosen.init(operator, options)
            except TypeError:
                # `pardiso_mkl_jax` does not support complex matrices, but `KLU` does.
                # `KLU` is a required dependency, so it is always installed.
                return KLU().init(operator, options)
        return chosen.init(operator, options)

    def init_symbolic(
        self, sparsity: SparsityPatternLike, options: SolverOptions = {}
    ) -> _State:
        # A sparsity pattern has no values, so a complex operator cannot be detected
        # here. `Pardiso.init_symbolic` only stores the sparsity pattern, so it does not
        # raise for complex values either.
        return self._chosen_solver.init_symbolic(sparsity, options)

    def update(
        self,
        state: _State,
        operator: AbstractLinearOperator,
        options: SolverOptions = {},
    ) -> _State:
        return self._solver_for_state(state).update(state, operator, options)

    def update_and_compute(
        self,
        state: _State,
        operator: AbstractLinearOperator,
        vector: PyTree[Array],
        options: SolverOptions,
    ) -> tuple[PyTree[Array], RESULTS, SolveStatistics, _State]:
        return self._solver_for_state(state).update_and_compute(
            state, operator, vector, options
        )

    def compute(
        self, state: _State, vector: PyTree[Array], options: SolverOptions
    ) -> tuple[PyTree[Array], RESULTS, SolveStatistics]:
        return self._solver_for_state(state).compute(state, vector, options)

    def transpose(
        self, state: _State, options: SolverOptions
    ) -> tuple[_State, SolverOptions]:
        return self._solver_for_state(state).transpose(state, options)

    def conj(
        self, state: _State, options: SolverOptions
    ) -> tuple[_State, SolverOptions]:
        return self._solver_for_state(state).conj(state, options)

    def assume_full_rank(self) -> bool:
        return self._chosen_solver.assume_full_rank()


class AutoSparseLinearSolver(AbstractLinearSolver[SolutionTrackingSolverState]):
    """A solver that selects a sparse direct solver for the JAX platform and precision.

    The selection depends on the platform, on x64 and on the installed packages:

    - On CPU with x64 enabled, it selects `Pardiso` if the optional `pardiso-mkl-jax`
      dependency is installed, and `KLU` otherwise. Both reuse factorizations and solve
      in double precision only, so they need x64.
    - On a CUDA GPU, it selects `CuDSS` if its optional dependency is installed. `CuDSS`
      reuses factorizations in each precision, so it does not need x64.
    - In all other cases, it selects `Spsolve`, which solves in single or double
      precision on each backend.

    It has the same stateful API as `Pardiso`, `KLU` and `CuDSS`, so it can replace any
    of them. If it selects `Spsolve`, the reuse calls do not save work.

    `pardiso_mkl_jax` does not support complex matrices, so `init` selects `KLU` for a
    complex operator in place of `Pardiso`. Thus `AutoSparseLinearSolver` can solve each
    system that `KLU` can solve. `init_symbolic` cannot make the same check, because a
    sparsity pattern has no values, so it keeps `Pardiso`. To reuse a symbolic analysis
    with a complex operator, use `KLU()` directly. `CuDSS` supports complex matrices, so
    it needs no such fallback.

    By default the selected solver is combined with an iterative solver (see
    `iterative`), which refines each solution until its relative residual is within the
    tolerance or the maximum number of steps is reached. Pass an
    `IterativeRefinementSettings` to change those, a `HybridSettings` to select another
    iterative solver, or `iterative=False` to solve with the chosen direct solver alone.
    """

    platform: str | None = None
    """The platform that the solver is selected for. If None, `jax.default_backend()` is
    used. Set "cpu", "gpu" or "tpu" to override the default. `Pardiso` and `KLU` are
    chosen only when this resolves to "cpu" and x64 is enabled. `CuDSS` is chosen only
    when it resolves to "gpu" and JAX has a CUDA device. Otherwise
    `Spsolve` is chosen."""
    iterative: bool | IterativeRefinementSettings | HybridSettings = True
    """Whether to combine the selected direct sparse solver with an iterative solver,
    either to increase the solution precision (`IterativeRefinement`) or to reuse a
    factorization for more operators (`HybridDirectIterative`). `True` (the default)
    refines with the default `IterativeRefinementSettings`, and `False` uses the direct
    solver alone. An `IterativeRefinementSettings` or a `HybridSettings` selects the
    iterative solver and its options."""
    diagnostics: bool = False
    """Whether the selected solver reads the factorization diagnostics, if it can report
    them. This only changes `CuDSS`, which reads them at the cost of one extra query per
    factorization. `Pardiso` reports them without this flag, and `KLU` and `Spsolve`
    report nothing."""

    @cached_property
    def _solver(self) -> SparseLinearSolver[SolutionTrackingSolverState]:
        """The solver to which each `AutoSparseLinearSolver` method forwards its call.

        This is `_AutoDispatch` alone if `iterative` is `False`, and a
        `HybridDirectIterative` that contains `_AutoDispatch` otherwise. Thus the solver
        state is a `HybridState` or the state that the selected direct solver uses.
        """
        dispatch = _AutoDispatch(self.platform, self.diagnostics)
        settings = self.iterative
        if settings is True:
            settings = IterativeRefinementSettings()
        solver = (
            dispatch
            if settings is False
            else create_hybrid_from_settings(dispatch, settings)
        )
        # Each state that `_AutoDispatch` or `HybridDirectIterative` uses satisfies
        # `SolutionTrackingSolverState`. A protocol is invariant in its state type, so
        # the type is cast.
        return cast(SparseLinearSolver[SolutionTrackingSolverState], solver)

    def select_solver(
        self, operator: AbstractLinearOperator
    ) -> SparseLinearSolver[SolutionTrackingSolverState]:
        """Return the solver that `AutoSparseLinearSolver` uses, like
        `lineax.AutoLinearSolver.select_solver`.

        With an iterative solver, this is a `HybridDirectIterative` that contains the
        selected direct solver. The selection does not depend on `operator`.
        """
        del operator
        return self._solver

    def init(
        self, operator: AbstractLinearOperator, options: SolverOptions = {}
    ) -> SolutionTrackingSolverState:
        return self._solver.init(operator, options)

    def init_symbolic(
        self, sparsity: SparsityPatternLike, options: SolverOptions = {}
    ) -> SolutionTrackingSolverState:
        return self._solver.init_symbolic(sparsity, options)

    def update(
        self,
        state: SolutionTrackingSolverState,
        operator: AbstractLinearOperator,
        options: SolverOptions = {},
    ) -> SolutionTrackingSolverState:
        return self._solver.update(state, operator, options)

    def update_and_compute(
        self,
        state: SolutionTrackingSolverState,
        operator: AbstractLinearOperator,
        vector: PyTree[Array],
        options: SolverOptions,
    ) -> tuple[PyTree[Array], RESULTS, SolveStatistics, SolutionTrackingSolverState]:
        return self._solver.update_and_compute(state, operator, vector, options)

    def compute(
        self,
        state: SolutionTrackingSolverState,
        vector: PyTree[Array],
        options: SolverOptions,
    ) -> tuple[PyTree[Array], RESULTS, SolveStatistics]:
        return self._solver.compute(state, vector, options)

    def transpose(
        self, state: SolutionTrackingSolverState, options: SolverOptions
    ) -> tuple[SolutionTrackingSolverState, SolverOptions]:
        return self._solver.transpose(state, options)

    def conj(
        self, state: SolutionTrackingSolverState, options: SolverOptions
    ) -> tuple[SolutionTrackingSolverState, SolverOptions]:
        return self._solver.conj(state, options)

    def assume_full_rank(self) -> bool:
        return self._solver.assume_full_rank()


AutoSparseLinearSolver.__init__.__doc__ = """**Arguments:**

- `platform`: optional platform string ("cpu", "gpu", "tpu") overriding the
    automatically detected `jax.default_backend()`. `Pardiso` (if installed) or `KLU`
    are chosen only when this resolves to "cpu" and x64 is enabled. `CuDSS` (if
    installed) is chosen only when this resolves to "gpu" and a CUDA device is visible.
    Otherwise `Spsolve` is chosen.
- `iterative`: whether to combine the selected direct sparse solver with an iterative
    solver, either to deal with limited precision (`IterativeRefinement`) or to allow
    increased factorization reuse (`HybridDirectIterative`). `True` (the default)
    refines with the `IterativeRefinementSettings` defaults, `False` uses the direct
    solver alone, and an explicit `IterativeRefinementSettings` or `HybridSettings`
    allows choosing a specific iterative solver and how it should be used.
- `diagnostics`: whether the selected solver reads the factorization diagnostics. This
    only changes `CuDSS`, which reads them at the cost of one extra query per
    factorization. `Pardiso` reports them without this flag, and `KLU` and `Spsolve`
    report nothing.
"""
