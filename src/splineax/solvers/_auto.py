"""`AutoSparseLinearSolver`, which selects a direct solver for the platform and the
installed libraries.

`_AutoDispatch` selects the direct solver and forwards each call of the stateful API to
it. By default, `AutoSparseLinearSolver` combines this dispatch with an iterative solver
through `create_hybrid_from_settings`. The dispatch is a class of its own, so that the
hybrid solver can contain it as its direct solver.
"""

from functools import cached_property
from typing import cast

import jax
from jaxtyping import Array, PyTree
from lineax import AbstractLinearOperator
from lineax._solution import RESULTS
from lineax._solve import AbstractLinearSolver

from splineax import _devices
from splineax._typing import SolverOptions, SolveStatistics
from splineax.operators._sparsity_patterns import SparsityPatternLike
from splineax.solvers._protocols import SolutionTrackingSolverState, SparseLinearSolver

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
"""The state of each direct solver that the dispatch can select."""


class _AutoDispatch(AbstractLinearSolver[_State]):
    """Selects a sparse direct solver based on the JAX platform, precision, and what is
    installed, and forwards the whole stateful API to it.

    This is the platform dispatch behind `AutoSparseLinearSolver`, split out so the
    refinement layer can wrap it. It carries no iterative refinement of its own.
    """

    platform: str | None = None
    """Platform to select for. If None, `jax.default_backend()` is used."""

    @cached_property
    def _chosen_solver(self) -> Pardiso | KLU | CuDSS | Spsolve:
        platform = self.platform if self.platform is not None else jax.default_backend()
        x64_enabled = jax.config.read("jax_enable_x64")
        # Pardiso and KLU are both double precision only, so either is only a valid
        # choice on CPU with x64 enabled. Pardiso is preferred when its optional
        # dependency is installed. KLU (a hard dependency) is always available as a
        # fallback.
        if platform == "cpu" and x64_enabled:
            return Pardiso() if is_pardiso_available() else KLU()
        # CuDSS has no x64 gate: it supports f32 and f64 (and complex) directly.
        # `is_cuda_backend_available` is the extra check `platform == "gpu"` cannot make
        # on its own, since that string covers ROCm too, which CuDSS cannot run on.
        if (
            platform == "gpu"
            and is_cudss_available()
            and _devices.is_cuda_backend_available()
        ):
            return CuDSS()
        # Everything else (TPU, ROCm, GPU without CuDSS installed, CPU without x64)
        # falls back to Spsolve, which works in single or double precision and on any
        # backend.
        return Spsolve()

    def select_solver(self, operator: AbstractLinearOperator) -> AbstractLinearSolver:
        """Check which solver this dispatch will use. Selection depends only on the
        platform, so the operator is accepted for signature parity only."""
        del operator
        return self._chosen_solver

    def _solver_for_state(self, state: _State) -> SparseLinearSolver[_State]:
        """The concrete solver that must handle `state`.

        Usually `self._chosen_solver`, except when it is `Pardiso` but `state` is not a
        Pardiso state: that means `init` fell back to `KLU` for a complex operator (see
        `AutoSparseLinearSolver`), and later calls on that same state must keep using
        `KLU`.
        """
        chosen = self._chosen_solver
        if isinstance(chosen, Pardiso) and not isinstance(state, PardisoState):
            chosen = KLU()
        # The chosen solver made `state`, so it accepts it. The state type of each
        # solver is narrower than `_State`, and the protocol cannot express this, so the
        # type is cast.
        return cast(SparseLinearSolver[_State], chosen)

    def init(
        self, operator: AbstractLinearOperator, options: SolverOptions = {}
    ) -> _State:
        chosen = self._chosen_solver
        if isinstance(chosen, Pardiso):
            try:
                return chosen.init(operator, options)
            except TypeError:
                # `pardiso_mkl_jax` does not support complex matrices. Fall back to
                # `KLU`, which does, rather than surfacing Pardiso's error for a case
                # Auto can handle. `KLU` is a hard dependency, always available here.
                return KLU().init(operator, options)
        return chosen.init(operator, options)

    def init_symbolic(
        self, sparsity: SparsityPatternLike, options: SolverOptions = {}
    ) -> _State:
        # No complex fallback is possible here, since a bare pattern carries no values.
        # Pardiso's `init_symbolic` is a no-op that only records the pattern, so this is
        # safe to delegate directly.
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
    sparsity pattern has no values, so it keeps `Pardiso`. For the reuse of a symbolic
    analysis with a complex operator, use `KLU()` directly. `CuDSS` supports complex
    matrices, so it needs no such fallback.

    By default the selected solver is combined with an iterative solver (see
    `iterative`), which refines each solution until its relative residual is within the
    tolerance or the maximum number of steps is reached. Pass an
    `IterativeRefinementSettings` to tune those, a `HybridSettings` to pick another
    iterative solver, or `iterative=False` to solve with the chosen direct solver alone.
    """

    platform: str | None = None
    """The platform that the solver is selected for. If None, `jax.default_backend()` is
    used. Set "cpu", "gpu" or "tpu" to override the default. `Pardiso` and `KLU` are
    chosen only when this resolves to "cpu" and x64 is enabled. `CuDSS` is chosen only
    when it resolves to "gpu" and a CUDA (not ROCm) device is visible. Otherwise
    `Spsolve` is chosen."""
    iterative: bool | IterativeRefinementSettings | HybridSettings = True
    """Whether to combine the selected direct sparse solver with an iterative solver,
    either to deal with limited precision (`IterativeRefinement`) or to allow increased
    factorization reuse (`HybridDirectIterative`). `True` (the default) refines with the
    `IterativeRefinementSettings` defaults, `False` uses the direct solver alone, and an
    explicit `IterativeRefinementSettings` or `HybridSettings` allows choosing a
    specific iterative solver and how it should be used."""

    @cached_property
    def _solver(self) -> SparseLinearSolver[SolutionTrackingSolverState]:
        """The exact solver `AutoSparseLinearSolver` runs.

        The platform dispatch, combined with an iterative solver unless `iterative` is
        `False`. Every stateful-API call and `select_solver` forward here, so with an
        iterative solver the state is a `HybridState` and without one the state is the
        chosen direct solver's own.
        """
        dispatch = _AutoDispatch(self.platform)
        settings = self.iterative
        if settings is True:
            settings = IterativeRefinementSettings()
        solver = (
            dispatch
            if settings is False
            else create_hybrid_from_settings(dispatch, settings)
        )
        # Each state of the dispatch and of the hybrid solver satisfies
        # `SolutionTrackingSolverState`. A protocol is invariant in its state type, so
        # the type is cast.
        return cast(SparseLinearSolver[SolutionTrackingSolverState], solver)

    def select_solver(
        self, operator: AbstractLinearOperator
    ) -> SparseLinearSolver[SolutionTrackingSolverState]:
        """The exact solver `AutoSparseLinearSolver` will run, including any iterative
        solver.

        Mirrors `lineax.AutoLinearSolver.select_solver`. With an iterative solver this
        is a `HybridDirectIterative` around the chosen direct solver. The operator is
        accepted for signature parity but selection depends only on the platform.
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
"""
