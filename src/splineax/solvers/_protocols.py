"""Protocols of the stateful linear solve API.

A solver that keeps a reusable state satisfies these protocols structurally, so it needs
no base class. `StatefulSolver` and `SolutionTrackingSolverState` do not depend on sparse
matrices, so they can describe any solver that keeps a state. `SparseLinearSolver` adds
`init_symbolic` for the sparse solvers of this package.
"""

from typing import Protocol, Self, TypeVar, runtime_checkable

from jaxtyping import Array, PyTree
from lineax import AbstractLinearOperator
from lineax._solution import RESULTS

from splineax._typing import SolverOptions, SolveStatistics
from splineax.operators._sparsity_patterns import SparsityPatternLike
from splineax.solvers._diagnostics import SolverDiagnostics

_StateT = TypeVar("_StateT")


@runtime_checkable
class SolutionTrackingSolverState(Protocol):
    """A solver state that records solves depending on it and frees its own memory.

    A state may own memory that must outlive every solve made with it. `track` marks a
    solution as a dependency, so a later `release` is ordered after that solve, and
    `release` frees that memory once the state is done. Both live on the state, so a caller
    releases without a reference to the solver. A state that owns nothing implements `track`
    as a no-op returning `self`, and `release` as a no-op.

    A state also reports what its solver knows about the factorization it holds, as
    `diagnostics`. A solver that reports nothing holds an all-`None` `SolverDiagnostics`.
    """

    @property
    def diagnostics(self) -> SolverDiagnostics:
        """What the solver reports about the factorization this state holds."""
        ...

    def track(self, solution: PyTree[Array]) -> Self:
        """Return a new state whose eventual `release` is ordered after `solution`."""
        ...

    def release(self) -> None:
        """Free any memory this state owns, ordered after its tracked solves."""
        ...


@runtime_checkable
class StatefulSolver(Protocol[_StateT]):
    """A solver that creates and updates a reusable state.

    This is the part of the lineax `AbstractLinearSolver` interface we rely on, plus
    `update`. A solver satisfies it structurally, so no base class is needed. `update` folds
    new information about the operator into an existing state, and `update_and_compute`
    does that and solves in one call, so a solver can choose how much of the state to
    rebuild after seeing the result of the solve.

    The states a solver produces from `init`, `update`/`update_and_compute`, and a state's `track` should share
    one pytree structure, so a state can be carried through a `scan` or `while_loop`, whose
    carry has a fixed structure. The sparse `init_symbolic` state may differ, since it holds
    only a symbolic analysis. Such a state must be `update`d before it is carried through a
    loop, for example by unrolling the first iteration.
    """

    def init(
        self, operator: AbstractLinearOperator, options: SolverOptions
    ) -> _StateT: ...

    def update(
        self,
        state: _StateT,
        operator: AbstractLinearOperator,
        options: SolverOptions = {},
    ) -> _StateT:
        """Fold a new operator into `state`, reusing prior work where possible."""
        ...

    def update_and_compute(
        self,
        state: _StateT,
        operator: AbstractLinearOperator,
        vector: PyTree[Array],
        options: SolverOptions,
    ) -> tuple[PyTree[Array], RESULTS, SolveStatistics, _StateT]:
        """Fold `operator` into `state` and solve against `vector`.

        Returns the solution, the result code, the solver statistics and the updated
        state. A solver may defer or skip the work in `update` when the solve shows that
        the existing state was good enough.
        """
        ...

    def compute(
        self, state: _StateT, vector: PyTree[Array], options: SolverOptions
    ) -> tuple[PyTree[Array], RESULTS, SolveStatistics]: ...

    def transpose(
        self, state: _StateT, options: SolverOptions
    ) -> tuple[_StateT, SolverOptions]: ...

    def conj(
        self, state: _StateT, options: SolverOptions
    ) -> tuple[_StateT, SolverOptions]: ...

    def assume_full_rank(self) -> bool: ...


@runtime_checkable
class TrackableState(Protocol):
    """A solver state that can order later operations after a solution."""

    def track(self, solution: PyTree[Array]) -> Self: ...


@runtime_checkable
class SparseLinearSolver(StatefulSolver[_StateT], Protocol[_StateT]):
    """Structural type for the sparse stateful solvers in this package.

    Extends the solver-agnostic `StatefulSolver` (init, update, compute, transpose, conj,
    assume_full_rank) with `init_symbolic`, which analyzes a known
    sparsity pattern into a reusable state before any values are available. `KLU`,
    `Pardiso`, `Spsolve`, and `AutoSparseLinearSolver` all satisfy it structurally.
    """

    def init_symbolic(
        self, sparsity: SparsityPatternLike, options: SolverOptions = {}
    ) -> _StateT:
        """Analyze a sparsity pattern into a state, reused by a later `update`.

        The pattern is conservative, see [`splineax.create_sparsity_pattern_tag`][].
        """
        ...
