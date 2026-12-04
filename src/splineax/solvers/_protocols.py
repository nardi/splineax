"""Protocols of the stateful linear solve API.

A solver that keeps a reusable state satisfies these protocols structurally, so it needs
no base class. `StatefulSolver` and `SolutionTrackingSolverState` do not depend on
sparse matrices, so they can describe any solver that keeps a state.
`SparseLinearSolver` adds `init_symbolic` for the sparse solvers of this package.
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
    """A solver state that orders its release after the solves that use it.

    A state can own memory that must stay valid for each solve made with it. `track`
    adds a solution as a dependency, so a later `release` is ordered after that solve.
    `release` frees the memory. Both are methods of the state, so a caller can release a
    state without a reference to the solver. A state that owns no memory returns `self`
    from `track`, and its `release` does nothing.

    `diagnostics` contains what the solver reports about the factorization of the state.
    A solver that reports nothing has a `SolverDiagnostics` with all fields None.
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

    The protocol contains the methods of the Lineax `AbstractLinearSolver` that splineax
    calls, plus `update` and `update_and_compute`. A solver satisfies it structurally,
    so it needs no base class. `update` adapts an existing state to a new operator.
    `update_and_compute` also solves, so a solver can decide how much of the state to
    compute again after it sees the result of the solve.

    The states from `init`, `update`, `update_and_compute` and `track` must have the
    same pytree structure. Then a state can be the carry of a `scan` or `while_loop`,
    which has a fixed structure. A state from `init_symbolic` can have a different
    structure, because it contains only a symbolic analysis. Such a state must go
    through `update` before it is carried through a loop, for example in an unrolled
    first iteration.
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
        """Adapt `state` to `operator`, and reuse the work in `state` where possible."""
        ...

    def update_and_compute(
        self,
        state: _StateT,
        operator: AbstractLinearOperator,
        vector: PyTree[Array],
        options: SolverOptions,
    ) -> tuple[PyTree[Array], RESULTS, SolveStatistics, _StateT]:
        """Adapt `state` to `operator` and solve for `vector`.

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
    """A stateful solver that can analyze a sparsity pattern before the values are
    known.

    It adds `init_symbolic` to `StatefulSolver`. The direct solvers,
    `HybridDirectIterative` and `AutoSparseLinearSolver` satisfy it structurally.
    """

    def init_symbolic(
        self, sparsity: SparsityPatternLike, options: SolverOptions = {}
    ) -> _StateT:
        """Analyze a sparsity pattern into a state, reused by a later `update`.

        The pattern is conservative, see [`splineax.create_sparsity_pattern_tag`][].
        """
        ...
