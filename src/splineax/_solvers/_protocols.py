"""Contains the protocols that define the stateful solve API.

A solver or solver state satisfies a protocol structurally, so it needs no base class.
`StatefulSolver` and `SolutionTrackingSolverState` do not refer to sparse matrices, so a
solver for other operators can also satisfy them. `SparseLinearSolver` adds
`init_symbolic`, which analyzes a sparsity pattern.
"""

from typing import Protocol, Self, TypeVar, runtime_checkable

from jaxtyping import Array, PyTree
from lineax import AbstractLinearOperator
from lineax._solution import RESULTS

from splineax._operators import SparsityPatternLike
from splineax._solvers._diagnostics import SolverDiagnostics
from splineax._typing import SolverOptions, SolveStatistics

__all__ = [
    "StatefulSolver",
    "SparseLinearSolver",
    "SolutionTrackingSolverState",
    "TrackableState",
]

_StateT = TypeVar("_StateT")


@runtime_checkable
class SolutionTrackingSolverState(Protocol):
    """A solver state that orders its release after the solves that use it.

    A state can own memory that must stay valid for each solve made with it. `track`
    adds a solution as a dependency, so a later `release` is ordered after that solve.
    `release` frees the memory. Both are state methods, so a caller can release a state
    without a reference to the solver. A state that owns no memory returns `self` from
    `track`, and its `release` does nothing.

    `diagnostics` contains what the solver reports about the factorization in the state.
    A solver that reports nothing has a `SolverDiagnostics` with all fields
    `NotReported()`.
    """

    @property
    def diagnostics(self) -> SolverDiagnostics:
        """The values that the solver reports about the factorization in this state."""
        ...

    def track(self, solution: PyTree[Array]) -> Self:
        """Return a new state whose `release` is ordered after the computation that
        creates `solution`."""
        ...

    def release(self) -> None:
        """Free the memory that this state owns, after the computation that creates each
        tracked solution."""
        ...


@runtime_checkable
class StatefulSolver(Protocol[_StateT]):
    """A solver that creates a solver state and updates it for a new operator.

    The protocol contains the methods that the Lineax `AbstractLinearSolver` has and
    that splineax calls, and `update` and `update_and_compute`. `update` adapts a state
    to a new operator. `update_and_compute` also solves, so the solver can decide after
    the solve which parts of the state to compute again.

    The states from `init`, `update`, `update_and_compute` and `track` must have the
    same pytree structure. Then a state can be a `scan` or `while_loop` carry, which has
    a fixed structure. A state from `init_symbolic` can have a different structure,
    because it contains only a symbolic analysis. Such a state must go through `update`
    before it is carried through a loop, for example in an unrolled first iteration.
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
        """Adapt `state` to `operator`, and keep the analysis or factorization in
        `state` where possible."""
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
        state. A solver can skip the factorization that `update` performs if the solve
        with the existing factorization is accurate enough.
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
    """A `StatefulSolver` that can analyze a sparsity pattern before the matrix values
    are known.

    It adds `init_symbolic` to `StatefulSolver`. The direct solvers,
    `HybridDirectIterative` and `AutoSparseLinearSolver` satisfy it structurally.
    """

    def init_symbolic(
        self, sparsity: SparsityPatternLike, options: SolverOptions = {}
    ) -> _StateT:
        """Return a solver state with the analysis computed from `sparsity`, which a
        later `update` can use.

        The sparsity pattern is conservative, see
        [`splineax.create_sparsity_pattern_tag`][].
        """
        ...
