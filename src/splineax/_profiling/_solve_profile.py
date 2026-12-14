"""Defines `SolveProfile`, the log that contains the solver operations, and the
functions that create one.

A `SolveProfile` collects the solver operation records while it is active.
`profile_solves` returns a function that collects the records that each call creates
into a new profile.
"""

import functools
from collections.abc import Callable
from types import TracebackType
from typing import ParamSpec, TypeVar, overload

import jax

from splineax._profiling._context import pop_profile, push_profile
from splineax._profiling._record import ProfileRecord
from splineax._profiling._render import render_profile

__all__ = ["SolveProfile", "create_solve_profile", "profile_solves"]

# Generic operations that begin a new state-sequence when grouping the log.
_SEQUENCE_STARTS = frozenset({"init", "init_symbolic"})


class SolveProfile:
    """A log containing the solver operations that run while the profile is active.

    Create one with `create_solve_profile`. `SolveProfile` is a context manager.
    Entering it (`with profile:`) makes it the active profile on this thread, so every
    operation that is recorded while it is active is appended to it. An operation that
    is recorded outside any `with` block, or while another profile is active, is not
    appended. A profile can be entered more than once, and each time it collects more
    records.

    `records` is the log in the order in which the operations ran. `sequences` splits
    the log at each generic `init` or `init_symbolic`, so each list contains the
    operations on one solver state and on the states that `update` created from it.
    Printing a `SolveProfile` renders an indented tree, in which the expensive
    operations, such as a new analysis or factorization, have a different color.
    """

    def __init__(self) -> None:
        self._records: list[ProfileRecord] = []
        """The records in the order in which their callbacks fired."""

    def __enter__(self) -> "SolveProfile":
        """Make this profile the active one on this thread, for every operation inside."""
        push_profile(self)
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        # Wait for the callbacks that this block started before the pop. Thus a solve
        # that started at the end of the block adds its records to this profile.
        jax.effects_barrier()
        pop_profile(self)

    def append_record(self, record: ProfileRecord) -> None:
        """Append one record to the log. A record callback calls this on its own thread."""
        # `list.append` is atomic under the GIL, so no lock is needed.
        self._records.append(record)

    @property
    def records(self) -> list[ProfileRecord]:
        """The recorded operations in the order in which their callbacks fired.

        A record fires after the operations that it depends on. Operations that do not
        depend on each other have no defined order.
        """
        return list(self._records)

    @property
    def sequences(self) -> list[list[ProfileRecord]]:
        """The records split at each generic `init` or `init_symbolic`.

        Each list contains the operations on one solver state and on the states that
        `update` created from it.
        """
        groups: list[list[ProfileRecord]] = []
        current: list[ProfileRecord] | None = None
        for record in self.records:
            starts = record.solver is None and record.operation in _SEQUENCE_STARTS
            if current is None or starts:
                current = []
                groups.append(current)
            current.append(record)
        return groups

    def render(self, color: bool | None = None) -> str:
        """Render the records as an indented tree.

        `color` forces ANSI colors on or off. With None, colors are used when the
        standard output is a terminal.
        """
        return render_profile(self.sequences, color)

    def __str__(self) -> str:
        return self.render()

    def __repr__(self) -> str:
        return self.render()


def create_solve_profile() -> SolveProfile:
    """Create a new, empty `SolveProfile`, for debugging the sparse solvers.

    Equivalent to `SolveProfile()`. Enter it as a context manager to record the analyze,
    factor, refactor, solve, and iterative-refinement operations run inside the block:

    ```{.python notest}
    profile = splineax.create_solve_profile()
    with profile:
        solution, state = splineax.linear_solve(operator, vector, solver)
        state.release()
    print(profile)
    ```
    """
    return SolveProfile()


_P = ParamSpec("_P")
_ReturnT = TypeVar("_ReturnT")


@overload
def profile_solves(
    fn: Callable[_P, _ReturnT],
    *,
    enabled: bool = True,
) -> Callable[_P, tuple[_ReturnT, SolveProfile | None]]: ...


@overload
def profile_solves(
    fn: None = None,
    *,
    enabled: bool = True,
) -> Callable[
    [Callable[_P, _ReturnT]], Callable[_P, tuple[_ReturnT, SolveProfile | None]]
]: ...


def profile_solves(
    fn: Callable[_P, _ReturnT] | None = None,
    *,
    enabled: bool = True,
) -> (
    Callable[_P, tuple[_ReturnT, SolveProfile | None]]
    | Callable[
        [Callable[_P, _ReturnT]], Callable[_P, tuple[_ReturnT, SolveProfile | None]]
    ]
):
    """Return a function that calls `fn` and records the solves that each call runs in a
    new `SolveProfile`.

    The wrapped function returns `(result, profile)` instead of `fn`'s own return value.
    Use it bare as `@profile_solves`, or with arguments as
    `@profile_solves(enabled=False)`. With `enabled=False`, every call runs `fn`
    directly and returns `(result, None)`. This lets you switch profiling off in one
    place without changing the call sites.

    Apply this directly to a `jax.jit`/`equinox.filter_jit`-decorated function, and
    always call it through the decorated name. Then the first call for an input shape
    runs through this wrapper with a profile active, so the executable that is compiled
    for that shape contains the profiling hooks. The hooks are only added at compile
    time. If you call the undecorated jit function, or call it through a second wrapper
    with `enabled=False`, a shape that it compiles first has no profiling hooks, and
    later calls for that shape record nothing.

    ```{.python notest}
    @splineax.profile_solves
    @equinox.filter_jit
    def solve(operator, vector, solver):
        solution, state = splineax.linear_solve(operator, vector, solver)
        state.release()
        return solution

    solution, profile = solve(operator, vector, solver)
    ```
    """

    def decorate(
        fn: Callable[_P, _ReturnT],
    ) -> Callable[_P, tuple[_ReturnT, SolveProfile | None]]:
        """Wrap one function according to the `enabled` flag that the enclosing call
        received."""

        @functools.wraps(fn)
        def wrapper(
            *args: _P.args, **kwargs: _P.kwargs
        ) -> tuple[_ReturnT, SolveProfile | None]:
            if not enabled:
                return fn(*args, **kwargs), None
            profile = create_solve_profile()
            with profile:
                result = fn(*args, **kwargs)
            return result, profile

        return wrapper

    # A bare `@profile_solves` passes the function in directly. The called form
    # `@profile_solves(enabled=...)` passes nothing and returns the decorator instead.
    if fn is None:
        return decorate
    return decorate(fn)
