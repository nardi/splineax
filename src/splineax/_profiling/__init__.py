"""Contains the solve profiling functionality, an opt-in logger that records stateful
solver operations for debugging and validation.

`create_solve_profile` creates a `SolveProfile`, which is a context manager that
collects the operations that the solvers perform into a log:

```{.python notest}
profile = splineax.create_solve_profile()
with profile:
    solution, state = splineax.linear_solve(operator, vector, solver)
    state.release()
print(profile)
```

Each record is written by a pure `jax.pure_callback` whose token is entangled with the
operation's input and output arrays (see `record_operation`). A record therefore fires
when the operation runs, and after the operations that it depends on. When XLA removes
an operation because no result depends on it, the record is removed as well.

Each time a callback fires, it appends into whichever `SolveProfile` is active on that
thread, or nowhere if none is. XLA can fire a callback on one of its own threads, where
no profile is active. Such a callback appends into the most recently activated profile
that is still open on any thread. `SolveProfile.records` is in the order in which the
callbacks fired. When two operations do not depend on each other, XLA can run them in
either order.

If no profile is active when a function is traced, the traced program contains no
callbacks. A function that `jax.jit` compiled while a profile was active keeps its
callbacks. Such a function is slower when it runs with no profile active.

The package imports nothing from `splineax`, so that every solver module can import it.
The package is private. `splineax` re-exports its public names, and the package also
re-exports the recording functions that the solvers use.
"""

from ._context import profiling_active as profiling_active
from ._record import ProfileFields as ProfileFields
from ._record import ProfileRecord as ProfileRecord
from ._record import ProfileValue as ProfileValue
from ._recording import EventRecord as EventRecord
from ._recording import compute_scope as compute_scope
from ._recording import hash_sparsity_pattern as hash_sparsity_pattern
from ._recording import record_event as record_event
from ._recording import record_operation as record_operation
from ._solve_profile import SolveProfile as SolveProfile
from ._solve_profile import create_solve_profile as create_solve_profile
from ._solve_profile import profile_solves as profile_solves

__all__ = [
    "profiling_active",
    "ProfileFields",
    "ProfileRecord",
    "ProfileValue",
    "EventRecord",
    "compute_scope",
    "hash_sparsity_pattern",
    "record_event",
    "record_operation",
    "SolveProfile",
    "create_solve_profile",
    "profile_solves",
]
