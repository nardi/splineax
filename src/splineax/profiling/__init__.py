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

Each record is written by a pure `jax.pure_callback` that is entangled with the arrays
that the operation uses (see `record_operation`). A record therefore fires when the
operation runs and after the operations that it depends on. When XLA removes an
operation because no result depends on it, the record is removed as well. Each time a
callback fires, it appends into whichever `SolveProfile` is currently entered on that
thread, or nowhere if none is. XLA can fire a callback on one of its own threads, which
has no profile entered. Such a callback appends into the most recently entered profile
that is still open on any thread. `SolveProfile.records` is in the order in which the
callbacks fired. When two operations do not depend on each other, XLA can run them in
any order. If no profile is active when a function is traced, the traced program
contains no callbacks. A function that `jax.jit` compiled while a profile was active
keeps its callbacks. Such a function is slower when it runs with no profile entered.

The package imports nothing from `splineax`, so that every solver module can import it.
"""

from ._record import ProfileRecord as ProfileRecord
from ._solve_profile import SolveProfile as SolveProfile
from ._solve_profile import create_solve_profile as create_solve_profile
from ._solve_profile import profile_solves as profile_solves
