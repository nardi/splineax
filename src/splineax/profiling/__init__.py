"""An opt-in solve profile for debugging the stateful sparse solvers.

`create_solve_profile` creates a `SolveProfile`, which is a context manager that
collects the solver's operations into a log:

```{.python notest}
profile = splineax.create_solve_profile()
with profile:
    solution, state = splineax.linear_solve(operator, vector, solver)
    state.release()
print(profile)
```

Each record is written by a pure `jax.pure_callback` that is entangled with the arrays of
the operation (see `record_operation`). A record therefore fires when the operation runs
and after the operations that it depends on. When XLA removes an operation because no
result depends on it, the record is removed as well. Each time a callback
fires, it appends into whichever `SolveProfile` is currently entered on that thread, or
nowhere if none is. XLA can fire a callback on one of its own threads, which has no
profile entered. Such a callback appends into the most recently entered profile that is
still open on any thread. `SolveProfile.records` is in the order in which the callbacks
fired. When two operations do not depend on each other, XLA can run them in any order.
When no profile is ever active for a given compiled shape, nothing is emitted into the
traced program at all. A function that `jax.jit` compiled while a profile was active keeps
its callbacks. Such a function is slower when it runs with no profile entered.
"""

from ._record import ProfileRecord as ProfileRecord
from ._solve_profile import SolveProfile as SolveProfile
from ._solve_profile import create_solve_profile as create_solve_profile
from ._solve_profile import profile_solves as profile_solves
