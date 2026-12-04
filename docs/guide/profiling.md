# The solve profile

When using a sparse direct solver, every linear solve is part of a larger chain of
operations. The solver analyzes a matrix's sparsity pattern, factorizes it, reuses or
rebuilds that factorization as the values change, solves against it, and when doing a
hybrid solve, additional iterative adjustments are performed. When a solve is slower
than expected, it might be the case that some work is unexpectedly being repeated. For
example, the solver might decide a new factorization needs to be rebuilt, while
according to how your computation is set up, it should be able to reuse the existing
factorization. The [stateful API](stateful.md) hides these decisions from the user,
which is convenient, but can make performance problems hard to diagnose.

The solve profiler exists to make these solver decisions visible to the user. The main
interface is `splineax.SolveProfile`, a context manager that records all solver
operations in an ordered log. Create one with `create_solve_profile`, activate it using
a `with` block, and inspect the log afterwards:

```python
import jax
import jax.numpy as jnp
from jax.experimental.sparse import BCOO

import splineax as splx

jax.config.update("jax_enable_x64", True)

dense = jnp.array(
    [
        [10.0, 2.0, 0.0, 0.0],
        [3.0, 14.0, 5.0, 0.0],
        [0.0, 6.0, 18.0, 9.0],
        [0.0, 0.0, 1.0, 12.0],
    ]
)
b1 = jnp.array([1.0, 2.0, 3.0, 4.0])
b2 = b1[::-1]

# Two matrices that share a sparsity pattern, tagged so `update` can reuse the analysis.
tag = splx.create_sparsity_pattern_tag(BCOO.fromdense(dense))
first = splx.BCOOLinearOperator(BCOO.fromdense(dense), tags=tag)
second = splx.BCOOLinearOperator(BCOO.fromdense(2.0 * dense), tags=tag)
solver = splx.KLU()

profile = splx.create_solve_profile()
with profile:
    solution, state = splx.linear_solve(first, b1, solver)
    solution, state = splx.linear_solve(second, b2, solver, state=state)
    state.release()

print(profile)
```

```text
solve profile
sequence 0
  init[shape=(4, 4), nse=10, sparsity_hash=0x60347]
    KLU.analyze
    KLU.factor
  compute
    KLU.solve_with_numeric => (rebuild="none")
  track
  update[shape=(4, 4), nse=10, sparsity_hash=0x60347] => (outcome=reused, reason="Identical sparsity tag")
    KLU.refactor => (reused=True, rebuild="none", rcond=8.329e-01, reason="Pivots stable: no error and rcond > 1e-08")
  compute
    KLU.solve_with_numeric => (rebuild="none")
  track
  release
    KLU.free_numeric
    KLU.free_symbolic
```

Each operation is formatted as `operation[inputs] => (outputs)`. Each `init` (or
`init_symbolic`) starts a new **state-sequence**, a number of operations that build on
the same base factorization. `sparsity_hash` identifies a unique sparsity pattern: two
operators with the same hash should reuse a single factorization (note that the hash
value is arbitrary and may change between runs). `profile.records` is a flat log that
contains the operations, and `profile.sequences` slices it into one list per sequence:

```{.python continuation}
assert len(profile.sequences) == 1
```

A *generic* operation is one of the stateful-API steps (`init`, `init_symbolic`,
`update`, `compute`, `track`, `release`), written bare. Nested under it are the
*solver-specific* operations it ran, written `SolverType.function`. The first solve
analyzes and factorizes. The second `update` shares the pattern, so it **reuses** the
analysis and only refactors. When printed to a terminal, the profile entries have
different colors. The colors mark the more expensive operations, such as a new analysis
or a new factorization for the matrix.

## Profiling and JIT

When you profile a compiled function, JAX must also trace the function for the first
time while a solve profile is active. The record callbacks are added to the traced
program only while a profile is active. A function that was traced without an active
profile contains no callbacks, so it records nothing when it runs later, also inside a
profile.

In this case, it is recommended to use the `splineax.profile_solves` decorator. If you
apply it after `jax.jit`/`equinox.filter_jit`, the function in question will always be
executed under a profile, and the profile object will be returned as a second return
value:

```{.python notest}
import equinox as eqx

@splx.profile_solves
@eqx.filter_jit
def solve(operator, vector, solver):
    solution, state = splx.linear_solve(operator, vector, solver)
    state.release()
    return solution

solution, profile = solve(operator, vector, solver)
```

To switch profiling off without touching the call sites, decorate with
`@splx.profile_solves(enabled=False)` instead. The function then runs as normal and
returns `None` as the profile.

Note that `jax.jit` compiles a function only once for each shape and then caches it.
Therefore, if you call the undecorated jitted function directly, or through a second
wrapper made with `enabled=False`, the first call for a shape may compile without the
profiling hooks. No later call for that shape will then be profiled, even when it is
called while a profile is enabled.

## Record order

In a compiled function, a record is written when XLA runs the operation, not when the
function is traced. `profile.records` lists the records in the order in which they were
written.

When recording an operation the outputs are passed through without modification, which
forces XLA to order it after the operation itself has been executed, but before any
further operation that depends on the outputs. XLA allows no stronger ordering. If A is
executed before B unconditionally (i.e. not depending on compiler internals), then A
also appears before B in the profile. If B does not consume the outputs that A produces,
their ordering is arbitrary in both execution and in the profile, and this ordering does
not necessarily have to be the same as the actual execution order.

When the outputs that an operation produces are not used at all, XLA can remove the
operation (dead code elimination), and in this case it has to remove the record in the
profile as well. For example, creating a solver state via `init` but then not using it
to solve anything can drop the `init` call entirely in execution, and this will be
reflected in the profile.

When `jax.vmap` performs vectorization over a value that is emitted in the profile, such
as `rebuild`, the profile will have one record per element in the batch dimension,
otherwise there will only be a single entry.

## Unordered records

Some operations produce no XLA outputs at all, for example `init_symbolic` on `Pardiso`
and `Spsolve`. For consistency, these operations are recorded via a "side effecting"
call, which means it cannot be removed by XLA. Their order relative to the other records
is not defined. JAX does not support side effects in a `lax.cond` under `jax.vmap`, so
calling these operations inside a vmapped function and profiling it will raise an error.

## Reuse mechanics

If you `update` a state with an operator that has a sparsity pattern which differs from
the previous operator, the existing analysis or factorization cannot be reused and the
solver will rebuild them from scratch. The profile will show this happened and why. For
example, with `KLU` the `update` operation will show `outcome="rebuilt"` and give a
`reason`, followed by a new `KLU.analyze`. Every choice has a `reason` like this,
saying why an analysis was rebuilt rather than reused, or why a fresh factorization was
taken instead of a refactor.

```{.python continuation}
other = BCOO.fromdense(dense[::-1])  # a different sparsity pattern
changed = splx.BCOOLinearOperator(other, tags=splx.create_sparsity_pattern_tag(other))
profile = splx.create_solve_profile()
with profile:
    solution, state = splx.linear_solve(first, b1, solver)
    solution, state = splx.linear_solve(changed, b1, solver, state=state)
    state.release()

update = next(record for record in profile.records if record.operation == "update")
assert update.outputs["outcome"] == "rebuilt"
assert update.outputs["reason"] == "Different sparsity tag"
print(profile)
```

```text
solve profile
sequence 0
  init[shape=(4, 4), nse=10, sparsity_hash=0x60347]
    KLU.analyze
    KLU.factor
  compute
    KLU.solve_with_numeric => (rebuild="none")
  track
  update[shape=(4, 4), nse=10, sparsity_hash=0x9e04a] => (outcome=rebuilt, reason="Different sparsity tag")
    KLU.analyze
    KLU.factor
  compute
    KLU.solve_with_numeric => (rebuild="none")
  track
  release
    KLU.free_numeric
    KLU.free_symbolic
```

## Limitations

- **Cached `lineax.linear_solve` traces.** `lineax.linear_solve` is compiled with
  `equinox.filter_jit`, which caches one trace for each solver type and input shape. If
  the first call for a shape runs without an active profile, the cached trace contains
  no record callbacks, and the later calls for that shape record nothing, also inside a
  profile. `splineax.linear_solve` and the functions that `thread_solver_state` returns
  trace the solve again when a profile becomes active, so they do not have this limit.
