# Stateful solves

A sparse direct solver generally does some expensive work (like reordering or
constructing a factorization) that does not change between right-hand sides, or between
matrices that share a structure. `splineax` lets you do that work once and reuse it,
through an explicit solver state that you create, update, and thread through your
solves.

The idea is to give the solver information about the operators it will solve, as soon as
you have it, and then let the solver decide what to recompute. You do not have to ask it
to factor or refactor explicitly. When given an operator it will reuse whatever it still
can, depending on the numerical properties that the operator has and on the solver
implementation details.

If you have a function that already calls `lineax.linear_solve` and you would rather not
thread the state by hand, there is a `thread_solver_state` function transformation that
does it for you, described in [Transforming existing Lineax
code](transform.md).

## The stateful solve API

Every solver in this package exposes the same small API.

- `state = solver.init(operator)` builds a state for an operator.
- `state = solver.update(state, operator)` updates an existing state for a new operator,
  and reuses earlier work where the two operators allow it.
- `solution, result, stats, state = solver.update_and_compute(state, operator, vector,
  options)` updates the solver state and performs a linear solve in one call. A solver
  can use it to decide what to rebuild based on the result that the solve returns. This
  is the API `splineax.linear_solve` calls, and a solver with no post-solve
  decision can implement it by calling `update`, then `compute`.
- `state.release()` frees the memory that the state holds once you no longer use the
  state. It is optional, and it has no effect for solvers whose state has no memory.
- `state = state.track(solution)` records that a solution depends on the state, so XLA
  cannot order the solve that produces `solution` after other operations on the state,
  such as `release`.

`lineax.linear_solve` does not return an updated state, so on its own these steps read
as:

```{.python notest}
state = solver.update(state, operator)
solution = lineax.linear_solve(operator, vector, solver, state=state)
state = state.track(solution)
```

`splineax.linear_solve` does all three for you and returns a `(solution, state)` tuple:

```python
import jax
import jax.numpy as jnp
import lineax as lx
from jax.experimental.sparse import BCOO

import splineax as splx

# KLU and Pardiso require 64-bit mode.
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

operator = splx.BCOOLinearOperator(BCOO.fromdense(dense))
solver = splx.KLU()

# The first call builds a fresh state. Thread it back in to reuse the factorization.
solution, state = splx.linear_solve(operator, b1, solver)
solution, state = splx.linear_solve(operator, b2, solver, state=state)

# Release it once you are done solving.
state.release()
```

When not given a `state`, `splineax.linear_solve` builds one with `init`. With a
`state`, it calls `update`, so passing the same operator again will cost nothing, and
passing a matrix with the same structure will reuse the previous analysis. In either
case it `track`s the solution before returning, so the state you get back is safe to
call `release` on.

The default solver is `AutoSparseLinearSolver`, which selects a solver for the platform
and precision. Any splineax solver works in its place.

## Reuse across changing values

Often you know the sparsity pattern before the values, or you solve several matrices
that share a pattern. Analyze the pattern once with `init_symbolic`. Then `update`
reuses that analysis for each matrix:

```{.python continuation}
# Only the structure matters here, not the values.
sparsity = BCOO.fromdense(dense)

state = solver.init_symbolic(sparsity)
state = solver.update(state, operator)
solution = lx.linear_solve(operator, b1, solver=solver, state=state).value
state.release()
```

`init_symbolic` accepts a `BCOO`, `BCSR`, `BCOOLinearOperator`, `BCSRLinearOperator`, a
sparsity-pattern tag, a tagged `lineax.JacobianLinearOperator` or
`lineax.FunctionLinearOperator`, or an `asdex.ColoredPattern`. Only its sparsity pattern
is read. The pattern that a tag or a tagged operator has is read without a
materialization, so `solver.init_symbolic(tag)` works before you know any point to
evaluate a Jacobian at.

### Shared patterns between operators

For `update` to reuse an analysis, it has to know the new operator has the same
structure as the last one. You assert that with a tag from
[`splineax.create_sparsity_pattern_tag`][], attached to both operators:

```{.python continuation}
tag = splx.create_sparsity_pattern_tag(sparsity)
first = splx.BCOOLinearOperator(BCOO.fromdense(dense), tags=tag)
second = splx.BCOOLinearOperator(BCOO.fromdense(2.0 * dense), tags=tag)

state = solver.init(first)
# The shared tag lets update reuse the analysis.
state = solver.update(state, second)
solution = lx.linear_solve(second, b1, solver=solver, state=state).value
state.release()
```

Two operators that have the same tag are asserted to have exactly the same index arrays,
in the same order. Given a concrete pattern the tag is a content hash, so operators
tagged separately still compare equal when their indices match. With no argument, or
under `jit` where the indices are traced, `create_sparsity_pattern_tag()` instead
returns a tag that contains only an id. Attach this tag to each operator that has the
pattern. Jacobian operators at different points that have the same tag from
[`splineax.create_sparsity_coloring_tag`][] reuse an analysis in the same way (see
[Operators](operators.md#reuse-across-points)). Some solvers can also reuse the analysis
for a transposed tagged operator.

There is also a `sparse_indices_sorted` tag. Attaching it to an operator asserts its
indices are already row-major sorted, so `Pardiso`, `Spsolve` and `CuDSS` skip the sort
they would otherwise do.

## Solves inside `jax.jit`

A factorization handle is a JAX array, not a Python object. Thus you can build the
state, solve and release the state inside one jitted function:

```{.python continuation}
@jax.jit
def solve_under_jit(values, b):
    operator = splx.BCOOLinearOperator(
        BCOO((values, sparsity.indices), shape=sparsity.shape, indices_sorted=True)
    )
    solution, state = splx.linear_solve(operator, b, solver)
    state.release()
    return solution.value


x = solve_under_jit(sparsity.data, b1)
```

`state.track` uses [`entangle-jax`](https://github.com/nardi/entangle-jax) to add a data
dependency that makes the state depend on the solution. This will ensure that XLA orders
each later operation that uses the state after this solve, even if the solution is not
used. `splineax.linear_solve` handles this tracking automatically.

`CuDSS` tracks its state the same way, but for a different reason. Each `factorize`
renames the token's cache entry, so a solve that still has the old token has to run
before the `update` that factorizes new values. Otherwise the solve finds no entry and
rebuilds the factorization from the token's arrays. `CuDSS` has no traced release, so
`jit` skips a `release` inside it. The cache evicts old factorizations, and a solve
whose factorization was evicted rebuilds it. That is slower but still correct.

## What each solver reuses

The API is the same across solvers, but what they reuse differs.

`KLU` has two handles, a symbolic analysis and a numeric factorization. `init` builds
both. `update` on a matching pattern reuses the analysis and rebuilds the numeric factor
for the new values, also when the new operator has the transposed pattern. `transpose`
reuses both and solves the transposed system directly.

`Pardiso` has one factorization handle. Under its default weighted matching, an
analysis that ignores the values is not sound, so `init_symbolic` defers the analysis.
It records the pattern only, and the first `update` with real values runs analyze and
factor. Later updates on the same pattern refactor while reusing that analysis. Like
`KLU`, it reuses the handle for an operator with the transposed pattern.

`CuDSS` has one token that contains its analysis. `init` analyzes and factorizes,
`init_symbolic` analyzes only, and `update` on a matching pattern reuses the analysis
and factorizes the new values. Whether `update` also reuses the previous pivots depends
on the reordering, see [`CuDSS`](solvers.md#cudss). `transpose` reuses the factors for a
symmetric matrix, and factorizes `A^T` for a general one, since cuDSS has no transpose
solve. For the same reason, `update` analyzes an operator with the transposed pattern
again.

`Spsolve` has no separate factorization phase, so its reuse methods do no work. Code
written against the API runs unchanged on any backend, and `AutoSparseLinearSolver`
calls the methods that the selected solver implements.

## Diagnostics in a loop

A solver state contains the factorization diagnostics as `state.diagnostics` (see
[Factorization diagnostics](solvers.md#factorization-diagnostics)). The diagnostics keep
a fixed structure, so a loop condition under `jax.jit` can read them. The example below
searches for the smallest shift that makes `matrix + shift * I` positive definite. Each
operator in the loop has the same sparsity pattern tag, so `update` reuses the analysis
and only factorizes the new values.

```{.python notest}
import jax
import jax.numpy as jnp
import lineax as lx
from jax.experimental.sparse import BCOO

import splineax as splx

jax.config.update("jax_enable_x64", True)

matrix = jnp.array([[1.0, 2.0, 0.0], [2.0, 1.0, 1.0], [0.0, 1.0, 3.0]])
b = jnp.ones(3)
shifts = jnp.array([0.0, 1.0, 2.0, 4.0, 8.0])

# The pattern contains the diagonal, so that each shift keeps the same pattern.
pattern = BCOO.fromdense(matrix + jnp.eye(3))
rows, columns = pattern.indices.T
tags = {lx.symmetric_tag, splx.create_sparsity_pattern_tag(pattern)}


def create_shifted_operator(shift):
    values = (matrix + shift * jnp.eye(3))[rows, columns]
    shifted = BCOO(
        (values, pattern.indices), shape=(3, 3), indices_sorted=True, unique_indices=True
    )
    return splx.BCOOLinearOperator(shifted, tags=tags)


@jax.jit
def find_smallest_shift():
    solver = splx.Pardiso()
    _, state = splx.linear_solve(create_shifted_operator(shifts[0]), b, solver)

    def is_not_definite(carry):
        index, state = carry
        return ~state.diagnostics.positive_definite & (index + 1 < len(shifts))

    def try_next_shift(carry):
        index, state = carry
        index = index + 1
        operator = create_shifted_operator(shifts[index])
        _, state = splx.linear_solve(operator, b, solver, state=state)
        return index, state

    index, state = jax.lax.while_loop(is_not_definite, try_next_shift, (0, state))
    state.release()
    return shifts[index]


smallest = find_smallest_shift()
```

Inside a function that `thread_solver_state` transforms, the state is not available
until the function returns. There, read the diagnostics from the solution as
`solution.stats["diagnostics"]`.

## Backend-agnostic code

Type a routine against the [`splineax.SparseLinearSolver`][] protocol and let the caller
select the solver:

```{.python continuation}
def solve_many(
    solver: splx.SparseLinearSolver,
    operator: lx.AbstractLinearOperator,
    right_hand_sides: list[jax.Array],
):
    solution, state = splx.linear_solve(operator, right_hand_sides[0], solver)
    results = [solution.value]
    for b in right_hand_sides[1:]:
        solution, state = splx.linear_solve(operator, b, solver, state=state)
        results.append(solution.value)
    state.release()
    return results


solve_many(splx.AutoSparseLinearSolver(), operator, [b1, b2])
```

## Profiling a stateful solve sequence

To see what a solver reuses or rebuilds across a state-sequence, run your solves inside
a profile from [`splineax.create_solve_profile`][] (or [`splineax.profile_solves`][] for
a jitted function). The profile records every analyze, factor, refactor and solve step.
See [the solve profile guide](profiling.md) for details.
