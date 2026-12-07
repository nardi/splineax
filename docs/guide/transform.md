# Transforming existing Lineax code

Many complicated numerical algorithms are built around linear solves at their
core. These range from root-finding and second-order minimization algorithms, to
differential equation solvers and statistical model fitting procedures built on
top of them. If such algorithms are written using Lineax, they might be able to
accept a splineax solver, but will not be able to make use of the stateful API,
since this requires changing how the solver is used. This means that they have
to be rewritten to be able to reuse factorizations over multiple solves.

To make this process easier and adaptable to code from third-party libraries,
`splineax.thread_solver_state` provides a function transformation that
takes a "naive" function calling `lineax.linear_solve` multiple times and
threads a solver state through it. The internal solves then reuse
factorizations, without having to change algorithm code.

This builds on the explicit stateful solve API from
[Stateful solves](stateful.md). It is recommended to become familiar with that
API first, in order to understand the changes the transform makes to your
function.

## Usage

Start with a function that calls `lineax.linear_solve`. When you give this to the
transform it traces the function, and for each call to `lineax.linear_solve` it adds
calls to `init` or `update` and to `track`, like `splx.linear_solve`. The first solve
builds the state with `init`, and every later solve passes the operator to `update`, so
a new matrix that shares the same pattern as the previous one will reuse the previous
analysis. The transformed function handles its arguments like `equinox.filter_jit`,
except that Python scalars are traced, as in `jax.jit`.

```python
import jax
import jax.numpy as jnp
import lineax as lx
from jax.experimental.sparse import BCOO

import splineax as splx

# KLU needs 64-bit mode.
jax.config.update("jax_enable_x64", True)

dense = jnp.array(
    [
        [10.0, 2.0, 0.0, 0.0],
        [3.0, 14.0, 5.0, 0.0],
        [0.0, 6.0, 18.0, 9.0],
        [0.0, 0.0, 1.0, 12.0],
    ]
)
pattern = BCOO.fromdense(dense)
indices = pattern.indices
tag = splx.create_sparsity_pattern_tag(pattern)

values = pattern.data
b1 = jnp.array([1.0, 2.0, 3.0, 4.0])
b2 = b1[::-1]

def solve_twice(values, first, second):
    operator = splx.BCOOLinearOperator(
        BCOO((values, indices), shape=(4, 4)), tags=tag
    )
    x1 = lx.linear_solve(operator, first, splx.KLU()).value
    x2 = lx.linear_solve(operator, second, splx.KLU()).value
    return x1 + x2
```

Here is a function written against plain Lineax. It solves one matrix against two
right-hand sides, unaware that anything is being reused.

```{.python continuation}
solve_twice_stateful = splx.thread_solver_state(solve_twice)
result = solve_twice_stateful(values, b1, b2)

assert jnp.allclose(result, solve_twice(values, b1, b2))
```

The transformed `solve_twice_stateful` returns the same answer as `solve_twice`. The
difference is in how the underlying solver is called. The factorization from the
first solve is passed to the second one and reused. The result is roughly
equivalent to the following:

```{.python continuation}
def solve_twice_stateful_explicit(values, first, second):
    operator = splx.BCOOLinearOperator(
        BCOO((values, indices), shape=(4, 4)), tags=tag
    )
    sol1, state = splx.linear_solve(operator, first, splx.KLU())
    x1 = sol1.value
    sol2, state = splx.linear_solve(operator, second, splx.KLU(), state=state)
    x2 = sol2.value
    state.release()
    return x1 + x2

assert jnp.allclose(solve_twice_stateful_explicit(values, b1, b2), solve_twice(values, b1, b2))
```

Reuse depends on the solver recognizing that the two operators share a pattern. That is
what the tag from `create_sparsity_pattern_tag` above asserts. Without a tag the two
solves are treated as unrelated matrices and each one analyzes from scratch. A tagged
`lineax.JacobianLinearOperator` (see [Operators](operators.md#jacobian-operators))
already has such a tag, so a Jacobian solved at many points needs no further
tagging.

## Reuse across a loop

A loop that solves every iteration should reuse one analysis for the whole loop.
To achieve this, the transform threads the state through the loop carry.

```{.python continuation}
def iterate(values, b):
    operator = splx.BCOOLinearOperator(
        BCOO((values, indices), shape=(4, 4)), tags=tag
    )

    def step(x, _):
        x = lx.linear_solve(operator, b + 0.1 * x, splx.KLU()).value
        return x, None

    final, _ = jax.lax.scan(step, b, xs=None, length=5)
    return final


run = splx.thread_solver_state(iterate)
final = run(values, b1)

assert jnp.allclose(final, iterate(values, b1))
```

This function solves only inside the loop, with no solve beforehand. The transform
unrolls the first iteration to create the state, and then passes the state through the
loop carry that the other iterations use. Thus you do not need to create a state
yourself. A `lax.while_loop` works the same way.

A loop may also solve with a tagged `lineax.JacobianLinearOperator` that it rebuilds at
every iteration, such as the Jacobian that a Newton step needs (see
[Operators](operators.md#jacobian-operators)). The state stores the sparse matrix that
the operator materializes to, so the first iteration analyzes and factorizes and every
later iteration only refactorizes.

## Initial and final solver states

By default the transformed function returns the output alone, and the transform releases
the state it built once the function returns. Pass `return_final_state=True` to get the
state back and release it yourself.

You can also pass an initial state with the `state` keyword argument, which lets you
thread a state across successive calls to the transformed function. If you pass a state,
the transformed function returns the pair by default.

```{.python continuation}
keep = splx.thread_solver_state(solve_twice, return_final_state=True)
output, state = keep(values, b1, b2)
# Pass the state back into another call to `keep`.
output, state = keep(values, b1, b2, state=state)
state.release()
```

## Transforming only specific solve calls

The `filter_solver` argument decides which solves are threaded. Its default is the
`StatefulSolver` protocol, so only the sparse solvers are threaded and a plain dense
Lineax solver is not changed.

```{.python continuation}
def mixed(matrix, b):
    return lx.linear_solve(lx.MatrixLinearOperator(matrix), b, lx.LU()).value


out = splx.thread_solver_state(mixed)(dense, b1)

assert jnp.allclose(out, jnp.linalg.solve(dense, b1))
```

You can pass a solver class, which is matched with `isinstance`, or a predicate
`(solver) -> bool` callable for finer control.

## Composition with jit, vmap, and grad

The transformed function is an ordinary JAX computation, so the usual transformations
work. An outer `jit` compiles the threaded solves, `grad` differentiates through them,
and `vmap` batches over operators and right-hand sides while one non-batched state is
shared.

```{.python continuation}
compiled = jax.jit(solve_twice_stateful)(values, b1, b2)
gradient = jax.grad(lambda values: jnp.sum(solve_twice_stateful(values, b1, b2) ** 2))(values)
batched = jax.vmap(
    lambda bb: solve_twice_stateful(values, bb, b2)
)(jnp.stack([b1, b2]))
```

Under `vmap` the check for reusing a factorization is evaluated over the whole batch
dimension. If it fails at any index along that dimension, a new factorization is created
for the entire batch. This is correct, and it costs no more than a check that ran at
each index separately. If it passes at every index, the batch reuses the factorization.

## Derivative solves

You can apply `jax.jacfwd` or `jax.jacrev` to the transformed function or inside it. In
both cases the solves that compute the derivative use the threaded state, so they do not
analyze or factorize the matrix again.

The `jax.grad` or `jax.jacrev` backward pass runs after the transformed function
returns. The `release` at the end of the function does not depend on this pass, so it
can run before the solve that uses a cotangent. The solve then finds a freed
factorization and factorizes the matrix again, which the profile shows as
`rebuild="freed"`. To prevent this, keep the final state and release it after the
derivative:

```{.python continuation}
def jacobian_then_release(values):
    jacobian, state = jax.jacrev(
        lambda values: keep(values, b1, b2), has_aux=True
    )(values)
    # `track` makes the `release` depend on the Jacobian.
    state.track(jacobian).release()
    return jacobian


jacobian = jax.jit(jacobian_then_release)(values)
```

## Limitations

The transform threads a single state and supports most control flow primitives. A few
cases have limits, listed here.

- **Reuse needs a shared pattern.** Threading a state does not by itself reuse a
  factorization. The solver reuses one only when it can tell that two operators share a
  pattern, because both have the same tag from
  [`splineax.create_sparsity_pattern_tag`][]. You have to make sure the operators get
  this tag, by supplying it when the operator is constructed.
- **`lax.cond` needs an initial state.** A solve inside a `cond` branch is threaded only
  when a solve before the `cond` has already created the state, since the untaken branch
  has to return a matching state. A first solve reached only inside a `cond` raises.
- **Custom derivatives need a solve in their primal.** A solve inside a `custom_jvp` or
  `custom_vjp` function is threaded, and so are the solves in its rule and backward
  function. A call is only found when a solve appears in its primal function. A solve
  that appears only in a rule or a backward function runs on its own.
- **A batched operator is not threaded.** A solve inside `jax.vmap` is threaded only if
  its vector is the only batched operand. Otherwise it runs as it does without the
  transform, so it analyzes and factorizes the matrix again.
- **Multiple solve families may not work.** The transform threads one state, so a single
  loop that interleaves two different solvers or patterns may not work, or perform
  poorly because factorizations are never reused. You might be able to use
  `filter_solver` to separate them and apply the transform multiple times.
- **An explicit `state` argument to `linear_solve` is overridden.** If the transformed
  function passes its own `state` to a threaded `lineax.linear_solve`, the transform
  ignores it and substitutes the state it threads. A solve skipped by the filter keeps
  its explicit state.
- **Loop states share one structure.** A loop carry has a fixed structure, so a state
  carried through a `scan` or `while_loop` must keep one pytree shape. A state from
  `init_symbolic` has a different structure, so the transform unrolls the first
  iteration. If the solver `update` changes the structure, the transform raises an
  error.
