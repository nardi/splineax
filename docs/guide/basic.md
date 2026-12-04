# Basic usage

`splineax` uses the standard Lineax workflow: build a linear *operator*, then call
`lineax.linear_solve` with a *solver*. The only difference is that the operator contains
a sparse matrix and the solver is a sparse solver.

## Solving a system

```python
import jax.numpy as jnp
import lineax as lx
from jax.experimental.sparse import BCOO

import splineax as splx

# A sparse matrix A and a right-hand side b.
dense = jnp.array(
    [
        [10.0, 2.0, 0.0, 0.0],
        [3.0, 14.0, 5.0, 0.0],
        [0.0, 6.0, 18.0, 9.0],
        [0.0, 0.0, 1.0, 12.0],
    ]
)
operator = splx.BCOOLinearOperator(BCOO.fromdense(dense))
b = jnp.array([1.0, 2.0, 3.0, 4.0])

solution = lx.linear_solve(operator, b, solver=splx.AutoSparseLinearSolver())
x = solution.value
```

`solution` is a `lineax.Solution`, as in plain Lineax. The vector that solves the linear
system is `solution.value`, and `solution.result` reports success or failure.

You can replace `AutoSparseLinearSolver` with any other splineax solver, for example
`splineax.KLU()` or `splineax.Spsolve()`. [Solvers](solvers.md) lists all of them.

!!! note

    These solvers only handle **square, nonsingular** systems. Passing a non-square
    operator raises a `ValueError` from `init`.

## Transposes, batching, and autodiff

Because the operators and solvers are ordinary Lineax components, the usual JAX
transformations work:

```{.python continuation}
import jax

# KLU solver requires 64-bit mode:
jax.config.update("jax_enable_x64", True)

# Solve the transposed system.
solution_T = lx.linear_solve(operator.T, b, solver=splx.KLU())

# Solve under jit.
solve = jax.jit(lambda v: lx.linear_solve(operator, v, solver=splx.KLU()).value)
x = solve(b)

# Batch over many right-hand sides with vmap.
bs = jnp.stack([b, b[::-1]])
xs = jax.vmap(solve)(bs)

# Differentiate through the solve (w.r.t. the right-hand side or the matrix entries).
jacobian = jax.jacrev(solve)(b)
```

## Reusing work across right-hand sides

It is common to solve `Ax = b` for the same `A` and many different `b`. Lineax lets you
compute the operator-only part once with `init`, then reuse the resulting `state`:

```{.python continuation}
solver = splx.KLU()
state = solver.init(operator, options={})

x1 = lx.linear_solve(operator, b, solver=solver, state=state).value
x2 = lx.linear_solve(operator, b[::-1], solver=solver, state=state).value
```

`init` analyzes the matrix and creates its factorization. Each solve that receives the
`state` uses this factorization, so only the triangular solves run again. This applies
to `KLU`, `Pardiso`, `CuDSS` and `HybridDirectIterative`. `Spsolve` factors the matrix
in each solve. To reuse a factorization for an operator with the same sparse layout but
different values, see [Stateful solves](stateful.md).
