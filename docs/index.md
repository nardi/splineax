# splineax

Sparse linear operators and direct solvers for
[Lineax](https://github.com/patrick-kidger/lineax).

`splineax` lets you solve a linear system in a sparse format
(`jax.experimental.sparse.BCOO` or `BCSR`) without constructing a dense matrix. It
provides interfaces to sparse *direct* solvers that work with `lineax.linear_solve`.

It provides:

- **Operators** that wrap a sparse array into a `lineax.AbstractLinearOperator`:
  [`BCOOLinearOperator`][splineax.BCOOLinearOperator] and
  [`BCSRLinearOperator`][splineax.BCSRLinearOperator].
- **Sparse Jacobians**: a `lineax.JacobianLinearOperator` or
  `lineax.FunctionLinearOperator` can be tagged via
  [`create_sparsity_coloring_tag`][splineax.create_sparsity_coloring_tag], in which case
  the sparse solvers materialize the operator as a sparse matrix via
  [asdex](https://github.com/adrhill/asdex).
- **Stateful solver protocols**: [`StatefulSolver`][splineax.StatefulSolver] and
  [`SparseLinearSolver`][splineax.SparseLinearSolver] allow for writing solver-agnostic
  code that reuses factorizations over multiple solves with multiple operators.
- **Solver library bindings**: [`Spsolve`][splineax.Spsolve] (any backend),
  [`KLU`][splineax.KLU] (CPU-only, SuiteSparse KLU), [`Pardiso`][splineax.Pardiso]
  (CPU-only, Intel oneMKL Pardiso, extra) and [`CuDSS`][splineax.CuDSS] (CUDA GPU-only,
  NVIDIA cuDSS, extra). `KLU`, `Pardiso` and `CuDSS` reuse their factorization.
- **Higher-level solvers**: [`AutoSparseLinearSolver`][splineax.AutoSparseLinearSolver],
  which selects an appropriate solver based on platform and settings, and
  [`HybridDirectIterative`][splineax.HybridDirectIterative], which combines a direct
  solver with an iterative solver that uses the factorization as its preconditioner. It
  can reuse a stale factorization for new operators, and
  [`IterativeRefinement`][splineax.IterativeRefinement] is a special case of it.
- **Lineax code interop**:
  [`thread_solver_state`][splineax.thread_solver_state] rewrites a function that
  calls `lineax.linear_solve` so its solves thread a solver state and reuse a
  factorization.

## Installation

```bash
pip install splineax
```

splineax supports JAX 0.10 and 0.11. JAX 0.11 needs Python 3.12 or newer. The code
imports private names from `jax._src`, which a new JAX minor version can change. Thus a
new JAX minor version is supported only after the tests pass on it. A JAX minor version
that is older than two years is dropped, as
[SPEC0](https://scientific-python.org/specs/spec-0000/) recommends.

On Python 3.12 or newer, each `pardiso-mkl-jax` wheel works only with the JAX version
that it was built against. With JAX 0.11, install `pardiso-mkl-jax` 0.3.0. With JAX
0.10, build `pardiso-mkl-jax` from source against the installed JAX version.

## Quick example

Solve a 10000 x 10000 system. As a dense matrix it would need 10^8 entries, but kept
sparse it has only ~3 x 10^4 nonzeros, and the solver never materializes the dense form.

```python
import jax.numpy as jnp
import lineax as lx
import numpy as np
from jax.experimental.sparse import BCOO

import splineax as splx

n = 10000
np.random.seed(0)

# A large, randomly sparse matrix with a heavy diagonal (so it is invertible).
diagonal_indices = np.stack([np.arange(n), np.arange(n)], axis=1)
off_diagonal_indices = np.unique(np.random.randint(0, n, size=(2 * n, 2)), axis=0)
indices = jnp.concatenate([diagonal_indices, off_diagonal_indices])
values = jnp.concatenate(
    [
        np.full(n, float(n)),
        np.random.uniform(low=-1, high=1, size=off_diagonal_indices.shape[0]),
    ]
)
matrix = BCOO((values, indices), shape=(n, n)).sum_duplicates()

operator = splx.BCOOLinearOperator(matrix)
vectors = [jnp.ones(n), jnp.arange(n) % 2]
solver = splx.AutoSparseLinearSolver()

# Solve once, then thread the returned state back in to reuse the factorization.
solution, state = splx.linear_solve(operator, vectors[0], solver)
assert jnp.allclose(matrix @ solution.value, vectors[0], atol=1e-4)

solution, state = splx.linear_solve(operator, vectors[1], solver, state=state)
assert jnp.allclose(matrix @ solution.value, vectors[1], atol=1e-4)

# Free the factorization when you are done with it.
state.release()
```

## Where to next

- [Basic usage](guide/basic.md): build operators and solve, as in plain Lineax.
- [Operators](guide/operators.md): `BCOO` vs `BCSR`, how to construct them, and details
  on sparse Jacobian operators.
- [Solvers](guide/solvers.md): what each solver does and when to use it.
- [Stateful solves](guide/stateful.md): reuse a factorization across many solves with
  the explicit stateful solve API.
- [Transforming existing Lineax code](guide/transform.md): thread solver state through a
  function's `lineax.linear_solve` calls automatically.
- [Profiling solves](guide/profiling.md): get insight into the low-level solver
  operations that are executed.
