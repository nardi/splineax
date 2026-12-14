# splineax

Sparse linear operators and direct solvers for
[Lineax](https://github.com/patrick-kidger/lineax).

`splineax` lets you solve a linear system in a sparse format
(`jax.experimental.sparse.BCOO` or `BCSR`) without constructing a dense matrix. It
provides interfaces to sparse *direct* solvers that work with `lineax.linear_solve`. It
also interfaces with [asdex](https://github.com/adrhill/asdex) for calculating sparse
Jacobians and using them as operators.

- **Operators**: `BCOOLinearOperator` and `BCSRLinearOperator` that contain sparse
  matrices, and tags for `lineax.JacobianLinearOperator` and
  `lineax.FunctionLinearOperator` that allow solvers to materialize them as sparse
  matrices via [asdex](https://github.com/adrhill/asdex).
- **Stateful solver protocols**: `StatefulSolver` and `SparseLinearSolver` for writing
  solver-agnostic code that reuses factorizations over many solves and operators.
- **Solver library bindings**: `Spsolve` (any backend), `KLU` (CPU-only, SuiteSparse
  KLU), `Pardiso` (CPU-only, Intel oneMKL Pardiso, installed as extra), and `CuDSS`
  (CUDA GPU-only, NVIDIA cuDSS, installed as extra). `KLU`, `Pardiso`, and `CuDSS` reuse
  their factorization across solves.
- **Higher-level solvers**: `AutoSparseLinearSolver`, which selects an appropriate
  solver based on platform and settings, and `HybridDirectIterative`, which combines a
  direct solver with an iterative solver that uses the factorization as its
  preconditioner. For example, `IterativeRefinement` applies a Richardson iteration to
  the direct solver result in order to recover a high-precision solution using a
  limited-precision solver.
- **Lineax code interop**: `thread_solver_state` rewrites a function that calls
  `lineax.linear_solve` so its solves thread a solver state and reuse a factorization.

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

## Example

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

## Testing on a GPU

`CuDSS` calls the NVIDIA cuDSS library, which is CUDA-only, so its tests skip on
ordinary (CPU) CI. The easiest way to run them for real is
[`notebooks/colab_gpu_tests.ipynb`](notebooks/colab_gpu_tests.ipynb):

[![Open In
Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/nardi/splineax/blob/main/notebooks/colab_gpu_tests.ipynb)

To run the test suite just open it, pick a GPU runtime, and choose *Run all*. It clones
the main branch (or another if you specify it), installs the locked environment with the
`cudss` extra, and runs the test suite. On any other machine with a CUDA 13 GPU, the same
run can be manually started as `uv run --python 3.12 --extra cudss pytest tests`. On a
GPU, the tests marked `cpu_only` skip, since they solve through `KLU` or `Pardiso`.

The last notebook cells print a coverage report for the lines that run only on a
GPU. Paste this report into a comment on the pull request. The `gpu-report` status check
on the pull request passes only for a passing report from a user with write access. The
report must also be for the current `src`, `tests`, `pyproject.toml` and `uv.lock`.

## Code conventions

The code follows the [Presentable Modules convention](https://github.com/nardi/presmod).
Each module lists its public interface in `__all__`, and its test file demonstrates each
name in that list. Run `uvx presmod check` to check the convention, and `uvx presmod
show splineax._solvers.direct._klu` to print the poster for a module.

## Documentation

Build the docs locally with `uv run zensical serve`, or view the [user guide and API
reference here](https://nardi.github.io/splineax).
