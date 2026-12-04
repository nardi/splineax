# Solvers

`splineax` provides four sparse direct solvers, an automatic selector that chooses one
of them, and [`HybridDirectIterative`][splineax.HybridDirectIterative], which pairs a
direct solver with an iterative solver. All implement Lineax's `AbstractLinearSolver`
interface (so they work with `lineax.linear_solve`) and the
[`SparseLinearSolver`][splineax.SparseLinearSolver] protocol (to support factorization
reuse, see [Stateful solves](stateful.md)). All handle **square, nonsingular** operators
only.

| Solver | Backend | Precision | Factorization reuse |
| --- | --- | --- | --- |
| [`Spsolve`][splineax.Spsolve] | any | input dtype | no (no-op fallbacks) |
| [`KLU`][splineax.KLU] | CPU only | float64 / complex128 | yes |
| [`Pardiso`][splineax.Pardiso] | CPU only | float64 | yes |
| [`CuDSS`][splineax.CuDSS] | CUDA GPU only | input dtype (f32/f64/complex) | yes |
| [`AutoSparseLinearSolver`][splineax.AutoSparseLinearSolver] | any | depends on choice | delegates |

## `Spsolve`

`Spsolve` calls `jax.experimental.sparse.linalg.spsolve`, which runs on any backend. On
CUDA, it computes a sparse QR factorization. On CPU, it calls
`scipy.sparse.linalg.spsolve` through a host callback.

```python
import splineax as splx

solver = splx.Spsolve(
    tol=1e-6, reorder=splx.solvers.SpsolveReordering.SYMRCM
)
```

- `tol`: tolerance used to decide whether the system is singular.
- `reorder`: fill-reducing reordering scheme.

`spsolve` has no batching rule, so `splineax` adds a sequential `vmap` rule. Thus
`jax.vmap`, `jax.jacfwd` and `jax.jacrev` work, and they solve one batch element at a
time.

## `KLU`

`KLU` calls [`klujax`](https://github.com/flaport/klujax), bindings for the SuiteSparse
KLU sparse LU solver. It natively supports operators in COO form, and can reuse a
symbolic and/or numeric factorization across many solves (see [Stateful
solves](stateful.md)).

```{.python continuation}
solver = splx.KLU()
```

!!! warning "CPU and double precision only"

    `klujax` calls a library that runs only on CPU. It does not enable the JAX x64 mode
    or select the CPU platform. `jax_enable_x64` must be on before you solve with
    `KLU`, or `klujax` raises an error. `float32` / `complex64` inputs are upcast to
    `float64` / `complex128`. If you need to stay on GPU/TPU, use
    [`Spsolve`][splineax.Spsolve].

## `Pardiso`

`Pardiso` calls [`pardiso-mkl-jax`](https://github.com/nardi/pardiso-mkl-jax), bindings
for the Pardiso direct sparse solver in Intel oneMKL. It natively supports operators in
CSR form, and like `KLU` it can reuse a symbolic and/or numeric factorization across
many solves (see [Stateful solves](stateful.md)).

`Pardiso` is an **optional dependency**: install it with

```bash
pip install splineax[pardiso]
```

```{.python notest}
solver = splx.Pardiso()
```

`Pardiso` selects its matrix type from the Lineax tags. An operator tagged
`lineax.symmetric_tag` that also has a tag from
[`create_sparsity_pattern_tag`][splineax.create_sparsity_pattern_tag] is factored as a
symmetric indefinite matrix and reports diagnostics (see [Factorization
diagnostics](#factorization-diagnostics)). Any other operator is factored as a general
matrix and reports nothing. `perturbed_pivots` also counts structurally zero diagonal
entries, so prefer `positive` and `negative` for a matrix that has them.

!!! warning "CPU, real-valued, and double precision only, and requires installation"

    `pardiso_mkl_jax` calls a library that runs only on CPU and only supports
    real-valued matrices (`float32` inputs are upcast to `float64`, and complex
    operators raise `TypeError`). Like `klujax`, it does not enable JAX's x64 mode
    automatically, so you must do that yourself. `Pardiso()` raises `ImportError` if
    `pardiso-mkl-jax` is not installed.
    [`AutoSparseLinearSolver`][splineax.AutoSparseLinearSolver] selects `Pardiso` on CPU
    if it is installed, and `KLU` otherwise.

## `CuDSS`

`CuDSS` calls the NVIDIA cuDSS library, a direct sparse solver with separate
analysis, factorization and solve phases. It is the only solver in this package that
both runs on GPU and allows real factorization reuse (see [Stateful
solves](stateful.md)). `Spsolve` runs on GPU too, but its reuse methods are no-ops.

`CuDSS` is an **optional dependency**: install it with

```bash
pip install splineax[cudss]
```

The extra needs Python 3.12 or newer on x86_64 Linux with CUDA 13, since `spineax`, the
cuDSS binding it installs, only publishes wheels for that setup. Anywhere else the
install still succeeds but skips `spineax`, and `CuDSS()` then raises `ImportError`.

```{.python notest}
solver = splx.CuDSS()

# COLAMD reordering, under which `update` reuses the previous pivots.
reusing = splx.CuDSS(reordering=splx.solvers.CuDSSReordering.COLAMD)
```

The native format that `CuDSS` uses is CSR with sorted column indices (see [BCOO or
BCSR?](operators.md#bcoo-or-bcsr)).

`CuDSS` selects its matrix type from the Lineax tags. It uses LDL^T for a symmetric
operator, Cholesky for a symmetric positive semidefinite operator, and general (LU)
otherwise. Pass a `CuDSSMatrixType` as `matrix_type` to choose the factorization
yourself. This will override the tags, and it is not checked against the matrix.

The `reordering` argument selects the fill-reducing reordering that cuDSS uses. The
default suits most matrices. The reordering also selects where cuDSS searches for each
pivot. Under `COLAMD` and `BTF_COLAMD`, cuDSS pivots globally. It searches the whole
column for a large pivot, which is available only for general (LU) matrices. Under the
other reorderings, cuDSS pivots locally. It searches only inside a diagonal block of the
matrix, and replaces a pivot that is too small with a small number (a perturbed pivot).

Under `COLAMD` and `BTF_COLAMD`, an `update` with new values refactorizes with the
previous pivots, which is cheaper than a new factorization. If the condition number that
the refactorization produces is too large for the new values, `update` creates a new
factorization instead, like `KLU` does. Under the other reorderings, an `update` always
creates a new factorization.

!!! warning "CUDA GPU only, and requires installation"

    cuDSS is a CUDA-only library: `CuDSS` raises an error at trace time if solved on any
    other platform. Unlike `KLU`/`Pardiso`, it needs no upcasting: `float32`, `float64`,
    `complex64`, and `complex128` are all supported directly. `CuDSS()` raises
    `ImportError` if the optional dependency is not installed. Use
    [`AutoSparseLinearSolver`][splineax.AutoSparseLinearSolver] for code that should
    work whether or not it is.

## Factorization diagnostics

A direct solver can report extra information about the factorization it is using, such
as whether the matrix is positive definite. A solve returns this information as
`solution.stats["diagnostics"]`, and a solver state contains it as `state.diagnostics`.

[`SolverDiagnostics`][splineax.SolverDiagnostics] has four fields. A field is
[`NotReported()`][splineax.NotReported] when the solver does not report it. If you use a
`NotReported` field as a boolean, it raises `TypeError`.

| Field | Meaning |
| --- | --- |
| `positive_definite` | Every pivot is positive and none was perturbed. |
| `positive`, `negative` | The number of positive and negative eigenvalues. |
| `perturbed_pivots` | The pivots the solver replaced by a small number. |

```{.python notest}
sparsity = BCOO.fromdense(matrix)
tags = {lx.symmetric_tag, splx.create_sparsity_pattern_tag(sparsity)}
operator = splx.BCOOLinearOperator(sparsity, tags=tags)

solution, state = splx.linear_solve(operator, b, splx.Pardiso())
diagnostics = solution.stats["diagnostics"]

if diagnostics.positive_definite:
    ...
```

| Solver | Reports |
| --- | --- |
| `Pardiso` | All four fields, for a symmetric operator with a sparsity tag. |
| `CuDSS(diagnostics=True)` | All four fields, for a symmetric operator. |
| Any other solver or operator | Nothing. |

`CuDSS` reports diagnostics only when it is constructed with `diagnostics=True`. This
costs one extra query per factorization. It also factors a positive semidefinite
operator as LDL^T, since Cholesky cannot tell a singular matrix from a definite one. If
you pass `matrix_type=CuDSSMatrixType.POSITIVE_DEFINITE`, `CuDSS` reports nothing.
`AutoSparseLinearSolver(diagnostics=True)` passes this argument to the `CuDSS` that it
selects.

A singular matrix is never reported as positive definite.
[`HybridDirectIterative`][splineax.HybridDirectIterative], `IterativeRefinement` and
[`AutoSparseLinearSolver`][splineax.AutoSparseLinearSolver] report the diagnostics that
their direct solver reports. When `HybridDirectIterative` reuses an older factorization
for a changed operator, the diagnostics will still describe that older factorization.

Under `jax.vmap` over the matrix values, `CuDSS` reports the counts for the whole batch,
so `positive_definite` is `True` only when every element is definite.

The diagnostics keep a fixed structure, so they can drive a loop under `jax.jit`. See
[Diagnostics in a loop](stateful.md#diagnostics-in-a-loop).

## `AutoSparseLinearSolver`

Selects a solver based on the platform (CPU/GPU/TPU) and the installed packages. On CPU
with x64 enabled, it selects [`Pardiso`][splineax.Pardiso] if the optional
`pardiso-mkl-jax` dependency is installed, and [`KLU`][splineax.KLU] otherwise. Both are
direct solvers that reuse factorizations. On a CUDA GPU (with either x64 on or off), it
selects [`CuDSS`][splineax.CuDSS] if its optional dependency is installed. In all other
cases it selects [`Spsolve`][splineax.Spsolve].

`pardiso_mkl_jax` does not support complex
matrices, so `AutoSparseLinearSolver` selects `KLU` for a complex operator in place of
`Pardiso`. `CuDSS` supports complex matrices, so it needs no such fallback.

```python
import jax.numpy as jnp
from jax.experimental.sparse import BCOO

import splineax as splx

operator = splx.BCOOLinearOperator(
    BCOO.fromdense(jnp.array([[2.0, 1.0], [1.0, 3.0]]))
)
solver = splx.AutoSparseLinearSolver()

# Inspect the solver it will run, like lineax.AutoLinearSolver.select_solver.
# With refinement on, this is an `IterativeRefinement` that uses the selected direct
# solver.
chosen = solver.select_solver(operator)

# Force a specific platform's choice.
cpu_solver = splx.AutoSparseLinearSolver(platform="cpu")  # -> Pardiso, or KLU
gpu_solver = splx.AutoSparseLinearSolver(platform="gpu")  # -> CuDSS if installed, else Spsolve
```

This is the recommended default for code that runs on several platforms. It uses
`Pardiso`, `KLU` or `CuDSS` where they are available, and `Spsolve` elsewhere. By
default it also refines every solution with [iterative
refinement](#iterativerefinement). Pass `iterative=False` to solve with the selected
direct solver alone.

```{.python continuation}
# The direct solve, refined until the residual is small (the default).
refining = splx.AutoSparseLinearSolver()

# The direct solve on its own.
plain = splx.AutoSparseLinearSolver(iterative=False)

# A looser tolerance and a lower step cap.
tuned = splx.AutoSparseLinearSolver(
    iterative=splx.IterativeRefinementSettings(tol=1e-8, max_steps=5)
)
```

## `HybridDirectIterative`

A direct solver will factor a matrix, after which it is cheap to perform many solves.
When a new matrix is provided, this factorization will need to be either updated or
recreated. However, in an iterative procedure where the matrix values change only a
little between updates, the factorization that was created from the previous matrix can
be used to provide an approximate inverse for the next one. This means that it can serve
as a good preconditioner for an iterative solver. `HybridDirectIterative` tries to
exploit this by pairing a direct solver with an iterative solver, and using the direct
solver as the preconditioner for the iterative one. To limit the number of (expensive)
factorization operations required, it first tries to use the preconditioned iterative
solve, and only when that is not successful updates the factorization.

```python
import jax
import jax.numpy as jnp
from jax.experimental.sparse import BCOO

import splineax as splx

# KLU requires 64-bit mode.
jax.config.update("jax_enable_x64", True)

dense = jnp.array([[4.0, 1.0, 0.0], [1.0, 5.0, 2.0], [0.0, 2.0, 6.0]])
vector = jnp.array([1.0, 2.0, 3.0])
tag = splx.create_sparsity_pattern_tag(BCOO.fromdense(dense))

solver = splx.HybridDirectIterative(
    splx.KLU(),
    splx.GMRESOptions(),
    reuse_direct=splx.FactorizationReuseOptions(max_reuses=20),
)

state = None
for step in range(3):
    # The shared tag says that every operator has the same sparsity pattern.
    operator = splx.BCOOLinearOperator(
        BCOO.fromdense(dense + 0.01 * step * jnp.eye(3)), tags=tag
    )
    solution, state = splx.linear_solve(operator, vector, solver, state=state)
    print(step, solution.stats["reused"], solution.stats["refactored"])
state.release()
```

The first solve will factor the matrix, after which the following ones will try the
stale factorization first (the one kept from an earlier matrix), giving up after a small
number of steps (`max_steps_stale`). If the iteration gets within solution tolerance, it
keeps the stale factorization. If it does not converge (in time), it will factor the new
matrix and then run the iterative solver with a higher step cap (`max_steps`). Every
solution is checked against the true residual,
$\lVert b - A x \rVert \le \mathrm{tol} \cdot \lVert b \rVert$. A solve that fails
even after creating a new factorization will return NaN with the result
`max_steps_reached`. This means that factorization reuse can make a solve cheaper (or
more expensive if you are unlucky), but it never changes whether a solve is successful
at all. Tuning the iteration and reuse options can help to avoid ineffective reuse,
where the fallback is triggered more often than not and you are better off using the
direct solver on its own.

The factorization is only reused through `splineax.linear_solve` (via
`update_and_compute`, see [Stateful solves](stateful.md)), and only between operators
that share a [sparsity pattern tag](stateful.md#shared-patterns-between-operators). A
plain `update` always creates a new factorization, and so does a differentiated solve.

### Iterative solver options

The `iterative` argument selects the iterative solver, with the options that belong to
it. Every option type has the step caps `max_steps` (for a factorization that was
created from the current matrix) and `max_steps_stale` (for a stale factorization, kept
low).

| Options | Method | Operator |
| --- | --- | --- |
| [`RichardsonOptions`][splineax.RichardsonOptions] | Iterative refinement | any |
| [`GMRESOptions`][splineax.GMRESOptions] | GMRES | any |
| [`BiCGStabOptions`][splineax.BiCGStabOptions] | BiCGStab | any |
| [`CGOptions`][splineax.CGOptions] | Conjugate gradients | symmetric positive definite |

`CGOptions` needs the operator to have `lineax.positive_semidefinite_tag`. The default
is `GMRESOptions`. `RichardsonOptions` runs [iterative
refinement](#iterativerefinement). The Krylov methods can converge when the stale
factorization is too far off for Richardson iteration.

### Reuse options

`reuse_direct` is `True` by default. Pass `False` to factor every new matrix, or a
[`FactorizationReuseOptions`][splineax.FactorizationReuseOptions] to set the limits.
`max_reuses` is the number of solves in a row that may use the same factorization.
`refactor_next_step_fraction` is the fraction of `max_steps_stale` that an iterative
solve with a stale factorization may take before the next solve creates a new
factorization.

Reuse pays off when creating a factorization costs much more than a few
back-substitutions, which holds for large matrices. For a small matrix, a new
factorization can be cheaper than the stale solve.

## `IterativeRefinement`

A direct solve returns `x0 = solve(b)`, accurate to the working precision that the
backend has. When you need higher precision, iterative refinement can improve the
solution. It forms the residual `r = b - A x`, solves `A dx = r` with the same
factorization, and adds the correction `x = x + dx`. Each step costs one matrix-vector
product and one back-substitution, not a new factorization.

`IterativeRefinement` is a [`HybridDirectIterative`](#hybriddirectiterative) solver that
has a `Richardson` iteration and does not reuse the direct solver state for a changed
operator. It runs this loop with any of the direct solvers above, and checks the
residual and returns NaN in the same way.

```{.python continuation}
import lineax as lx

refined = splx.IterativeRefinement(splx.Spsolve(), tol=1e-6, max_steps=10)
solution = lx.linear_solve(operator, vector, solver=refined)
```

- `tol`: the target relative residual. Defaults to `1e-10`.
- `max_steps`: the maximum number of correction steps before returning NaN. Defaults to
  `10`.

The threshold is floored at machine precision, so a tolerance tighter than the working
precision can reach still reports success rather than returning NaN. A single-precision
solve, for instance, cannot push the relative residual much below `1e-6`, and refinement
will not demand it. `IterativeRefinement` has the same stateful API as its direct solver
(see [Stateful solves](stateful.md)), so it reuses factorizations across right-hand
sides in the same way.
