# Operators

An *operator* is a `lineax.AbstractLinearOperator` that contains a sparse matrix, so you
can use the matrix with `lineax.linear_solve` and the other Lineax functions. `splineax`
has one operator for each JAX sparse format.

| Operator | Matrix type | Storage |
| --- | --- | --- |
| [`BCOOLinearOperator`][splineax.BCOOLinearOperator] | `jax.experimental.sparse.BCOO` | coordinate (row, col, value) |
| [`BCSRLinearOperator`][splineax.BCSRLinearOperator] | `jax.experimental.sparse.BCSR` | compressed sparse row |

Both contain a two-dimensional sparse matrix of shape `(a, b)`. `mv` takes a vector of
shape `(b,)` and returns a vector of shape `(a,)`.

## Constructing operators

```python
import jax.numpy as jnp
from jax.experimental.sparse import BCOO, BCSR

import splineax as splx

dense = jnp.array([[2.0, 0.0, 1.0], [0.0, 3.0, 0.0], [1.0, 0.0, 4.0]])

bcoo_operator = splx.BCOOLinearOperator(BCOO.fromdense(dense))
bcsr_operator = splx.BCSRLinearOperator(BCSR.fromdense(dense))
```

You can build the `BCOO` or `BCSR` matrix in any way, for example with `fromdense` or
directly from `(data, indices)` or `(data, indices, indptr)`. The operator stores the
matrix as it is. Matrices with integer `data` are upcast to float32 or float64, because
a linear solve needs an inexact dtype.

## Supported operations

Both operators implement the methods of `AbstractLinearOperator`:

- `operator.mv(vector)` computes the sparse matrix-vector product.
- `operator.as_matrix()` returns a dense array, for example to debug or to use dense
  linear algebra methods.
- `operator.T` and `operator.transpose()` return the transpose, which stays sparse.
- `operator.in_structure()` and `operator.out_structure()` return the shape and dtype of
  the input vector and of the output vector of `mv`.
- `lineax.conj(operator)` returns the conjugate, which Lineax uses to differentiate
  complex solves.

## Tags

Like other Lineax operators, you can attach `tags` describing structural properties
(symmetry, positive-definiteness, and so on):

```{.python continuation}
import lineax as lx

operator = splx.BCOOLinearOperator(
    BCOO.fromdense(dense), tags=lx.symmetric_tag
)
```

!!! warning

    Tags are **unchecked**. If you tag a matrix with a property it does not have, you
    may get incorrect results. Only assign tags when you are sure they apply to the
    matrix.

## Jacobian operators

A `lineax.JacobianLinearOperator` represents the Jacobian `d(fn)/dx` of a function at a
point without forming the matrix. If you give it a sparsity tag, the splineax solvers
materialize it as a sparse `BCOO` matrix with [asdex](https://github.com/adrhill/asdex).
The tag contains the sparsity pattern of the Jacobian and a coloring of it. A coloring
splits the columns (or rows) into groups whose nonzero elements never overlap, so the
matrix costs one JVP (or VJP) per color instead of one per column or row. For example, a
function that operates elementwise has a diagonal Jacobian. All of its columns fit in
one color, so a single JVP computes the whole matrix.

```python
import jax
import jax.numpy as jnp
import lineax as lx

import splineax as splx

# The KLU solver requires 64-bit mode.
jax.config.update("jax_enable_x64", True)


def residual(y, args):
    return 3.0 * y + y**2 + 0.5 * jnp.roll(y, 1) * y


y0 = jnp.linspace(0.5, 1.5, 5)

# Detect the sparsity pattern of `residual` and color it.
tag = splx.create_sparsity_coloring_tag(residual, y0)
operator = lx.JacobianLinearOperator(residual, y0, tags=tag)

b = jnp.arange(1.0, 6.0)
solution = lx.linear_solve(operator, b, solver=splx.KLU()).value
```

### Sparse materialization

To materialize the Jacobian of a function at a point as a sparse matrix, the solvers
call [`materialise_as_bcoo`][splineax.materialise_as_bcoo]. You can call it yourself
when you want the matrix directly:

```{.python continuation}
jacobian = splx.materialise_as_bcoo(operator).matrix
```

The entries of the `BCOO` come out in the same order as the indices in the tag.

### Pattern tags and coloring tags

There are two ways to create a tag that indicates an operator has a certain sparsity
pattern:

- [`create_sparsity_pattern_tag`][splineax.create_sparsity_pattern_tag] contains only
  the pattern. The first materialization colors it and caches the coloring on the tag,
  and later materializations reuse that coloring.
- [`create_sparsity_coloring_tag`][splineax.create_sparsity_coloring_tag] colors the
  pattern right away. It takes a known pattern (a `BCOO`, a `BCSR`, a sparse operator,
  an `asdex.SparsityPattern`, a dense boolean mask, or an `asdex.ColoredPattern`), or a
  function and a point, and then it detects the pattern first. Only the shape and dtype
  of the point matter, so a `jax.ShapeDtypeStruct` works as well.

Both kinds of tag compare equal when their patterns match, so a solver can reuse its
analysis for operators that have either tag (see [Stateful solves](stateful.md)). For
example, the Jacobian of `residual` has a diagonal, a subdiagonal and one corner entry,
and a tag of that known pattern equals the detected tag:

```{.python continuation}
from jax.experimental.sparse import BCOO

pattern = BCOO.fromdense(jnp.eye(5) + jnp.eye(5, k=-1) + jnp.eye(5, k=4))
assert splx.create_sparsity_pattern_tag(pattern) == tag
```

### Coloring direction

With `jac="fwd"` the tag colors columns and the materialization uses JVPs. With
`jac="bwd"` it colors rows and uses VJPs. These names match the `jac` argument of
`lineax.JacobianLinearOperator`. A tag that contains a precomputed coloring always uses
that coloring. For a tag without a coloring, the materialization uses the `jac` of the
operator. If `jac` is None, asdex selects the direction that needs fewer colors. A
function that only defines a `jax.custom_vjp` has no forward derivative, so give its
operator `jac="bwd"`:

```{.python continuation}
row_tag = splx.create_sparsity_coloring_tag(residual, y0, jac="bwd")
row_operator = lx.JacobianLinearOperator(residual, y0, tags=row_tag, jac="bwd")
```

### Function operators

A `lineax.FunctionLinearOperator` with a tag is materialized in the same way. This
operator represents a linear function, so its matrix is exactly the Jacobian of `mv` at
any point. Thus a function operator of the JVP of `residual` has the same indices and
values as the Jacobian operator above:

```{.python continuation}
def residual_jvp(tangent):
    _, output_tangent = jax.jvp(lambda y: residual(y, None), (y0,), (tangent,))
    return output_tangent


function_operator = lx.FunctionLinearOperator(
    residual_jvp, jax.ShapeDtypeStruct(y0.shape, y0.dtype), tags=tag
)
function_jacobian = splx.materialise_as_bcoo(function_operator).matrix
assert jnp.array_equal(function_jacobian.indices, jacobian.indices)
assert jnp.allclose(function_jacobian.data, jacobian.data)
```

`lineax.linearise` of a tagged Jacobian operator returns a function operator with the
same tags, so it is materialized in the same way.

### Sparsity patterns

A sparsity pattern is the set of indices of a matrix where its values can be nonzero.
Sparsity patterns in splineax are *conservative*. An entry in the pattern can be zero or
nonzero, and an entry that is not in the pattern is always zero. Thus a dense pattern,
which contains all entries of the matrix, is always correct, but it is inefficient. If a
pattern has many more entries than the matrix has nonzeros, the coloring needs more
colors, and the sparse solvers store and factor the extra entries as zeros.

If the Jacobian of a tagged operator has a nonzero entry outside the pattern of the tag,
its sparse matrix is incorrect, and no error is raised. The JVP or VJP of one color sums
the columns or rows of that color, so the value of an entry outside the pattern is added
to an entry in the pattern. [asdex has
tools](https://adrianhill.de/asdex/how-to/verification/) to verify a coloring. A
coloring that asdex detects is always valid, unless asdex has a bug.

`BCOO.fromdense` keeps only the nonzero entries by default. Assume that a function
creates dense matrices that have the same structure, but for some inputs a value of the
matrix is zero by coincidence. Then the sparse matrix that `fromdense` creates has a
smaller pattern and a different tag, so a solver cannot recognize it as a matrix with
the same structure. Read the values at fixed indices to keep each entry in the pattern:

```{.python continuation}
dense_values = jnp.eye(3) + jnp.eye(3, k=1)
new_values = dense_values.at[0, 1].set(0.0)
fixed_pattern = BCOO.fromdense(dense_values)
fixed_tag = splx.create_sparsity_pattern_tag(fixed_pattern)

# `fromdense` drops the new zero, so the tag changes.
assert splx.create_sparsity_pattern_tag(BCOO.fromdense(new_values)) != fixed_tag

rows, columns = fixed_pattern.indices.T
kept = BCOO((new_values[rows, columns], fixed_pattern.indices), shape=(3, 3))
assert splx.create_sparsity_pattern_tag(kept) == fixed_tag
```

### Reuse across points

The sparsity pattern depends on the computation graph of the function and not on the
point. Create the tag once and use it at every point, for example in a Newton iteration.
Tags are static data of an operator, so a jitted function compiles once for all
operators that have the same tag. If the tag is the same, the `update` of a solver can
also reuse its analysis.

```{.python continuation}
import equinox as eqx


@eqx.filter_jit
def newton_step(point, state):
    step_operator = lx.JacobianLinearOperator(residual, point, tags=tag)
    solution, state = splx.linear_solve(
        step_operator, residual(point, None), splx.KLU(), state=state
    )
    return point - solution.value, state


y, state = newton_step(y0, None)
for _ in range(3):
    y, state = newton_step(y, state)
state.release()
```

### Transposed operators

When an operator is transposed, its tags are transposed as well. The transpose of a
tagged `lineax.JacobianLinearOperator` is a `lineax.FunctionLinearOperator` of the VJP,
and its tag has the transposed pattern. The coloring of the tag is kept, with its
direction swapped, because a column coloring of a matrix is a row coloring of its
transpose. `BCOOLinearOperator` and `BCSRLinearOperator` transpose their tags in the
same way.

```{.python continuation}
transposed = splx.materialise_as_bcoo(operator.T).matrix
assert jnp.allclose(transposed.todense(), jacobian.todense().T)
```

### Limits

- Only real dtypes are supported.
- Pytree inputs and outputs are raveled in leaf order into one vector each.
- To use a tag to compute a sparse Jacobian, it has to be built from concrete indices. A
  tag created under `jax.jit` from traced indices, or by `create_sparsity_pattern_tag()`
  with no argument, contains only an id, and a solver will reject it for a Jacobian or
  function operator.

## BCOO or BCSR?

Each solver gives the correct solution for either format. Use the format that your data
is already in.

- [`Spsolve`][splineax.Spsolve], [`Pardiso`][splineax.Pardiso] and
  [`CuDSS`][splineax.CuDSS] need CSR with sorted column indices. They convert a `BCOO`
  and sort an unsorted `BCSR`. This work repeats on each solve of the same operator, so
  an unsorted matrix emits a [`PerformanceWarning`][splineax.PerformanceWarning]. For a
  `BCOO`, call `.sort_indices()` one time to avoid the cost and the warning.
- [`KLU`][splineax.KLU] reads coordinate triples in any index order. It converts a
  `BCSR` to `BCOO`.

If you already have a `BCSR`, use `BCSRLinearOperator`. Otherwise, use
`BCOOLinearOperator`.
