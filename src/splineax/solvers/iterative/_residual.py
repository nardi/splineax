"""Residual norms and acceptance checks for the iterative solvers.

An iterative solve stops when the norm of its residual falls below a threshold. Both
`Richardson` and `HybridDirectIterative` compute the residual of a pytree vector, floor
the threshold at the working precision and check the vector structure. These functions
are in one module so that both solvers use the same threshold.
"""

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.tree_util as jtu
from jaxtyping import Array, Bool, Float, PyTree
from lineax import AbstractLinearOperator
from lineax._misc import strip_weak_dtype
from lineax._solution import RESULTS

CONVERGENCE_FLOOR_ULPS = 100.0
"""How close to machine precision the residual is allowed to demand.

A solve in a fixed working precision cannot push the relative residual below a small
multiple of that precision's machine epsilon, since the residual itself is formed with
rounding error of that size. The convergence threshold is floored at this many ulps
times the working epsilon, so a healthy solve at a tolerance tighter than the precision
can reach still reports success. An ill-conditioned solve that cannot reach the floored
tolerance still fails."""


def compute_tree_norm(tree: PyTree[Array]) -> Float[Array, ""]:
    """Euclidean norm over all leaves of a pytree, treating them as one flat vector."""
    squared = sum(jnp.sum(jnp.abs(leaf) ** 2) for leaf in jtu.tree_leaves(tree))
    return jnp.sqrt(squared)


def add_trees(left: PyTree[Array], right: PyTree[Array]) -> PyTree[Array]:
    return jtu.tree_map(lambda first, second: first + second, left, right)


def subtract_trees(left: PyTree[Array], right: PyTree[Array]) -> PyTree[Array]:
    return jtu.tree_map(lambda first, second: first - second, left, right)


def compute_residual_norm(
    operator: AbstractLinearOperator, solution: PyTree[Array], vector: PyTree[Array]
) -> Float[Array, ""]:
    """The norm of `vector - operator @ solution`."""
    return compute_tree_norm(subtract_trees(vector, operator.mv(solution)))


def compute_convergence_threshold(
    operator: AbstractLinearOperator, vector: PyTree[Array], tolerance: float
) -> Float[Array, ""]:
    """The residual norm a solution must reach, `tolerance * ||vector||` with a floor.

    The floor is `CONVERGENCE_FLOOR_ULPS` times the machine epsilon of the precision
    that the residual is computed in.
    """
    dtypes = [leaf.dtype for leaf in jtu.tree_leaves(operator.out_structure())]
    dtypes += [leaf.dtype for leaf in jtu.tree_leaves(vector)]
    floor = CONVERGENCE_FLOOR_ULPS * jnp.finfo(jnp.result_type(*dtypes)).eps
    return jnp.maximum(tolerance, floor) * compute_tree_norm(vector)


def check_vector_structure(
    operator: AbstractLinearOperator, vector: PyTree[Array]
) -> None:
    """Raise a `ValueError` unless `vector` has the structure that `operator` returns.

    This is the check that `lineax.linear_solve` makes before it calls a solver.
    """
    vector_structure = strip_weak_dtype(jax.eval_shape(lambda: vector))
    operator_structure = strip_weak_dtype(operator.out_structure())
    # The comparison is `is True` to handle the possibility of a tracer.
    if eqx.tree_equal(vector_structure, operator_structure) is not True:
        raise ValueError(
            "Vector and operator structures do not match. Got a vector with structure "
            f"{vector_structure} and an operator with out-structure "
            f"{operator_structure}."
        )


def replace_with_nan_unless_accepted(
    solution: PyTree[Array], accepted: Bool[Array, ""], vector: PyTree[Array]
) -> tuple[PyTree[Array], RESULTS]:
    """Return the solution and its result, with NaN in place of a solution that failed.

    The caller sees the failure in the result code and in the values, so a solution that
    never met the tolerance cannot be mistaken for a good one. A vector with a
    non-finite entry gets the result `nonfinite_input`, as in `lineax.linear_solve`.
    """
    finite_input = jnp.all(
        jnp.stack([jnp.all(jnp.isfinite(leaf)) for leaf in jtu.tree_leaves(vector)])
    )
    failure = RESULTS.where(
        finite_input, RESULTS.max_steps_reached, RESULTS.nonfinite_input
    )
    result = RESULTS.where(accepted, RESULTS.successful, failure)
    checked = jtu.tree_map(lambda leaf: jnp.where(accepted, leaf, jnp.nan), solution)
    return checked, result
