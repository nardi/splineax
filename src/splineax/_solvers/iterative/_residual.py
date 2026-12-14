"""Contains the residual norms and the convergence checks that the iterative solvers
use.

An iterative solve stops when its residual norm is below a threshold. `Richardson` and
`HybridDirectIterative` both compute the residual for a pytree vector, use the same
lower limit for the threshold and check the vector structure. The functions are in a
shared module, so that both solvers use the same threshold.
"""

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.tree_util as jtu
from jaxtyping import Array, Bool, Float, PyTree
from lineax import AbstractLinearOperator
from lineax._misc import strip_weak_dtype
from lineax._solution import RESULTS

__all__ = [
    "compute_residual_norm",
    "compute_convergence_threshold",
    "check_vector_structure",
    "replace_with_nan_unless_accepted",
    "compute_tree_norm",
    "add_trees",
    "subtract_trees",
]

CONVERGENCE_FLOOR_ULPS = 100.0
"""The lower limit of the relative convergence threshold, as a multiple of the machine
epsilon.

The residual is computed with a rounding error that is a small multiple of the machine
epsilon for the precision. Thus a solve cannot get a relative residual below this error.
The relative tolerance is increased to at least this many times the machine epsilon. A
solve with a smaller tolerance than the precision allows can then still succeed. An
ill-conditioned solve that cannot reach the increased tolerance still fails."""


def compute_tree_norm(tree: PyTree[Array]) -> Float[Array, ""]:
    """Return the Euclidean norm of all leaves in `tree`, as one vector."""
    squared = sum(jnp.sum(jnp.abs(leaf) ** 2) for leaf in jtu.tree_leaves(tree))
    return jnp.sqrt(squared)


def add_trees(left: PyTree[Array], right: PyTree[Array]) -> PyTree[Array]:
    """Return the leaf-wise sum of two pytrees with the same structure."""
    return jtu.tree_map(lambda first, second: first + second, left, right)


def subtract_trees(left: PyTree[Array], right: PyTree[Array]) -> PyTree[Array]:
    """Return the leaf-wise difference `left - right` of two pytrees."""
    return jtu.tree_map(lambda first, second: first - second, left, right)


def compute_residual_norm(
    operator: AbstractLinearOperator, solution: PyTree[Array], vector: PyTree[Array]
) -> Float[Array, ""]:
    """Return the norm of `vector - operator @ solution`."""
    return compute_tree_norm(subtract_trees(vector, operator.mv(solution)))


def compute_convergence_threshold(
    operator: AbstractLinearOperator, vector: PyTree[Array], tolerance: float
) -> Float[Array, ""]:
    """Return the residual norm below which a solution is accepted, `tolerance *
    ||vector||` with a lower limit.

    The lower limit for `tolerance` is `CONVERGENCE_FLOOR_ULPS` times the machine
    epsilon for the residual precision.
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
    # The comparison is `is True`, because the result can be a tracer.
    if eqx.tree_equal(vector_structure, operator_structure) is not True:
        raise ValueError(
            "Vector and operator structures do not match. Got a vector with structure "
            f"{vector_structure} and an operator with out-structure "
            f"{operator_structure}."
        )


def replace_with_nan_unless_accepted(
    solution: PyTree[Array], accepted: Bool[Array, ""], vector: PyTree[Array]
) -> tuple[PyTree[Array], RESULTS]:
    """Return the solution and its result code, with NaN in place of a solution that
    failed.

    The failure is in the result code and in the values, so a solution that did not
    reach the tolerance cannot be used by accident. A vector with a value that is not
    finite gets the result `nonfinite_input`, as in `lineax.linear_solve`.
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
