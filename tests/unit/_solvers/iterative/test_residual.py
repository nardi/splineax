"""Demonstrations for `splineax._solvers.iterative._residual`."""

from __future__ import annotations

import jax.numpy as jnp
import lineax as lx
import numpy as np
import pytest
from lineax._solution import RESULTS

import splineax as splx
from splineax import (
    HybridDirectIterative,
)
from splineax._solvers.iterative._residual import (
    add_trees,
    check_vector_structure,
    compute_convergence_threshold,
    compute_residual_norm,
    compute_tree_norm,
    replace_with_nan_unless_accepted,
    subtract_trees,
)

from ..conftest import (
    create_perturbed_operators,
)


def test_tree_norm_is_the_norm_of_all_leaves() -> None:
    """`compute_tree_norm` returns one norm for all leaves.

    `compute_tree_norm` returns the Euclidean norm of all leaves, as if they were one
    vector.
    """
    tree = {"first": jnp.array([3.0]), "second": jnp.array([0.0, 4.0])}

    assert jnp.allclose(compute_tree_norm(tree), 5.0)


def test_tree_sum_and_difference_act_on_each_leaf() -> None:
    """Tree sums and differences act on each leaf.

    `add_trees` and `subtract_trees` combine the leaves at the same position.
    """
    left = (jnp.array([1.0, 2.0]), jnp.array(3.0))
    right = (jnp.array([0.5, 0.5]), jnp.array(1.0))

    total = add_trees(left, right)
    difference = subtract_trees(left, right)

    assert jnp.array_equal(total[0], jnp.array([1.5, 2.5]))
    assert jnp.array_equal(total[1], jnp.array(4.0))
    assert jnp.array_equal(difference[0], jnp.array([0.5, 1.5]))
    assert jnp.array_equal(difference[1], jnp.array(2.0))


def test_residual_norm_is_zero_for_the_exact_solution() -> None:
    """`compute_residual_norm` returns the norm of the residual.

    `compute_residual_norm` returns the norm of `vector - operator @ solution`. The norm
    is zero for the exact solution. For the zero solution, the norm is the square root
    of 20.
    """
    operator = lx.MatrixLinearOperator(jnp.diag(jnp.array([2.0, 4.0])))
    vector = jnp.array([2.0, 4.0])

    assert jnp.allclose(compute_residual_norm(operator, jnp.ones(2), vector), 0.0)
    assert jnp.allclose(
        compute_residual_norm(operator, jnp.zeros(2), vector), 20.0**0.5
    )


def test_convergence_threshold_scales_with_the_vector_norm() -> None:
    """The convergence threshold scales with the vector norm.

    `compute_convergence_threshold` returns the tolerance times the norm of the vector.
    For the vector `[3, 4]` and the tolerance `1e-3`, it returns `5e-3`.
    """
    operator = lx.MatrixLinearOperator(jnp.eye(2))
    vector = jnp.array([3.0, 4.0])

    threshold = compute_convergence_threshold(operator, vector, 1e-3)

    assert jnp.allclose(threshold, 5e-3)


def test_convergence_threshold_has_a_floor_from_the_precision() -> None:
    """The convergence threshold has a floor from the precision.

    A tolerance below the floor is replaced by the floor. The floor is 100 times the
    machine epsilon of the precision. The test uses `float32` and a tolerance of zero,
    so the threshold is the floor times the vector norm 5.
    """
    operator = lx.MatrixLinearOperator(jnp.eye(2, dtype=jnp.float32))
    vector = jnp.array([3.0, 4.0], dtype=jnp.float32)

    threshold = compute_convergence_threshold(operator, vector, 0.0)

    floor = 100.0 * float(jnp.finfo(jnp.float32).eps)
    assert jnp.allclose(threshold, floor * 5.0)


def test_check_vector_structure_accepts_a_matching_vector() -> None:
    """`check_vector_structure` accepts a matching vector.

    `check_vector_structure` returns without an error for a matching vector. For a
    vector of another size, it raises a `ValueError` with the message "structures do not
    match".
    """
    operator = lx.MatrixLinearOperator(jnp.eye(3))

    check_vector_structure(operator, jnp.ones(3))
    with pytest.raises(ValueError, match="structures do not match"):
        check_vector_structure(operator, jnp.ones(2))


def test_failed_solution_is_replaced_with_nan() -> None:
    """A failed solution becomes NaN.

    `replace_with_nan_unless_accepted` returns NaN and the result `max_steps_reached`
    for a solution that failed. An accepted solution is unchanged and has the result
    `successful`.
    """
    solution = jnp.array([1.0, 2.0])
    vector = jnp.ones(2)

    accepted, accepted_result = replace_with_nan_unless_accepted(
        solution, jnp.array(True), vector
    )
    failed, failed_result = replace_with_nan_unless_accepted(
        solution, jnp.array(False), vector
    )

    assert jnp.array_equal(accepted, solution)
    assert accepted_result == RESULTS.successful
    assert jnp.isnan(failed).all()
    assert failed_result == RESULTS.max_steps_reached


def test_nonfinite_vector_gives_the_nonfinite_input_result() -> None:
    """A nonfinite vector gives the `nonfinite_input` result.

    A vector with a value that is not finite gives the result `nonfinite_input`. This is
    the result that `lineax.linear_solve` returns for such a vector.
    """
    _, result = replace_with_nan_unless_accepted(
        jnp.ones(2), jnp.array(False), jnp.array([1.0, jnp.inf])
    )

    assert result == RESULTS.nonfinite_input


@pytest.mark.cpu_only
def test_mismatched_vector_structure_raises(direct: splx.SparseLinearSolver) -> None:
    """A mismatched vector structure raises an error.

    A vector of the wrong size is rejected before any solve, as in `lineax`.
    `update_and_compute` of `HybridDirectIterative` raises a `ValueError` with the
    message "structures do not match".
    """
    operators, _ = create_perturbed_operators([0.0, 1e-3])
    solver = HybridDirectIterative(direct)
    state = solver.init(operators[0], {})

    with pytest.raises(ValueError, match="structures do not match"):
        solver.update_and_compute(state, operators[1], np.ones(3), {})
    state.release()
