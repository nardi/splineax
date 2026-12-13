"""Demonstrations for `splineax._solvers.direct._factorization_tokens`."""

from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp
import lineax as lx
import numpy as np
from jaxtyping import Array, Integer

import splineax as splx
from splineax._solvers.direct._factorization_tokens import (
    add_solution_dependency,
    create_solution_witness,
)


class StubToken(eqx.Module):
    """A factorization token that only counts the solutions that depend on it."""

    n_dependent_solutions: Integer[Array, ""]


def test_a_witness_has_the_values_of_a_solution() -> None:
    """A solution witness contains the solution values.

    `create_solution_witness` returns the values of a Lineax `Solution`. The same call
    accepts a plain array of solution values.
    """
    operator = lx.MatrixLinearOperator(jnp.diag(jnp.array([2.0, 4.0])))
    solution = lx.linear_solve(operator, jnp.array([2.0, 4.0]))
    witness = create_solution_witness(solution, record=lambda value, name: value)
    np.testing.assert_allclose(witness, [1.0, 1.0])
    values = jnp.array([3.0, 5.0])
    np.testing.assert_allclose(
        create_solution_witness(values, record=lambda value, name: value), values
    )


def test_a_witness_records_a_track_operation() -> None:
    """A solution witness appears in the profile.

    In an active profile, `create_solution_witness` records the `track` operation. The
    default `record` argument writes the record, so a solve profile shows each tracked
    solution.
    """
    profile = splx.create_solve_profile()
    with profile:
        witness = create_solution_witness(jnp.array([1.0, 2.0]))
        witness.block_until_ready()
    assert [record.operation for record in profile.records] == ["track"]


def test_a_witness_stops_the_gradient() -> None:
    """A solution witness blocks gradients.

    A witness has no gradient with respect to the solution values. The stopped gradient
    keeps a tracked solver state free of tangents inside `jax.grad`.
    """

    def sum_witness(values: jax.Array) -> jax.Array:
        witness = create_solution_witness(values, record=lambda value, name: value)
        return jnp.sum(witness)

    gradient = jax.grad(sum_witness)(jnp.array([1.0, 2.0]))
    np.testing.assert_allclose(gradient, [0.0, 0.0])


def test_a_dependency_counts_one_more_solution() -> None:
    """A dependency increases the solution count.

    `add_solution_dependency` increments the count of dependent solutions by one. The
    returned token is a new token, and the argument token keeps the old count.
    """
    token = StubToken(jnp.int32(2))
    witness = jnp.array([1.0, 2.0])
    updated = add_solution_dependency(token, witness)
    assert isinstance(updated, StubToken)
    assert int(updated.n_dependent_solutions) == 3
    assert int(token.n_dependent_solutions) == 2


def test_a_dependency_composes_with_jit() -> None:
    """A dependency count works under `jax.jit`.

    `add_solution_dependency` counts the solutions of a jitted function. Each call in
    the function adds one to the count, and the function returns the final token.
    """

    @jax.jit
    def track_twice(values: jax.Array) -> StubToken:
        token = StubToken(jnp.int32(0))
        witness = create_solution_witness(values, record=lambda value, name: value)
        token = add_solution_dependency(token, witness)
        return add_solution_dependency(token, witness)

    result = track_twice(jnp.array([1.0, 2.0]))
    assert int(result.n_dependent_solutions) == 2
