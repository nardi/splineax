"""Tests for the solution dependencies in
`splineax.solvers.direct._factorization_tokens`."""

import equinox as eqx
import jax
import jax.numpy as jnp
import lineax as lx
from jaxtyping import Array, Integer

from splineax.solvers.direct._factorization_tokens import (
    add_solution_dependency,
    create_solution_witness,
)


class CountingToken(eqx.Module):
    """A token with only the count of dependent solutions."""

    n_dependent_solutions: Integer[Array, ""]


def test_witness_reads_solution_value():
    """A witness of a Lineax `Solution` has the values of the solution."""
    value = jnp.arange(3.0)
    solution = lx.linear_solve(
        lx.IdentityLinearOperator(jax.eval_shape(lambda: value)), value
    )
    witness = create_solution_witness(solution)
    assert jnp.array_equal(witness, value)


def test_witness_accepts_bare_value():
    """A witness of a bare value pytree has the same values."""
    value = {"a": jnp.ones(2)}
    witness = create_solution_witness(value)
    assert jnp.array_equal(witness["a"], value["a"])


def test_witness_has_no_gradient():
    """The gradient through a witness is zero."""
    gradient = jax.grad(lambda x: create_solution_witness(x).sum())(jnp.ones(2))
    assert jnp.array_equal(gradient, jnp.zeros(2))


def test_dependency_increments_count():
    """A dependency adds one to the number of dependent solutions of the token."""
    token = CountingToken(jnp.int32(2))
    token = add_solution_dependency(token, jnp.ones(2))
    assert int(token.n_dependent_solutions) == 3
