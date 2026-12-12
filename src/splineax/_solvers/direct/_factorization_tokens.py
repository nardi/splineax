"""Contains the functions that order a factorization release after its solves.

A native factorization must stay in memory until each solve that reads it has run. The
`KLU`, `Pardiso` and `CuDSS` solver states have a `track` method that calls
`add_solution_dependency`. This function makes the factorization token depend on the
solution. The `release` method reads the token, so it runs after the tracked solves.
"""

from collections.abc import Callable
from typing import Protocol, TypeVar

import equinox as eqx
import jax
import jax.numpy as jnp
from entangle_jax import entangle
from jaxtyping import Array, Integer, PyTree
from lineax._solution import Solution

from splineax._profiling import record_operation

__all__ = ["create_solution_witness", "add_solution_dependency"]


class CountedToken(Protocol):
    """A factorization token that counts the solutions that depend on it."""

    @property
    def n_dependent_solutions(self) -> Integer[Array, ""]:
        """The number of solutions that were tracked on the token."""
        ...


CountedTokenT = TypeVar("CountedTokenT", bound=CountedToken)


def create_solution_witness(
    solution: Solution | PyTree[Array],
    record: Callable[[PyTree[Array], str], PyTree[Array]] = record_operation,
) -> PyTree[Array]:
    """Return the solution values, with their gradient stopped, for
    `add_solution_dependency`.

    `solution` is a Lineax `Solution` or a pytree of solution values. The gradient is
    stopped, so that a tracked solver state has no tangent inside `jax.grad`. `record`
    records the `track` operation in an active profile.
    """
    value = solution.value if isinstance(solution, Solution) else solution
    value = record(value, "track")
    return jax.lax.stop_gradient(value)


def add_solution_dependency(
    token: CountedTokenT, witness: PyTree[Array]
) -> CountedTokenT:
    """Return `token` with one more dependent solution, and with a data dependency on
    `witness`.

    An operation that reads the returned token, such as a release, runs after `witness`
    is computed.
    """
    counted = token.n_dependent_solutions + jnp.int32(1)
    token = eqx.tree_at(lambda token: token.n_dependent_solutions, token, counted)
    return entangle(token, witness)
