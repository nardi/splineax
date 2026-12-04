"""The solution count of the factorization tokens of `KLU`, `Pardiso` and `CuDSS`.

A native factorization must stay in memory until each solve that reads it has run.
`track` of a state adds the solution to the count of its token, and orders the token
after the solution. The `release` of the state uses the token, so it runs after the
tracked solves.
"""

from collections.abc import Callable
from typing import Protocol, TypeVar

import equinox as eqx
import jax
import jax.numpy as jnp
from entangle_jax import entangle
from jaxtyping import Array, Integer, PyTree
from lineax._solution import Solution

from splineax.profiling._recording import record_operation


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
    """Return the values of `solution` as a witness for an execution order.

    `solution` is a Lineax `Solution` or a bare value pytree. The witness has no
    gradient, so a tracked state stays usable inside `jax.grad` of the solve. `record`
    records the `track` operation in an active profile.
    """
    value = solution.value if isinstance(solution, Solution) else solution
    value = record(value, "track")
    return jax.lax.stop_gradient(value)


def add_solution_dependency(
    token: CountedTokenT, witness: PyTree[Array]
) -> CountedTokenT:
    """Return `token` with one more dependent solution, ordered after `witness`.

    An operation that uses the returned token, such as a release, runs after the
    computation of `witness`.
    """
    counted = token.n_dependent_solutions + jnp.int32(1)
    token = eqx.tree_at(lambda token: token.n_dependent_solutions, token, counted)
    return entangle(token, witness)
