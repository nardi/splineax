"""Tests for the `Spsolve` solver in `splineax.solvers.direct._spsolve`."""

from __future__ import annotations

import jax.numpy as jnp
from jax.experimental.sparse import BCOO

from splineax import BCOOLinearOperator, Spsolve
from tests.unit.conftest import COMPLEX_MATRIX


def test_conj_of_a_complex_state_solves_the_conjugate_matrix() -> None:
    """`conj` of a complex state solves against the conjugate of the matrix."""
    operator = BCOOLinearOperator(BCOO.fromdense(COMPLEX_MATRIX))
    solver = Spsolve()
    vector = jnp.array([1.0 + 1.0j, 2.0 + 0.0j, 3.0 - 1.0j, 2.0j])
    state = solver.init(operator, {})
    conjugated, _ = solver.conj(state, {})
    solution = solver.compute(conjugated, vector, {})[0]
    expected = jnp.linalg.solve(jnp.asarray(COMPLEX_MATRIX).conj(), vector)
    assert jnp.allclose(solution, expected, atol=1e-5)
