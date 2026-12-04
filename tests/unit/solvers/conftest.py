"""Fixtures and helpers that more than one test module of `splineax.solvers` uses."""

from __future__ import annotations

import jax
import jax.extend.core
import jax.numpy as jnp
import lineax as lx
import numpy as np
import pytest
from jax.experimental.sparse import BCOO

import splineax as splx
from splineax import (
    KLU,
    BCOOLinearOperator,
    HybridDirectIterative,
    NotReported,
    Pardiso,
    SolverDiagnostics,
)
from splineax.solvers.direct._pardiso import is_pardiso_available
from tests.unit.conftest import (
    RIGHT_HAND_SIDE,
    SQUARE_MATRIX,
)

SINGULAR_MATRIX = np.block(
    [[np.ones((2, 2)), np.zeros((2, 2))], [np.zeros((2, 2)), np.diag([3.0, 4.0])]]
)


def read_count(value: jax.Array | NotReported) -> int:
    """Return a count of `SolverDiagnostics` as an `int`, and fail if it is
    `NotReported`."""
    assert not isinstance(value, NotReported)
    return int(value)


def has_no_diagnostics(diagnostics: SolverDiagnostics) -> bool:
    """Return whether each field of `diagnostics` is `NotReported`."""
    return all(
        isinstance(value, NotReported)
        for value in (
            diagnostics.positive_definite,
            diagnostics.positive,
            diagnostics.negative,
            diagnostics.perturbed_pivots,
        )
    )


def create_diagnostics_right_hand_side(dense: np.ndarray) -> jax.Array:
    """Create the right-hand side `[1, 2, ..., n]` for a matrix of size `n`."""
    return jnp.arange(1.0, len(dense) + 1.0)


def compute_inertia(dense: np.ndarray) -> tuple[int, int]:
    """Return the numbers of positive and negative eigenvalues of a symmetric matrix."""
    eigenvalues = np.linalg.eigvalsh(dense)
    return int((eigenvalues > 0).sum()), int((eigenvalues < 0).sum())


@pytest.fixture
def pardiso(enable_x64: None) -> Pardiso:
    """A `Pardiso` solver, with x64 enabled, skipped when it is not installed."""
    if not is_pardiso_available():
        pytest.skip("The optional `pardiso-mkl-jax` dependency is not installed.")
    return Pardiso()


REFINEMENT_TOLERANCE = 1e-10


def create_perturbed_operators(
    scales: list[float], seed: int = 0
) -> tuple[list[BCOOLinearOperator], list[np.ndarray]]:
    """Operators with one sparsity pattern, whose values are perturbed by each scale.

    A scale of `0.01` multiplies every nonzero by a random factor within one percent of
    one, so the operator stays close to the unperturbed matrix.
    """
    base_matrix = np.asarray(SQUARE_MATRIX, dtype=np.float64)
    sparsity = BCOO.fromdense(jnp.asarray(base_matrix))
    tag = splx.create_sparsity_pattern_tag(sparsity)
    random_state = np.random.default_rng(seed)
    operators, matrices = [], []
    for scale in scales:
        factors = 1.0 + scale * random_state.uniform(-1.0, 1.0, size=base_matrix.shape)
        matrix = base_matrix * factors
        operators.append(BCOOLinearOperator(BCOO.fromdense(matrix), tags=tag))
        matrices.append(matrix)
    return operators, matrices


def create_float64_right_hand_side() -> np.ndarray:
    """Return `RIGHT_HAND_SIDE` as a float64 NumPy array."""
    return np.asarray(RIGHT_HAND_SIDE, dtype=np.float64)


def compute_dense_relative_residual(matrix: np.ndarray, solution: jax.Array) -> float:
    """Return the relative residual of `solution` for `matrix` and `RIGHT_HAND_SIDE`.

    The residual is computed with NumPy in float64.
    """
    right_hand_side = create_float64_right_hand_side()
    return float(
        np.linalg.norm(right_hand_side - matrix @ np.asarray(solution))
        / np.linalg.norm(right_hand_side)
    )


def solve_sequence(
    solver: HybridDirectIterative, operators: list[BCOOLinearOperator]
) -> list[lx.Solution]:
    """Solve each operator in turn, threading the state through `linear_solve`."""
    solutions = []
    state = None
    for operator in operators:
        solution, state = splx.linear_solve(
            operator, create_float64_right_hand_side(), solver, state=state
        )
        solutions.append(solution)
    assert state is not None
    state.release()
    return solutions


@pytest.fixture(params=["klu", "pardiso"])
def direct(request: pytest.FixtureRequest, enable_x64: None) -> splx.SparseLinearSolver:
    """The direct solver under test, with x64 enabled as `KLU` and `Pardiso` need."""
    if request.param == "pardiso":
        if not is_pardiso_available():
            pytest.skip("The optional `pardiso-mkl-jax` dependency is not installed.")
        return splx.Pardiso()
    return KLU()


EXPECTED_SOLUTION = jnp.linalg.solve(
    np.asarray(SQUARE_MATRIX), np.asarray(RIGHT_HAND_SIDE)
)


def create_shared_pattern_operators() -> tuple[BCOOLinearOperator, BCOOLinearOperator]:
    """Two operators with the same sparsity pattern and different values."""
    sparsity = BCOO.fromdense(SQUARE_MATRIX)
    tag = splx.create_sparsity_pattern_tag(sparsity)
    first = BCOOLinearOperator(sparsity, tags=tag)
    second = BCOOLinearOperator(BCOO.fromdense(2.0 * SQUARE_MATRIX), tags=tag)
    return first, second
