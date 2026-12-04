"""Tests for the factorization diagnostics that solver states and solves report.

`Pardiso` and `CuDSS` report the inertia of a symmetric matrix, which these tests check
against `numpy.linalg.eigvalsh`. A solver that reports nothing holds a
`SolverDiagnostics` whose fields are all `NotReported`. The tests that take the
`diagnostics_solver` fixture run on both solvers, and `CuDSS` runs only on a GPU. The
`CuDSS` logic is also tested eagerly against the fake `spineax.cudss` module, which runs
on CPU.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import lineax as lx
import numpy as np
import pytest
from jax.experimental.sparse import BCOO

import splineax as splx
from splineax import KLU, Spsolve
from splineax._solvers._diagnostics import NotReported, SolverDiagnostics

from ..conftest import (
    DEFINITE_MATRIX,
    INDEFINITE_MATRIX,
    RIGHT_HAND_SIDE,
    SQUARE_MATRIX,
    OperatorFactory,
    create_symmetric_operator,
    create_tridiagonal_matrix,
)
from .conftest import (
    compute_inertia,
    create_diagnostics_right_hand_side,
    has_no_diagnostics,
    read_count,
)

_SHIFTS = (0.0, 0.5, 1.0, 2.0, 4.0, 8.0)


def _smallest_definite_shift(dense: np.ndarray) -> float:
    """Return the smallest value of `_SHIFTS` that makes `dense` positive definite."""
    return next(
        shift
        for shift in _SHIFTS
        if np.linalg.eigvalsh(dense + shift * np.eye(len(dense))).min() > 0
    )


def _shifted_operator_factory(dense: np.ndarray):
    """A function from a shift to the operator of `dense + shift * I` on one pattern."""
    template = create_symmetric_operator(dense)
    matrix = template.matrix
    pattern = splx.create_sparsity_pattern_tag(template)
    on_diagonal = jnp.asarray(matrix.indices[:, 0] == matrix.indices[:, 1])

    def operator_at(shift: jax.Array) -> splx.BCOOLinearOperator:
        data = matrix.data + jnp.where(on_diagonal, shift, 0.0)
        shifted = BCOO(
            (data, matrix.indices),
            shape=matrix.shape,
            indices_sorted=True,
            unique_indices=True,
        )
        return splx.BCOOLinearOperator(shifted, {lx.symmetric_tag, pattern})

    return operator_at


def test_empty_diagnostics_has_no_leaves() -> None:
    """An empty `SolverDiagnostics` has no leaves.

    A `SolverDiagnostics` without values has no pytree leaves. An instance whose fields
    are all `NotReported` does not change a loop carry.
    """
    assert jax.tree.leaves(SolverDiagnostics()) == []


def test_not_reported_field_raises_in_a_boolean_check() -> None:
    """A field that is not reported raises an error in a boolean check.

    A field of `SolverDiagnostics` that the solver does not report is `NotReported`.
    A boolean check of it raises `TypeError`, because the check has no answer.
    """
    field = SolverDiagnostics().positive_definite
    assert isinstance(field, NotReported)
    with pytest.raises(TypeError, match="does not report"):
        bool(field)


@pytest.mark.parametrize(
    "solver_type", [Spsolve, pytest.param(KLU, marks=pytest.mark.cpu_only)]
)
def test_solvers_without_diagnostics_report_nothing(
    solver_type: type[Spsolve] | type[KLU],
    make_operator: OperatorFactory,
    enable_x64: None,
) -> None:
    """Solvers without diagnostics report empty diagnostics.

    `Spsolve` and `KLU` report an empty `SolverDiagnostics`. The state and the stats
    both contain an instance for which `has_no_diagnostics` is true.
    """
    operator = make_operator(SQUARE_MATRIX)
    solution, state = splx.linear_solve(operator, RIGHT_HAND_SIDE, solver_type())
    state.release()
    assert isinstance(state.diagnostics, SolverDiagnostics)
    assert has_no_diagnostics(state.diagnostics)
    assert isinstance(solution.stats["diagnostics"], SolverDiagnostics)
    assert has_no_diagnostics(solution.stats["diagnostics"])


def test_diagnostics_in_stats_survive_grad(
    make_operator: OperatorFactory, enable_x64: None
) -> None:
    """A solve with diagnostics in the stats is differentiable.

    `jax.grad` differentiates a loss that contains a solve with `Spsolve`. The solve
    returns diagnostics in the stats, and the gradient has the shape of the right-hand
    side.
    """
    operator = make_operator(SQUARE_MATRIX)

    def loss(vector: jax.Array) -> jax.Array:
        solution, state = splx.linear_solve(operator, vector, Spsolve())
        state.release()
        return jnp.sum(solution.value)

    gradient = jax.grad(loss)(RIGHT_HAND_SIDE)
    assert gradient.shape == RIGHT_HAND_SIDE.shape


@pytest.mark.parametrize(
    "dense", [DEFINITE_MATRIX, INDEFINITE_MATRIX], ids=["definite", "indefinite"]
)
def test_counts_match_eigenvalues(
    diagnostics_solver: splx.SparseLinearSolver, dense: np.ndarray
) -> None:
    """The inertia counts equal the signs of the eigenvalues.

    The test runs on a definite and on an indefinite symmetric matrix. The `positive`
    and `negative` counts equal the numbers of positive and negative eigenvalues. The
    `perturbed_pivots` count is 0, and `positive_definite` is true if no eigenvalue is
    negative. The state reports the same `positive` count, and the solution matches the
    dense solution.
    """
    operator = create_symmetric_operator(dense)
    solution, state = splx.linear_solve(
        operator, create_diagnostics_right_hand_side(dense), diagnostics_solver
    )
    state.release()
    positive, negative = compute_inertia(dense)
    diagnostics = solution.stats["diagnostics"]
    assert int(diagnostics.positive) == positive
    assert int(diagnostics.negative) == negative
    assert read_count(diagnostics.perturbed_pivots) == 0
    assert bool(diagnostics.positive_definite) == (negative == 0)
    np.testing.assert_allclose(
        solution.value,
        np.linalg.solve(dense, np.asarray(create_diagnostics_right_hand_side(dense))),
        atol=1e-10,
    )
    assert read_count(state.diagnostics.positive) == positive


def test_refactor_updates_the_counts(
    diagnostics_solver: splx.SparseLinearSolver,
) -> None:
    """`update` refreshes the inertia counts.

    A state from `init` on a definite matrix has `positive_definite` set. `update` with
    a new operator on the same pattern then gives the counts of that operator. The test
    updates with a tridiagonal matrix that has other values and then with the definite
    matrix again.
    """
    first = create_symmetric_operator(DEFINITE_MATRIX)
    state = diagnostics_solver.init(first, {})
    assert bool(state.diagnostics.positive_definite)
    # Both matrices have the pattern of `DEFINITE_MATRIX`, with other values.
    for dense in (
        create_tridiagonal_matrix([2.0, -3.0, 1.0, 4.0, -1.0]),
        DEFINITE_MATRIX,
    ):
        operator = create_symmetric_operator(dense)
        state = diagnostics_solver.update(state, operator, {})
        positive, negative = compute_inertia(dense)
        assert read_count(state.diagnostics.positive) == positive
        assert read_count(state.diagnostics.negative) == negative
    state.release()


def test_shift_search_in_a_jitted_loop(
    diagnostics_solver: splx.SparseLinearSolver,
) -> None:
    """A shift search runs in a jitted loop.

    A `while_loop` under `jit` raises the shift until `positive_definite` holds. The
    loop passes the state through its carry and reads the flag from the stats. The
    returned shift equals the result of `_smallest_definite_shift`.
    """
    dense = create_tridiagonal_matrix([2.0, 1.0, 3.0, 0.5, 2.5, 1.5]) - 2.6 * np.eye(6)
    operator_at = _shifted_operator_factory(dense)
    shifts = jnp.asarray(_SHIFTS)
    rhs = create_diagnostics_right_hand_side(dense)

    @jax.jit
    def search() -> jax.Array:
        state = diagnostics_solver.init(operator_at(shifts[0]), {})

        def keep_going(carry):
            index, _, definite = carry
            return ~definite & (index + 1 < len(_SHIFTS))

        def raise_shift(carry):
            index, state, _ = carry
            index = index + 1
            solution, state = splx.linear_solve(
                operator_at(shifts[index]), rhs, diagnostics_solver, state=state
            )
            return index, state, solution.stats["diagnostics"].positive_definite

        index, state, _ = jax.lax.while_loop(
            keep_going,
            raise_shift,
            (jnp.int32(0), state, state.diagnostics.positive_definite),
        )
        state.release()
        return shifts[index]

    assert float(search()) == _smallest_definite_shift(dense)


def test_shift_search_through_the_transform(
    diagnostics_solver: splx.SparseLinearSolver,
) -> None:
    """`thread_solver_state` runs a shift search.

    The search is written with `lineax.linear_solve` and reads the `positive_definite`
    flag from the stats. `thread_solver_state` threads the solver state through it under
    `jit`. The returned shift equals the result of `_smallest_definite_shift`.
    """
    dense = create_tridiagonal_matrix([2.0, 1.0, 3.0, 0.5, 2.5, 1.5]) - 2.6 * np.eye(6)
    operator_at = _shifted_operator_factory(dense)
    shifts = jnp.asarray(_SHIFTS)
    rhs = create_diagnostics_right_hand_side(dense)

    def search() -> jax.Array:
        def keep_going(carry):
            index, definite = carry
            return ~definite & (index + 1 < len(_SHIFTS))

        def raise_shift(carry):
            index, _ = carry
            index = index + 1
            solution = lx.linear_solve(
                operator_at(shifts[index]), rhs, diagnostics_solver
            )
            return index, solution.stats["diagnostics"].positive_definite

        index, _ = jax.lax.while_loop(
            keep_going, raise_shift, (jnp.int32(0), jnp.bool_(False))
        )
        return shifts[index]

    threaded = jax.jit(splx.thread_solver_state(search))
    assert float(threaded()) == _smallest_definite_shift(dense)
