"""Helpers and reference data that test modules in more than one package use."""

from __future__ import annotations

from collections.abc import Callable
from functools import partial
from typing import Protocol

import jax
import jax.extend.core
import jax.numpy as jnp
import lineax as lx
import numpy as np
import pytest
import scipy.sparse
from jax.experimental.sparse import BCOO, BCSR
from jaxtyping import Array

import splineax as splx
from splineax import (
    KLU,
    AutoSparseLinearSolver,
    BCOOLinearOperator,
    BCSRLinearOperator,
    CuDSS,
    Pardiso,
    ProfileRecord,
    Spsolve,
)
from splineax._operators._sparsity_pattern_tags import (
    ContentSparsityPatternTag,
    select_sparsity_pattern_tag,
)
from splineax._solvers.direct._pardiso import is_pardiso_available


class OperatorFactory(Protocol):
    """Builds the operator under test from a dense reference matrix."""

    def __call__(
        self, dense_matrix: jax.Array, tags: object = ()
    ) -> lx.AbstractLinearOperator: ...


# A diagonally dominant (hence nonsingular, well-conditioned) square matrix, so the
# direct solve is well posed and comparable against a dense reference solver.
SQUARE_MATRIX: jax.Array = jnp.array(
    [
        [1.0, 2.0, 0.0, 7.0],
        [3.0, 4.0, 5.0, 0.0],
        [0.0, 6.0, 8.0, 9.0],
        [0.0, 0.0, 1.0, 2.0],
    ]
) + 10.0 * jnp.eye(4)
RIGHT_HAND_SIDE: jax.Array = jnp.array([1.0, 2.0, 3.0, 4.0])


def _zero_diagonal_saddle_point(half: int, seed: int) -> np.ndarray:
    """A well-conditioned `[[0, B], [B.T, -C]]` matrix with an all-zero leading
    diagonal.

    Every other reference matrix here is diagonally dominant, which is the easiest case
    a sparse direct solver ever sees. This one is the opposite: half its diagonal
    entries are structurally zero, so the solver has to permute large entries onto the
    diagonal to factor it stably rather than perturbing the tiny pivots it finds there.
    A solver that gets that wrong still returns a solution and still reports success.
    Only the residual gives it away, so this shape is worth pinning explicitly.
    """
    random_state = np.random.default_rng(seed)
    block = scipy.sparse.random(
        half, half, density=0.3, random_state=random_state, format="csr"
    ).toarray()
    assert np.linalg.matrix_rank(block) == half, "off-diagonal block is singular"
    lower_right = np.diag(random_state.uniform(0.5, 1.5, size=half))
    return np.block([[np.zeros((half, half)), block], [block.T, -lower_right]])


# Kept as float64 NumPy arrays rather than `jax.Array`s like the constants above: this
# module is imported before any test enables x64, so a `jnp.asarray` here would round
# the matrix to float32 at import time and blunt the very distinction it exists to
# draw. Tests convert them under the `enable_x64` fixture instead.
ZERO_DIAGONAL_MATRIX: np.ndarray = _zero_diagonal_saddle_point(half=16, seed=0)
ZERO_DIAGONAL_RIGHT_HAND_SIDE: np.ndarray = np.random.default_rng(1).uniform(
    -1.0, 1.0, size=ZERO_DIAGONAL_MATRIX.shape[0]
)
# A non-square (wide) matrix, to confirm the square-only contract is enforced.
WIDE_MATRIX: jax.Array = jnp.array([[1.0, 0.0, 2.0], [0.0, 3.0, 0.0]])
# A diagonally dominant complex matrix, to exercise the complex128 solve path.
COMPLEX_MATRIX: jax.Array = jnp.array(
    [
        [10.0 + 2.0j, 1.0 + 0.0j, 0.0, 0.0],
        [0.0, 8.0 - 1.0j, 2.0 + 0.0j, 0.0],
        [0.0, 0.0, 9.0 + 0.0j, 1.0 + 1.0j],
        [1.0 + 0.0j, 0.0, 0.0, 7.0 + 0.0j],
    ]
)
COMPLEX_RIGHT_HAND_SIDE: jax.Array = jnp.array(
    [1.0 + 1.0j, 2.0 + 0.0j, 3.0 - 1.0j, 2.0j]
)


def create_bcoo_operator(
    dense_matrix: jax.Array, tags: object = ()
) -> BCOOLinearOperator:
    """Create a `BCOOLinearOperator` from a dense matrix."""
    return BCOOLinearOperator(BCOO.fromdense(dense_matrix), tags)


def create_bcsr_operator(
    dense_matrix: jax.Array, tags: object = ()
) -> BCSRLinearOperator:
    """Create a `BCSRLinearOperator` with sorted indices from a dense matrix."""
    # `BCSR.fromdense` builds its indices by converting from a `BCOO.fromdense`
    # result, which is already row-then-column sorted, but it never sets
    # `indices_sorted` on the `BCSR` it returns. Setting it here ourselves reflects
    # what is actually true of this matrix and keeps the solver tests free of the
    # `PerformanceWarning` that an (accurately) unsorted `BCSR` would raise.
    unsorted = BCSR.fromdense(dense_matrix)
    sorted_bcsr = BCSR(
        (unsorted.data, unsorted.indices, unsorted.indptr),
        shape=unsorted.shape,
        indices_sorted=True,
    )
    return BCSRLinearOperator(sorted_bcsr, tags)


@pytest.fixture(params=["bcoo", "bcsr"])
def make_operator(request: pytest.FixtureRequest) -> OperatorFactory:
    """Return a factory that creates a sparse linear operator from a dense array."""
    return {
        "bcoo": create_bcoo_operator,
        "bcsr": create_bcsr_operator,
    }[request.param]


@pytest.fixture(
    params=[
        Spsolve,
        pytest.param(KLU, marks=pytest.mark.cpu_only),
        pytest.param(
            Pardiso,
            marks=[
                pytest.mark.skipif(
                    not is_pardiso_available(),
                    reason="pardiso-mkl-jax is not installed",
                ),
                pytest.mark.cpu_only,
            ],
        ),
        pytest.param(CuDSS, marks=pytest.mark.cudss_gpu),
        AutoSparseLinearSolver,
    ],
    ids=["spsolve", "klu", "pardiso", "cudss", "auto"],
)
def solver(request: pytest.FixtureRequest, enable_x64: None) -> lx.AbstractLinearSolver:
    """Return an instance of each sparse direct solver.

    `AutoSparseLinearSolver` selects `Pardiso` or `KLU` on a CPU when x64 is enabled,
    and `Spsolve` otherwise. `Pardiso` is skipped if `pardiso-mkl-jax` is not installed.
    `CuDSS` is skipped if it is not installed or no CUDA GPU is visible. The fixture
    requests `enable_x64`, because `KLU` and `Pardiso` require x64.
    """
    return request.param()


@pytest.fixture(
    params=[
        pytest.param(
            Pardiso,
            marks=[
                pytest.mark.skipif(
                    not is_pardiso_available(),
                    reason="pardiso-mkl-jax is not installed",
                ),
                pytest.mark.cpu_only,
            ],
        ),
        pytest.param(partial(CuDSS, diagnostics=True), marks=pytest.mark.cudss_gpu),
    ],
    ids=["pardiso", "cudss"],
)
def diagnostics_solver(
    request: pytest.FixtureRequest, enable_x64: None
) -> lx.AbstractLinearSolver:
    """Return each solver that reports the inertia of a symmetric matrix."""
    return request.param()


def list_operations(profile: splx.SolveProfile) -> list[str]:
    """Return the operation names of the records of `profile`, in order."""
    return [record.operation for record in profile.records]


class NoSolverFilter:
    """The default of the `solver` argument of `select_records`.

    It is different from `solver=None`, which selects the records that have no solver.
    """


NO_SOLVER_FILTER = NoSolverFilter()


def select_records(
    profile: splx.SolveProfile,
    operation: str,
    solver: str | None | NoSolverFilter = NO_SOLVER_FILTER,
) -> list[ProfileRecord]:
    """Return the records of `profile` for `operation`.

    If `solver` is given, only the records of that solver are returned.
    """
    records = [r for r in profile.records if r.operation == operation]
    if not isinstance(solver, NoSolverFilter):
        records = [r for r in records if r.solver == solver]
    return records


def create_chained_solves(sparsity: BCOO) -> Callable[[Array, Array], Array]:
    """Build a function that solves twice through one threaded state, then releases it.

    Both operators carry `sparsity`'s indices and one shared tag, so the second solve
    runs an `update` against the state the first solve returned.
    """
    tag = splx.create_sparsity_pattern_tag(sparsity)

    def operator_of(values: Array) -> splx.BCOOLinearOperator:
        return splx.BCOOLinearOperator(
            BCOO(
                (values, sparsity.indices),
                shape=sparsity.shape,
                indices_sorted=True,
            ),
            tags=tag,
        )

    def chained_solves(data: Array, rhs: Array) -> Array:
        first, state = splx.linear_solve(operator_of(data), rhs, splx.KLU())
        second, state = splx.linear_solve(
            operator_of(2.0 * data), first.value, splx.KLU(), state=state
        )
        state.release()
        return second.value.sum()

    return chained_solves


def square_function(point: jax.Array, args: object) -> jax.Array:
    """A square nonlinear map with an invertible banded Jacobian."""
    del args
    return 3.0 * point + point**2 + 0.5 * jnp.roll(point, 1) * point


SQUARE_POINT = jnp.linspace(0.5, 1.5, 5)


JACOBIAN_RIGHT_HAND_SIDE = jnp.arange(1.0, 6.0)


def solve_jacobian_densely(point: jax.Array, transpose: bool = False) -> np.ndarray:
    """Solve the Jacobian system of `square_function` at `point` with NumPy.

    The right-hand side is `JACOBIAN_RIGHT_HAND_SIDE`. If `transpose` is true, the
    transposed system is solved.
    """
    jacobian = np.asarray(
        jax.jacfwd(lambda input_point: square_function(input_point, None))(point),
        dtype=np.float64,
    )
    if transpose:
        jacobian = jacobian.T
    return np.linalg.solve(
        jacobian, np.asarray(JACOBIAN_RIGHT_HAND_SIDE, dtype=np.float64)
    )


def create_tridiagonal_matrix(diagonal: list[float]) -> np.ndarray:
    """Create a matrix with `diagonal` on the diagonal and ones next to it."""
    size = len(diagonal)
    return (
        np.diag(diagonal)
        + np.diag(np.ones(size - 1), 1)
        + np.diag(np.ones(size - 1), -1)
    )


DEFINITE_MATRIX = create_tridiagonal_matrix([4.0, 5.0, 6.0, 7.0, 8.0])


INDEFINITE_MATRIX = create_tridiagonal_matrix([2.0, -3.0, 1.0, 4.0, -1.0, 5.0])


SparseOperator = splx.BCOOLinearOperator | splx.BCSRLinearOperator


def create_symmetric_operator(
    dense: np.ndarray,
    make: Callable[..., SparseOperator] = create_bcoo_operator,
    tags: frozenset[object] = frozenset({lx.symmetric_tag}),
) -> SparseOperator:
    """An operator tagged symmetric, with a sparsity tag of its own pattern."""
    operator = make(jnp.asarray(dense), tags)
    pattern = splx.create_sparsity_pattern_tag(operator.matrix)
    return make(jnp.asarray(dense), tags | {pattern})


def select_content_tag(operator: BCOOLinearOperator) -> ContentSparsityPatternTag:
    """Return the content sparsity pattern tag of `operator`."""
    tag = select_sparsity_pattern_tag(operator.tags)
    assert isinstance(tag, ContentSparsityPatternTag)
    return tag


def create_tagged_operator(matrix: jax.Array) -> BCOOLinearOperator:
    """Create a `BCOOLinearOperator` of `matrix`, tagged with its sparsity pattern."""
    pattern = BCOO.fromdense(matrix)
    return BCOOLinearOperator(pattern, tags=splx.create_sparsity_pattern_tag(pattern))


# A non-symmetric matrix, so a pattern differs from its transpose.
NONSYMMETRIC_MATRIX = jnp.array(
    [
        [10.0, 2.0, 0.0, 7.0],
        [3.0, 14.0, 5.0, 0.0],
        [0.0, 6.0, 18.0, 9.0],
        [0.0, 0.0, 1.0, 12.0],
    ]
)
