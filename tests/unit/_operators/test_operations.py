"""Demonstrations for `splineax._operators._operations`."""

from typing import Protocol, cast

import equinox as eqx
import jax
import jax.numpy as jnp
import lineax as lx
import numpy as np
import pytest
from jax.experimental.sparse import BCOO, BCSR

from splineax._operators._bcoo import BCOOLinearOperator
from splineax._operators._bcsr import BCSRLinearOperator
from splineax._operators._operations import (
    register_sparse_operator,
    sparse_as_matrix,
    sparse_in_structure,
    sparse_mv,
    sparse_out_structure,
)

from .conftest import SQUARE_MATRIX


class OperatorFactory(Protocol):
    """Builds the operator under test from a dense reference matrix."""

    def __call__(
        self, dense_matrix: jax.Array, tags: object = ()
    ) -> lx.AbstractLinearOperator: ...


# A non-square (wide) matrix, to exercise the asymmetry between input/output structures.
WIDE_MATRIX: jax.Array = jnp.array([[1.0, 0.0, 2.0], [0.0, 3.0, 0.0]])


# A complex matrix, to exercise conjugation and complex dtype handling.
COMPLEX_MATRIX: jax.Array = jnp.array([[1.0 + 2.0j, 0.0], [4.0 - 1.0j, 3.0j]])


def create_bcoo_operator(
    dense_matrix: jax.Array, tags: object = ()
) -> BCOOLinearOperator:
    """Create a `BCOOLinearOperator` from a dense matrix."""
    return BCOOLinearOperator(BCOO.fromdense(dense_matrix), tags)


def create_bcsr_operator(
    dense_matrix: jax.Array, tags: object = ()
) -> BCSRLinearOperator:
    """Create a `BCSRLinearOperator` from a dense matrix, without a sort."""
    return BCSRLinearOperator(BCSR.fromdense(dense_matrix), tags)


class UnregisteredOperator(lx.AbstractLinearOperator):
    """A linear operator that contains a `BCOO` matrix and has no registrations."""

    matrix: BCOO
    tags: frozenset[object] = eqx.field(static=True)

    def mv(self, vector: jax.Array) -> jax.Array:
        """Return the product of the matrix and `vector`."""
        return sparse_mv(self.matrix, vector)

    def as_matrix(self) -> jax.Array:
        """Return the matrix as a dense array."""
        return sparse_as_matrix(self.matrix)

    def transpose(self) -> "UnregisteredOperator":
        """Return the transposed operator."""
        return UnregisteredOperator(self.matrix.T, self.tags)

    def in_structure(self) -> jax.ShapeDtypeStruct:
        """Return the shape and dtype of the input vector."""
        return sparse_in_structure(self)

    def out_structure(self) -> jax.ShapeDtypeStruct:
        """Return the shape and dtype of the output vector."""
        return sparse_out_structure(self)

    def _conj(self) -> "UnregisteredOperator":
        """Return the operator, because the matrix is real."""
        return self


@pytest.fixture(params=["bcoo", "bcsr"])
def make_operator(request: pytest.FixtureRequest) -> OperatorFactory:
    """Return a factory that creates a sparse linear operator from a dense array."""
    return {
        "bcoo": create_bcoo_operator,
        "bcsr": create_bcsr_operator,
    }[request.param]


def test_sparse_matrix_vector_product_matches_dense(
    make_operator: OperatorFactory,
) -> None:
    """`sparse_mv` returns the product of a sparse matrix and a vector.

    The result is the same as the product with the dense matrix.
    """
    matrix = cast(
        BCOOLinearOperator | BCSRLinearOperator, make_operator(WIDE_MATRIX)
    ).matrix
    vector = jnp.array([1.0, 2.0, 3.0])
    assert jnp.allclose(sparse_mv(matrix, vector), WIDE_MATRIX @ vector)


def test_sparse_as_matrix_returns_the_dense_matrix(
    make_operator: OperatorFactory,
) -> None:
    """`sparse_as_matrix` returns a sparse matrix as a dense array."""
    matrix = cast(
        BCOOLinearOperator | BCSRLinearOperator, make_operator(WIDE_MATRIX)
    ).matrix
    assert jnp.array_equal(sparse_as_matrix(matrix), WIDE_MATRIX)


def test_sparse_structures_have_the_shape_of_the_vectors(
    make_operator: OperatorFactory,
) -> None:
    """`sparse_in_structure` and `sparse_out_structure` describe the vectors.

    A matrix with shape `(2, 3)` maps a vector of length 3 to a vector of length 2.
    """
    operator = cast(BCOOLinearOperator | BCSRLinearOperator, make_operator(WIDE_MATRIX))
    assert sparse_in_structure(operator) == jax.ShapeDtypeStruct(
        (3,), WIDE_MATRIX.dtype
    )
    assert sparse_out_structure(operator) == jax.ShapeDtypeStruct(
        (2,), WIDE_MATRIX.dtype
    )


def test_matrix_vector_product_matches_dense(make_operator: OperatorFactory) -> None:
    """`mv` must reproduce ordinary dense matrix-vector multiplication, for both square
    and non-square matrices (the latter confirms the shapes are not assumed square)."""
    square_operator = make_operator(SQUARE_MATRIX)
    square_vector = jnp.array([1.0, -2.0, 3.0, 0.5])
    assert jnp.allclose(
        square_operator.mv(square_vector), SQUARE_MATRIX @ square_vector
    )

    wide_operator = make_operator(WIDE_MATRIX)
    wide_vector = jnp.array([1.0, 2.0, 3.0])
    assert jnp.allclose(wide_operator.mv(wide_vector), WIDE_MATRIX @ wide_vector)


def test_as_matrix_round_trips_to_dense(make_operator: OperatorFactory) -> None:
    """`as_matrix` must materialize back to exactly the dense matrix we wrapped, so that
    densifying consumers (and our own band extraction tests) have a faithful
    reference."""
    assert jnp.allclose(make_operator(SQUARE_MATRIX).as_matrix(), SQUARE_MATRIX)
    assert jnp.allclose(make_operator(WIDE_MATRIX).as_matrix(), WIDE_MATRIX)


def test_transpose_matches_dense_transpose(make_operator: OperatorFactory) -> None:
    """`transpose()` and the `T` property must both give the dense transpose. Uses the
    wide matrix so a wrong implementation that assumed squareness would fail on
    shape."""
    operator = make_operator(WIDE_MATRIX)
    assert jnp.allclose(operator.transpose().as_matrix(), WIDE_MATRIX.T)
    assert jnp.allclose(operator.T.as_matrix(), WIDE_MATRIX.T)


def test_in_and_out_structure_describe_shapes(make_operator: OperatorFactory) -> None:
    """A matrix of shape `(out, in)` must report `in_structure`/`out_structure` (and the
    derived sizes) consistent with mapping a vector of length `in` to one of length
    `out`. The wide matrix makes the in/out distinction observable."""
    operator = make_operator(WIDE_MATRIX)  # shape (2, 3): out_size=2, in_size=3
    assert operator.in_structure() == jax.ShapeDtypeStruct((3,), WIDE_MATRIX.dtype)
    assert operator.out_structure() == jax.ShapeDtypeStruct((2,), WIDE_MATRIX.dtype)
    assert operator.in_size() == 3
    assert operator.out_size() == 2


def test_integer_matrix_is_promoted_to_floating(
    make_operator: OperatorFactory,
) -> None:
    """An integer matrix is promoted to a floating point dtype, like in
    `MatrixLinearOperator`, because lineax operators require an inexact dtype."""
    operator = make_operator(jnp.array([[1, 2], [3, 4]], dtype=jnp.int32))
    assert jnp.issubdtype(operator.as_matrix().dtype, jnp.floating)


def test_non_2d_matrix_is_rejected(make_operator: OperatorFactory) -> None:
    """The operators model 2-D linear maps, so constructing one from a 1-D array must
    fail loudly instead of silently producing nonsense."""
    with pytest.raises(ValueError):
        make_operator(jnp.array([1.0, 2.0, 3.0]))


def test_conjugate_matches_dense_conjugate(make_operator: OperatorFactory) -> None:
    """`lx.conj` must elementwise-conjugate the operator. Tested on a complex matrix,
    since for real matrices conjugation is a no-op and would not catch a broken
    implementation."""
    operator = make_operator(COMPLEX_MATRIX)
    assert jnp.allclose(lx.conj(operator).as_matrix(), COMPLEX_MATRIX.conj())


def test_untagged_operator_reports_no_properties(
    make_operator: OperatorFactory,
) -> None:
    """An operator created without tags must report `False` for every structural
    property. Lineax solvers branch on these predicates, so a spurious `True` could
    select an invalid (e.g. symmetric-only) solver path."""
    operator = make_operator(SQUARE_MATRIX)
    assert lx.is_symmetric(operator) is False
    assert lx.is_diagonal(operator) is False
    assert lx.is_lower_triangular(operator) is False
    assert lx.is_upper_triangular(operator) is False
    assert lx.is_positive_semidefinite(operator) is False
    assert lx.is_negative_semidefinite(operator) is False
    assert lx.has_unit_diagonal(operator) is False


def test_tags_drive_property_predicates(make_operator: OperatorFactory) -> None:
    """Passing a tag must make the corresponding predicate report `True`, confirming the
    `singledispatch` registrations actually consult the operator's tags (the mechanism
    by which a caller asserts known structure)."""
    operator = make_operator(SQUARE_MATRIX, tags=lx.symmetric_tag)
    assert lx.is_symmetric(operator) is True


def test_diagonal_extraction_matches_dense(make_operator: OperatorFactory) -> None:
    """`lx.diagonal` equals the dense main diagonal, also under `jax.jit`.

    The `jax.jit` case shows that the extraction is traceable, and does not read the
    values in Python."""
    operator = make_operator(SQUARE_MATRIX)
    expected_diagonal = jnp.diagonal(SQUARE_MATRIX, 0)
    assert jnp.allclose(lx.diagonal(operator), expected_diagonal)
    assert jnp.allclose(jax.jit(lx.diagonal)(operator), expected_diagonal)


def test_tridiagonal_extraction_matches_dense(make_operator: OperatorFactory) -> None:
    """`lx.tridiagonal` must return the (main, lower, upper) diagonals matching the
    dense matrix. The reference matrix has off-band entries, so this also confirms those
    are correctly excluded from the bands."""
    operator = make_operator(SQUARE_MATRIX)
    main_diagonal, lower_diagonal, upper_diagonal = lx.tridiagonal(operator)
    assert jnp.allclose(main_diagonal, jnp.diagonal(SQUARE_MATRIX, 0))
    assert jnp.allclose(lower_diagonal, jnp.diagonal(SQUARE_MATRIX, -1))
    assert jnp.allclose(upper_diagonal, jnp.diagonal(SQUARE_MATRIX, 1))


def test_linear_solve_matches_numpy(make_operator: OperatorFactory) -> None:
    """End-to-end integration proof: `lx.linear_solve` against the operator must recover
    the same solution as `numpy.linalg.solve`. This only succeeds if every dispatch
    registration the solver relies on is present, so it is the strongest single test
    that the operator is genuinely usable inside Lineax."""
    diagonally_dominant_matrix = SQUARE_MATRIX + 10.0 * jnp.eye(4)
    right_hand_side = jnp.array([1.0, 2.0, 3.0, 4.0])
    operator = make_operator(diagonally_dominant_matrix)
    solution = lx.linear_solve(operator, right_hand_side, solver=lx.LU()).value
    expected_solution = jnp.linalg.solve(
        np.asarray(diagonally_dominant_matrix), np.asarray(right_hand_side)
    )
    assert jnp.allclose(solution, expected_solution, atol=1e-5)


def test_registration_enables_the_lineax_functions() -> None:
    """`register_sparse_operator` registers the Lineax functions for an operator class.

    Lineax checks the structure of an operator when it creates the operator. So an
    operator class that has no registration cannot be created, and after the
    registration the tags and the matrix give the answers that a `BCOOLinearOperator`
    gives.
    """
    matrix = BCOO.fromdense(SQUARE_MATRIX)
    tags = frozenset({lx.symmetric_tag})
    with pytest.raises(NotImplementedError, match="has not been implemented"):
        UnregisteredOperator(matrix, tags)
    register_sparse_operator(UnregisteredOperator)
    operator = UnregisteredOperator(matrix, tags)
    assert lx.is_symmetric(operator) is True
    assert lx.is_diagonal(operator) is False
    assert jnp.allclose(lx.diagonal(operator), jnp.diagonal(SQUARE_MATRIX))
    assert lx.conj(operator) is operator
