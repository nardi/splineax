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


class TestSparseFunctions:
    """The sparse functions compute with a sparse operator.

    `sparse_mv`, `sparse_as_matrix` and the structure functions match the dense matrix.
    """

    def test_sparse_matrix_vector_product_matches_dense(
        self,
        make_operator: OperatorFactory,
    ) -> None:
        """A sparse matrix-vector product equals the dense product.

        `sparse_mv` returns the product of a `BCOO` or `BCSR` matrix and a vector. The
        result is the same as the product of the dense wide matrix and the vector.
        """
        matrix = cast(
            BCOOLinearOperator | BCSRLinearOperator, make_operator(WIDE_MATRIX)
        ).matrix
        vector = jnp.array([1.0, 2.0, 3.0])
        assert jnp.allclose(sparse_mv(matrix, vector), WIDE_MATRIX @ vector)

    def test_sparse_as_matrix_returns_the_dense_matrix(
        self,
        make_operator: OperatorFactory,
    ) -> None:
        """A sparse matrix is converted to the dense matrix.

        `sparse_as_matrix` returns a `BCOO` or `BCSR` matrix as a dense array that
        equals the dense reference matrix.
        """
        matrix = cast(
            BCOOLinearOperator | BCSRLinearOperator, make_operator(WIDE_MATRIX)
        ).matrix
        assert jnp.array_equal(sparse_as_matrix(matrix), WIDE_MATRIX)

    def test_sparse_structures_have_the_shape_of_the_vectors(
        self,
        make_operator: OperatorFactory,
    ) -> None:
        """The structures of a sparse operator describe its vectors.

        A matrix with shape `(2, 3)` maps a vector of length 3 to a vector of length 2.
        `sparse_in_structure` returns a `jax.ShapeDtypeStruct` for length 3 and
        `sparse_out_structure` returns one for length 2. Both have the dtype of the
        matrix.
        """
        operator = cast(
            BCOOLinearOperator | BCSRLinearOperator, make_operator(WIDE_MATRIX)
        )
        assert sparse_in_structure(operator) == jax.ShapeDtypeStruct(
            (3,), WIDE_MATRIX.dtype
        )
        assert sparse_out_structure(operator) == jax.ShapeDtypeStruct(
            (2,), WIDE_MATRIX.dtype
        )


class TestOperatorMethods:
    """The sparse operators implement the `lineax` operator methods.

    `BCOOLinearOperator` and `BCSRLinearOperator` give the same results as the dense
    matrix.
    """

    def test_matrix_vector_product_matches_dense(
        self, make_operator: OperatorFactory
    ) -> None:
        """The `mv` method equals the dense matrix-vector product.

        The test uses a square matrix and a wide matrix. The wide matrix confirms that
        `mv` does not assume square shapes.
        """
        square_operator = make_operator(SQUARE_MATRIX)
        square_vector = jnp.array([1.0, -2.0, 3.0, 0.5])
        assert jnp.allclose(
            square_operator.mv(square_vector), SQUARE_MATRIX @ square_vector
        )

        wide_operator = make_operator(WIDE_MATRIX)
        wide_vector = jnp.array([1.0, 2.0, 3.0])
        assert jnp.allclose(wide_operator.mv(wide_vector), WIDE_MATRIX @ wide_vector)

    def test_as_matrix_round_trips_to_dense(
        self, make_operator: OperatorFactory
    ) -> None:
        """The `as_matrix` method returns the dense matrix.

        The result equals the matrix that the operator wraps, for a square matrix and
        for a wide matrix. Densifying consumers and the band extraction tests use it as
        a reference.
        """
        assert jnp.allclose(make_operator(SQUARE_MATRIX).as_matrix(), SQUARE_MATRIX)
        assert jnp.allclose(make_operator(WIDE_MATRIX).as_matrix(), WIDE_MATRIX)

    def test_transpose_matches_dense_transpose(
        self, make_operator: OperatorFactory
    ) -> None:
        """A transposed operator equals the dense transpose.

        The `transpose` method and the `T` property return an operator with the
        transposed dense matrix. The wide matrix exposes an implementation that assumes
        square matrices, because such an implementation fails on the shape.
        """
        operator = make_operator(WIDE_MATRIX)
        assert jnp.allclose(operator.transpose().as_matrix(), WIDE_MATRIX.T)
        assert jnp.allclose(operator.T.as_matrix(), WIDE_MATRIX.T)

    def test_conjugate_matches_dense_conjugate(
        self, make_operator: OperatorFactory
    ) -> None:
        """Conjugation conjugates each entry of the operator.

        A call to `lineax.conj` returns an operator with the conjugate of the dense
        matrix. The test uses a complex matrix, because conjugation does not change a
        real matrix and would not detect a broken implementation.
        """
        operator = make_operator(COMPLEX_MATRIX)
        assert jnp.allclose(lx.conj(operator).as_matrix(), COMPLEX_MATRIX.conj())

    def test_in_and_out_structure_describe_shapes(
        self, make_operator: OperatorFactory
    ) -> None:
        """The structures of an operator match its shape.

        A wide matrix with shape `(2, 3)` has an input structure of length 3 and an
        output structure of length 2. The sizes are `in_size` equal to 3 and `out_size`
        equal to 2. The wide matrix makes the distinction between input and output
        observable.
        """
        operator = make_operator(WIDE_MATRIX)  # shape (2, 3): out_size=2, in_size=3
        assert operator.in_structure() == jax.ShapeDtypeStruct((3,), WIDE_MATRIX.dtype)
        assert operator.out_structure() == jax.ShapeDtypeStruct((2,), WIDE_MATRIX.dtype)
        assert operator.in_size() == 3
        assert operator.out_size() == 2

    def test_integer_matrix_is_promoted_to_floating(
        self,
        make_operator: OperatorFactory,
    ) -> None:
        """An integer matrix is promoted to a floating dtype.

        The dense form of an operator that has an integer matrix has a floating dtype.
        This matches `lineax.MatrixLinearOperator`, because Lineax operators require an
        inexact dtype.
        """
        operator = make_operator(jnp.array([[1, 2], [3, 4]], dtype=jnp.int32))
        assert jnp.issubdtype(operator.as_matrix().dtype, jnp.floating)

    def test_non_2d_matrix_is_rejected(self, make_operator: OperatorFactory) -> None:
        """A matrix that is not two-dimensional is rejected.

        A one-dimensional array raises a `ValueError` when the test creates an operator
        from it. The operators model two-dimensional linear maps, so the creation fails
        instead of producing a wrong operator.
        """
        with pytest.raises(ValueError):
            make_operator(jnp.array([1.0, 2.0, 3.0]))


class TestLineaxFunctions:
    """The `lineax` functions accept the sparse operators.

    After `register_sparse_operator`, the `lineax` functions accept an operator class.
    """

    def test_untagged_operator_reports_no_properties(
        self,
        make_operator: OperatorFactory,
    ) -> None:
        """An operator without tags reports no structural property.

        The predicates `lineax.is_symmetric`, `lineax.is_diagonal`,
        `lineax.is_lower_triangular`, `lineax.is_upper_triangular`,
        `lineax.is_positive_semidefinite`, `lineax.is_negative_semidefinite` and
        `lineax.has_unit_diagonal` return `False`. Lineax solvers branch on these
        predicates. A wrong `True` can select an invalid solver path, such as a path for
        symmetric operators.
        """
        operator = make_operator(SQUARE_MATRIX)
        assert lx.is_symmetric(operator) is False
        assert lx.is_diagonal(operator) is False
        assert lx.is_lower_triangular(operator) is False
        assert lx.is_upper_triangular(operator) is False
        assert lx.is_positive_semidefinite(operator) is False
        assert lx.is_negative_semidefinite(operator) is False
        assert lx.has_unit_diagonal(operator) is False

    def test_tags_drive_property_predicates(
        self, make_operator: OperatorFactory
    ) -> None:
        """A tag changes the matching property predicate.

        An operator with `lineax.symmetric_tag` makes `lineax.is_symmetric` return
        `True`. This shows that the `singledispatch` registrations read the tags of the
        operator. Callers assert known structure in this way.
        """
        operator = make_operator(SQUARE_MATRIX, tags=lx.symmetric_tag)
        assert lx.is_symmetric(operator) is True

    def test_tridiagonal_tag_drives_is_tridiagonal(
        self, make_operator: OperatorFactory
    ) -> None:
        """A tridiagonal tag makes the operator tridiagonal.

        An operator with `lineax.tridiagonal_tag` makes `lineax.is_tridiagonal` return
        `True`.
        """
        operator = make_operator(SQUARE_MATRIX, tags=lx.tridiagonal_tag)
        assert lx.is_tridiagonal(operator) is True

    def test_diagonal_extraction_matches_dense(
        self, make_operator: OperatorFactory
    ) -> None:
        """The extracted diagonal equals the dense diagonal.

        `lineax.diagonal` returns the main diagonal of the dense matrix, also under
        `jax.jit`. The `jax.jit` case shows that the extraction can be traced and does
        not read the values in Python.
        """
        operator = make_operator(SQUARE_MATRIX)
        expected_diagonal = jnp.diagonal(SQUARE_MATRIX, 0)
        assert jnp.allclose(lx.diagonal(operator), expected_diagonal)
        assert jnp.allclose(jax.jit(lx.diagonal)(operator), expected_diagonal)

    def test_tridiagonal_extraction_matches_dense(
        self, make_operator: OperatorFactory
    ) -> None:
        """The extracted bands equal the dense bands.

        `lineax.tridiagonal` returns the main diagonal, the lower diagonal and the upper
        diagonal of the dense matrix. The reference matrix has entries outside the
        bands. This shows that the bands exclude those entries.
        """
        operator = make_operator(SQUARE_MATRIX)
        main_diagonal, lower_diagonal, upper_diagonal = lx.tridiagonal(operator)
        assert jnp.allclose(main_diagonal, jnp.diagonal(SQUARE_MATRIX, 0))
        assert jnp.allclose(lower_diagonal, jnp.diagonal(SQUARE_MATRIX, -1))
        assert jnp.allclose(upper_diagonal, jnp.diagonal(SQUARE_MATRIX, 1))

    def test_linear_solve_matches_numpy(self, make_operator: OperatorFactory) -> None:
        """A linear solve with the operator matches the NumPy solution.

        `lineax.linear_solve` with `lineax.LU` returns the solution of
        `numpy.linalg.solve` for a diagonally dominant matrix. This integration test
        succeeds only if every dispatch registration that the solver uses is present. It
        shows that the operator is usable inside Lineax.
        """
        diagonally_dominant_matrix = SQUARE_MATRIX + 10.0 * jnp.eye(4)
        right_hand_side = jnp.array([1.0, 2.0, 3.0, 4.0])
        operator = make_operator(diagonally_dominant_matrix)
        solution = lx.linear_solve(operator, right_hand_side, solver=lx.LU()).value
        expected_solution = jnp.linalg.solve(
            np.asarray(diagonally_dominant_matrix), np.asarray(right_hand_side)
        )
        assert jnp.allclose(solution, expected_solution, atol=1e-5)

    def test_registration_enables_the_lineax_functions(
        self,
    ) -> None:
        """Registration enables the Lineax functions for an operator class.

        Lineax checks the structure of an operator when the operator is created. An
        operator class without a registration raises a `NotImplementedError` at
        creation. After `register_sparse_operator`, `UnregisteredOperator` gives the
        answers that a `BCOOLinearOperator` gives for the tags and the matrix. The
        predicate `lineax.is_symmetric` is true, `lineax.is_diagonal` is false,
        `lineax.diagonal` matches the dense diagonal and `lineax.conj` returns the same
        operator.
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
