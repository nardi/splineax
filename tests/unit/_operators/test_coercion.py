"""Demonstrations for `splineax._operators._coercion`."""

import equinox as eqx
import jax
import jax.numpy as jnp
import lineax as lx
import numpy as np
import pytest
from jax.experimental.sparse import BCOO, BCSR

from splineax._operators._bcoo import BCOOLinearOperator
from splineax._operators._bcsr import BCSRLinearOperator
from splineax._operators._coercion import (
    convert_to_sparse_operator,
    create_operator_from_sparsity_pattern,
    prepare_solver_state_operator,
    shares_values,
)
from splineax._operators._sparsity_detection import create_sparsity_coloring_tag
from splineax._operators._sparsity_pattern_tags import (
    ContentSparsityPatternTag,
    select_sparsity_pattern_tag,
)
from splineax._operators._sparsity_patterns import create_sparsity_pattern_tag

from ..conftest import SQUARE_POINT, square_function
from .conftest import SQUARE_MATRIX


class TestSparseOperatorConversion:
    """`convert_to_sparse_operator` returns a sparse operator.

    A tagged operator is converted, and an operator without a sparse form is rejected.
    """

    def test_sparse_operators_are_converted_to_themselves(
        self,
    ) -> None:
        """A sparse operator is returned unchanged by the conversion.

        `convert_to_sparse_operator` returns the same object for a `BCOOLinearOperator`
        and for a `BCSRLinearOperator`. The function does not copy the matrix, because
        the operator is already sparse.
        """
        bcoo_operator = BCOOLinearOperator(BCOO.fromdense(SQUARE_MATRIX))
        bcsr_operator = BCSRLinearOperator(BCSR.fromdense(SQUARE_MATRIX))
        assert convert_to_sparse_operator(bcoo_operator, "Solver") is bcoo_operator
        assert convert_to_sparse_operator(bcsr_operator, "Solver") is bcsr_operator

    def test_tagged_jacobian_operator_is_converted_to_bcoo(
        self,
    ) -> None:
        """A tagged Jacobian operator is converted to a sparse operator.

        `convert_to_sparse_operator` converts a `lineax.JacobianLinearOperator` that has
        a tag from `create_sparsity_coloring_tag` to a `BCOOLinearOperator`. The matrix
        of the result is the Jacobian of the function at the point.
        """
        tag = create_sparsity_coloring_tag(square_function, SQUARE_POINT)
        operator = lx.JacobianLinearOperator(square_function, SQUARE_POINT, tags=tag)
        converted = convert_to_sparse_operator(operator, "Solver")
        assert isinstance(converted, BCOOLinearOperator)
        expected = jax.jacfwd(lambda point: square_function(point, None))(SQUARE_POINT)
        np.testing.assert_allclose(converted.as_matrix(), expected, rtol=1e-6)

    def test_unsupported_operator_is_rejected_with_the_solver_name(
        self,
    ) -> None:
        """An operator that is not sparse is rejected with the solver name.

        `convert_to_sparse_operator` raises a `TypeError` for a
        `lineax.MatrixLinearOperator`, because the operator is dense and has no sparsity
        tag. The message names the solver that the caller passes, here `MySolver`.
        """
        with pytest.raises(TypeError, match="`MySolver` requires a sparse operator"):
            convert_to_sparse_operator(lx.MatrixLinearOperator(jnp.eye(2)), "MySolver")

    def test_untagged_lineax_operator_is_rejected(self, solver) -> None:
        """A solver rejects a Lineax operator without a sparsity tag.

        The `init` method of each solver raises a `TypeError` for a
        `lineax.JacobianLinearOperator` without a sparsity tag. The message mentions the
        sparsity-pattern tag.
        """
        operator = lx.JacobianLinearOperator(square_function, SQUARE_POINT)
        with pytest.raises(TypeError, match="sparsity-pattern tag"):
            solver.init(operator, {})


class TestSolverStateOperator:
    """`prepare_solver_state_operator` prepares an operator for a state.

    The operator in a state contains only arrays.
    """

    def test_operator_with_array_leaves_is_stored_as_it_is(
        self,
    ) -> None:
        """An operator with only array leaves is stored unchanged.

        A sparse operator has only array leaves, so `prepare_solver_state_operator`
        returns the same object.
        """
        operator = BCOOLinearOperator(BCOO.fromdense(SQUARE_MATRIX))
        assert prepare_solver_state_operator(operator) is operator

    def test_tagged_jacobian_operator_is_stored_as_a_sparse_matrix(
        self,
    ) -> None:
        """A tagged Jacobian operator is stored as a sparse operator.

        `prepare_solver_state_operator` converts a tagged
        `lineax.JacobianLinearOperator` to a `BCOOLinearOperator`. The function of the
        Jacobian operator is not an array, so the state stores the matrix. Each leaf of
        the result is an array.
        """
        tag = create_sparsity_coloring_tag(square_function, SQUARE_POINT)
        operator = lx.JacobianLinearOperator(square_function, SQUARE_POINT, tags=tag)
        prepared = prepare_solver_state_operator(operator)
        assert isinstance(prepared, BCOOLinearOperator)
        assert all(eqx.is_array(leaf) for leaf in jax.tree.leaves(prepared))

    def test_untagged_jacobian_operator_is_stored_as_it_is(
        self,
    ) -> None:
        """An untagged Jacobian operator is stored unchanged.

        An operator without a sparsity tag cannot be materialized, so
        `prepare_solver_state_operator` returns the same object. The caller then reports
        the missing tag when the solver reads the operator.
        """
        operator = lx.JacobianLinearOperator(square_function, SQUARE_POINT)
        assert prepare_solver_state_operator(operator) is operator

    def test_state_holds_only_arrays(self, solver) -> None:
        """A solver state has only array leaves.

        A state that a solver creates from a tagged `lineax.JacobianLinearOperator` has
        only array leaves. The function inside the operator is not an array, so a state
        that kept it could not be the carry of a loop.
        """
        tag = create_sparsity_coloring_tag(square_function, SQUARE_POINT)
        point = SQUARE_POINT.astype(jnp.float64)
        operator = lx.JacobianLinearOperator(square_function, point, tags=tag)
        state = solver.init(operator, {})
        assert all(eqx.is_array(leaf) for leaf in jax.tree.leaves(state))
        if hasattr(state, "release"):
            state.release()


class TestValueSharing:
    """`shares_values` finds operators with the same value array.

    Equal values in different arrays are not shared.
    """

    def test_operator_and_transpose_share_values(
        self,
    ) -> None:
        """An operator and its transpose share values.

        `shares_values` is true for a `BCOOLinearOperator` and its transpose, because
        they contain the same array of values. The check is an identity check on the
        array, so it does not compare numbers.
        """
        operator = BCOOLinearOperator(BCOO.fromdense(SQUARE_MATRIX))
        assert shares_values(operator, operator.transpose())

    def test_equal_values_in_different_arrays_are_not_shared(
        self,
    ) -> None:
        """Equal values in different arrays are not shared.

        `shares_values` is false for two `BCOOLinearOperator` objects that contain equal
        values in different arrays.
        """
        first = BCOOLinearOperator(BCOO.fromdense(SQUARE_MATRIX))
        second = BCOOLinearOperator(BCOO.fromdense(SQUARE_MATRIX))
        assert not shares_values(first, second)

    def test_operator_without_a_sparse_matrix_shares_no_values(
        self,
    ) -> None:
        """A dense operator shares no values with a sparse operator.

        `shares_values` is false for a `BCOOLinearOperator` and a
        `lineax.MatrixLinearOperator` in both argument orders. An operator that is not a
        sparse operator never shares values.
        """
        sparse = BCOOLinearOperator(BCOO.fromdense(SQUARE_MATRIX))
        dense = lx.MatrixLinearOperator(SQUARE_MATRIX)
        assert not shares_values(sparse, dense)
        assert not shares_values(dense, sparse)


class TestOperatorCreation:
    """`create_operator_from_sparsity_pattern` creates a sparse operator.

    The operator has the entries of the pattern and the given values.
    """

    def test_operator_is_created_from_a_pattern_and_values(
        self,
    ) -> None:
        """An operator is created from a pattern and values.

        `create_operator_from_sparsity_pattern` creates an operator that has the tag and
        the given values. The matrix of the operator has the values at the indices of
        the tag and zeros at all other positions.
        """
        tag = create_sparsity_pattern_tag(BCOO.fromdense(SQUARE_MATRIX))
        assert isinstance(tag, ContentSparsityPatternTag)
        values = jnp.arange(1.0, tag.indices.shape[0] + 1.0)
        operator = create_operator_from_sparsity_pattern(tag, values)
        assert select_sparsity_pattern_tag(operator.tags) == tag
        dense = np.zeros(tag.shape)
        dense[tag.indices[:, 0], tag.indices[:, 1]] = np.asarray(values)
        np.testing.assert_array_equal(operator.as_matrix(), dense)

    def test_created_operator_is_sorted_for_row_major_entries(
        self,
    ) -> None:
        """A created operator is marked sorted for row-major entries.

        `create_operator_from_sparsity_pattern` sets `indices_sorted` of the matrix when
        the entries of the tag are in row-major order. A tag with entries in another
        order gives a matrix that has `indices_sorted` unset.
        """
        sorted_tag = ContentSparsityPatternTag(
            np.array([[0, 0], [0, 1], [1, 1]]), (2, 2)
        )
        shuffled_tag = ContentSparsityPatternTag(
            np.array([[1, 1], [0, 0], [0, 1]]), (2, 2)
        )
        values = jnp.ones(3)
        assert create_operator_from_sparsity_pattern(
            sorted_tag, values
        ).matrix.indices_sorted
        assert not create_operator_from_sparsity_pattern(
            shuffled_tag, values
        ).matrix.indices_sorted
