"""Demonstrations for `splineax._operators._sparse_formats`."""

import warnings

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import scipy.sparse
from jax.experimental.sparse import BCOO, BCSR

from splineax._operators import _sparse_formats
from splineax._operators._bcoo import BCOOLinearOperator
from splineax._operators._bcsr import BCSRLinearOperator
from splineax._operators._sparse_formats import (
    COOArrays,
    CSRArrays,
    PerformanceWarning,
    convert_sparsity_pattern_to_csr,
    extract_coo_arrays,
    extract_csr_arrays,
    gather_upper_triangle,
    sort_to_bcsr,
    transpose_bcsr,
)
from splineax._operators._sparsity_pattern_tags import (
    ContentSparsityPatternTag,
    sparse_indices_sorted,
)
from splineax._operators._sparsity_patterns import (
    create_sparsity_pattern_tag,
    select_upper_triangle,
)

from .conftest import SQUARE_MATRIX


def create_unsorted_bcoo() -> BCOO:
    """Create a `BCOO` with the entries of `SQUARE_MATRIX` in reverse order."""
    sorted_matrix = BCOO.fromdense(SQUARE_MATRIX)
    return BCOO(
        (sorted_matrix.data[::-1], sorted_matrix.indices[::-1]),
        shape=sorted_matrix.shape,
    )


class TestArrayReading:
    """The CSR and COO arrays are read from a sparse operator.

    The arrays contain the indices and the values of the operator.
    """

    def test_csr_arrays_are_read_from_a_bcsr(
        self,
    ) -> None:
        """CSR arrays are read from a `BCSR` matrix.

        `extract_csr_arrays` returns the row pointer, the indices and the values. They
        equal the arrays of the reference matrix from `scipy.sparse.csr_matrix`. The
        index arrays have the dtype int32.
        """
        matrix = BCSR.fromdense(SQUARE_MATRIX)
        csr: CSRArrays = extract_csr_arrays(matrix)
        indptr, indices, values = csr
        assert indptr.dtype == jnp.int32
        assert indices.dtype == jnp.int32
        reference = scipy.sparse.csr_matrix(np.asarray(SQUARE_MATRIX))
        np.testing.assert_array_equal(indptr, reference.indptr)
        np.testing.assert_array_equal(indices, reference.indices)
        np.testing.assert_array_equal(values, reference.data)

    @pytest.mark.parametrize(
        "operator",
        [
            BCOOLinearOperator(BCOO.fromdense(SQUARE_MATRIX)),
            BCSRLinearOperator(BCSR.fromdense(SQUARE_MATRIX)),
        ],
        ids=["bcoo", "bcsr"],
    )
    def test_coo_arrays_are_read_from_an_operator(
        self,
        operator: BCOOLinearOperator | BCSRLinearOperator,
    ) -> None:
        """COO arrays are read from a sparse operator.

        `extract_coo_arrays` returns the rows, the columns, the values and the shape of
        a `BCOOLinearOperator` and of a `BCSRLinearOperator`. The index arrays have the
        dtype int32. The arrays describe the same matrix for both formats.
        """
        coo: COOArrays
        coo, shape = extract_coo_arrays(operator)
        rows, columns, values = coo
        assert shape == (4, 4)
        assert rows.dtype == jnp.int32
        assert columns.dtype == jnp.int32
        dense = np.zeros(shape)
        dense[np.asarray(rows), np.asarray(columns)] = np.asarray(values)
        np.testing.assert_array_equal(dense, SQUARE_MATRIX)

    def test_gradient_stops_at_the_csr_values(
        self,
    ) -> None:
        """The CSR values have no gradient.

        The gradient of the sum of the values that `extract_csr_arrays` returns is zero
        for each entry of the data. The native factorization has no differentiation
        rule, so the gradient stops at the values.
        """
        plain = BCSR.fromdense(SQUARE_MATRIX)

        def sum_values(data: jax.Array) -> jax.Array:
            matrix = BCSR((data, plain.indices, plain.indptr), shape=plain.shape)
            return jnp.sum(extract_csr_arrays(matrix)[2])

        gradient = jax.grad(sum_values)(plain.data)
        np.testing.assert_array_equal(gradient, np.zeros_like(plain.data))


class TestSorting:
    """`sort_to_bcsr` sorts the indices of a sparse matrix.

    An unsorted matrix is sorted with a `PerformanceWarning`, unless a tag says that it
    is sorted.
    """

    def test_sorted_bcoo_is_converted_without_a_warning(
        self,
    ) -> None:
        """A sorted `BCOO` is converted without a warning.

        `sort_to_bcsr` converts the operator of a sorted `BCOO` to a `BCSR` that has the
        same dense matrix. The call emits no warning.
        """
        operator = BCOOLinearOperator(BCOO.fromdense(SQUARE_MATRIX))
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            matrix = sort_to_bcsr(operator, "Solver")
        np.testing.assert_array_equal(matrix.todense(), SQUARE_MATRIX)

    def test_sorted_bcsr_is_returned_as_it_is(
        self,
    ) -> None:
        """A sorted `BCSR` is returned unchanged.

        `sort_to_bcsr` returns the same object for a `BCSR` that has `indices_sorted`
        set to true.
        """
        plain = BCSR.fromdense(SQUARE_MATRIX)
        matrix = BCSR(
            (plain.data, plain.indices, plain.indptr),
            shape=plain.shape,
            indices_sorted=True,
        )
        assert sort_to_bcsr(BCSRLinearOperator(matrix), "Solver") is matrix

    def test_sorted_matrix_emits_no_warning(self) -> None:
        """A sorted matrix emits no sort warning.

        `warn_if_unsorted` emits no warning for a `BCSR` matrix that has
        `indices_sorted` set to true.
        """
        plain = BCSR.fromdense(SQUARE_MATRIX)
        matrix = BCSR(
            (plain.data, plain.indices, plain.indptr),
            shape=plain.shape,
            indices_sorted=True,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            _sparse_formats.warn_if_unsorted(matrix, "Solver")

    def test_unsorted_matrix_is_sorted_with_a_warning(
        self,
    ) -> None:
        """An unsorted matrix is sorted with a warning.

        `sort_to_bcsr` sorts an unsorted `BCOO` to a `BCSR` and emits a
        `PerformanceWarning`. The `BCSR` from `fromdense` is not marked as sorted, so
        the call emits the warning for it as well. The warning names the solver, because
        the solver is the code that pays for the sort.
        """
        operator = BCOOLinearOperator(create_unsorted_bcoo())
        with pytest.warns(PerformanceWarning, match="`MySolver` received a `BCOO`"):
            matrix = sort_to_bcsr(operator, "MySolver")
        np.testing.assert_array_equal(matrix.todense(), SQUARE_MATRIX)
        unsorted_bcsr = BCSRLinearOperator(BCSR.fromdense(SQUARE_MATRIX))
        with pytest.warns(PerformanceWarning, match="`MySolver` received a `BCSR`"):
            sort_to_bcsr(unsorted_bcsr, "MySolver")

    def test_sorted_tag_suppresses_the_warning(
        self,
    ) -> None:
        """A sorted tag suppresses the sort warning.

        An operator with the `sparse_indices_sorted` tag is not checked for a sort, even
        when its indices are in reverse order. The tag asserts the order, so
        `sort_to_bcsr` emits no warning.
        """
        operator = BCOOLinearOperator(create_unsorted_bcoo(), sparse_indices_sorted)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            sort_to_bcsr(operator, "Solver")

    def test_performance_warning_can_be_an_error(
        self,
    ) -> None:
        """A `PerformanceWarning` can be turned into an error.

        `PerformanceWarning` is a subclass of `UserWarning`. A warning filter with the
        action `error` makes `sort_to_bcsr` raise it for an unsorted operator. A caller
        can use this filter to find the operators that a solver sorts at each solve.
        """
        assert issubclass(PerformanceWarning, UserWarning)
        operator = BCOOLinearOperator(create_unsorted_bcoo())
        with warnings.catch_warnings():
            warnings.simplefilter("error", PerformanceWarning)
            with pytest.raises(PerformanceWarning):
                sort_to_bcsr(operator, "Solver")


class TestConversions:
    """Sparse formats convert to CSR arrays.

    A sparsity pattern, a transpose and an upper triangle convert to CSR arrays.
    """

    def test_matrix_pattern_is_converted_to_csr_with_its_values(
        self,
    ) -> None:
        """A matrix is converted to CSR arrays with its values.

        `convert_sparsity_pattern_to_csr` returns the CSR arrays and the shape of a
        `BCOO` matrix. The values are the values of the matrix. The arrays equal the
        arrays of the reference matrix from `scipy.sparse.csr_matrix`, which has sorted
        columns in each row.
        """
        (indptr, indices, values), shape = convert_sparsity_pattern_to_csr(
            BCOO.fromdense(SQUARE_MATRIX), "Solver"
        )
        reference = scipy.sparse.csr_matrix(np.asarray(SQUARE_MATRIX))
        assert shape == (4, 4)
        np.testing.assert_array_equal(indptr, reference.indptr)
        np.testing.assert_array_equal(indices, reference.indices)
        np.testing.assert_array_equal(values, reference.data)

    def test_pattern_without_values_is_converted_to_ones(
        self, enable_x64: None
    ) -> None:
        """A pattern without values is converted with ones.

        `convert_sparsity_pattern_to_csr` gives the value one to each entry of a
        `ContentSparsityPatternTag`. The values have the dtype float64, so a symbolic
        analysis can use them.
        """
        tag = create_sparsity_pattern_tag(BCOO.fromdense(SQUARE_MATRIX))
        assert isinstance(tag, ContentSparsityPatternTag)
        (_, _, values), shape = convert_sparsity_pattern_to_csr(tag, "Solver")
        assert shape == (4, 4)
        assert values.dtype == jnp.float64
        np.testing.assert_array_equal(values, np.ones(tag.indices.shape[0]))

    def test_bcsr_is_transposed_with_sorted_indices(
        self,
    ) -> None:
        """A transposed `BCSR` has sorted indices.

        `transpose_bcsr` returns the transposed matrix with `indices_sorted` set to
        true. JAX has no transpose for a `BCSR`, and the flag lets a solver skip the
        sort.
        """
        transposed = transpose_bcsr(BCSR.fromdense(SQUARE_MATRIX))
        assert transposed.indices_sorted
        np.testing.assert_array_equal(transposed.todense(), SQUARE_MATRIX.T)

    @pytest.mark.parametrize(
        "dense",
        [SQUARE_MATRIX, SQUARE_MATRIX.at[1, 1].set(0.0)],
        ids=["full_diagonal", "zero_diagonal_entry"],
    )
    def test_upper_triangle_is_gathered_from_csr_arrays(self, dense: jax.Array) -> None:
        """The upper triangle is gathered from CSR arrays.

        `gather_upper_triangle` returns the CSR arrays of the upper triangle of a sorted
        CSR matrix. The test checks a matrix with a full diagonal and a matrix that
        lacks one diagonal entry in the pattern. The result equals `numpy.triu` of the
        dense matrix, so the missing diagonal entry is stored as a zero.
        """
        matrix = BCOO.fromdense(dense, nse=int(jnp.count_nonzero(dense)))
        tag = create_sparsity_pattern_tag(matrix)
        assert isinstance(tag, ContentSparsityPatternTag)
        selection = select_upper_triangle(tag)
        csr, _ = convert_sparsity_pattern_to_csr(matrix, "Solver")
        indptr, indices, values = gather_upper_triangle(csr, selection)
        upper = scipy.sparse.csr_matrix(
            (np.asarray(values), np.asarray(indices), np.asarray(indptr)), shape=(4, 4)
        )
        np.testing.assert_array_equal(upper.toarray(), np.triu(np.asarray(dense)))
