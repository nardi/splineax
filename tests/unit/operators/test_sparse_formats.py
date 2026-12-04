"""Tests for the sparse format conversions in `splineax.operators._sparse_formats`."""

import warnings

import jax.numpy as jnp
import numpy as np
from jax.experimental.sparse import BCOO, BCSR

import splineax as splx
from splineax.operators._sparse_formats import (
    convert_sparsity_pattern_to_csr,
    warn_if_unsorted,
)
from splineax.operators._sparsity_pattern_tags import ContentSparsityPatternTag
from tests.unit.operators.conftest import SQUARE_MATRIX


def test_sorted_matrix_emits_no_warning() -> None:
    """`warn_if_unsorted` emits no warning for a `BCSR` flagged `indices_sorted`."""
    plain = BCSR.fromdense(SQUARE_MATRIX)
    matrix = BCSR(
        (plain.data, plain.indices, plain.indptr),
        shape=plain.shape,
        indices_sorted=True,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        warn_if_unsorted(matrix, "Solver")


def test_pattern_without_values_gets_unit_values(enable_x64: None) -> None:
    """A sparsity pattern without values converts to CSR arrays with float64 ones as
    the values."""
    tag = splx.create_sparsity_pattern_tag(BCOO.fromdense(SQUARE_MATRIX))
    assert isinstance(tag, ContentSparsityPatternTag)
    (_, _, values), shape = convert_sparsity_pattern_to_csr(tag, "Solver")
    assert values.dtype == jnp.float64
    np.testing.assert_array_equal(values, np.ones(tag.indices.shape[0]))
    assert shape == SQUARE_MATRIX.shape
