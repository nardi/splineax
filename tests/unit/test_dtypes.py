"""Tests for the dtype predicate in `splineax._dtypes`."""

import jax.numpy as jnp
import numpy as np
import pytest

from splineax._dtypes import is_complex_dtype


@pytest.mark.parametrize(
    "dtype", [np.complex64, np.complex128, jnp.complex64, np.dtype("complex128")]
)
def test_is_complex_dtype_accepts_complex_dtypes(dtype: np.dtype) -> None:
    """`is_complex_dtype` is true for the complex dtypes of NumPy and JAX, as a scalar type
    and as a `numpy.dtype`."""
    assert is_complex_dtype(dtype)


@pytest.mark.parametrize(
    "dtype", [np.float32, np.float64, jnp.int32, np.dtype("bool"), jnp.bfloat16]
)
def test_is_complex_dtype_rejects_real_dtypes(dtype: np.dtype) -> None:
    """`is_complex_dtype` is false for real floating point, integer and boolean dtypes."""
    assert not is_complex_dtype(dtype)
