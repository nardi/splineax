"""Demonstrations for `splineax._dtypes`."""

import jax.numpy as jnp
import numpy as np
import pytest

from splineax._dtypes import is_complex_dtype


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128, jnp.complex64])
def test_is_complex_dtype_accepts_complex_dtypes(dtype: type[np.generic]) -> None:
    """`is_complex_dtype` returns true for a complex floating point dtype."""
    assert is_complex_dtype(dtype)


@pytest.mark.parametrize(
    "dtype", [np.float32, np.float64, np.int32, np.bool_, jnp.bfloat16]
)
def test_is_complex_dtype_rejects_real_dtypes(dtype: type[np.generic]) -> None:
    """`is_complex_dtype` returns false for a real, integer or boolean dtype."""
    assert not is_complex_dtype(dtype)


def test_is_complex_dtype_accepts_a_dtype_instance() -> None:
    """`is_complex_dtype` accepts a `numpy.dtype` object as well as a scalar type."""
    assert is_complex_dtype(np.dtype(np.complex64))
    assert not is_complex_dtype(np.dtype(np.float64))
