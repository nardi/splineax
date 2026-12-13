"""Demonstrations for `splineax._dtypes`."""

import jax.numpy as jnp
import numpy as np
import pytest

from splineax._dtypes import is_complex_dtype


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128, jnp.complex64])
def test_is_complex_dtype_accepts_complex_dtypes(dtype: type[np.generic]) -> None:
    """`is_complex_dtype` accepts complex dtypes.

    `is_complex_dtype` returns true for a complex floating point dtype. The test passes
    `numpy.complex64`, `numpy.complex128` and `jax.numpy.complex64`.
    """
    assert is_complex_dtype(dtype)


@pytest.mark.parametrize(
    "dtype", [np.float32, np.float64, np.int32, np.bool_, jnp.bfloat16]
)
def test_is_complex_dtype_rejects_real_dtypes(dtype: type[np.generic]) -> None:
    """`is_complex_dtype` rejects real dtypes.

    `is_complex_dtype` returns false for a real, integer or boolean dtype. The test
    passes `numpy.float32`, `numpy.float64`, `numpy.int32`, `numpy.bool_` and
    `jax.numpy.bfloat16`.
    """
    assert not is_complex_dtype(dtype)


def test_is_complex_dtype_accepts_a_dtype_instance() -> None:
    """`is_complex_dtype` accepts dtype instances.

    `is_complex_dtype` accepts a `numpy.dtype` object as well as a scalar type. It
    returns true for the dtype `complex64` and false for the dtype `float64`.
    """
    assert is_complex_dtype(np.dtype(np.complex64))
    assert not is_complex_dtype(np.dtype(np.float64))
