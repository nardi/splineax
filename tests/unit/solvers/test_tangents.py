"""Tests for the symbolic-zero helpers in `splineax.solvers._tangents`."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax._src.ad_util import SymbolicZero  # noqa: PLC2701

from splineax.solvers._tangents import check_zero_tangent, create_zero_tangent_array


def test_check_zero_tangent_raises_for_a_nonzero_tangent() -> None:
    """`check_zero_tangent` raises `ValueError` that names the argument with a tangent."""
    with pytest.raises(ValueError, match="`state`"):
        check_zero_tangent(jnp.ones(2), "state")


def test_create_zero_tangent_array_uses_float0_for_integer_primals() -> None:
    """`create_zero_tangent_array` returns a NumPy `float0` array for an integer
    primal."""
    zero = SymbolicZero(jax.typeof(jnp.arange(3)).to_tangent_aval())
    tangent = create_zero_tangent_array(zero)
    assert isinstance(tangent, np.ndarray)
    assert tangent.dtype == jax.dtypes.float0
    assert tangent.shape == (3,)
