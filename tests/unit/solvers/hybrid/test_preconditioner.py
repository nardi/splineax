"""Tests for `FactorizationInverse` in `splineax.solvers.hybrid._preconditioner`."""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental.sparse import BCOO

from splineax import KLU, BCOOLinearOperator
from splineax.solvers.hybrid._preconditioner import FactorizationInverse
from tests.unit.conftest import RIGHT_HAND_SIDE, SQUARE_MATRIX


@pytest.mark.cpu_only
def test_as_matrix_raises_not_implemented(enable_x64: None) -> None:
    """`as_matrix` of `FactorizationInverse` raises `NotImplementedError`, because only a
    matrix-vector product is available."""
    operator = BCOOLinearOperator(BCOO.fromdense(SQUARE_MATRIX))
    direct = KLU()
    state = direct.init(operator, {})
    inverse = FactorizationInverse(direct, state, {}, operator.in_structure(), False)
    with pytest.raises(NotImplementedError, match="matrix-vector product"):
        inverse.as_matrix()
    state.release()


@pytest.mark.cpu_only
def test_transpose_applies_the_inverse_of_the_transposed_matrix(
    enable_x64: None,
) -> None:
    """The transpose of `FactorizationInverse` applies the inverse of the transposed
    matrix."""
    operator = BCOOLinearOperator(BCOO.fromdense(SQUARE_MATRIX))
    direct = KLU()
    state = direct.init(operator, {})
    inverse = FactorizationInverse(direct, state, {}, operator.in_structure(), False)
    transposed = inverse.transpose()
    assert isinstance(transposed, FactorizationInverse)
    product = transposed.mv(RIGHT_HAND_SIDE)
    state.release()
    expected = np.linalg.solve(np.asarray(SQUARE_MATRIX).T, np.asarray(RIGHT_HAND_SIDE))
    assert jnp.allclose(product, expected, atol=1e-5)
