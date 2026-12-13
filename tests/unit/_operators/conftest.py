"""Reference matrices and functions for the tests of `splineax._operators`."""

import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental.sparse import BCOO


def banded_function(point: jax.Array, args: None) -> jax.Array:
    """A nonlinear function with a tridiagonal Jacobian."""
    del args
    return point**2 + 0.5 * jnp.roll(point, 1) * point + jnp.roll(point, -1)


def create_banded_pattern(size: int) -> BCOO:
    """The tridiagonal pattern of `banded_function`, with periodic corners."""
    dense = np.eye(size) + np.eye(size, k=1) + np.eye(size, k=-1)
    dense[0, -1] = dense[-1, 0] = 1.0
    return BCOO.fromdense(jnp.asarray(dense))


# A wide matrix, so the transposed tag also has a different shape.
WIDE_MATRIX = jnp.array([[1.0, 0.0, 2.0], [0.0, 3.0, 0.0]])


# A non-symmetric square matrix, so the transposed pattern differs from the original.
SQUARE_MATRIX = jnp.array(
    [
        [1.0, 2.0, 0.0, 7.0],
        [3.0, 4.0, 5.0, 0.0],
        [0.0, 6.0, 8.0, 9.0],
        [0.0, 0.0, 1.0, 2.0],
    ]
)
