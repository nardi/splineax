"""A predicate on JAX and NumPy dtypes that the operators and the solvers share.

The sparse operators read it for their symmetry checks, and the direct solvers read it
for their dtype policies. It is not in `operators/` or `solvers/` because both import
it.
"""

import jax.numpy as jnp
import numpy as np


def is_complex_dtype(dtype: np.dtype | type[np.generic]) -> bool:
    """Return whether `dtype` is a complex floating point dtype."""
    return bool(jnp.issubdtype(dtype, jnp.complexfloating))
