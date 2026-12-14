"""Contains `is_complex_dtype`, which the operators and the solvers both use.

The sparse operators use it for their symmetry checks, and the direct solvers use it for
their dtype policies. The module is separate from `operators` and `solvers`, because
both packages import it.
"""

import jax.numpy as jnp
import numpy as np

__all__ = ["is_complex_dtype"]


def is_complex_dtype(dtype: np.dtype | type[np.generic]) -> bool:
    """Return whether `dtype` is a complex floating point dtype."""
    return bool(jnp.issubdtype(dtype, jnp.complexfloating))
