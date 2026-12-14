"""Contains the checks that verify the platform on which JAX runs a computation.

The native solver libraries run on one platform each. KLU and Pardiso run only on CPU,
and cuDSS runs only on a CUDA GPU. The checks do not depend on a solver, so they are in
this module, which the solvers and the automatic solver selection both import.
"""

from functools import lru_cache
from typing import Literal, TypeVar

import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, PyTree

__all__ = ["ensure_device_platform", "is_cuda_backend_available"]

_ArgumentsT = TypeVar("_ArgumentsT", bound=PyTree[Array])


def ensure_device_platform(
    args: _ArgumentsT, platform: Literal["cpu", "cuda"], message: str
) -> _ArgumentsT:
    """Return `args` unchanged, and raise with `message` if they are not on `platform`.

    The check runs when the computation runs, through `jax.lax.platform_dependent` and
    `equinox.error_if`, so it also applies under `jax.jit`.
    """
    on_platform = jax.lax.platform_dependent(
        args,
        default=lambda _: jnp.bool_(False),
        **{platform: lambda _: jnp.bool_(True)},
    )
    return eqx.error_if(args, ~on_platform, message)


@lru_cache(maxsize=1)
def is_cuda_backend_available() -> bool:
    """Return whether JAX has a CUDA device.

    The result is cached, because the JAX backends do not change in a process.
    """
    try:
        return bool(jax.devices("cuda"))
    except RuntimeError:
        return False
