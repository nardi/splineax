"""Checks of the platform on which JAX runs a computation.

The native solver libraries run on one platform each. KLU and Pardiso run only on CPU,
and cuDSS runs only on a CUDA GPU. The checks here do not depend on a solver, so the
solvers and the automatic solver selection share them.
"""

from functools import lru_cache
from typing import Literal, TypeVar

import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, PyTree

_ArgumentsT = TypeVar("_ArgumentsT", bound=PyTree[Array])


def ensure_device_platform(
    args: _ArgumentsT, platform: Literal["cpu", "cuda"], message: str
) -> _ArgumentsT:
    """Return `args` unchanged, and raise with `message` if they are not on `platform`.

    The check runs when the computation runs, through `jax.lax.platform_dependent` and
    `equinox.error_if`, so it also applies under `jax.jit`. The `"cuda"` platform does not
    include ROCm, which `jax.default_backend()` also reports as `"gpu"`.
    """
    on_platform = jax.lax.platform_dependent(
        args,
        default=lambda _: jnp.bool_(False),
        **{platform: lambda _: jnp.bool_(True)},
    )
    return eqx.error_if(args, ~on_platform, message)


@lru_cache(maxsize=1)
def is_cuda_backend_available() -> bool:
    """Whether JAX has a CUDA device.

    A ROCm GPU or a CPU does not count. `jax.devices("cuda")` raises `RuntimeError` when
    JAX has no CUDA backend, and this returns False then. The result is cached, because
    the backends of JAX do not change in a process.
    """
    try:
        return bool(jax.devices("cuda"))
    except RuntimeError:
        return False
