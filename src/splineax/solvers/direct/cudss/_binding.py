"""The lazy import of the optional `spineax.cudss` binding and its release call.

The binding calls `jax.devices()` and loads the CUDA extension when it is imported, so
the import is deferred until a solve runs. The state and the solver modules both call
the binding, so these functions are in a module that neither of them owns.
"""

import importlib.util
from types import ModuleType
from typing import TYPE_CHECKING

import jax.core

if TYPE_CHECKING:
    from spineax.cudss import FactorToken


def is_cudss_available() -> bool:
    """Return whether the optional cuDSS binding can be imported, without the import.

    `importlib.util.find_spec` imports only the top-level `spineax` package and not its
    `cudss` submodule. The `cudss` submodule calls `jax.devices()` and loads the CUDA
    extension when it is imported, so that import waits until a solve runs.

    `find_spec` returns None for a missing submodule. If `spineax` itself is not
    installed, `find_spec` raises `ModuleNotFoundError`, and the function returns False.
    """
    try:
        return importlib.util.find_spec("spineax.cudss") is not None
    except ModuleNotFoundError:
        return False


def import_spineax_cudss() -> ModuleType:
    # The import waits until a `CuDSS` solve runs. Thus an import of splineax or a new
    # `CuDSS` instance does not load CUDA.
    from spineax import cudss

    return cudss


def release_unless_traced(cudss: ModuleType, token: "FactorToken") -> bool:
    """Release `token` eagerly, unless its id is a tracer under `jax.jit`.

    Returns whether the release ran. `spineax.cudss.release` calls `jax.device_get` on
    the token id, so it cannot run in a traced function. cuDSS has no traced release
    primitive, unlike the handles of klujax and Pardiso. A skipped release does not
    give wrong results. The cache has a size limit and removes old factorizations. If a
    solve needs a factorization that was removed, cuDSS computes it again, which
    `spineax.cudss.rebuild_count()` counts.
    """
    if isinstance(token.id, jax.core.Tracer):
        return False
    cudss.release(token)
    return True
