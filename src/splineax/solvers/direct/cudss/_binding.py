"""The lazy import of the optional `spineax.cudss` binding.

The binding calls `jax.devices()` and loads the CUDA extension when it is imported, so
the import is deferred until a solve runs. The state and the solver modules both call
the binding, so these functions are in a module that neither of them owns.
"""

import importlib.util
from types import ModuleType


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


# The `fake_cudss` fixture of the tests replaces this function, so only a test run
# on a CUDA device imports the real binding.
def import_spineax_cudss() -> ModuleType:  # pragma: gpu only
    # The import waits until a `CuDSS` solve runs. Thus an import of splineax or a new
    # `CuDSS` instance does not load CUDA.
    from spineax import cudss

    return cudss
