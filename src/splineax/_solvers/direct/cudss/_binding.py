"""Contains the functions that import the optional `spineax.cudss` module and check
that it is available.

`spineax.cudss` calls `jax.devices()` and loads the CUDA extension when it is imported,
so the import waits until a solve runs. `_state.py` and `_solver.py` both call
`spineax.cudss`, so these functions are in a separate module.
"""

import importlib.util
from types import ModuleType

__all__ = ["is_cudss_available"]


def is_cudss_available() -> bool:
    """Return whether `spineax.cudss` can be imported, without importing it.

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


# The `fake_cudss` fixture in the tests replaces this function, so only a test run
# on a CUDA device imports the real binding.
def import_spineax_cudss() -> ModuleType:  # pragma: gpu only
    # The import waits until a `CuDSS` solve runs. Thus neither `import splineax` nor a
    # new `CuDSS` instance loads CUDA.
    from spineax import cudss

    return cudss
