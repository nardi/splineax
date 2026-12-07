"""The lazy import of the optional `spineax.cudss` binding.

The binding calls `jax.devices()` and loads the CUDA extension when it is imported, so
the import is deferred until a solve runs. The state and the solver modules both call
the binding, so these functions are in a module that neither of them owns.
"""

import importlib.util
from types import ModuleType


def is_cudss_available() -> bool:
    """Whether the optional cuDSS binding is importable, without importing it.

    Checked with `importlib.util.find_spec` (no execution), which only imports the
    binding's lightweight top-level package, not its `cudss` submodule: that
    submodule's real import calls `jax.devices()` and dlopens the CUDA extension, and
    must stay deferred until a solve actually runs (mirrors `_pardiso.py`'s
    `is_pardiso_available`).

    `find_spec` on a dotted name only returns `None` for a missing submodule. If the
    top-level package itself isn't installed at all (the common case here, since the
    binding is an optional dependency), it raises `ModuleNotFoundError` instead, which
    is caught here alongside the "not installed" case it otherwise signals.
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
