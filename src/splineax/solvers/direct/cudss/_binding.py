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


def import_spineax_cudss() -> ModuleType:
    # Lazy import: deferred until a CuDSS solve actually runs, so importing splineax, or
    # even constructing a `CuDSS` instance, never touches CUDA unless the solver is
    # actually used (mirrors `_klu.py`'s `import_klujax()`).
    from spineax import cudss

    return cudss


def release_unless_traced(cudss: ModuleType, token: "FactorToken") -> bool:
    """Release `token` eagerly, unless its id is still a tracer (running under jit).

    Returns whether the release ran. `spineax.cudss.release` calls `jax.device_get` on
    the token id, so it can only run eagerly, never traced (there is no traced release
    primitive for cuDSS, unlike klujax's/Pardiso's native handles). Skipping the release
    under jit is safe: the cache bounds memory on its own, evicting old factorizations as
    needed and transparently rebuilding one that is still referenced but was evicted
    (`spineax.cudss.rebuild_count()` counts this). A skipped release is therefore only
    ever a missed optimization: correct but slower, never wrong.
    """
    if isinstance(token.id, jax.core.Tracer):
        return False
    cudss.release(token)
    return True
