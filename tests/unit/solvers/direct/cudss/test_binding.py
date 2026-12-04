"""Tests for the import of `spineax.cudss` and the availability check of `CuDSS`."""

from __future__ import annotations

import equinox as eqx
import pytest

import splineax.solvers.direct.cudss._binding as _binding_module
from splineax import CuDSS
from splineax.solvers.direct.cudss._binding import is_cudss_available
from tests.fake_cudss import FakeCuDSS
from tests.unit.conftest import SQUARE_MATRIX, OperatorFactory


def test_cudss_available_survives_missing_parent_package(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`is_cudss_available` must return `False`, not raise, when `spineax` isn't installed
    at all, not just its `cudss` submodule. `importlib.util.find_spec` raises
    `ModuleNotFoundError` for a dotted name whose parent package is missing, which is the
    common case since the binding is an optional dependency.

    Forces that error rather than relying on the package being absent, so the check is the
    same on a machine that really does have the binding installed.
    """

    def raise_module_not_found(name: str) -> None:
        raise ModuleNotFoundError(f"No module named {name!r}")

    monkeypatch.setattr(
        _binding_module.importlib.util, "find_spec", raise_module_not_found
    )
    assert is_cudss_available() is False


def test_release_under_jit_is_skipped(
    make_operator: OperatorFactory, fake_cudss: FakeCuDSS
) -> None:
    """A traced `release` cannot reach the eager-only `spineax.cudss.release`, so it is
    skipped and the cache keeps the entry until eviction."""
    state = CuDSS().init(make_operator(SQUARE_MATRIX), {})
    eqx.filter_jit(lambda traced_state: traced_state.release())(state)
    assert not fake_cudss.release_calls
    state.release()
    assert len(fake_cudss.release_calls) == 1
