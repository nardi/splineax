"""Tests for the import of `spineax.cudss` and the availability check of `CuDSS`."""

from __future__ import annotations

import equinox as eqx
import pytest

from splineax import CuDSS
from splineax._solvers.direct.cudss._binding import is_cudss_available

from .....fake_cudss import FakeCuDSS
from ....conftest import SQUARE_MATRIX, OperatorFactory


def test_cudss_available_survives_missing_parent_package(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The availability check survives a missing parent package.

    `is_cudss_available` returns `False` and does not raise if `spineax` is not
    installed. For a dotted name, `importlib.util.find_spec` raises
    `ModuleNotFoundError` if the parent package is missing. The test patches `find_spec`
    to raise this error, so the result is the same on a machine that has the binding
    installed.
    """

    def raise_module_not_found(name: str) -> None:
        raise ModuleNotFoundError(f"No module named {name!r}")

    monkeypatch.setattr(
        "splineax._solvers.direct.cudss._binding.importlib.util.find_spec",
        raise_module_not_found,
    )
    assert is_cudss_available() is False


def test_release_under_jit_is_skipped(
    make_operator: OperatorFactory, fake_cudss: FakeCuDSS
) -> None:
    """A `release` call under `jit` is skipped.

    A traced `release` cannot reach the eager-only `spineax.cudss.release`, so the cache
    keeps the entry until eviction. The fake records no release call after the traced
    `release` of a state from `CuDSS.init`. A later eager `release` of the state records
    one release call.
    """
    state = CuDSS().init(make_operator(SQUARE_MATRIX), {})
    eqx.filter_jit(lambda traced_state: traced_state.release())(state)
    assert not fake_cudss.release_calls
    state.release()
    assert len(fake_cudss.release_calls) == 1
