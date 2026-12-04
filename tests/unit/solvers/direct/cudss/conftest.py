"""Helpers for the tests of `splineax.solvers.direct.cudss`."""

from __future__ import annotations

import lineax as lx
import numpy as np

from splineax import CuDSS
from tests.unit.conftest import create_symmetric_operator


def create_cudss_state(
    dense: np.ndarray, tags: frozenset[object] = frozenset({lx.symmetric_tag})
):
    """Create a `CuDSS` state with diagnostics for a symmetric operator of `dense`."""
    return CuDSS(diagnostics=True).init(create_symmetric_operator(dense, tags=tags), {})
