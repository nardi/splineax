"""Tests for the residual checks in `splineax.solvers.iterative._residual`."""

from __future__ import annotations

import numpy as np
import pytest

import splineax as splx
from splineax import (
    HybridDirectIterative,
)
from tests.unit.solvers.conftest import (
    create_perturbed_operators,
)


@pytest.mark.cpu_only
def test_mismatched_vector_structure_raises(direct: splx.SparseLinearSolver) -> None:
    """A vector of the wrong size is rejected before any solve, as in `lineax`."""
    operators, _ = create_perturbed_operators([0.0, 1e-3])
    solver = HybridDirectIterative(direct)
    state = solver.init(operators[0], {})

    with pytest.raises(ValueError, match="structures do not match"):
        solver.update_and_compute(state, operators[1], np.ones(3), {})
    state.release()
