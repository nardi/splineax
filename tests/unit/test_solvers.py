"""Demonstrations for the solver options in `splineax.solvers`."""

import splineax
from splineax.solvers import (
    CuDSSMatrixType,
    CuDSSMemory,
    CuDSSReordering,
    SpsolveReordering,
)


def test_solver_options_are_only_in_the_solvers_module() -> None:
    """The solver options are not in the top-level package.

    The module `splineax.solvers` contains `CuDSSMatrixType`, `CuDSSMemory`,
    `CuDSSReordering` and `SpsolveReordering`. The package `splineax` does not export
    any of them.
    """
    options = [CuDSSMatrixType, CuDSSMemory, CuDSSReordering, SpsolveReordering]
    assert not any(hasattr(splineax, option.__name__) for option in options)
