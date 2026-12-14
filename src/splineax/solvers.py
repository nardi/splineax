"""Contains the options of the `CuDSS` and `Spsolve` solvers.

The top-level package `splineax` does not export these option enums, so they are only in
this module.
"""

from splineax._solvers import CuDSSMatrixType as CuDSSMatrixType
from splineax._solvers import CuDSSMemory as CuDSSMemory
from splineax._solvers import CuDSSReordering as CuDSSReordering
from splineax._solvers import SpsolveReordering as SpsolveReordering

__all__ = [
    "CuDSSMatrixType",
    "CuDSSMemory",
    "CuDSSReordering",
    "SpsolveReordering",
]
