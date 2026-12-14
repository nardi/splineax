"""Contains the `CuDSS` solver, which calls the NVIDIA cuDSS library through
`spineax.cudss`.

cuDSS runs only on a CUDA GPU, and `spineax` is an optional dependency. The solver has
more code than the other direct solvers, so its options, the order in which its
phases run, its solver state and the solver class are in separate modules.
"""

from ._binding import is_cudss_available as is_cudss_available
from ._options import CuDSSMatrixType as CuDSSMatrixType
from ._options import CuDSSMemory as CuDSSMemory
from ._options import CuDSSReordering as CuDSSReordering
from ._solver import CuDSS as CuDSS
from ._state import CuDSSState as CuDSSState

__all__ = [
    "is_cudss_available",
    "CuDSSMatrixType",
    "CuDSSMemory",
    "CuDSSReordering",
    "CuDSS",
    "CuDSSState",
]
