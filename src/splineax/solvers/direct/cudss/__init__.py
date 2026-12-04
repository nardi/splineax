"""The `CuDSS` solver, which wraps the NVIDIA cuDSS library through `spineax.cudss`.

cuDSS runs only on a CUDA GPU, and `spineax` is an optional dependency. The solver has
more parts than the other direct solvers, so its options, the execution order of its
phases, its state and the solver class are in separate modules.
"""

from ._options import CuDSSMatrixType as CuDSSMatrixType
from ._options import CuDSSMemory as CuDSSMemory
from ._options import CuDSSReordering as CuDSSReordering
from ._solver import CuDSS as CuDSS
