"""Contains the public names of the splineax solvers below `splineax.solvers`.

The solvers are defined in the private package `splineax._solvers`. The top-level
package `splineax` re-exports the same names.
"""

import typing

from jax._src.deprecations import deprecation_getattr

from splineax._operators import create_sparsity_pattern_tag, find_sparsity_pattern_tag
from splineax._solvers import KLU as KLU
from splineax._solvers import AutoSparseLinearSolver as AutoSparseLinearSolver
from splineax._solvers import BiCGStabOptions as BiCGStabOptions
from splineax._solvers import CGOptions as CGOptions
from splineax._solvers import CuDSS as CuDSS
from splineax._solvers import CuDSSMatrixType as CuDSSMatrixType
from splineax._solvers import CuDSSMemory as CuDSSMemory
from splineax._solvers import CuDSSReordering as CuDSSReordering
from splineax._solvers import FactorizationReuseOptions as FactorizationReuseOptions
from splineax._solvers import GMRESOptions as GMRESOptions
from splineax._solvers import HybridDirectIterative as HybridDirectIterative
from splineax._solvers import HybridSettings as HybridSettings
from splineax._solvers import HybridState as HybridState
from splineax._solvers import IterativeOptions as IterativeOptions
from splineax._solvers import IterativeRefinement as IterativeRefinement
from splineax._solvers import IterativeRefinementSettings as IterativeRefinementSettings
from splineax._solvers import Pardiso as Pardiso
from splineax._solvers import PerformanceWarning as PerformanceWarning
from splineax._solvers import Richardson as Richardson
from splineax._solvers import RichardsonOptions as RichardsonOptions
from splineax._solvers import SolutionTrackingSolverState as SolutionTrackingSolverState
from splineax._solvers import SolverDiagnostics as SolverDiagnostics
from splineax._solvers import SparseLinearSolver as SparseLinearSolver
from splineax._solvers import Spsolve as Spsolve
from splineax._solvers import SpsolveReordering as SpsolveReordering
from splineax._solvers import StatefulSolver as StatefulSolver
from splineax._solvers import SupportedIterativeOptions as SupportedIterativeOptions
from splineax._solvers import linear_solve as linear_solve
from splineax._solvers import sparse_indices_sorted as sparse_indices_sorted

_deprecations = {
    "operator_pattern_tag": (
        "splineax.solvers.operator_pattern_tag is deprecated. "
        "Use splineax.operators.find_sparsity_pattern_tag.",
        find_sparsity_pattern_tag,
    ),
    "sparsity_pattern_tag": (
        "splineax.solvers.sparsity_pattern_tag is deprecated. "
        "Use splineax.operators.create_sparsity_pattern_tag.",
        create_sparsity_pattern_tag,
    ),
    "TrackingSolverState": (
        "splineax.solvers.TrackingSolverState is deprecated. "
        "Use splineax.solvers.SolutionTrackingSolverState.",
        SolutionTrackingSolverState,
    ),
    "ReuseOptions": (
        "splineax.solvers.ReuseOptions is deprecated. "
        "Use splineax.solvers.FactorizationReuseOptions.",
        FactorizationReuseOptions,
    ),
    "ReorderingScheme": (
        "splineax.solvers.ReorderingScheme is deprecated. "
        "Use splineax.solvers.SpsolveReordering.",
        SpsolveReordering,
    ),
}
"""The names that this module deprecates. Each name maps to a warning message and to the
object that the name refers to."""

__getattr__ = deprecation_getattr(__name__, _deprecations)

# The type checker does not read `__getattr__`, so it gets the deprecated names here.
if typing.TYPE_CHECKING:
    pass
