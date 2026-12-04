"""Contains the splineax solvers, the protocols that define their stateful API and
`linear_solve`.

A splineax solver is a Lineax solver with a solver state that is kept between solves.
The solver `update` method adapts the state to a new operator, and keeps the symbolic
analysis or the factorization where the new operator allows it. `linear_solve` solves
with such a state and returns the updated state. The direct solvers are in the `direct`
subpackage, the iterative solvers are in `iterative` and `HybridDirectIterative` is in
`hybrid`. The package is private. It re-exports the names that `splineax`,
`splineax.solvers` and `splineax._transform` use.
"""

from splineax._operators import PerformanceWarning as PerformanceWarning
from splineax._operators import sparse_indices_sorted as sparse_indices_sorted

from ._auto import AutoSparseLinearSolver as AutoSparseLinearSolver
from ._diagnostics import NotReported as NotReported
from ._diagnostics import SolverDiagnostics as SolverDiagnostics
from ._linear_solve import linear_solve as linear_solve
from ._prepared_solve import solve_factorization as solve_factorization
from ._prepared_solve import solve_prepared_tangent as solve_prepared_tangent
from ._protocols import SolutionTrackingSolverState as SolutionTrackingSolverState
from ._protocols import SparseLinearSolver as SparseLinearSolver
from ._protocols import StatefulSolver as StatefulSolver
from ._protocols import TrackableState as TrackableState
from ._tangents import create_zero_tangent_array as create_zero_tangent_array
from .direct import KLU as KLU
from .direct import CuDSS as CuDSS
from .direct import CuDSSMatrixType as CuDSSMatrixType
from .direct import CuDSSMemory as CuDSSMemory
from .direct import CuDSSReordering as CuDSSReordering
from .direct import Pardiso as Pardiso
from .direct import Spsolve as Spsolve
from .direct import SpsolveReordering as SpsolveReordering
from .direct import SymbolicAnalysisOnly as SymbolicAnalysisOnly
from .hybrid import FactorizationReuseOptions as FactorizationReuseOptions
from .hybrid import HybridDirectIterative as HybridDirectIterative
from .hybrid import HybridSettings as HybridSettings
from .hybrid import HybridState as HybridState
from .hybrid import IterativeRefinement as IterativeRefinement
from .hybrid import IterativeRefinementSettings as IterativeRefinementSettings
from .iterative import BiCGStabOptions as BiCGStabOptions
from .iterative import CGOptions as CGOptions
from .iterative import GMRESOptions as GMRESOptions
from .iterative import IterativeOptions as IterativeOptions
from .iterative import Richardson as Richardson
from .iterative import RichardsonOptions as RichardsonOptions
from .iterative import SupportedIterativeOptions as SupportedIterativeOptions

__all__ = [
    "PerformanceWarning",
    "sparse_indices_sorted",
    "AutoSparseLinearSolver",
    "NotReported",
    "SolverDiagnostics",
    "linear_solve",
    "solve_factorization",
    "solve_prepared_tangent",
    "SolutionTrackingSolverState",
    "SparseLinearSolver",
    "StatefulSolver",
    "TrackableState",
    "create_zero_tangent_array",
    "KLU",
    "CuDSS",
    "CuDSSMatrixType",
    "CuDSSMemory",
    "CuDSSReordering",
    "Pardiso",
    "Spsolve",
    "SpsolveReordering",
    "SymbolicAnalysisOnly",
    "FactorizationReuseOptions",
    "HybridDirectIterative",
    "HybridSettings",
    "HybridState",
    "IterativeRefinement",
    "IterativeRefinementSettings",
    "BiCGStabOptions",
    "CGOptions",
    "GMRESOptions",
    "IterativeOptions",
    "Richardson",
    "RichardsonOptions",
    "SupportedIterativeOptions",
]
