"""Contains the options of the `CuDSS` and `Spsolve` solvers, and the deprecated import
paths below `splineax.solvers`.

The top-level package `splineax` does not export the option enums, so they are only in this
module. Version 0.4.2 released the other names at this path. They are deprecated, and
version 0.5.0 will remove them. Use the top-level names instead, such as `splineax.KLU`.
"""

import typing

from splineax._jax_internals import deprecation_getattr
from splineax._operators import (
    create_sparsity_pattern_tag as _create_sparsity_pattern_tag,
)
from splineax._operators import find_sparsity_pattern_tag as _find_sparsity_pattern_tag
from splineax._operators import sparse_indices_sorted as _sparse_indices_sorted
from splineax._solvers import KLU as _KLU
from splineax._solvers import AutoSparseLinearSolver as _AutoSparseLinearSolver
from splineax._solvers import BiCGStabOptions as _BiCGStabOptions
from splineax._solvers import CGOptions as _CGOptions
from splineax._solvers import CuDSS as _CuDSS
from splineax._solvers import CuDSSMatrixType as CuDSSMatrixType
from splineax._solvers import CuDSSMemory as CuDSSMemory
from splineax._solvers import CuDSSReordering as CuDSSReordering
from splineax._solvers import FactorizationReuseOptions as _FactorizationReuseOptions
from splineax._solvers import GMRESOptions as _GMRESOptions
from splineax._solvers import HybridDirectIterative as _HybridDirectIterative
from splineax._solvers import HybridSettings as _HybridSettings
from splineax._solvers import HybridState as _HybridState
from splineax._solvers import IterativeOptions as _IterativeOptions
from splineax._solvers import IterativeRefinement as _IterativeRefinement
from splineax._solvers import (
    IterativeRefinementSettings as _IterativeRefinementSettings,
)
from splineax._solvers import Pardiso as _Pardiso
from splineax._solvers import PerformanceWarning as _PerformanceWarning
from splineax._solvers import Richardson as _Richardson
from splineax._solvers import RichardsonOptions as _RichardsonOptions
from splineax._solvers import (
    SolutionTrackingSolverState as _SolutionTrackingSolverState,
)
from splineax._solvers import SolverDiagnostics as _SolverDiagnostics
from splineax._solvers import SparseLinearSolver as _SparseLinearSolver
from splineax._solvers import Spsolve as _Spsolve
from splineax._solvers import SpsolveReordering as SpsolveReordering
from splineax._solvers import StatefulSolver as _StatefulSolver
from splineax._solvers import SupportedIterativeOptions as _SupportedIterativeOptions
from splineax._solvers import linear_solve as _linear_solve

__all__ = ["CuDSSMatrixType", "CuDSSMemory", "CuDSSReordering", "SpsolveReordering"]

_deprecations = {
    "AutoSparseLinearSolver": (
        "splineax.solvers.AutoSparseLinearSolver is deprecated. "
        "Use splineax.AutoSparseLinearSolver.",
        _AutoSparseLinearSolver,
    ),
    "BiCGStabOptions": (
        "splineax.solvers.BiCGStabOptions is deprecated. Use splineax.BiCGStabOptions.",
        _BiCGStabOptions,
    ),
    "CGOptions": (
        "splineax.solvers.CGOptions is deprecated. Use splineax.CGOptions.",
        _CGOptions,
    ),
    "CuDSS": (
        "splineax.solvers.CuDSS is deprecated. Use splineax.CuDSS.",
        _CuDSS,
    ),
    "GMRESOptions": (
        "splineax.solvers.GMRESOptions is deprecated. Use splineax.GMRESOptions.",
        _GMRESOptions,
    ),
    "HybridDirectIterative": (
        "splineax.solvers.HybridDirectIterative is deprecated. "
        "Use splineax.HybridDirectIterative.",
        _HybridDirectIterative,
    ),
    "HybridSettings": (
        "splineax.solvers.HybridSettings is deprecated. Use splineax.HybridSettings.",
        _HybridSettings,
    ),
    "HybridState": (
        "splineax.solvers.HybridState is deprecated. Use splineax.HybridState.",
        _HybridState,
    ),
    "IterativeOptions": (
        "splineax.solvers.IterativeOptions is deprecated. "
        "Use splineax.IterativeOptions.",
        _IterativeOptions,
    ),
    "IterativeRefinement": (
        "splineax.solvers.IterativeRefinement is deprecated. "
        "Use splineax.IterativeRefinement.",
        _IterativeRefinement,
    ),
    "IterativeRefinementSettings": (
        "splineax.solvers.IterativeRefinementSettings is deprecated. "
        "Use splineax.IterativeRefinementSettings.",
        _IterativeRefinementSettings,
    ),
    "KLU": (
        "splineax.solvers.KLU is deprecated. Use splineax.KLU.",
        _KLU,
    ),
    "Pardiso": (
        "splineax.solvers.Pardiso is deprecated. Use splineax.Pardiso.",
        _Pardiso,
    ),
    "PerformanceWarning": (
        "splineax.solvers.PerformanceWarning is deprecated. "
        "Use splineax.PerformanceWarning.",
        _PerformanceWarning,
    ),
    "Richardson": (
        "splineax.solvers.Richardson is deprecated. Use splineax.Richardson.",
        _Richardson,
    ),
    "RichardsonOptions": (
        "splineax.solvers.RichardsonOptions is deprecated. "
        "Use splineax.RichardsonOptions.",
        _RichardsonOptions,
    ),
    "SolverDiagnostics": (
        "splineax.solvers.SolverDiagnostics is deprecated. "
        "Use splineax.SolverDiagnostics.",
        _SolverDiagnostics,
    ),
    "SparseLinearSolver": (
        "splineax.solvers.SparseLinearSolver is deprecated. "
        "Use splineax.SparseLinearSolver.",
        _SparseLinearSolver,
    ),
    "Spsolve": (
        "splineax.solvers.Spsolve is deprecated. Use splineax.Spsolve.",
        _Spsolve,
    ),
    "StatefulSolver": (
        "splineax.solvers.StatefulSolver is deprecated. Use splineax.StatefulSolver.",
        _StatefulSolver,
    ),
    "SupportedIterativeOptions": (
        "splineax.solvers.SupportedIterativeOptions is deprecated. "
        "Use splineax.SupportedIterativeOptions.",
        _SupportedIterativeOptions,
    ),
    "linear_solve": (
        "splineax.solvers.linear_solve is deprecated. Use splineax.linear_solve.",
        _linear_solve,
    ),
    "sparse_indices_sorted": (
        "splineax.solvers.sparse_indices_sorted is deprecated. "
        "Use splineax.sparse_indices_sorted.",
        _sparse_indices_sorted,
    ),
    "sparsity_pattern_tag": (
        "splineax.solvers.sparsity_pattern_tag is deprecated. "
        "Use splineax.create_sparsity_pattern_tag.",
        _create_sparsity_pattern_tag,
    ),
    "operator_pattern_tag": (
        "splineax.solvers.operator_pattern_tag is deprecated. "
        "Use splineax.find_sparsity_pattern_tag.",
        _find_sparsity_pattern_tag,
    ),
    "TrackingSolverState": (
        "splineax.solvers.TrackingSolverState is deprecated. "
        "Use splineax.SolutionTrackingSolverState.",
        _SolutionTrackingSolverState,
    ),
    "ReuseOptions": (
        "splineax.solvers.ReuseOptions is deprecated. "
        "Use splineax.FactorizationReuseOptions.",
        _FactorizationReuseOptions,
    ),
    "ReorderingScheme": (
        "splineax.solvers.ReorderingScheme is deprecated. "
        "Use splineax.solvers.SpsolveReordering.",
        SpsolveReordering,
    ),
}
"""The deprecated names in this module. Each name maps to a warning message and to the
object that the name refers to."""

__getattr__ = deprecation_getattr(__name__, _deprecations)

# The type checker does not read `__getattr__`, so it gets the deprecated names here.
if typing.TYPE_CHECKING:
    from splineax._operators import create_sparsity_pattern_tag as sparsity_pattern_tag
    from splineax._operators import find_sparsity_pattern_tag as operator_pattern_tag
    from splineax._operators import sparse_indices_sorted as sparse_indices_sorted
    from splineax._solvers import KLU as KLU
    from splineax._solvers import AutoSparseLinearSolver as AutoSparseLinearSolver
    from splineax._solvers import BiCGStabOptions as BiCGStabOptions
    from splineax._solvers import CGOptions as CGOptions
    from splineax._solvers import CuDSS as CuDSS
    from splineax._solvers import FactorizationReuseOptions as ReuseOptions
    from splineax._solvers import GMRESOptions as GMRESOptions
    from splineax._solvers import HybridDirectIterative as HybridDirectIterative
    from splineax._solvers import HybridSettings as HybridSettings
    from splineax._solvers import HybridState as HybridState
    from splineax._solvers import IterativeOptions as IterativeOptions
    from splineax._solvers import IterativeRefinement as IterativeRefinement
    from splineax._solvers import (
        IterativeRefinementSettings as IterativeRefinementSettings,
    )
    from splineax._solvers import Pardiso as Pardiso
    from splineax._solvers import PerformanceWarning as PerformanceWarning
    from splineax._solvers import Richardson as Richardson
    from splineax._solvers import RichardsonOptions as RichardsonOptions
    from splineax._solvers import SolutionTrackingSolverState as TrackingSolverState
    from splineax._solvers import SolverDiagnostics as SolverDiagnostics
    from splineax._solvers import SparseLinearSolver as SparseLinearSolver
    from splineax._solvers import Spsolve as Spsolve
    from splineax._solvers import SpsolveReordering as ReorderingScheme
    from splineax._solvers import StatefulSolver as StatefulSolver
    from splineax._solvers import SupportedIterativeOptions as SupportedIterativeOptions
    from splineax._solvers import linear_solve as linear_solve
