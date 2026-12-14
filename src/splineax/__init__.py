"""Sparse linear solvers and sparse linear operators for JAX and Lineax.

This package contains the public API. The code is in four private packages, and this
package re-exports their public names.

`_operators` contains Lineax operators for the BCOO and BCSR formats of
`jax.experimental.sparse`, and the sparsity pattern tags that give another operator a
sparse structure. `_solvers` contains `linear_solve` and the splineax solvers. The
direct solvers call sparse solver libraries, and `HybridDirectIterative` combines a
direct solver with an iterative solver. `_transform` contains `thread_solver_state`,
which adds a solver state to existing Lineax code. `_profiling` contains `SolveProfile`,
which records the operations that the solvers perform.

Each private package re-exports the names that the other packages import. The module
`solvers` contains the option enums of `CuDSS` and `Spsolve`, which this package does
not export.
"""

# `import splineax` also imports this module, so that `splineax.solvers.CuDSSReordering`
# works without a separate import.
from . import solvers as solvers
from ._operators import (
    BCOOLinearOperator as BCOOLinearOperator,
)
from ._operators import (
    BCSRLinearOperator as BCSRLinearOperator,
)
from ._operators import (
    JacobianDirection as JacobianDirection,
)
from ._operators import (
    create_sparsity_coloring_tag as create_sparsity_coloring_tag,
)
from ._operators import (
    create_sparsity_pattern_tag as create_sparsity_pattern_tag,
)
from ._operators import (
    find_sparsity_pattern_tag as find_sparsity_pattern_tag,
)
from ._operators import (
    materialise_as_bcoo as materialise_as_bcoo,
)
from ._operators import (
    sparse_indices_sorted as sparse_indices_sorted,
)
from ._profiling import (
    ProfileRecord as ProfileRecord,
)
from ._profiling import (
    SolveProfile as SolveProfile,
)
from ._profiling import (
    create_solve_profile as create_solve_profile,
)
from ._profiling import (
    profile_solves as profile_solves,
)
from ._solvers import (
    KLU as KLU,
)
from ._solvers import (
    AutoSparseLinearSolver as AutoSparseLinearSolver,
)
from ._solvers import (
    BiCGStabOptions as BiCGStabOptions,
)
from ._solvers import (
    CGOptions as CGOptions,
)
from ._solvers import (
    CuDSS as CuDSS,
)
from ._solvers import (
    FactorizationReuseOptions as FactorizationReuseOptions,
)
from ._solvers import (
    GMRESOptions as GMRESOptions,
)
from ._solvers import (
    HybridDirectIterative as HybridDirectIterative,
)
from ._solvers import (
    HybridSettings as HybridSettings,
)
from ._solvers import (
    HybridState as HybridState,
)
from ._solvers import (
    IterativeOptions as IterativeOptions,
)
from ._solvers import (
    IterativeRefinement as IterativeRefinement,
)
from ._solvers import (
    IterativeRefinementSettings as IterativeRefinementSettings,
)
from ._solvers import (
    NotReported as NotReported,
)
from ._solvers import (
    Pardiso as Pardiso,
)
from ._solvers import (
    PerformanceWarning as PerformanceWarning,
)
from ._solvers import (
    Richardson as Richardson,
)
from ._solvers import (
    RichardsonOptions as RichardsonOptions,
)
from ._solvers import (
    SolutionTrackingSolverState as SolutionTrackingSolverState,
)
from ._solvers import (
    SolverDiagnostics as SolverDiagnostics,
)
from ._solvers import (
    SparseLinearSolver as SparseLinearSolver,
)
from ._solvers import (
    Spsolve as Spsolve,
)
from ._solvers import (
    StatefulSolver as StatefulSolver,
)
from ._solvers import (
    SupportedIterativeOptions as SupportedIterativeOptions,
)
from ._solvers import (
    SymbolicAnalysisOnly as SymbolicAnalysisOnly,
)
from ._solvers import (
    linear_solve as linear_solve,
)
from ._transform import (
    thread_solver_state as thread_solver_state,
)

__all__ = [
    "linear_solve",
    "thread_solver_state",
    "AutoSparseLinearSolver",
    "KLU",
    "Pardiso",
    "Spsolve",
    "CuDSS",
    "HybridDirectIterative",
    "HybridSettings",
    "HybridState",
    "FactorizationReuseOptions",
    "IterativeRefinement",
    "IterativeRefinementSettings",
    "Richardson",
    "IterativeOptions",
    "RichardsonOptions",
    "GMRESOptions",
    "CGOptions",
    "BiCGStabOptions",
    "SupportedIterativeOptions",
    "StatefulSolver",
    "SparseLinearSolver",
    "SolutionTrackingSolverState",
    "SolverDiagnostics",
    "NotReported",
    "SymbolicAnalysisOnly",
    "PerformanceWarning",
    "BCOOLinearOperator",
    "BCSRLinearOperator",
    "materialise_as_bcoo",
    "create_sparsity_pattern_tag",
    "create_sparsity_coloring_tag",
    "find_sparsity_pattern_tag",
    "sparse_indices_sorted",
    "JacobianDirection",
    "SolveProfile",
    "ProfileRecord",
    "create_solve_profile",
    "profile_solves",
    "solvers",
]
