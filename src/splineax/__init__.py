"""Sparse linear solvers and sparse linear operators for JAX and Lineax.

The splineax solvers have a state that contains a factorization. A later solve with a
matrix that has the same sparsity pattern can reuse the symbolic analysis or the
factorization in the state. The top-level namespace re-exports the public names of the
subpackages `solvers`, `operators`, `transform` and `profiling`.
"""

from .operators import (
    BCOOLinearOperator as BCOOLinearOperator,
)
from .operators import (
    BCSRLinearOperator as BCSRLinearOperator,
)
from .operators import (
    JacobianDirection as JacobianDirection,
)
from .operators import (
    create_sparsity_coloring_tag as create_sparsity_coloring_tag,
)
from .operators import (
    create_sparsity_pattern_tag as create_sparsity_pattern_tag,
)
from .operators import (
    find_sparsity_pattern_tag as find_sparsity_pattern_tag,
)
from .operators import (
    materialise_as_bcoo as materialise_as_bcoo,
)
from .operators import (
    sparse_indices_sorted as sparse_indices_sorted,
)
from .profiling import (
    ProfileRecord as ProfileRecord,
)
from .profiling import (
    SolveProfile as SolveProfile,
)
from .profiling import (
    create_solve_profile as create_solve_profile,
)
from .profiling import (
    profile_solves as profile_solves,
)
from .solvers import (
    KLU as KLU,
)
from .solvers import (
    AutoSparseLinearSolver as AutoSparseLinearSolver,
)
from .solvers import (
    BiCGStabOptions as BiCGStabOptions,
)
from .solvers import (
    CGOptions as CGOptions,
)
from .solvers import (
    CuDSS as CuDSS,
)
from .solvers import (
    FactorizationReuseOptions as FactorizationReuseOptions,
)
from .solvers import (
    GMRESOptions as GMRESOptions,
)
from .solvers import (
    HybridDirectIterative as HybridDirectIterative,
)
from .solvers import (
    HybridSettings as HybridSettings,
)
from .solvers import (
    HybridState as HybridState,
)
from .solvers import (
    IterativeOptions as IterativeOptions,
)
from .solvers import (
    IterativeRefinement as IterativeRefinement,
)
from .solvers import (
    IterativeRefinementSettings as IterativeRefinementSettings,
)
from .solvers import (
    NotReported as NotReported,
)
from .solvers import (
    Pardiso as Pardiso,
)
from .solvers import (
    PerformanceWarning as PerformanceWarning,
)
from .solvers import (
    Richardson as Richardson,
)
from .solvers import (
    RichardsonOptions as RichardsonOptions,
)
from .solvers import (
    SolutionTrackingSolverState as SolutionTrackingSolverState,
)
from .solvers import (
    SolverDiagnostics as SolverDiagnostics,
)
from .solvers import (
    SparseLinearSolver as SparseLinearSolver,
)
from .solvers import (
    Spsolve as Spsolve,
)
from .solvers import (
    StatefulSolver as StatefulSolver,
)
from .solvers import (
    SupportedIterativeOptions as SupportedIterativeOptions,
)
from .solvers import (
    SymbolicAnalysisOnly as SymbolicAnalysisOnly,
)
from .solvers import (
    linear_solve as linear_solve,
)
from .transform import (
    thread_solver_state as thread_solver_state,
)
