"""Sparse linear solvers and sparse linear operators for JAX and Lineax.

The subpackage `operators` contains Lineax operator classes that wrap JAX BCOO/BCSR, and
tags for expressing an operator has a certain sparse structure (which can be used on e.g.
`JacobianLinearOperator`). The solvers in `solvers` wrap various direct sparse solver
libraries that can solve using these sparse operators, and additionally have some
higher-level solvers on top (e.g. iterative refinement). The `transform` subpackage
provides a convenience layer for interacting with existing Lineax code, and `profiling`
provides tooling to visualize which lower-level operations the solvers execute. The
top-level namespace re-exports the full public API for convenience.
"""

import typing

from splineax._jax_internals import deprecation_getattr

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
    linear_solve as linear_solve,
)
from .transform import (
    thread_solver_state as thread_solver_state,
)

_deprecations = {
    "stateful_solve_transform": (
        "splineax.stateful_solve_transform is deprecated. "
        "Use splineax.thread_solver_state.",
        thread_solver_state,
    ),
    "sparsity_pattern_tag": (
        "splineax.sparsity_pattern_tag is deprecated. "
        "Use splineax.create_sparsity_pattern_tag.",
        create_sparsity_pattern_tag,
    ),
    "sparsity_coloring_tag": (
        "splineax.sparsity_coloring_tag is deprecated. "
        "Use splineax.create_sparsity_coloring_tag.",
        create_sparsity_coloring_tag,
    ),
    "TrackingSolverState": (
        "splineax.TrackingSolverState is deprecated. "
        "Use splineax.SolutionTrackingSolverState.",
        SolutionTrackingSolverState,
    ),
    "ReuseOptions": (
        "splineax.ReuseOptions is deprecated. Use splineax.FactorizationReuseOptions.",
        FactorizationReuseOptions,
    ),
}
"""The names that this module deprecates. Each name maps to a warning message and to the
object that the name refers to."""

__getattr__ = deprecation_getattr(__name__, _deprecations)

# The type checker does not read `__getattr__`, so it gets the deprecated names here.
if typing.TYPE_CHECKING:
    from .operators import (
        create_sparsity_coloring_tag as sparsity_coloring_tag,
    )
    from .operators import (
        create_sparsity_pattern_tag as sparsity_pattern_tag,
    )
    from .solvers import (
        FactorizationReuseOptions as ReuseOptions,
    )
    from .solvers import (
        SolutionTrackingSolverState as TrackingSolverState,
    )
    from .transform import (
        thread_solver_state as stateful_solve_transform,
    )
