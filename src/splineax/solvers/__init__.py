"""Contains the splineax solvers, the protocols that define their stateful API and
`linear_solve`.

A splineax solver is a Lineax solver with a solver state that is kept between solves.
The solver `update` method adapts the state to a new operator, and keeps the symbolic
analysis or the factorization where the new operator allows it. `linear_solve` solves
with such a state and returns the updated state. The direct solvers are in the `direct`
subpackage, the iterative solvers are in `iterative` and `HybridDirectIterative` is in
`hybrid`. This package re-exports their public names.
"""

import typing

from splineax._jax_internals import deprecation_getattr
from splineax.operators._sparse_formats import PerformanceWarning as PerformanceWarning
from splineax.operators._sparsity_pattern_tags import find_sparsity_pattern_tag
from splineax.operators._sparsity_pattern_tags import (
    sparse_indices_sorted as sparse_indices_sorted,
)
from splineax.operators._sparsity_patterns import create_sparsity_pattern_tag

from ._auto import AutoSparseLinearSolver as AutoSparseLinearSolver
from ._diagnostics import SolverDiagnostics as SolverDiagnostics
from ._linear_solve import linear_solve as linear_solve
from ._protocols import SolutionTrackingSolverState as SolutionTrackingSolverState
from ._protocols import SparseLinearSolver as SparseLinearSolver
from ._protocols import StatefulSolver as StatefulSolver
from .direct._klu import KLU as KLU
from .direct._pardiso import Pardiso as Pardiso
from .direct._spsolve import Spsolve as Spsolve
from .direct._spsolve import SpsolveReordering as SpsolveReordering
from .direct.cudss import CuDSS as CuDSS
from .direct.cudss import CuDSSMatrixType as CuDSSMatrixType
from .direct.cudss import CuDSSMemory as CuDSSMemory
from .direct.cudss import CuDSSReordering as CuDSSReordering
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
    from splineax.operators._sparsity_pattern_tags import (
        find_sparsity_pattern_tag as operator_pattern_tag,
    )
    from splineax.operators._sparsity_patterns import (
        create_sparsity_pattern_tag as sparsity_pattern_tag,
    )

    from ._protocols import SolutionTrackingSolverState as TrackingSolverState
    from .direct._spsolve import SpsolveReordering as ReorderingScheme
    from .hybrid import FactorizationReuseOptions as ReuseOptions
