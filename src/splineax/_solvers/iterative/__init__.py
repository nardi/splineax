"""Contains `Richardson` and iterative solver option classes, used to select which Lineax
iterative solver `HybridDirectIterative` runs.

The package contains no factorization code. `HybridDirectIterative` in the `hybrid`
package combines these iterative solvers with a direct solver, and uses the residual
functions that this package re-exports.
"""

from ._options import BiCGStabOptions as BiCGStabOptions
from ._options import CGOptions as CGOptions
from ._options import GMRESOptions as GMRESOptions
from ._options import IterativeOptions as IterativeOptions
from ._options import RichardsonOptions as RichardsonOptions
from ._options import SupportedIterativeOptions as SupportedIterativeOptions
from ._residual import check_vector_structure as check_vector_structure
from ._residual import compute_convergence_threshold as compute_convergence_threshold
from ._residual import compute_residual_norm as compute_residual_norm
from ._residual import (
    replace_with_nan_unless_accepted as replace_with_nan_unless_accepted,
)
from ._richardson import Richardson as Richardson

__all__ = [
    "BiCGStabOptions",
    "CGOptions",
    "GMRESOptions",
    "IterativeOptions",
    "RichardsonOptions",
    "SupportedIterativeOptions",
    "check_vector_structure",
    "compute_convergence_threshold",
    "compute_residual_norm",
    "replace_with_nan_unless_accepted",
    "Richardson",
]
