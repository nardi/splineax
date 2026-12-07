"""The hybrid solver, which combines a direct solver and an iterative solver.

The package is a sibling of `direct` and `iterative`, because the hybrid solver uses
one solver of each kind.
"""

from ._factorization_reuse import FactorizationReuseOptions as FactorizationReuseOptions
from ._settings import HybridSettings as HybridSettings
from ._settings import IterativeRefinement as IterativeRefinement
from ._settings import IterativeRefinementSettings as IterativeRefinementSettings
from ._settings import create_hybrid_from_settings as create_hybrid_from_settings
from ._solver import HybridDirectIterative as HybridDirectIterative
from ._state import HybridState as HybridState
