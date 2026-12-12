"""Contains the import paths below `splineax.operators`, which are deprecated.

Use the top-level names, such as `splineax.BCOOLinearOperator`. The operators and the
sparsity pattern tags are defined in the private package `splineax._operators`.
"""

import typing

from jax._src.deprecations import deprecation_getattr

from splineax._operators import BCOOLinearOperator as BCOOLinearOperator
from splineax._operators import BCSRLinearOperator as BCSRLinearOperator
from splineax._operators import JacobianDirection as JacobianDirection
from splineax._operators import (
    create_sparsity_coloring_tag as create_sparsity_coloring_tag,
)
from splineax._operators import (
    create_sparsity_pattern_tag as create_sparsity_pattern_tag,
)
from splineax._operators import find_sparsity_pattern_tag as find_sparsity_pattern_tag
from splineax._operators import materialise_as_bcoo as materialise_as_bcoo
from splineax._operators import sparse_indices_sorted as sparse_indices_sorted

_deprecations = {
    "sparsity_coloring_tag": (
        "splineax.operators.sparsity_coloring_tag is deprecated. "
        "Use splineax.operators.create_sparsity_coloring_tag.",
        create_sparsity_coloring_tag,
    ),
}
"""The deprecated names in this module. Each name maps to a warning message and to the
object that the name refers to."""

__getattr__ = deprecation_getattr(__name__, _deprecations)

# The type checker does not read `__getattr__`, so it gets the deprecated names here.
if typing.TYPE_CHECKING:
    pass
