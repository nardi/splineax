"""Contains the import paths below `splineax.operators`, which are deprecated.

Version 0.4.2 released these paths. Use the top-level names instead, such as
`splineax.BCOOLinearOperator`. Version 0.5.0 will remove this module.
"""

import typing

from splineax._jax_internals import deprecation_getattr
from splineax._operators import BCOOLinearOperator as _BCOOLinearOperator
from splineax._operators import BCSRLinearOperator as _BCSRLinearOperator
from splineax._operators import JacobianDirection as _JacobianDirection
from splineax._operators import (
    create_sparsity_coloring_tag as _create_sparsity_coloring_tag,
)
from splineax._operators import materialise_as_bcoo as _materialise_as_bcoo

__all__ = []

_deprecations = {
    "BCOOLinearOperator": (
        "splineax.operators.BCOOLinearOperator is deprecated. "
        "Use splineax.BCOOLinearOperator.",
        _BCOOLinearOperator,
    ),
    "BCSRLinearOperator": (
        "splineax.operators.BCSRLinearOperator is deprecated. "
        "Use splineax.BCSRLinearOperator.",
        _BCSRLinearOperator,
    ),
    "JacobianDirection": (
        "splineax.operators.JacobianDirection is deprecated. "
        "Use splineax.JacobianDirection.",
        _JacobianDirection,
    ),
    "materialise_as_bcoo": (
        "splineax.operators.materialise_as_bcoo is deprecated. "
        "Use splineax.materialise_as_bcoo.",
        _materialise_as_bcoo,
    ),
    "sparsity_coloring_tag": (
        "splineax.operators.sparsity_coloring_tag is deprecated. "
        "Use splineax.create_sparsity_coloring_tag.",
        _create_sparsity_coloring_tag,
    ),
}
"""The deprecated names in this module. Each name maps to a warning message and to the
object that the name refers to."""

__getattr__ = deprecation_getattr(__name__, _deprecations)

# The type checker does not read `__getattr__`, so it gets the deprecated names here.
if typing.TYPE_CHECKING:
    from splineax._operators import BCOOLinearOperator as BCOOLinearOperator
    from splineax._operators import BCSRLinearOperator as BCSRLinearOperator
    from splineax._operators import JacobianDirection as JacobianDirection
    from splineax._operators import (
        create_sparsity_coloring_tag as sparsity_coloring_tag,
    )
    from splineax._operators import materialise_as_bcoo as materialise_as_bcoo
