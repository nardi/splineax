"""Contains sparse linear operators (BCOO/BCSR) and sparsity pattern tags (used to
indicate to a solver an operator has a certain sparse structure).

`BCOOLinearOperator` and `BCSRLinearOperator` are Lineax operators that contain a sparse
matrix from `jax.experimental.sparse`. A tag from `create_sparsity_pattern_tag` or
`create_sparsity_coloring_tag` gives a `lineax.JacobianLinearOperator` or
`lineax.FunctionLinearOperator` a sparsity pattern, so that a sparse solver can
materialize and factorize it. The package does not import `splineax._solvers`, so each
solver module can import it.
"""

from ._bcoo import BCOOLinearOperator as BCOOLinearOperator
from ._bcsr import BCSRLinearOperator as BCSRLinearOperator
from ._coloring import JacobianDirection as JacobianDirection
from ._sparsity_detection import (
    create_sparsity_coloring_tag as create_sparsity_coloring_tag,
)
from ._sparsity_pattern_tags import (
    find_sparsity_pattern_tag as find_sparsity_pattern_tag,
)
from ._sparsity_pattern_tags import sparse_indices_sorted as sparse_indices_sorted
from ._sparsity_patterns import (
    create_sparsity_pattern_tag as create_sparsity_pattern_tag,
)
from ._tagged import materialise_as_bcoo as materialise_as_bcoo
