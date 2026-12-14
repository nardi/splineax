"""Contains sparse linear operators (BCOO/BCSR) and sparsity pattern tags (used to
indicate to a solver an operator has a certain sparse structure).

`BCOOLinearOperator` and `BCSRLinearOperator` are Lineax operators that contain a sparse
matrix from `jax.experimental.sparse`. A tag from `create_sparsity_pattern_tag` or
`create_sparsity_coloring_tag` gives a `lineax.JacobianLinearOperator` or
`lineax.FunctionLinearOperator` a sparsity pattern, so that a sparse solver can
materialize and factorize it. The package does not import `splineax._solvers`, so each
solver module can import it. The package is private. `splineax` re-exports its public
names, and the package also re-exports the helpers that `splineax._solvers` uses.
"""

from ._bcoo import BCOOLinearOperator as BCOOLinearOperator
from ._bcsr import BCSRLinearOperator as BCSRLinearOperator
from ._coercion import convert_to_sparse_operator as convert_to_sparse_operator
from ._coercion import (
    create_operator_from_sparsity_pattern as create_operator_from_sparsity_pattern,
)
from ._coercion import prepare_solver_state_operator as prepare_solver_state_operator
from ._coercion import shares_values as shares_values
from ._coloring import JacobianDirection as JacobianDirection
from ._sparse_formats import COOArrays as COOArrays
from ._sparse_formats import CSRArrays as CSRArrays
from ._sparse_formats import PerformanceWarning as PerformanceWarning
from ._sparse_formats import (
    convert_sparsity_pattern_to_csr as convert_sparsity_pattern_to_csr,
)
from ._sparse_formats import extract_coo_arrays as extract_coo_arrays
from ._sparse_formats import extract_csr_arrays as extract_csr_arrays
from ._sparse_formats import gather_upper_triangle as gather_upper_triangle
from ._sparse_formats import sort_to_bcsr as sort_to_bcsr
from ._sparse_formats import transpose_bcsr as transpose_bcsr
from ._sparsity_detection import (
    create_sparsity_coloring_tag as create_sparsity_coloring_tag,
)
from ._sparsity_pattern_tags import (
    ContentSparsityPatternTag as ContentSparsityPatternTag,
)
from ._sparsity_pattern_tags import (
    find_sparsity_pattern_tag as find_sparsity_pattern_tag,
)
from ._sparsity_pattern_tags import sparse_indices_sorted as sparse_indices_sorted
from ._sparsity_patterns import AlignedTranspose as AlignedTranspose
from ._sparsity_patterns import NotTransposed as NotTransposed
from ._sparsity_patterns import PatternSource as PatternSource
from ._sparsity_patterns import ReorderedTranspose as ReorderedTranspose
from ._sparsity_patterns import SparsityPatternLike as SparsityPatternLike
from ._sparsity_patterns import (
    compare_transposed_patterns as compare_transposed_patterns,
)
from ._sparsity_patterns import (
    create_sparsity_pattern_tag as create_sparsity_pattern_tag,
)
from ._sparsity_patterns import (
    read_concrete_sparsity_pattern as read_concrete_sparsity_pattern,
)
from ._sparsity_patterns import read_sparsity_pattern as read_sparsity_pattern
from ._sparsity_patterns import select_upper_triangle as select_upper_triangle
from ._tagged import materialise_as_bcoo as materialise_as_bcoo

__all__ = [
    "BCOOLinearOperator",
    "BCSRLinearOperator",
    "convert_to_sparse_operator",
    "create_operator_from_sparsity_pattern",
    "prepare_solver_state_operator",
    "shares_values",
    "JacobianDirection",
    "COOArrays",
    "CSRArrays",
    "PerformanceWarning",
    "convert_sparsity_pattern_to_csr",
    "extract_coo_arrays",
    "extract_csr_arrays",
    "gather_upper_triangle",
    "sort_to_bcsr",
    "transpose_bcsr",
    "create_sparsity_coloring_tag",
    "ContentSparsityPatternTag",
    "find_sparsity_pattern_tag",
    "sparse_indices_sorted",
    "AlignedTranspose",
    "NotTransposed",
    "PatternSource",
    "ReorderedTranspose",
    "SparsityPatternLike",
    "compare_transposed_patterns",
    "create_sparsity_pattern_tag",
    "read_concrete_sparsity_pattern",
    "read_sparsity_pattern",
    "select_upper_triangle",
    "materialise_as_bcoo",
]
