"""Reading sparsity patterns from the inputs that the solvers and the tag functions accept.

A sparsity pattern can come from a sparse matrix, a sparse operator, an asdex pattern or
coloring, a dense boolean mask, a tag or a tagged Lineax operator. This module reads the
index array from each of them, and creates the tag of a pattern. Tag creation is here and
not in `_sparsity_pattern_tags.py`, because it reads the pattern with the functions of
this module, and these functions read the tag classes.
"""

import jax
import jax.core
import lineax as lx
import numpy as np
from asdex import ColoredPattern, SparsityPattern
from jax.experimental.sparse import BCOO, BCSR
from jaxtyping import Integer

from ._coloring import read_coloring_indices
from ._protocols import SparseLinearOperator
from ._sparsity_pattern_tags import (
    ContentSparsityPatternTag,
    IdentitySparsityPatternTag,
    SparsityPatternTag,
    create_tag_from_coloring,
    operator_pattern_tag,
)

PatternSource = (
    BCOO | BCSR | SparseLinearOperator | SparsityPattern | ColoredPattern | np.ndarray
)
"""Everything a sparsity pattern can be read from without a function."""

TaggedOperator = (
    lx.JacobianLinearOperator | lx.FunctionLinearOperator | lx.TaggedLinearOperator
)
"""The lineax operators that a solver accepts when they carry a sparsity-pattern tag."""


def pattern_indices(
    pattern: PatternSource | ContentSparsityPatternTag | TaggedOperator,
) -> tuple[Integer[np.ndarray, "nse 2"] | None, tuple[int, ...] | None]:
    """Read a pattern's COO index array and shape as concrete numpy data.

    Returns `(None, None)` when the indices are traced, or for a tagged lineax operator
    whose tag carries no indices. A dense boolean mask lists its entries in row-major
    order, the same order asdex uses for it.
    """
    match pattern:
        case ContentSparsityPatternTag():
            return pattern.indices, tuple(pattern.shape)
        case (
            lx.JacobianLinearOperator()
            | lx.FunctionLinearOperator()
            | lx.TaggedLinearOperator()
        ):
            tag = operator_pattern_tag(pattern)
            if isinstance(tag, ContentSparsityPatternTag):
                return tag.indices, tuple(tag.shape)
            return None, None
        case ColoredPattern():
            return read_coloring_indices(pattern)
        case SparsityPattern(rows=rows, cols=cols, shape=shape):
            indices = np.stack([np.asarray(rows), np.asarray(cols)], axis=1)
            return indices, tuple(shape)
        case np.ndarray():
            return np.argwhere(pattern), tuple(pattern.shape)
        case BCOO():
            indices, shape = pattern.indices, pattern.shape
        case BCSR():
            bcoo = pattern.to_bcoo()
            indices, shape = bcoo.indices, bcoo.shape
        case _ if isinstance(pattern, SparseLinearOperator):
            return pattern_indices(pattern.matrix)
        case _:
            return None, None
    if isinstance(indices, jax.core.Tracer):
        return None, None
    return np.asarray(indices), tuple(shape)


def sparsity_pattern_tag(
    pattern: PatternSource | ContentSparsityPatternTag | TaggedOperator | None = None,
) -> SparsityPatternTag:
    """Create a tag marking an operator's structural sparsity pattern.

    Attach the tag to operators through their `tags` argument. Two operators carrying
    equal tags are asserted to have exactly the same index arrays, in the same order, so
    a solver may reuse one operator's factorization for the other.

    Given a concrete `pattern`, the tag is content-hashed, so independently tagged
    operators with the same indices get equal tags. With no argument, or a pattern whose
    indices are traced under jit, the tag instead carries a random id. Thread that one
    tag object onto every operator sharing the pattern to mark them as equal.

    A content-hashed tag also lets a solver turn a tagged `lineax.JacobianLinearOperator`
    or `lineax.FunctionLinearOperator` into a `BCOO`. The Jacobian coloring this needs is
    computed on first use and cached on the tag. A pattern that already holds a coloring
    (an `asdex.ColoredPattern`) keeps it. Use [`splineax.sparsity_coloring_tag`][] to
    compute the coloring up front.

    Given a tag, or a lineax operator that carries one, that tag is returned.
    """
    match pattern:
        case None:
            return IdentitySparsityPatternTag()
        case ColoredPattern():
            return create_tag_from_coloring(pattern)
        case ContentSparsityPatternTag():
            return pattern
        case (
            lx.JacobianLinearOperator()
            | lx.FunctionLinearOperator()
            | lx.TaggedLinearOperator()
        ):
            operator_tag = operator_pattern_tag(pattern)
            if operator_tag is not None:
                return operator_tag
    indices, shape = pattern_indices(pattern)
    if indices is None or shape is None:
        return IdentitySparsityPatternTag()
    return ContentSparsityPatternTag(indices, shape)
