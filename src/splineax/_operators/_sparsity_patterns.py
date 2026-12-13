"""Contains the functions that read sparsity patterns from the inputs that the solvers
accept, and the tag functions.

A sparsity pattern can come from a sparse matrix, a sparse operator, an asdex pattern or
coloring, a dense boolean mask, a tag or a tagged Lineax operator. This module reads the
index array from each of them, creates the tag that describes a pattern and compares two
patterns. Tag creation is here and not in `_sparsity_pattern_tags.py`, because it reads
the pattern with the functions in this module, and these functions read the tag classes.

A sparsity pattern is conservative, as `create_sparsity_pattern_tag` defines in its
docstring.
"""

import functools
from typing import NamedTuple

import equinox as eqx
import jax
import jax.core
import jax.numpy as jnp
import lineax as lx
import numpy as np
from asdex import ColoredPattern, SparsityPattern
from jax.experimental.sparse import BCOO, BCSR
from jaxtyping import Array, Inexact, Integer

from splineax._singleton import Singleton

from ._coloring import read_coloring_indices
from ._protocols import SparseLinearOperator
from ._sparsity_pattern_tags import (
    ContentSparsityPatternTag,
    IdentitySparsityPatternTag,
    SparsityPatternTag,
    create_tag_from_coloring,
    find_sparsity_pattern_tag,
    select_sparsity_pattern_tag,
)

__all__ = [
    "create_sparsity_pattern_tag",
    "SparsityPatternLike",
    "TaggedOperator",
    "PatternSource",
    "read_sparsity_pattern",
    "read_concrete_sparsity_pattern",
    "SparsityPatternCoordinates",
    "SparseMatrixCoordinates",
    "compare_transposed_patterns",
    "NotTransposed",
    "AlignedTranspose",
    "ReorderedTranspose",
    "select_upper_triangle",
    "UpperTriangleSelection",
]

PatternSource = (
    BCOO | BCSR | SparseLinearOperator | SparsityPattern | ColoredPattern | np.ndarray
)
"""Everything a sparsity pattern can be read from without a function."""

TaggedOperator = (
    lx.JacobianLinearOperator | lx.FunctionLinearOperator | lx.TaggedLinearOperator
)
"""The lineax operators that a solver accepts when they have a sparsity-pattern tag."""

SparsityPatternLike = (
    BCOO
    | BCSR
    | SparseLinearOperator[BCOO | BCSR]
    | ColoredPattern
    | ContentSparsityPatternTag
    | TaggedOperator
)
"""Everything that a solver accepts as a sparsity pattern in `init_symbolic`."""


class SparsityPatternCoordinates(eqx.Module):
    """The entry coordinates in a sparsity pattern that has no values."""

    rows: Integer[Array, " nse"]
    """The int32 row index of each entry."""

    columns: Integer[Array, " nse"]
    """The int32 column index of each entry."""

    shape: tuple[int, ...] = eqx.field(static=True)
    """The matrix shape."""


class SparseMatrixCoordinates(eqx.Module):
    """The entry coordinates and values in a sparse matrix."""

    rows: Integer[Array, " nse"]
    """The int32 row index of each entry."""

    columns: Integer[Array, " nse"]
    """The int32 column index of each entry."""

    shape: tuple[int, ...] = eqx.field(static=True)
    """The matrix shape."""

    values: Inexact[Array, " nse"]
    """The value of each entry."""


def _split_indices(
    indices: Integer[Array | np.ndarray, "nse 2"],
) -> tuple[Integer[Array, " nse"], Integer[Array, " nse"]]:
    """Split an `(nse, 2)` index array into int32 rows and columns."""
    indices = jnp.asarray(indices)
    return indices[:, 0].astype(jnp.int32), indices[:, 1].astype(jnp.int32)


def read_sparsity_pattern(
    sparsity: SparsityPatternLike, solver_name: str
) -> SparsityPatternCoordinates | SparseMatrixCoordinates:
    """Read the coordinates from a sparsity pattern for `init_symbolic`.

    A `BCOO`, a `BCSR` and their operators give `SparseMatrixCoordinates`, and the other
    forms give `SparsityPatternCoordinates`. A tag, a tagged Lineax operator and an
    `asdex.ColoredPattern` contain the pattern as host-side data, so nothing is
    materialized. Their entry order is the order in which a later solve pairs values
    with the indices. An unsupported input, or a tagged operator without concrete
    indices, raises a `TypeError` that names `solver_name`.
    """
    match sparsity:
        case ColoredPattern():
            indices, shape = read_coloring_indices(sparsity)
            return SparsityPatternCoordinates(*_split_indices(indices), tuple(shape))
        case ContentSparsityPatternTag(indices=indices, shape=shape):
            return SparsityPatternCoordinates(*_split_indices(indices), tuple(shape))
        case BCOO():
            return SparseMatrixCoordinates(
                *_split_indices(sparsity.indices), tuple(sparsity.shape), sparsity.data
            )
        case BCSR():
            return read_sparsity_pattern(sparsity.to_bcoo(), solver_name)
        case (
            lx.JacobianLinearOperator()
            | lx.FunctionLinearOperator()
            | lx.TaggedLinearOperator()
        ):
            tag = select_sparsity_pattern_tag(sparsity.tags)
            if not isinstance(tag, ContentSparsityPatternTag):
                raise TypeError(
                    f"`{solver_name}.init_symbolic` needs a sparsity-pattern tag with "
                    f"concrete indices on a `lineax.{type(sparsity).__name__}`."
                )
            return read_sparsity_pattern(tag, solver_name)
        case _ if isinstance(sparsity, SparseLinearOperator):
            return read_sparsity_pattern(sparsity.matrix, solver_name)
        case _:
            raise TypeError(
                f"`{solver_name}.init_symbolic` requires a `BCOO`, `BCSR`, "
                "`BCOOLinearOperator`, `BCSRLinearOperator`, a sparsity-pattern tag, a "
                "tagged `lineax.JacobianLinearOperator` or "
                "`lineax.FunctionLinearOperator`, or an `asdex.ColoredPattern`. Got "
                f"{type(sparsity).__name__}."
            )


def read_concrete_sparsity_pattern(
    pattern: PatternSource | ContentSparsityPatternTag | lx.AbstractLinearOperator,
) -> tuple[Integer[np.ndarray, "nse 2"] | None, tuple[int, ...] | None]:
    """Read a pattern's COO index array and shape as concrete numpy data.

    Returns `(None, None)` when the indices are traced, for a tagged lineax operator
    whose tag has no indices, and for any other lineax operator. A dense boolean
    mask lists its entries in row-major order, the same order asdex uses for it.
    """
    match pattern:
        case ContentSparsityPatternTag():
            return pattern.indices, tuple(pattern.shape)
        case (
            lx.JacobianLinearOperator()
            | lx.FunctionLinearOperator()
            | lx.TaggedLinearOperator()
        ):
            tag = find_sparsity_pattern_tag(pattern)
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
            return read_concrete_sparsity_pattern(pattern.matrix)
        case _:
            return None, None
    if isinstance(indices, jax.core.Tracer):
        return None, None
    return np.asarray(indices), tuple(shape)


def create_sparsity_pattern_tag(
    pattern: PatternSource | ContentSparsityPatternTag | TaggedOperator | None = None,
) -> SparsityPatternTag:
    """Create a tag that marks the sparsity pattern that an operator has.

    A sparsity pattern is conservative. An entry in the pattern can be zero or nonzero,
    and an entry outside the pattern is always zero. A pattern with more entries than
    the matrix has nonzeros gives correct results. The extra entries are stored and
    factorized as zeros, and a coloring for a larger pattern can need more colors.

    If the Jacobian that a tagged `lineax.JacobianLinearOperator` or
    `lineax.FunctionLinearOperator` represents has a nonzero entry outside the pattern,
    its sparse matrix is incorrect. No error is raised. For one color, the JVP or VJP
    sums the columns or rows that have that color, so an entry outside the pattern adds
    its value to an entry in the pattern.

    Attach the tag to operators through their `tags` argument. Two operators that have
    equal tags are asserted to have exactly the same index arrays, in the same order, so
    a solver can reuse the symbolic analysis from one operator for the other.

    Given a concrete `pattern`, the tag is content-hashed, so independently tagged
    operators with the same indices get equal tags. With no argument, or a pattern whose
    indices are traced under jit, the tag contains a random id instead. Attach this tag
    object to each operator that has the pattern.

    With a content-hashed tag, a solver can also materialize a tagged
    `lineax.JacobianLinearOperator` or `lineax.FunctionLinearOperator` as a `BCOO`. The
    Jacobian coloring that this needs is computed on first use and cached on the tag. If
    the pattern already contains a coloring (an `asdex.ColoredPattern`), the tag keeps
    it. Use
    [`splineax.create_sparsity_coloring_tag`][] to compute the coloring up front.

    Given a tag, or a Lineax operator that has one, that tag is returned.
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
            operator_tag = find_sparsity_pattern_tag(pattern)
            if operator_tag is not None:
                return operator_tag
    indices, shape = read_concrete_sparsity_pattern(pattern)
    if indices is None or shape is None:
        return IdentitySparsityPatternTag()
    return ContentSparsityPatternTag(indices, shape)


class UpperTriangleSelection(NamedTuple):
    """The upper triangle from a sorted CSR matrix, as host-side constants."""

    indptr: Integer[np.ndarray, " rows_plus_one"]
    """The int32 row pointer that the upper triangle has in CSR form."""

    indices: Integer[np.ndarray, " upper_nse"]
    """The int32 column indices that the upper triangle has."""

    gather: Integer[np.ndarray, " upper_nse"]
    """For each entry in the upper triangle, its position in the values that the full
    matrix stores. The position `nse` is a structural zero that stands in for a missing
    diagonal entry."""


@functools.lru_cache(maxsize=32)
def select_upper_triangle(tag: ContentSparsityPatternTag) -> UpperTriangleSelection:
    """Select the upper triangle, diagonal included, from the matrix that a tag
    describes.

    The symmetric Pardiso matrix types read only the upper triangle in CSR form, and
    they need every diagonal entry stored, even a zero one. A matrix is first sorted
    into CSR order, which is row-major with sorted columns, so the selection is made in
    that order. A diagonal entry that the pattern does not contain is added, and its
    position refers to a zero value.

    This reads the tag on the host, so it costs nothing per solve, and it is cached per
    tag.
    """
    size = int(tag.shape[0])
    entries = tag.indices
    nse = entries.shape[0]
    order = np.lexsort((entries[:, 1], entries[:, 0]))
    rows, columns = entries[order, 0], entries[order, 1]
    positions = np.arange(nse)
    upper = columns >= rows
    has_diagonal = np.zeros(size, dtype=bool)
    has_diagonal[rows[columns == rows]] = True
    missing = np.flatnonzero(~has_diagonal)
    selected_rows = np.concatenate([rows[upper], missing])
    selected_columns = np.concatenate([columns[upper], missing])
    selected_positions = np.concatenate(
        [positions[upper], np.full(missing.shape, nse, dtype=positions.dtype)]
    )
    final_order = np.lexsort((selected_columns, selected_rows))
    indptr = np.zeros(size + 1, dtype=np.int32)
    np.cumsum(np.bincount(selected_rows, minlength=size), out=indptr[1:])
    selection = UpperTriangleSelection(
        indptr,
        selected_columns[final_order].astype(np.int32),
        selected_positions[final_order],
    )
    for array in selection:
        array.flags.writeable = False
    return selection


def _match_transposed_entries(
    state_tag: ContentSparsityPatternTag, operator_tag: ContentSparsityPatternTag
) -> Integer[np.ndarray, " nse"] | None:
    """Find the operator entry that matches each entry in the state's matrix, if
    the operator is its transpose.

    Returns `entry_order` with `operator_values[entry_order]` listing the operator's
    values in the state's entry order, or None when the two patterns do not match
    after one is transposed.
    """
    rows, columns = state_tag.shape
    if tuple(operator_tag.shape) != (columns, rows):
        return None
    state_indices = np.asarray(state_tag.indices, dtype=np.int64)
    operator_indices = np.asarray(operator_tag.indices, dtype=np.int64)
    if state_indices.shape != operator_indices.shape:
        return None
    # An operator entry (i, j) is the state entry (j, i), so both get the same flat key.
    operator_keys = operator_indices[:, 0] * rows + operator_indices[:, 1]
    state_keys = state_indices[:, 1] * rows + state_indices[:, 0]
    ascending_order = np.argsort(operator_keys, kind="stable")
    sorted_keys = operator_keys[ascending_order]
    has_duplicates = np.any(sorted_keys[1:] == sorted_keys[:-1])
    if has_duplicates or sorted_keys.size == 0:
        return None
    matching_position = np.minimum(
        np.searchsorted(sorted_keys, state_keys), sorted_keys.size - 1
    )
    if np.any(sorted_keys[matching_position] != state_keys):
        return None
    return ascending_order[matching_position]


class NotTransposed(Singleton):
    """The operator's pattern does not match the transposed pattern that a state
    analyzed."""


class AlignedTranspose(Singleton):
    """The operator's pattern is the state's pattern transposed, entry by entry.

    This holds for a tag and its own transpose. The operator entry `k` is the
    state entry `k` transposed.
    """


class ReorderedTranspose(eqx.Module):
    """The operator's pattern is the state's pattern transposed, in another order.

    This holds for a transpose that was sorted again, such as one stored as a `BCSR`.
    """

    entry_order: Integer[np.ndarray, " nse"]
    """The order with which `operator_values[entry_order]` lists the operator's values
    in the state's entry order."""


TransposeComparison = NotTransposed | AlignedTranspose | ReorderedTranspose
"""The result that `compare_transposed_patterns` returns."""


@functools.lru_cache(maxsize=32)
def compare_transposed_patterns(
    state_tag: object | None, operator_tag: object | None
) -> TransposeComparison:
    """Compare the operator's pattern with the transposed pattern that a state
    analyzed.

    For a transpose, the state's matrix factorization solves the operator through a
    transposed solve. Only a pattern with indices can match in another order.
    """
    if state_tag is None or operator_tag is None or state_tag == operator_tag:
        return NotTransposed()
    if not isinstance(
        state_tag, (ContentSparsityPatternTag, IdentitySparsityPatternTag)
    ):
        return NotTransposed()
    if state_tag.transpose() == operator_tag:
        return AlignedTranspose()
    if isinstance(state_tag, ContentSparsityPatternTag) and isinstance(
        operator_tag, ContentSparsityPatternTag
    ):
        entry_order = _match_transposed_entries(state_tag, operator_tag)
        if entry_order is not None:
            return ReorderedTranspose(entry_order)
    return NotTransposed()
