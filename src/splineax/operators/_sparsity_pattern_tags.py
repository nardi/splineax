"""Defines the tag classes for sparse operators.

`sparse_indices_sorted` states that the indices of a matrix are sorted. A sparsity
pattern tag states that operators have the same sparsity pattern, and contains the
pattern and its Jacobian coloring. The module also registers the transpose rule of the
pattern tags with Lineax. It does not read patterns from other inputs, so that
`_sparsity_patterns.py` can import the tag classes.
"""

import secrets

import asdex
import lineax as lx
import numpy as np
from asdex import ColoredPattern, SparsityPattern
from jaxtyping import Integer

from ._coloring import (
    JacobianDirection,
    convert_direction_to_asdex_mode,
    find_reusable_mode,
    move_coloring_to_entries,
    read_coloring_indices,
    transpose_coloring,
    transpose_direction,
)
from ._protocols import OperatorWithTags


class _HasRepr:
    """A tag object whose only content is its repr, like the tags of Lineax."""

    def __init__(self, string: str) -> None:
        self.string = string

    def __repr__(self) -> str:
        return self.string


sparse_indices_sorted = _HasRepr("sparse_indices_sorted")
"""A tag that asserts that the indices of an operator are row-major sorted.

`Pardiso`, `Spsolve` and `CuDSS` do not sort the matrix of an operator with this tag.
`BCOOLinearOperator` and `BCSRLinearOperator` add the tag when their matrix has
`indices_sorted`.
"""


class ContentSparsityPatternTag:
    """A sparsity-pattern tag identified by the content of its index arrays.

    Two tags are equal when their indices match exactly. Thus a solver can reuse its
    analysis for two operators with the same pattern, also when they were tagged
    separately. asdex uses the same method in `_HashableEntries`, which stores concrete
    index arrays as hashable static data.

    The tag also contains the Jacobian coloring that a solver needs to materialize a
    tagged `lineax.JacobianLinearOperator` or `lineax.FunctionLinearOperator` as a
    `BCOO`.
    The coloring is either given up front or computed on first use and cached. It is
    not part of equality, so a colored tag and an uncolored tag of one pattern compare
    equal.
    """

    __slots__ = ("_colorings", "_hash", "coloring", "indices", "shape")

    def __init__(
        self,
        indices: Integer[np.ndarray, "nse 2"],
        shape: tuple[int, ...],
        coloring: ColoredPattern | None = None,
    ) -> None:
        # One index dtype for every source, so equal patterns compare and hash equal.
        self.indices = np.asarray(indices, dtype=np.int64)
        """The `(nse, 2)` array of row and column indices, in entry order."""
        self.shape = shape
        """The shape of the matrix the pattern belongs to."""
        self.coloring = coloring
        """A precomputed coloring, which every materialization uses. Its entries are
        in the same order as `indices`."""
        self._hash: int | None = None
        self._colorings: dict[JacobianDirection | None, ColoredPattern] = {}

    def create_asdex_sparsity_pattern(self) -> SparsityPattern:
        """Return the pattern as an `asdex.SparsityPattern`, keeping the entry order."""
        return SparsityPattern.from_coo(
            self.indices[:, 0], self.indices[:, 1], (self.shape[0], self.shape[1])
        )

    def get_jacobian_coloring(
        self, jac: JacobianDirection | None = None
    ) -> ColoredPattern:
        """Return a Jacobian coloring of the pattern.

        If the tag has a precomputed coloring, it is returned and `jac` is ignored.
        Otherwise the pattern is colored for `jac` on first use and the result is cached
        on the tag. With `jac` set to None, asdex selects the direction. The coloring
        keeps the entry order of `indices`, so a `BCOO` built from it has its entries in
        that order too.
        """
        if self.coloring is not None:
            return self.coloring
        cached = self._colorings.get(jac)
        if cached is None:
            cached = asdex.jacobian_coloring_from_sparsity(
                self.create_asdex_sparsity_pattern(),
                mode=convert_direction_to_asdex_mode(jac),
            )
            self._colorings[jac] = cached
        return cached

    def __hash__(self) -> int:
        # Content hashing is O(nnz), so compute it lazily and cache it. A frozenset
        # hashes the tag every time it is built.
        if self._hash is None:
            self._hash = hash((self.indices.tobytes(), self.shape))
        return self._hash

    def __eq__(self, other: object) -> bool:
        if self is other:
            return True
        if not isinstance(other, ContentSparsityPatternTag):
            return NotImplemented
        return self.shape == other.shape and np.array_equal(self.indices, other.indices)

    def transpose(self) -> "ContentSparsityPatternTag":
        """Return the tag of the transposed pattern.

        The two index columns swap places and the entries keep their order. `BCOO.T`
        transposes the same way, so the entries of the new tag are in the order of the
        values of the transposed matrix.
        """
        transposed_indices = np.ascontiguousarray(self.indices[:, ::-1])
        transposed_coloring = (
            None if self.coloring is None else transpose_coloring(self.coloring)
        )
        transposed = ContentSparsityPatternTag(
            transposed_indices, self.shape[::-1], transposed_coloring
        )
        # A cached coloring is transposed as well, with its direction swapped.
        for jac, coloring in self._colorings.items():
            transposed_cached = transpose_coloring(coloring)
            if transposed_cached is not None:
                transposed._colorings[transpose_direction(jac)] = transposed_cached
        return transposed

    def sort_row_major(self) -> "ContentSparsityPatternTag":
        """Return the tag with its entries sorted by row, then by column.

        A `BCSR` matrix always stores its entries in this order, so a `BCSR` operator
        uses this method to put the entries of its tag in the order of its own entries.
        """
        order = np.lexsort((self.indices[:, 1], self.indices[:, 0]))
        sorted_indices = self.indices[order]
        sorted_coloring = None
        if self.coloring is not None:
            mode = find_reusable_mode(self.coloring)
            if mode is not None:
                sorted_coloring = move_coloring_to_entries(
                    self.coloring, sorted_indices, self.shape, mode
                )
        return ContentSparsityPatternTag(sorted_indices, self.shape, sorted_coloring)


class IdentitySparsityPatternTag:
    """A sparsity-pattern tag identified by a random id, for use under jit.

    A traced index array cannot be hashed, so this tag replaces the content tag under
    jit. Two instances are not equal, and operators that have the same instance share a
    pattern. The random id keeps the tag hashable, and equal after pytree flattening and
    unflattening, which the identity of a plain `object()` does not guarantee.
    """

    __slots__ = ("_id", "transposed")

    def __init__(self, identifier: int | None = None, transposed: bool = False) -> None:
        self._id = secrets.randbits(128) if identifier is None else identifier
        self.transposed = transposed

    def __hash__(self) -> int:
        return hash((self._id, self.transposed))

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, IdentitySparsityPatternTag):
            return NotImplemented
        return self._id == other._id and self.transposed == other.transposed

    def transpose(self) -> "IdentitySparsityPatternTag":
        """Return the tag of the transposed pattern.

        It keeps the random id and flips `transposed`. Transposing twice will return a
        tag equal to the original, and every transpose of one tag compares equal.
        """
        return IdentitySparsityPatternTag(self._id, not self.transposed)


SparsityPatternTag = ContentSparsityPatternTag | IdentitySparsityPatternTag
"""Either kind of sparsity-pattern tag."""


def select_sparsity_pattern_tag(tags: frozenset[object]) -> SparsityPatternTag | None:
    """Return the sparsity-pattern tag among `tags`, or None if there is none.

    An operator has at most one pattern tag, so the first one found is the only one.
    """
    for tag in tags:
        if isinstance(tag, (ContentSparsityPatternTag, IdentitySparsityPatternTag)):
            return tag
    return None


def _transpose_sparsity_pattern_tag(
    tags: frozenset[object],
) -> SparsityPatternTag | None:
    """Transpose rule for `lineax.transpose_tags`, which drops tags no rule matches.

    With this rule a transposed operator has the tag of the transposed pattern. This
    applies to `lineax.JacobianLinearOperator`, `lineax.FunctionLinearOperator`,
    `lineax.TaggedLinearOperator` and the sparse operators in this package.
    """
    tag = select_sparsity_pattern_tag(tags)
    if tag is None:
        return None
    return tag.transpose()


lx.transpose_tags_rules.append(_transpose_sparsity_pattern_tag)


def create_tag_from_coloring(coloring: ColoredPattern) -> ContentSparsityPatternTag:
    """Build a content pattern tag that contains `coloring` and has its entry order."""
    indices, shape = read_coloring_indices(coloring)
    return ContentSparsityPatternTag(indices, shape, coloring)


def find_sparsity_pattern_tag(
    operator: lx.AbstractLinearOperator,
) -> SparsityPatternTag | None:
    """Return the sparsity pattern tag of `operator`, or None if it has no tag.

    The solvers compare this tag with the tag of their state in `update`. If the tags
    are equal, the solver reuses the symbolic analysis of the state.
    """
    if not isinstance(operator, OperatorWithTags):
        return None
    return select_sparsity_pattern_tag(operator.tags)
