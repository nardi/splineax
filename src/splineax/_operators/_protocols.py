"""Contains the protocols that type the sparse operators.

The functions in `_operations.py` accept both sparse operator classes, and the tag
functions accept each Lineax operator that has tags. These inputs are typed with
protocols, so that `BCOOLinearOperator` and `BCSRLinearOperator` need no common base
class.
"""

from typing import Protocol, TypeVar, runtime_checkable

import numpy as np
from lineax import AbstractLinearOperator

__all__ = ["SparseLinearOperator", "OperatorWithTags"]


class SparseMatrix(Protocol):
    """A sparse matrix that has a shape and a dtype, such as `BCOO` or `BCSR`."""

    @property
    def shape(self) -> tuple[int, ...]: ...
    @property
    def dtype(self) -> np.dtype: ...


SparseMatrixT = TypeVar("SparseMatrixT", bound=SparseMatrix, covariant=True)


@runtime_checkable
class SparseLinearOperator(Protocol[SparseMatrixT]):
    """The members that `BCOOLinearOperator` and `BCSRLinearOperator` both have.

    A function that is typed with this protocol accepts any object with these members.
    """

    @property
    def matrix(self) -> SparseMatrixT: ...
    @property
    def tags(self) -> frozenset[object]: ...

    def in_size(self) -> int: ...
    def out_size(self) -> int: ...
    def _conj(self) -> AbstractLinearOperator: ...


@runtime_checkable
class OperatorWithTags(Protocol):
    """An operator that has a set of tags."""

    tags: frozenset[object]
