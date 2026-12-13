"""Demonstrations for `splineax._operators._protocols`."""

import equinox as eqx
import jax
import jax.numpy as jnp
import lineax as lx
from jax.experimental.sparse import BCOO, BCSR

from splineax._operators._bcoo import BCOOLinearOperator
from splineax._operators._bcsr import BCSRLinearOperator
from splineax._operators._operations import sparse_in_structure
from splineax._operators._protocols import OperatorWithTags, SparseLinearOperator

from .conftest import SQUARE_MATRIX


class MatrixHolder(eqx.Module):
    """A class that has the members of a `SparseLinearOperator` and no base class."""

    matrix: BCOO
    tags: frozenset[object]

    def in_size(self) -> int:
        """Return the number of columns."""
        return self.matrix.shape[1]

    def out_size(self) -> int:
        """Return the number of rows."""
        return self.matrix.shape[0]

    def _conj(self) -> lx.AbstractLinearOperator:
        """Return the operator that contains the conjugate of the matrix."""
        return BCOOLinearOperator(self.matrix)


def test_sparse_operators_satisfy_the_sparse_protocol() -> None:
    """`BCOOLinearOperator` and `BCSRLinearOperator` are a `SparseLinearOperator`.

    The two classes have no common base class, so the protocol is the only type that
    both of them have.
    """
    assert isinstance(
        BCOOLinearOperator(BCOO.fromdense(SQUARE_MATRIX)), SparseLinearOperator
    )
    assert isinstance(
        BCSRLinearOperator(BCSR.fromdense(SQUARE_MATRIX)), SparseLinearOperator
    )


def test_class_with_the_members_satisfies_the_sparse_protocol() -> None:
    """A class that has the members of the protocol is accepted by the functions.

    The class does not inherit from the protocol. `sparse_in_structure` reads only the
    matrix of the object.
    """
    holder = MatrixHolder(BCOO.fromdense(SQUARE_MATRIX), frozenset())
    assert isinstance(holder, SparseLinearOperator)
    assert sparse_in_structure(holder) == jax.ShapeDtypeStruct(
        (4,), SQUARE_MATRIX.dtype
    )


def test_object_without_the_members_does_not_satisfy_the_sparse_protocol() -> None:
    """An object that has no `matrix` is not a `SparseLinearOperator`."""
    assert not isinstance(lx.MatrixLinearOperator(jnp.eye(2)), SparseLinearOperator)


def test_operators_with_tags_satisfy_the_tag_protocol() -> None:
    """An object that has a `tags` attribute is an `OperatorWithTags`.

    This holds for the Lineax operators and the sparse operators, and not for an object
    that has no tags.
    """
    assert isinstance(
        lx.JacobianLinearOperator(lambda point, args: point, jnp.ones(2)),
        OperatorWithTags,
    )
    assert isinstance(
        BCOOLinearOperator(BCOO.fromdense(SQUARE_MATRIX)), OperatorWithTags
    )
    assert not isinstance(object(), OperatorWithTags)
