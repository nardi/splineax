"""Contains operator coercion functions that convert a sparse or sparsity-tagged operator
into a `BCOO`- or `BCSR`-backed sparse operator.

A direct solver accepts a `BCOOLinearOperator`, a `BCSRLinearOperator`, or a Lineax
operator with a sparsity-pattern tag. The functions here convert such an operator into a
sparse operator, and prepare the operator that a solver state stores. They are in
`operators` and not in `solvers`, because they only read and build operators.
"""

import equinox as eqx
import jax
import jax.numpy as jnp
import lineax as lx
import numpy as np
from jax.experimental.sparse import BCOO
from jaxtyping import Array, Inexact
from lineax import AbstractLinearOperator

from ._bcoo import BCOOLinearOperator
from ._bcsr import BCSRLinearOperator
from ._sparsity_pattern_tags import (
    ContentSparsityPatternTag,
    select_sparsity_pattern_tag,
)
from ._sparsity_patterns import TaggedOperator
from ._tagged import materialise_as_bcoo

__all__ = [
    "convert_to_sparse_operator",
    "prepare_solver_state_operator",
    "shares_values",
    "create_operator_from_sparsity_pattern",
]


def convert_to_sparse_operator(
    operator: AbstractLinearOperator, solver_name: str
) -> BCOOLinearOperator | BCSRLinearOperator:
    """Return `operator` as one of the sparse operators the solvers read.

    A `BCOOLinearOperator` or `BCSRLinearOperator` is returned as it is. A tagged
    `lineax.JacobianLinearOperator` or `lineax.FunctionLinearOperator`, also inside a
    `lineax.TaggedLinearOperator`, is materialized with `materialise_as_bcoo`. Any other
    operator raises a `TypeError` that names `solver_name`.
    """
    match operator:
        case BCOOLinearOperator() | BCSRLinearOperator():
            return operator
        case (
            lx.JacobianLinearOperator()
            | lx.FunctionLinearOperator()
            | lx.TaggedLinearOperator()
        ):
            return materialise_as_bcoo(operator)
        case _:
            raise TypeError(
                f"`{solver_name}` requires a sparse operator backed by a `BCOO` or "
                "`BCSR` matrix (such as `splineax.BCOOLinearOperator` or "
                "`splineax.BCSRLinearOperator`), or a `lineax.JacobianLinearOperator` "
                "or `lineax.FunctionLinearOperator` with a sparsity-pattern tag. Got "
                f"{type(operator).__name__}."
            )


def prepare_solver_state_operator(
    operator: AbstractLinearOperator,
) -> AbstractLinearOperator:
    """Return the operator that a solver state stores, which has only array leaves.

    A state can be the carry in a `jax.lax.scan` or `jax.lax.while_loop`, or an output
    from `jax.lax.cond`, which needs every leaf in the output to be an array. A tagged
    `lineax.JacobianLinearOperator` contains its function, which is a leaf that is not
    an array. Thus the state stores the sparse matrix that the operator materializes to,
    and matrix-vector products with the stored operator are sparse products. An
    operator that already has only array leaves, or that has no sparsity-pattern tag to
    materialize with, is stored as it is.
    """
    if all(eqx.is_array(leaf) for leaf in jax.tree.leaves(operator)):
        return operator
    if isinstance(operator, TaggedOperator) and isinstance(
        select_sparsity_pattern_tag(operator.tags), ContentSparsityPatternTag
    ):
        return materialise_as_bcoo(operator)
    return operator


def shares_values(
    operator: AbstractLinearOperator, other: AbstractLinearOperator
) -> bool:
    """Return whether two sparse operators contain the same array object that stores the
    values.

    This is a trace-time identity check, so it is true for an operator and its
    transpose, and false for two operators that only have equal values.
    """
    match operator, other:
        case (
            BCOOLinearOperator() | BCSRLinearOperator(),
            BCOOLinearOperator() | BCSRLinearOperator(),
        ):
            return operator.matrix.data is other.matrix.data
        case _:
            return False


def create_operator_from_sparsity_pattern(
    tag: ContentSparsityPatternTag, values: Inexact[Array, " nse"]
) -> BCOOLinearOperator:
    """Build the operator that has the pattern that `tag` describes and the values
    `values`.

    The values are in the entry order that the tag has, and the operator has the tag.
    The `BCOO` is marked as sorted when the tag entries are in row-major order. A
    transposed `BCOO` does not have this mark, but the transposed tag still has its
    entry order.
    """
    indices = np.asarray(tag.indices, dtype=np.int64)
    entry_keys = indices[:, 0] * tag.shape[1] + indices[:, 1]
    return BCOOLinearOperator(
        BCOO(
            (values, jnp.asarray(indices, dtype=jnp.int32)),
            shape=tuple(tag.shape),
            indices_sorted=bool(np.all(entry_keys[1:] >= entry_keys[:-1])),
            unique_indices=True,
        ),
        tags=tag,
    )
