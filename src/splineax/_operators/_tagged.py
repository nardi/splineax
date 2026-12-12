"""Contains `materialise_as_bcoo`, which materializes a tagged Lineax operator as a
`BCOO`.

A `lineax.JacobianLinearOperator` or `lineax.FunctionLinearOperator` that has a content
sparsity-pattern tag can be materialized as a `BCOO` with asdex. The tag contains the
pattern and a Jacobian coloring for it, so the materialization costs one JVP or VJP per
color instead of one per column or row.

A `lineax.FunctionLinearOperator` is treated as a linear function, so its matrix is the
Jacobian that its `mv` has. A `FunctionLinearOperator` that computes `jax.jvp(f, (x,),
(v,))` therefore gives the same `BCOO` as a `JacobianLinearOperator` that differentiates
`f` at `x`.
"""

from collections.abc import Callable
from typing import cast

import asdex
import jax
import lineax as lx
from jax.experimental.sparse import BCOO
from jaxtyping import Array, PyTree
from lineax._operator import _NoAuxIn

from splineax._dtypes import is_complex_dtype

from ._bcoo import BCOOLinearOperator
from ._bcsr import BCSRLinearOperator
from ._coloring import JacobianDirection
from ._sparsity_detection import create_example_point, flatten_function
from ._sparsity_pattern_tags import (
    ContentSparsityPatternTag,
    select_sparsity_pattern_tag,
)

__all__ = ["materialise_as_bcoo"]


def materialise_as_bcoo(operator: lx.AbstractLinearOperator) -> BCOOLinearOperator:
    """Materialize a sparse or tagged operator as a `BCOOLinearOperator`.

    A `BCOOLinearOperator` is returned as it is, and a `BCSRLinearOperator` is
    converted. A `lineax.JacobianLinearOperator` or `lineax.FunctionLinearOperator` must
    have a tag from [`splineax.create_sparsity_pattern_tag`][] or
    [`splineax.create_sparsity_coloring_tag`][] built from concrete indices. Its matrix
    is then computed with asdex, one JVP or VJP per color in the tag's coloring. The
    result entries are in the same order as the tag's indices. A
    `lineax.TaggedLinearOperator` around either of them adds its own tags.

    If the tag contains a coloring, the direction that this coloring has is used.
    Otherwise the direction is the `jac` that a `lineax.JacobianLinearOperator` has, and
    asdex selects it when `jac` is None or for a `lineax.FunctionLinearOperator`.

    Inputs and outputs may be pytrees, which are raveled in leaf order. Only real dtypes
    are supported.
    """
    return _materialise_with_tags(operator, frozenset())


def _materialise_with_tags(
    operator: lx.AbstractLinearOperator, outer_tags: frozenset[object]
) -> BCOOLinearOperator:
    """Materialize `operator` as in `materialise_as_bcoo`, adding `outer_tags` to it.

    `outer_tags` collects the tags from the `lineax.TaggedLinearOperator`s around it.
    """
    function: Callable[[PyTree[Array]], PyTree[Array]]
    jac: JacobianDirection | None
    match operator:
        case BCOOLinearOperator(matrix=matrix, tags=tags):
            if not outer_tags:
                return operator
            return BCOOLinearOperator(matrix, tags | outer_tags)
        case BCSRLinearOperator(matrix=matrix, tags=tags):
            return BCOOLinearOperator(matrix.to_bcoo(), tags | outer_tags)
        case lx.TaggedLinearOperator(operator=inner_operator, tags=tags):
            return _materialise_with_tags(inner_operator, tags | outer_tags)
        case lx.JacobianLinearOperator(fn=fn, x=point, args=args, jac=jac):
            # The same function lineax differentiates in `mv`.
            function = _NoAuxIn(fn, args)
        case lx.FunctionLinearOperator():
            # A linear function has the same Jacobian at each point, so the point is
            # zero.
            function = operator.mv
            point = create_example_point(operator.in_structure())
            jac = None
        case _:
            raise TypeError(
                "`materialise_as_bcoo` requires a `BCOOLinearOperator`, a "
                "`BCSRLinearOperator`, or a `lineax.JacobianLinearOperator` or "
                "`lineax.FunctionLinearOperator` carrying a sparsity-pattern tag, got "
                f"`{type(operator).__name__}`."
            )
    tags = operator.tags | outer_tags
    pattern_tag = _checked_pattern_tag(operator, tags)
    function_of_flat_point, flat_point = flatten_function(function, point)
    coloring = pattern_tag.get_jacobian_coloring(jac)
    matrix = cast(
        BCOO,
        asdex.jacobian_from_coloring(function_of_flat_point, coloring, "bcoo")(
            flat_point
        ),
    )
    return BCOOLinearOperator(matrix, tags)


def _checked_pattern_tag(
    operator: lx.AbstractLinearOperator, tags: frozenset[object]
) -> ContentSparsityPatternTag:
    """Return the content pattern tag among `tags`, checking it fits `operator`.

    Raises if there is no tag, if the tag has no indices, if its shape does not
    match the operator, or if the operator has a complex dtype.
    """
    operator_name = type(operator).__name__
    pattern_tag = select_sparsity_pattern_tag(tags)
    if pattern_tag is None:
        raise TypeError(
            f"A `lineax.{operator_name}` needs a sparsity-pattern tag to be "
            "materialized sparsely. Create one with "
            "`splineax.create_sparsity_pattern_tag` or "
            "`splineax.create_sparsity_coloring_tag`."
        )
    if not isinstance(pattern_tag, ContentSparsityPatternTag):
        raise TypeError(
            f"The sparsity-pattern tag of this `lineax.{operator_name}` was created "
            "without concrete indices, so it cannot be used to materialize the "
            "operator. Create the tag from a concrete pattern, outside `jax.jit`."
        )
    expected_shape = (operator.out_size(), operator.in_size())
    if tuple(pattern_tag.shape) != expected_shape:
        raise ValueError(
            f"The sparsity-pattern tag has shape {tuple(pattern_tag.shape)}, but the "
            f"`lineax.{operator_name}` has shape {expected_shape}."
        )
    leaves = jax.tree.leaves((operator.in_structure(), operator.out_structure()))
    if any(is_complex_dtype(leaf.dtype) for leaf in leaves):
        raise TypeError(
            f"Sparse materialization of a `lineax.{operator_name}` only supports real "
            "dtypes."
        )
    return pattern_tag
