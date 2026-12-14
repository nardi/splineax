"""Contains `create_sparsity_coloring_tag`, which creates a tag with a Jacobian
coloring.

`create_sparsity_coloring_tag` creates a tag that contains a Jacobian coloring. It
detects the sparsity pattern that a function has with asdex, or reads a known pattern,
and colors it. This module is separate from `_coloring.py`, because it creates tags and
the tag classes import `_coloring.py`.
"""

from collections.abc import Callable
from typing import cast, overload

import asdex
import jax
import jax.numpy as jnp
from asdex import ColoredPattern
from jax.flatten_util import ravel_pytree
from jaxtyping import Array, ArrayLike, Inexact, PyTree
from lineax._operator import inexact_asarray

from ._coloring import (
    JacobianDirection,
    convert_asdex_mode_to_direction,
    convert_direction_to_asdex_mode,
)
from ._protocols import SparseLinearOperator
from ._sparsity_pattern_tags import ContentSparsityPatternTag, create_tag_from_coloring
from ._sparsity_patterns import PatternSource, read_concrete_sparsity_pattern

__all__ = ["create_sparsity_coloring_tag", "create_example_point", "flatten_function"]


def create_example_point(
    point: PyTree[Inexact[ArrayLike, "..."] | jax.ShapeDtypeStruct],
) -> PyTree[Inexact[Array, "..."]]:
    """Convert a pytree that contains arrays or `jax.ShapeDtypeStruct`s into concrete
    arrays.

    Only the shapes and dtypes are meaningful to the callers, which use the result to
    trace a function.
    """

    def create_example_leaf(
        leaf: Inexact[ArrayLike, "..."] | jax.ShapeDtypeStruct,
    ) -> Inexact[Array, "..."]:
        if isinstance(leaf, jax.ShapeDtypeStruct):
            return jnp.zeros(leaf.shape, leaf.dtype)
        return inexact_asarray(leaf)

    return jax.tree.map(create_example_leaf, point)


def flatten_function(
    function: Callable[[PyTree[Array]], PyTree[Array]],
    point: PyTree[Array],
) -> tuple[Callable[[Array], Array], Array]:
    """Return a function that calls `function` and maps a flat vector to a flat vector.

    Also returns `point` raveled. Inputs and outputs are raveled in
    pytree leaf order, which is the order the splineax solvers ravel vectors in.
    """
    flat_point, unravel_point = ravel_pytree(point)

    def function_of_flat_point(flat_input: Array) -> Array:
        flat_output, _ = ravel_pytree(function(unravel_point(flat_input)))
        return flat_output

    return function_of_flat_point, flat_point


@overload
def create_sparsity_coloring_tag(
    pattern: PatternSource,
    *,
    jac: JacobianDirection | None = None,
) -> ContentSparsityPatternTag: ...


@overload
def create_sparsity_coloring_tag(
    pattern: Callable[[PyTree[Array], PyTree], PyTree[Array]],
    point: PyTree[Inexact[ArrayLike, "..."] | jax.ShapeDtypeStruct],
    args: PyTree = None,
    *,
    jac: JacobianDirection | None = None,
) -> ContentSparsityPatternTag: ...


def create_sparsity_coloring_tag(
    pattern: PatternSource | Callable[[PyTree[Array], PyTree], PyTree[Array]],
    point: PyTree[Inexact[ArrayLike, "..."] | jax.ShapeDtypeStruct] = None,
    args: PyTree = None,
    *,
    jac: JacobianDirection | None = None,
) -> ContentSparsityPatternTag:
    """Create a sparsity-pattern tag that contains a Jacobian coloring.

    A tagged `lineax.JacobianLinearOperator` or `lineax.FunctionLinearOperator` is
    materialized as a `BCOO` with one JVP or VJP per color. This function computes the
    coloring now, so no solver has to compute it later. The tag compares equal to a tag
    that [`splineax.create_sparsity_pattern_tag`][] creates for the same pattern, so a
    solver can reuse its analysis for operators with either tag. The pattern is
    conservative, see [`splineax.create_sparsity_pattern_tag`][].

    Coloring runs host-side on numpy data, so call this outside `jax.jit` and close over
    the tag or pass it in as a static value.

    **Arguments:**

    - `pattern`: either a known pattern, or a function `fn(x, args) -> y` whose Jacobian
        pattern is detected with asdex. A known pattern is a `BCOO`, a `BCSR`, a sparse
        operator from this package, an `asdex.SparsityPattern`, a dense boolean mask, or
        an `asdex.ColoredPattern`. A colored pattern is used as it is.
    - `point`: with a function, a point that has the right structure, as arrays or
        `jax.ShapeDtypeStruct`s. Only the shapes and dtypes matter. Inputs and outputs
        may be pytrees, which are raveled in leaf order.
    - `args`: with a function, extra arguments to it that are not differentiated.
    - `jac`: `"fwd"` colors columns for JVPs, `"bwd"` colors rows for VJPs. With None,
        asdex selects the direction that needs fewer colors.
    """
    if point is not None:
        # The overloads only allow a `point` together with a function.
        function = cast(Callable[[PyTree[Array], PyTree], PyTree[Array]], pattern)
        function_of_flat_point, flat_point = flatten_function(
            lambda input_point: function(input_point, args),
            create_example_point(point),
        )
        coloring = asdex.jacobian_coloring(
            function_of_flat_point,
            flat_point,
            mode=convert_direction_to_asdex_mode(jac),
        )
        return create_tag_from_coloring(coloring)
    match pattern:
        case ColoredPattern():
            coloring_jac = convert_asdex_mode_to_direction(pattern.mode)
            if jac is not None and coloring_jac != jac:
                raise ValueError(
                    f"The coloring was computed for `jac={coloring_jac!r}`, which does "
                    f"not match `jac={jac!r}`."
                )
            return create_tag_from_coloring(pattern)
        case _ if callable(pattern) and not isinstance(pattern, SparseLinearOperator):
            raise TypeError(
                "Detecting the pattern of a function needs a `point` of the right "
                "structure."
            )
        case _:
            # Without a `point`, the overloads only allow a known pattern.
            indices, shape = read_concrete_sparsity_pattern(
                cast(PatternSource, pattern)
            )
            if indices is None or shape is None:
                raise TypeError(
                    "`create_sparsity_coloring_tag` needs concrete indices, so it "
                    "cannot be called on a traced pattern or on an unsupported type. "
                    f"Got `{type(pattern).__name__}`."
                )
            tag = ContentSparsityPatternTag(indices, shape)
            tag.coloring = tag.get_jacobian_coloring(jac)
            return tag
