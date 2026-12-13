"""Contains helpers that convert Jacobian coloring directions between asdex and Lineax
names.

asdex computes the colorings, and names their directions `"fwd"` and `"rev"`. Lineax
names them `"fwd"` and `"bwd"`. This module converts between the two names, and moves a
coloring to a new entry order or to the transposed pattern. It does not import the tag
classes, so that the tag classes can import it.
"""

from typing import Literal, assert_never

import numpy as np
from asdex import ColoredPattern, SparsityPattern
from jaxtyping import Integer

__all__ = [
    "JacobianDirection",
    "convert_direction_to_asdex_mode",
    "convert_asdex_mode_to_direction",
    "transpose_direction",
    "read_coloring_indices",
    "move_coloring_to_entries",
    "find_reusable_mode",
    "transpose_coloring",
]

JacobianDirection = Literal["fwd", "bwd"]
"""The direction a Jacobian is computed in, named as in `lineax.JacobianLinearOperator`.

`"fwd"` colors columns and uses one JVP per color. `"bwd"` colors rows and uses one VJP
per color.
"""

AsdexMode = Literal["fwd", "rev"]
"""The mode names asdex uses for a Jacobian coloring, where `"rev"` means `"bwd"`."""


def convert_direction_to_asdex_mode(
    jac: JacobianDirection | None,
) -> AsdexMode | None:
    """Convert a Lineax direction into the mode name that asdex uses."""
    match jac:
        case "bwd":
            return "rev"
        case "fwd" | None:
            return jac
        case _:
            assert_never(jac)


def convert_asdex_mode_to_direction(mode: str) -> JacobianDirection:
    """Convert an asdex mode name into the Lineax direction."""
    match mode:
        case "fwd":
            return "fwd"
        case "rev":
            return "bwd"
        case _:
            raise ValueError(
                f"A Jacobian coloring must have mode `fwd` or `rev`, got `{mode}`."
            )


def transpose_direction(jac: JacobianDirection | None) -> JacobianDirection | None:
    """Swap `"fwd"` and `"bwd"`, and keep None."""
    match jac:
        case "fwd":
            return "bwd"
        case "bwd":
            return "fwd"
        case None:
            return None
        case _:
            assert_never(jac)


def read_coloring_indices(
    coloring: ColoredPattern,
) -> tuple[Integer[np.ndarray, "nse 2"], tuple[int, ...]]:
    """Read the COO index array and the shape from a coloring as concrete numpy data.

    The row and column indices that an asdex coloring contains are always concrete, so
    this never reads a traced array.
    """
    sparsity = coloring.sparsity
    indices = np.stack([np.asarray(sparsity.rows), np.asarray(sparsity.cols)], axis=1)
    return indices, tuple(sparsity.shape)


def move_coloring_to_entries(
    coloring: ColoredPattern,
    indices: Integer[np.ndarray, "nse 2"],
    shape: tuple[int, ...],
    mode: AsdexMode,
) -> ColoredPattern:
    """Build a coloring with the colors from `coloring` on a new list of entries.

    The colors belong to rows or columns, not to entries. So the same colors stay valid
    when the entries change order, and also when the pattern is transposed and `mode` is
    swapped at the same time.
    """
    sparsity = SparsityPattern.from_coo(
        indices[:, 0], indices[:, 1], (shape[0], shape[1])
    )
    return ColoredPattern(
        sparsity=sparsity,
        colors=coloring.colors,
        num_colors=coloring.num_colors,
        symmetric=False,
        mode=mode,
    )


def find_reusable_mode(coloring: ColoredPattern) -> AsdexMode | None:
    """Return the mode that a plain row or column coloring has, or None for any other
    kind.

    Only a plain coloring can move to new entries with `move_coloring_to_entries`. A
    symmetric (star) coloring has extra structure that is tied to its entries.
    """
    if coloring.symmetric:
        return None
    match coloring.mode:
        case "fwd":
            return "fwd"
        case "rev":
            return "rev"
        case _:
            return None


def transpose_coloring(coloring: ColoredPattern) -> ColoredPattern | None:
    """Return a coloring for the transposed pattern, or None if it cannot be reused.

    A column coloring for a matrix is a row coloring for its transpose, so the colors
    stay valid when the mode is swapped. A symmetric (star) coloring has extra structure
    that is not valid for the transpose, so the result is None and the transposed tag is
    colored again.
    """
    mode = find_reusable_mode(coloring)
    if mode is None:
        return None
    indices, shape = read_coloring_indices(coloring)
    transposed_mode: AsdexMode = "rev" if mode == "fwd" else "fwd"
    return move_coloring_to_entries(
        coloring, indices[:, ::-1], shape[::-1], transposed_mode
    )
