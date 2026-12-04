"""Tests for `create_sparsity_coloring_tag` in
`splineax.operators._sparsity_detection`."""

from typing import Any, cast

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental.sparse import BCOO

from splineax import create_sparsity_coloring_tag, create_sparsity_pattern_tag
from tests.unit.operators.conftest import banded_function, create_banded_pattern


def test_detected_tag_matches_the_known_pattern() -> None:
    """Detecting the pattern of a function gives the same tag as the known pattern."""
    detected = create_sparsity_coloring_tag(banded_function, jnp.ones(6))
    assert detected == create_sparsity_pattern_tag(create_banded_pattern(6))
    abstract = create_sparsity_coloring_tag(
        banded_function, jax.ShapeDtypeStruct((6,), jnp.float32)
    )
    assert abstract == detected


def test_detection_ravels_pytrees() -> None:
    """A function of pytrees is detected on its raveled input and output."""

    def function(point: dict[str, jax.Array], args: None) -> tuple[jax.Array, ...]:
        del args
        return point["a"] * point["b"], point["a"] ** 2

    tag = create_sparsity_coloring_tag(function, {"a": jnp.ones(2), "b": jnp.ones(2)})
    expected = np.array([[1, 0, 1, 0], [0, 1, 0, 1], [1, 0, 0, 0], [0, 1, 0, 0]])
    assert tag == create_sparsity_pattern_tag(expected.astype(bool))


def test_traced_pattern_is_rejected() -> None:
    """A coloring tag needs concrete indices."""

    @jax.jit
    def build_tag(matrix: BCOO) -> jax.Array:
        create_sparsity_coloring_tag(matrix)
        return matrix.data

    with pytest.raises(TypeError, match="concrete indices"):
        build_tag(create_banded_pattern(6))


def test_function_without_point_is_rejected() -> None:
    """`create_sparsity_coloring_tag` raises `TypeError` for a function without a
    `point`."""
    with pytest.raises(TypeError, match="needs a `point`"):
        create_sparsity_coloring_tag(cast(Any, banded_function))
