"""Demonstrations for `splineax._operators._sparsity_detection`."""

from typing import Any, cast

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental.sparse import BCOO

from splineax._operators._sparsity_detection import (
    create_example_point,
    create_sparsity_coloring_tag,
    flatten_function,
)
from splineax._operators._sparsity_patterns import create_sparsity_pattern_tag

from .conftest import banded_function, create_banded_pattern


def test_detected_tag_matches_the_known_pattern() -> None:
    """A detected sparsity tag equals the known tag.

    `create_sparsity_coloring_tag` detects the pattern of `banded_function` and gives
    the same tag as `create_sparsity_pattern_tag` for the known banded pattern. An
    abstract input of type `jax.ShapeDtypeStruct` gives an equal tag.
    """
    detected = create_sparsity_coloring_tag(banded_function, jnp.ones(6))
    assert detected == create_sparsity_pattern_tag(create_banded_pattern(6))
    abstract = create_sparsity_coloring_tag(
        banded_function, jax.ShapeDtypeStruct((6,), jnp.float32)
    )
    assert abstract == detected


def test_detection_ravels_pytrees() -> None:
    """Detection works for functions of pytrees.

    A function with a dictionary input and a tuple output is detected on its raveled
    input and output. The detected tag equals the tag of the expected pattern for four
    inputs and four outputs.
    """

    def function(point: dict[str, jax.Array], args: None) -> tuple[jax.Array, ...]:
        del args
        return point["a"] * point["b"], point["a"] ** 2

    tag = create_sparsity_coloring_tag(function, {"a": jnp.ones(2), "b": jnp.ones(2)})
    expected = np.array([[1, 0, 1, 0], [0, 1, 0, 1], [1, 0, 0, 0], [0, 1, 0, 0]])
    assert tag == create_sparsity_pattern_tag(expected.astype(bool))


def test_traced_pattern_is_rejected() -> None:
    """A coloring tag needs a concrete pattern.

    `create_sparsity_coloring_tag` raises a `TypeError` that mentions concrete indices
    when a `jax.jit` function calls it with a traced `BCOO` matrix.
    """

    @jax.jit
    def build_tag(matrix: BCOO) -> jax.Array:
        create_sparsity_coloring_tag(matrix)
        return matrix.data

    with pytest.raises(TypeError, match="concrete indices"):
        build_tag(create_banded_pattern(6))


def test_function_without_point_is_rejected() -> None:
    """A function without an example point is rejected.

    `create_sparsity_coloring_tag` raises a `TypeError` that mentions the missing
    `point` when it receives a function and no point.
    """
    with pytest.raises(TypeError, match="needs a `point`"):
        create_sparsity_coloring_tag(cast(Any, banded_function))


def test_example_point_replaces_shapes_with_zeros() -> None:
    """An example point has zeros in place of abstract leaves.

    `create_example_point` creates a zero array for each `jax.ShapeDtypeStruct` leaf,
    with the dtype of the leaf. A leaf that is an array stays an array with the same
    values.
    """
    point = {
        "abstract": jax.ShapeDtypeStruct((3,), jnp.float32),
        "concrete": jnp.arange(2.0),
    }
    example = create_example_point(point)
    np.testing.assert_array_equal(example["abstract"], np.zeros(3))
    assert example["abstract"].dtype == jnp.float32
    np.testing.assert_array_equal(example["concrete"], np.arange(2.0))


def test_example_point_converts_integers_to_floating_point() -> None:
    """An example point has no integer leaves.

    `create_example_point` converts an integer leaf to an array with an inexact dtype.
    """
    example = create_example_point(jnp.array([1, 2]))
    assert jnp.issubdtype(example.dtype, jnp.inexact)


def test_flattened_function_maps_a_vector_to_a_vector() -> None:
    """A flattened function maps a flat vector to a flat vector.

    `flatten_function` ravels the input and the output of a function. The function of
    the pytree and the function of the flat vector give the same numbers, in the order
    of the pytree leaves.
    """

    def function(point: dict[str, jax.Array]) -> tuple[jax.Array, jax.Array]:
        return point["a"] * 2.0, point["b"] + 1.0

    point = {"a": jnp.array([1.0, 2.0]), "b": jnp.array([3.0])}
    flat_function, flat_point = flatten_function(function, point)
    np.testing.assert_array_equal(flat_point, [1.0, 2.0, 3.0])
    np.testing.assert_array_equal(flat_function(flat_point), [2.0, 4.0, 4.0])
