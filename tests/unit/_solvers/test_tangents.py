"""Demonstrations for `splineax._solvers._tangents`."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax._src.ad_util import SymbolicZero  # noqa: PLC2701

from splineax._solvers._tangents import (
    check_zero_tangent,
    create_symbolic_zero_tangents,
    create_zero_tangent_array,
    has_tangent,
    instantiate_tangent,
    replace_symbolic_zeros_with_none,
)


def test_symbolic_zero_tangents_have_the_structure_of_the_primal() -> None:
    """Symbolic zero tangents have the structure of the primal.

    `create_symbolic_zero_tangents` returns a `SymbolicZero` with the shape of the leaf
    for each array leaf. A leaf that is not an array gets `None`.
    """
    primal = {"values": jnp.ones(3), "name": "label"}

    tangent = create_symbolic_zero_tangents(primal)

    assert isinstance(tangent["values"], SymbolicZero)
    assert tangent["values"].shape == (3,)
    assert tangent["name"] is None


def test_has_tangent_ignores_symbolic_zeros() -> None:
    """`has_tangent` ignores symbolic zeros.

    `has_tangent` is true only if a leaf is not a symbolic zero. A pytree that contains
    only symbolic zeros has no tangent.
    """
    zeros = create_symbolic_zero_tangents((jnp.ones(2), jnp.ones(3)))

    assert not has_tangent(zeros)
    assert has_tangent((zeros[0], jnp.ones(3)))


def test_check_zero_tangent_rejects_a_tangent() -> None:
    """`check_zero_tangent` rejects a tangent that is not zero.

    `check_zero_tangent` raises a `ValueError` that names the argument. Symbolic zeros
    pass the check.
    """
    zeros = create_symbolic_zero_tangents(jnp.ones(2))

    check_zero_tangent(zeros, "solver")
    with pytest.raises(ValueError, match="tangent for `options`"):
        check_zero_tangent(jnp.ones(2), "options")


def test_zero_tangent_array_has_the_shape_of_the_symbolic_zero() -> None:
    """A zero tangent array has the shape of the symbolic zero.

    `create_zero_tangent_array` returns zeros with the shape and dtype of the symbolic
    zero. A tangent on an integer value has the dtype `float0`, so the function returns
    a NumPy array for it.
    """
    float_zero = create_symbolic_zero_tangents(jnp.ones((2, 3)))
    integer_zero = create_symbolic_zero_tangents(jnp.arange(4))

    float_array = create_zero_tangent_array(float_zero)
    integer_array = create_zero_tangent_array(integer_zero)

    assert jnp.array_equal(float_array, jnp.zeros((2, 3)))
    assert isinstance(integer_array, np.ndarray)
    assert integer_array.dtype == jax.dtypes.float0


def test_instantiate_tangent_replaces_only_symbolic_zeros() -> None:
    """`instantiate_tangent` replaces only symbolic zeros.

    `instantiate_tangent` keeps an array tangent. It replaces a symbolic zero with zeros
    that have the shape of the primal.
    """
    primal = (jnp.ones(2), jnp.ones(3))
    tangent = (create_symbolic_zero_tangents(primal[0]), jnp.full(3, 2.0))

    instantiated = instantiate_tangent(primal, tangent)

    assert jnp.array_equal(instantiated[0], jnp.zeros(2))
    assert jnp.array_equal(instantiated[1], jnp.full(3, 2.0))


def test_symbolic_zeros_are_replaced_with_none() -> None:
    """Symbolic zeros become `None`.

    `replace_symbolic_zeros_with_none` marks a leaf without a tangent as `None` and
    keeps an array tangent. Equinox marks such a leaf in the same way.
    """
    primal = (jnp.ones(2), jnp.ones(3))
    tangent = (create_symbolic_zero_tangents(primal[0]), jnp.full(3, 2.0))

    replaced = replace_symbolic_zeros_with_none(tangent)

    assert replaced[0] is None
    assert jnp.array_equal(replaced[1], jnp.full(3, 2.0))
