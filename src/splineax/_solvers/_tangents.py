"""Contains the functions that create, check and replace symbolic zero tangents.

A custom JVP rule with `symbolic_zeros=True` gets a `SymbolicZero` leaf for each input
that has no tangent. The `linear_solve` custom JVP rule uses these functions to skip the
tangent solve if no input has a tangent. `splineax.thread_solver_state` uses them to
call a custom JVP rule that expects arrays.
"""

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.tree_util as jtu
import numpy as np
from jax._src.ad_util import SymbolicZero  # noqa: PLC2701
from jaxtyping import Array, PyTree

__all__ = [
    "create_symbolic_zero_tangents",
    "has_tangent",
    "check_zero_tangent",
    "create_zero_tangent_array",
    "instantiate_tangent",
    "replace_symbolic_zeros_with_none",
]


def create_symbolic_zero_tangents(primal: PyTree) -> PyTree:
    """Return a tangent pytree for `primal` with a `SymbolicZero` for each array leaf.

    A custom JVP rule must return tangent outputs with the same pytree structure as the
    primal outputs. A `SymbolicZero` is a pytree leaf, so it keeps this structure. A
    `Zero` is a pytree node, so it changes the structure.

    A leaf that is not an array, such as the function that a
    `lineax.JacobianLinearOperator` has, gets `None`. `_StaticOutputs` in
    `_linear_solve.py` removes these leaves from the primal outputs, so both structures
    stay equal.
    """
    return jtu.tree_map(
        lambda x: (
            SymbolicZero(jax.typeof(x).to_tangent_aval()) if eqx.is_array(x) else None
        ),
        primal,
    )


def has_tangent(tangent: PyTree) -> bool:
    """Return whether `tangent` has a leaf that is not a symbolic zero."""
    return any(type(t) is not SymbolicZero for t in jtu.tree_leaves(tangent))


def check_zero_tangent(tangent: PyTree, name: str) -> None:
    """Raise an error if `tangent` has a leaf that is not a symbolic zero.

    The solve cannot differentiate with respect to the solver, the options or the solver
    state. A tangent on one of them is an error, and `name` identifies the argument in
    the error message.
    """
    if has_tangent(tangent):
        raise ValueError(
            f"`splineax.linear_solve` received a tangent for `{name}`, which is a "
            "constant of the solve and cannot be differentiated."
        )


def create_zero_tangent_array(zero: SymbolicZero) -> Array | np.ndarray:
    """Return the array of zeros that a symbolic zero tangent stands for.

    A tangent on an integer or boolean value has the dtype `float0`, which only NumPy
    can create.
    """
    if zero.dtype == jax.dtypes.float0:
        return np.zeros(zero.shape, dtype=jax.dtypes.float0)
    return jnp.zeros(zero.shape, zero.dtype)


def instantiate_tangent(primal: PyTree, tangent: PyTree) -> PyTree:
    """Replace each symbolic zero in `tangent` with an array of zeros with its shape and
    dtype."""
    return jtu.tree_map(
        lambda _, t: create_zero_tangent_array(t) if type(t) is SymbolicZero else t,
        primal,
        tangent,
    )


def replace_symbolic_zeros_with_none(tangent: PyTree) -> PyTree:
    """Replace each symbolic zero in `tangent` with `None`, which is how Equinox marks a
    leaf without a tangent."""
    return jtu.tree_map(lambda t: None if type(t) is SymbolicZero else t, tangent)
