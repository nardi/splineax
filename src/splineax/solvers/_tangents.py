"""Helpers for the symbolic zero tangents in custom JVP rules.

A custom JVP rule with `symbolic_zeros=True` receives `SymbolicZero` leaves for the
inputs without a tangent. These helpers create such zeros, test for them and replace
them. The rule of `linear_solve` uses them to skip a tangent solve when no input has a
tangent. The transform uses them to rebuild a `custom_jvp` rule that expects arrays.
"""

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.tree_util as jtu
import numpy as np
from jax._src.ad_util import SymbolicZero  # noqa: PLC2701
from jaxtyping import Array, PyTree


def create_symbolic_zero_tangents(primal: PyTree) -> PyTree:
    """The all-zero tangent pytree matching `primal`, one `SymbolicZero` per leaf.

    A custom JVP rule must return tangent outputs with the same container structure as
    the primal outputs, and a solve returns a rich pytree: the solution value, the
    RESULTS code, the stats, and the solver state. `SymbolicZero` leaves keep both
    structures equal (unlike `Zero`, which is itself a pytree node and would change the
    structure) while telling JAX no tangent flows there. Only the solution value carries
    a real tangent.

    A leaf that is not an array, such as the function inside a stored
    `lineax.JacobianLinearOperator`, gets `None`. `_StaticOutputs` drops those leaves
    from the primal outputs too, so both structures still match.
    """
    return jtu.tree_map(
        lambda x: (
            SymbolicZero(jax.typeof(x).to_tangent_aval()) if eqx.is_array(x) else None
        ),
        primal,
    )


def has_tangent(tangent: PyTree) -> bool:
    """Whether a tangent pytree holds any leaf that is not a symbolic zero."""
    return any(type(t) is not SymbolicZero for t in jtu.tree_leaves(tangent))


def check_zero_tangent(tangent: PyTree, name: str) -> None:
    """Raise if a tangent pytree holds any leaf that is not a symbolic zero.

    The solver, the options, and the state are constants of the differentiation: the
    factorization does not depend differentiably on anything, so a tangent on them
    means the caller differentiated something the solve cannot thread through.
    """
    if has_tangent(tangent):
        raise ValueError(
            f"`splineax.linear_solve` received a tangent for `{name}`, which is a "
            "constant of the solve and cannot be differentiated."
        )


def create_zero_tangent_array(zero: SymbolicZero) -> Array | np.ndarray:
    """Return the array of zeros that a symbolic zero tangent stands for.

    The tangent of an integer or boolean value has the dtype `float0`, which only NumPy
    can create.
    """
    if zero.dtype == jax.dtypes.float0:
        return np.zeros(zero.shape, dtype=jax.dtypes.float0)
    return jnp.zeros(zero.shape, zero.dtype)


def instantiate_tangent(primal: PyTree, tangent: PyTree) -> PyTree:
    """Replace symbolic-zero leaves with concrete zero arrays, keeping real tangents."""
    return jtu.tree_map(
        lambda _, t: create_zero_tangent_array(t) if type(t) is SymbolicZero else t,
        primal,
        tangent,
    )


def replace_symbolic_zeros_with_none(tangent: PyTree) -> PyTree:
    """Replace symbolic-zero leaves with `None`, as equinox's filter JVP expects."""
    return jtu.tree_map(lambda t: None if type(t) is SymbolicZero else t, tangent)
