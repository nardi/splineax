"""Contains each name that `splineax` imports from the internal JAX modules, and the
functions that read and write primitive parameters whose layout differs between JAX
releases.

JAX does not guarantee a stable API for `jax._src` and `jax.interpreters`, and the
parameters of a primitive can change in a minor release. This module isolates these
dependencies, so that a new JAX release needs changes only here. The functions select a
layout from the parameters that an equation has, not from the JAX version number.

JAX 0.10 stores the body of `scan`, `while`, `jit`, `custom_jvp_call` and
`custom_vjp_call` as a `ClosedJaxpr`. JAX 0.11 stores it as a `Jaxpr` without constants.
It also describes the `scan` operands with flat trees in place of `num_consts` and
`num_carry`, and passes the constants of a custom derivative rule as inputs.
"""

from collections.abc import Mapping, Sequence
from typing import Protocol, assert_never, cast

from jax._src.deprecations import deprecation_getattr as deprecation_getattr
from jax._src.interpreters.partial_eval import dce_jaxpr as dce_jaxpr
from jax._src.interpreters.partial_eval import separate_consts as separate_consts
from jax.extend.core import ClosedJaxpr, Jaxpr
from jax.interpreters.ad import Zero as Zero
from jaxtyping import Array

__all__ = [
    "FlatTree",
    "PrimitiveParams",
    "Zero",
    "as_closed_jaxpr",
    "close_rule_jaxpr",
    "dce_jaxpr",
    "deprecation_getattr",
    "extend_scan_layout",
    "match_jaxpr_type",
    "read_backward_cotangents",
    "read_scan_layout",
    "separate_consts",
]

PrimitiveParams = Mapping[str, object]
"""The parameters of a JAX primitive equation, as `JaxprEqn.params` contains them."""


class FlatTree(Protocol):
    """The members of `jax._src.flattree.FlatTree` that this module reads.

    A `scan` describes its operands and outputs with flat trees in JAX 0.11. The class
    is in a private module that JAX 0.10 does not contain, so this Protocol is the type.
    """

    @property
    def vals(self) -> tuple[object, ...]:
        """The values in the tree. A filtered tree contains only the kept values."""
        ...

    def unpack(self) -> tuple["FlatTree", ...]:
        """Return the groups of a tuple tree."""
        ...


def as_closed_jaxpr(jaxpr: Jaxpr | ClosedJaxpr) -> ClosedJaxpr:
    """Return `jaxpr` as a `ClosedJaxpr`. A `Jaxpr` gets an empty list of constants."""
    match jaxpr:
        case ClosedJaxpr():
            return jaxpr
        case Jaxpr():
            return ClosedJaxpr(jaxpr, [])
        case _:
            assert_never(jaxpr)


def match_jaxpr_type(
    separated: ClosedJaxpr, original: Jaxpr | ClosedJaxpr
) -> Jaxpr | ClosedJaxpr:
    """Return `separated` with the type of `original`, so that it can replace `original`
    in the parameters of an equation.

    `separated` must have no constants, as `separate_consts` returns it, because a
    `Jaxpr` cannot contain the constant values.
    """
    match original:
        case ClosedJaxpr():
            return separated
        case Jaxpr():
            return separated.jaxpr
        case _:
            assert_never(original)


def close_rule_jaxpr(jaxpr: Jaxpr, consts: Sequence[object]) -> ClosedJaxpr:
    """Return a jaxpr and its constants from a custom derivative rule as a
    `ClosedJaxpr`.

    The rule functions in the `custom_jvp_call` and `custom_vjp_call` parameters return
    a jaxpr and a list of constant values. In JAX 0.10 the jaxpr reads the constants
    from its constant variables. In JAX 0.11 it reads them from its first input
    variables, so these become the constant variables of the result.
    """
    num_leading_inputs = len(consts) - len(jaxpr.constvars)
    if num_leading_inputs > 0:
        jaxpr = jaxpr.replace(
            constvars=jaxpr.invars[:num_leading_inputs],
            invars=jaxpr.invars[num_leading_inputs:],
        )
    return ClosedJaxpr(jaxpr, list(consts))


def read_backward_cotangents(results: Sequence[object]) -> list[Array | Zero]:
    """Return the cotangents from the results of the backward function that the
    `custom_vjp_call` bind parameters contain.

    In JAX 0.10 the results are the cotangents. In JAX 0.11 the results are the
    cotangents and the log entries of a rule from `defvjp_with_logs`, and the log entries
    are dropped. A cotangent is never a list, so a list as the first result identifies
    the second layout.
    """
    if len(results) == 2 and isinstance(results[0], list):
        results = results[0]
    # The backward function returns an array or a `Zero` for each operand.
    return cast(list[Array | Zero], list(results))


def read_scan_layout(params: PrimitiveParams) -> tuple[int, int]:
    """Return the number of constants and the number of carries of a `scan`.

    The operands of a `scan` are the constants, then the carries, then the stacked
    inputs.
    """
    if "num_consts" in params:
        return cast(int, params["num_consts"]), cast(int, params["num_carry"])
    consts_group, carry_group, _ = cast(FlatTree, params["ft_in"]).unpack()
    return len(consts_group.vals), len(carry_group.vals)


def extend_scan_layout(
    params: PrimitiveParams, num_leading_consts: int, num_trailing_carry: int
) -> dict[str, object]:
    """Return a copy of the `scan` parameters for a body that has more operands.

    The body has `num_leading_consts` new constants before the original constants, and
    `num_trailing_carry` new carries after the original carries. Each new carry is also
    a new output after the original carry outputs.
    """
    extended = dict(params)
    if "num_consts" in params:
        extended["num_consts"] = cast(int, params["num_consts"]) + num_leading_consts
        extended["num_carry"] = cast(int, params["num_carry"]) + num_trailing_carry
        return extended
    # The flat tree module does not exist in JAX 0.10, so it is imported only for a
    # `scan` that has flat tree parameters. The type checker reads the JAX version in
    # the lock file, which can be 0.10.
    from jax._src import flattree  # ty: ignore[unresolved-import]

    consts_group, carry_group, xs_group = cast(FlatTree, params["ft_in"]).unpack()
    carry_out_group, ys_group = cast(FlatTree, params["ft_out"]).unpack()
    extended["ft_in"] = flattree.pack(
        (
            (flattree.nones(num_leading_consts), consts_group),
            (carry_group, flattree.nones(num_trailing_carry)),
            xs_group,
        )
    )
    extended["ft_out"] = flattree.pack(
        ((carry_out_group, flattree.nones(num_trailing_carry)), ys_group)
    )
    return extended
