"""Tests for the parameter layout functions in `splineax._jax_internals`.

The tests of the transform run these functions with the parameters of the installed JAX
version. The tests in this file also cover the layout of the other supported JAX
version, with parameters that the tests create.
"""

import types

import jax
import jax._src
import jax.core
import jax.numpy as jnp
import pytest
from jax.extend.core import ClosedJaxpr

from splineax._jax_internals import (
    as_closed_jaxpr,
    close_rule_jaxpr,
    extend_scan_layout,
    match_jaxpr_type,
    read_backward_cotangents,
    read_scan_layout,
    separate_consts,
)


class _FlatTreeGroup:
    """A group of a flat tree that contains only its values."""

    def __init__(self, num_values: int) -> None:
        self.vals = (None,) * num_values


class _FlatTree:
    """A tuple flat tree that contains the given groups."""

    def __init__(self, *groups: object) -> None:
        self.groups = groups

    def unpack(self) -> tuple[object, ...]:
        """Return the groups."""
        return self.groups


def _create_closed_jaxpr() -> ClosedJaxpr:
    """Return a traced function that closes over an array, so it has a constant."""
    weights = jnp.arange(3.0)
    return jax.make_jaxpr(lambda x: jnp.sin(x) * weights)(jnp.ones(3))


def test_as_closed_jaxpr_wraps_a_jaxpr_without_constants() -> None:
    """A `Jaxpr` gets no constants, and a `ClosedJaxpr` is returned unchanged."""
    closed = jax.make_jaxpr(jnp.sin)(1.0)
    assert as_closed_jaxpr(closed) is closed
    wrapped = as_closed_jaxpr(closed.jaxpr)
    assert wrapped.jaxpr is closed.jaxpr
    assert wrapped.consts == []


def test_match_jaxpr_type_returns_the_type_of_the_original() -> None:
    """The result is a `ClosedJaxpr` or a `Jaxpr`, as the original is."""
    separated, _ = separate_consts(_create_closed_jaxpr())
    assert match_jaxpr_type(separated, separated) is separated
    assert match_jaxpr_type(separated, separated.jaxpr) is separated.jaxpr


def test_close_rule_jaxpr_reads_constants_from_leading_inputs() -> None:
    """A jaxpr that reads its constants from its first inputs gives the same results
    as the original function."""
    closed = _create_closed_jaxpr()
    separated, consts = separate_consts(closed)
    assert consts
    assert not separated.jaxpr.constvars
    rule = close_rule_jaxpr(separated.jaxpr, consts)
    assert len(rule.jaxpr.constvars) == len(consts)
    assert len(rule.jaxpr.invars) == len(closed.jaxpr.invars)
    x = jnp.linspace(0.0, 1.0, 3)
    (expected,) = jax.core.eval_jaxpr(closed.jaxpr, closed.consts, x)
    (actual,) = jax.core.eval_jaxpr(rule.jaxpr, rule.consts, x)
    assert jnp.allclose(actual, expected)


def test_close_rule_jaxpr_keeps_a_jaxpr_with_constant_variables() -> None:
    """A jaxpr that reads its constants from its constant variables is not changed."""
    separated, consts = separate_consts(_create_closed_jaxpr())
    closed = close_rule_jaxpr(separated.jaxpr, consts)
    kept = close_rule_jaxpr(closed.jaxpr, closed.consts)
    assert kept.jaxpr.constvars == closed.jaxpr.constvars
    assert kept.jaxpr.invars == closed.jaxpr.invars


def test_read_scan_layout_of_a_traced_scan() -> None:
    """The counts of a traced `scan` are its constants and its carries."""
    weights = jnp.arange(3.0)

    def body(carry: jax.Array, x: jax.Array) -> tuple[jax.Array, jax.Array]:
        """Add `x` times the weights to the carry, and return the old carry."""
        return carry + x * weights, carry

    traced = jax.make_jaxpr(lambda c, xs: jax.lax.scan(body, c, xs))(
        jnp.zeros(3), jnp.ones((2, 3))
    )
    (eqn,) = [eqn for eqn in traced.jaxpr.eqns if eqn.primitive.name == "scan"]
    num_consts, num_carry = read_scan_layout(eqn.params)
    assert num_carry == 1
    assert num_consts + num_carry + 1 == len(eqn.invars)


def test_read_scan_layout_of_counts() -> None:
    """The counts are read from `num_consts` and `num_carry`."""
    assert read_scan_layout({"num_consts": 2, "num_carry": 3}) == (2, 3)


def test_read_scan_layout_of_flat_trees() -> None:
    """The counts are read from the groups of `ft_in`."""
    ft_in = _FlatTree(_FlatTreeGroup(2), _FlatTreeGroup(3), _FlatTreeGroup(1))
    assert read_scan_layout({"ft_in": ft_in}) == (2, 3)


def test_extend_scan_layout_of_counts() -> None:
    """The counts increase, and the other parameters stay the same."""
    params = {"num_consts": 2, "num_carry": 3, "length": 4}
    extended = extend_scan_layout(params, 1, 5)
    assert extended == {"num_consts": 3, "num_carry": 8, "length": 4}
    assert params["num_consts"] == 2


def test_extend_scan_layout_of_flat_trees(monkeypatch: pytest.MonkeyPatch) -> None:
    """The new constants come before the original constants, and the new carries come
    after the original carries in the inputs and the outputs."""
    flattree = types.SimpleNamespace(
        pack=lambda tree: ("pack", tree), nones=lambda count: ("nones", count)
    )
    monkeypatch.setattr(jax._src, "flattree", flattree, raising=False)
    consts, carry, xs = (_FlatTreeGroup(n) for n in (2, 3, 1))
    carry_out, ys = _FlatTreeGroup(3), _FlatTreeGroup(1)
    params = {"ft_in": _FlatTree(consts, carry, xs), "ft_out": _FlatTree(carry_out, ys)}
    extended = extend_scan_layout(params, 1, 5)
    assert extended["ft_in"] == (
        "pack",
        ((("nones", 1), consts), (carry, ("nones", 5)), xs),
    )
    assert extended["ft_out"] == ("pack", ((carry_out, ("nones", 5)), ys))


def test_read_backward_cotangents_of_cotangents() -> None:
    """Results that are the cotangents are returned as a list."""
    cotangents = (jnp.ones(2), jnp.zeros(3))
    result = read_backward_cotangents(cotangents)
    assert isinstance(result, list)
    assert len(result) == 2
    assert all(read is given for read, given in zip(result, cotangents))


def test_read_backward_cotangents_without_log_entries() -> None:
    """Results that contain the cotangents and the log entries give the cotangents."""
    cotangents = [jnp.ones(2), jnp.zeros(3)]
    result = read_backward_cotangents((cotangents, None))
    assert len(result) == 2
    assert all(read is given for read, given in zip(result, cotangents))
