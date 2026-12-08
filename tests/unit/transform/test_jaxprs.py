"""Tests for the nested jaxpr search in `splineax.transform._jaxprs`."""

from __future__ import annotations

import jax

from splineax.transform._jaxprs import find_nested_jaxprs


def test_find_nested_jaxprs_reads_raw_jaxprs_in_a_tuple() -> None:
    """A raw `Jaxpr` in a tuple param of an equation is returned as it is."""
    inner = jax.make_jaxpr(lambda value: value + 1.0)(1.0).jaxpr
    equation = jax.make_jaxpr(lambda value: value * 2.0)(1.0).jaxpr.eqns[0]
    nested = find_nested_jaxprs(equation.replace(params={"branches": (inner,)}))
    assert len(nested) == 1
    assert nested[0] is inner
