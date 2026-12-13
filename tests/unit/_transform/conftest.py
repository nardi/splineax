"""Reference systems and helper functions for the tests of `splineax._transform`."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import cast

import jax
import jax.numpy as jnp
import lineax as lx
import numpy as np
import pytest
from jax import make_jaxpr
from jax.experimental.sparse import BCOO
from jax.extend.core import Jaxpr, JaxprEqn, Literal
from lineax._solve import linear_solve_p

import splineax as splx
from splineax._transform._equations import JaxprArgs, JaxprReturn, JaxprValue
from splineax._transform._protocols import NestedInterpreter, PrimitiveThreader
from splineax._transform.primitives import PRIMITIVE_THREADERS

# Kept as float64 numpy arrays. This module is imported before x64 is enabled, so a
# `jnp` constant here would round to float32 and then mismatch the float64 arrays the
# tests build under the fixture. The helpers convert to `jnp` inside the tests instead.
DENSE_MATRIX = np.array([[10.0, 2.0, 0.0], [3.0, 14.0, 5.0], [0.0, 6.0, 18.0]])


FIRST_RIGHT_HAND_SIDE = np.array([1.0, 2.0, 3.0])


SECOND_RIGHT_HAND_SIDE = np.array([3.0, 2.0, 1.0])


def create_matrix() -> jax.Array:
    """Return `DENSE_MATRIX` as a JAX array."""
    return jnp.asarray(DENSE_MATRIX)


def create_first_right_hand_side() -> jax.Array:
    """Return `FIRST_RIGHT_HAND_SIDE` as a JAX array."""
    return jnp.asarray(FIRST_RIGHT_HAND_SIDE)


def create_second_right_hand_side() -> jax.Array:
    """Return `SECOND_RIGHT_HAND_SIDE` as a JAX array."""
    return jnp.asarray(SECOND_RIGHT_HAND_SIDE)


def create_sparse_indices() -> jax.Array:
    """Return the indices of `DENSE_MATRIX` in `BCOO` format."""
    return BCOO.fromdense(create_matrix()).indices


def create_sparse_data() -> jax.Array:
    """Return the stored values of `DENSE_MATRIX` in `BCOO` format."""
    return BCOO.fromdense(create_matrix()).data


def create_two_solve_function(
    tag: object, solver: lx.AbstractLinearSolver | None = None
):
    """A function that solves one matrix against two right-hand sides, sharing a
    pattern.

    Solves with `KLU` unless another `solver` is given.
    """
    indices = create_sparse_indices()
    solver = splx.KLU() if solver is None else solver

    def fn(data: jax.Array, b1: jax.Array, b2: jax.Array):
        operator = splx.BCOOLinearOperator(
            BCOO((data, indices), shape=(3, 3)), tags=tag
        )
        x1 = lx.linear_solve(operator, b1, solver).value
        x2 = lx.linear_solve(operator, b2, solver).value
        return x1, x2

    return fn


def count_primitive(jaxpr, needle: str) -> int:
    """Count equations whose primitive name, or the `name` of the FFI target the
    equation calls, contains `needle`, recursing into sub-jaxprs."""
    total = 0
    for eqn in jaxpr.eqns:
        target = eqn.params.get("name")
        if needle in eqn.primitive.name or (
            isinstance(target, str) and needle in target
        ):
            total += 1
        for value in eqn.params.values():
            inner = getattr(value, "jaxpr", value)
            if hasattr(inner, "eqns"):
                total += count_primitive(inner, needle)
    return total


def create_custom_jvp_solve(tag: object, solver: lx.AbstractLinearSolver | None = None):
    """A `custom_jvp` function that solves `A x = b` for the values of `A`, with its own
    rule.

    The rule solves the tangent system `A dx = db - dA x` with the same solver, so a
    solve appears in the primal and in the rule. Solves with `KLU` unless another
    `solver` is given.
    """
    indices = create_sparse_indices()
    solver = splx.KLU() if solver is None else solver

    def operator_of(data: jax.Array) -> splx.BCOOLinearOperator:
        return splx.BCOOLinearOperator(BCOO((data, indices), shape=(3, 3)), tags=tag)

    @jax.custom_jvp
    def solve(data: jax.Array, right_hand_side: jax.Array) -> jax.Array:
        return lx.linear_solve(operator_of(data), right_hand_side, solver).value

    @solve.defjvp
    def solve_jvp(primals, tangents):
        data, right_hand_side = primals
        data_tangent, right_hand_side_tangent = tangents
        solution = solve(data, right_hand_side)
        tangent_right_hand_side = right_hand_side_tangent - operator_of(
            data_tangent
        ).mv(solution)
        solution_tangent = lx.linear_solve(
            operator_of(data), tangent_right_hand_side, solver
        ).value
        return solution, solution_tangent

    return solve


def create_fresh_system(size: int) -> tuple[jax.Array, object]:
    """A tridiagonal matrix of this size and its sparsity tag.

    `lineax` caches the trace of a solve for each solver and shape. A cached trace has
    the records of the profile that was active when `lineax` made it. A test that counts
    records uses a size that no other test uses.
    """
    dense = 3.0 * jnp.eye(size) - jnp.eye(size, k=1) - jnp.eye(size, k=-1)
    return dense, splx.create_sparsity_pattern_tag(BCOO.fromdense(dense))


CUDSS_ANALYZE_TARGET = "spineax_token_analyze"
"""The FFI target name prefix of cuDSS's analysis phase, one per dtype."""


def create_loop_only_while_function(tag: object):
    """A function that solves only in a `while_loop`, with no solve before the loop."""
    indices = create_sparse_indices()

    def fn(data: jax.Array, b: jax.Array):
        operator = splx.BCOOLinearOperator(
            BCOO((data, indices), shape=(3, 3)), tags=tag
        )

        def body(carry):
            i, x = carry
            return i + 1, lx.linear_solve(operator, x + b, splx.KLU()).value

        _, final = jax.lax.while_loop(lambda c: c[0] < 3, body, (0, b))
        return final

    return fn


def record_threader_calls(
    monkeypatch: pytest.MonkeyPatch, primitive_name: str
) -> list[str]:
    """Replace a registered handler with a wrapper, and return the list that the wrapper
    fills with the name of the primitive for each call.

    The wrapper calls the original handler, so the transform gives the same results.
    """
    original = PRIMITIVE_THREADERS[primitive_name]
    calls: list[str] = []

    def recording_threader(
        interpreter: NestedInterpreter, eqn: JaxprEqn, operands: JaxprArgs
    ) -> JaxprReturn:
        calls.append(eqn.primitive.name)
        return original(interpreter, eqn, operands)

    monkeypatch.setitem(
        cast(dict[str, PrimitiveThreader], PRIMITIVE_THREADERS),
        primitive_name,
        recording_threader,
    )
    return calls


def find_first_solve(
    function: Callable[..., object], *arguments: jax.Array
) -> tuple[JaxprEqn, list[JaxprValue]]:
    """Return the first `linear_solve_p` equation in the jaxpr of `function`, and the
    values of its operands.

    The function evaluates the equations before the solve with their own primitives, and
    it looks into the bodies of `pjit` equations.
    """
    closed = make_jaxpr(function)(*arguments)

    def evaluate(
        jaxpr: Jaxpr, consts: Sequence[JaxprValue], values: Sequence[JaxprValue]
    ) -> tuple[JaxprEqn, list[JaxprValue]] | list[JaxprValue]:
        environment = dict(zip(jaxpr.constvars, consts))
        environment.update(zip(jaxpr.invars, values))
        for eqn in jaxpr.eqns:
            operands = [
                atom.val if isinstance(atom, Literal) else environment[atom]
                for atom in eqn.invars
            ]
            if eqn.primitive is linear_solve_p:
                return eqn, operands
            if eqn.primitive.name in ("pjit", "jit"):
                inner = eqn.params["jaxpr"]
                outputs = evaluate(inner.jaxpr, inner.consts, operands)
                if isinstance(outputs, tuple):
                    return outputs
            else:
                bind_params = eqn.primitive.get_bind_params(eqn.params)
                result = eqn.primitive.bind(*operands, **bind_params)
                outputs = list(result) if eqn.primitive.multiple_results else [result]
            environment.update(zip(eqn.outvars, outputs))
        return [
            atom.val if isinstance(atom, Literal) else environment[atom]
            for atom in jaxpr.outvars
        ]

    found = evaluate(closed.jaxpr, closed.consts, arguments)
    assert isinstance(found, tuple), "The function contains no solve."
    return found
