"""Demonstrations for `splineax._transform.primitives`."""

from __future__ import annotations

from collections.abc import Callable

import jax
import jax.numpy as jnp
from jax import make_jaxpr

from splineax._transform.primitives import (
    PRIMITIVE_THREADERS,
    thread_cond,
    thread_custom_jvp_call,
    thread_custom_vjp_call,
    thread_remat,
    thread_scan,
    thread_while,
)


def create_cond_function(operand: jax.Array) -> jax.Array:
    """Select between two branches with `jax.lax.cond`."""
    return jax.lax.cond(operand[0] > 0, lambda: operand * 2.0, lambda: operand)


def create_scan_function(operand: jax.Array) -> jax.Array:
    """Add each element of the operand with `jax.lax.scan`."""
    return jnp.asarray(
        jax.lax.scan(lambda carry, x: (carry + x, carry), 0.0, operand)[0]
    )


def create_while_function(operand: jax.Array) -> jax.Array:
    """Double the operand three times with `jax.lax.while_loop`."""
    return jax.lax.while_loop(
        lambda carry: carry[0] < 3,
        lambda carry: (carry[0] + 1, carry[1] * 2.0),
        (0, operand),
    )[1]


def create_remat_function(operand: jax.Array) -> jax.Array:
    """Call a function that `jax.checkpoint` wraps."""
    return jax.checkpoint(lambda x: x * 2.0)(operand)


@jax.custom_jvp
def double_with_jvp(operand: jax.Array) -> jax.Array:
    """Double the operand, with a custom JVP rule."""
    return operand * 2.0


@double_with_jvp.defjvp
def double_with_jvp_rule(
    primals: tuple[jax.Array], tangents: tuple[jax.Array]
) -> tuple[jax.Array, jax.Array]:
    """Return the doubled primal and the doubled tangent."""
    return double_with_jvp(primals[0]), tangents[0] * 2.0


@jax.custom_vjp
def double_with_vjp(operand: jax.Array) -> jax.Array:
    """Double the operand, with a custom VJP rule."""
    return operand * 2.0


def double_with_vjp_forward(operand: jax.Array) -> tuple[jax.Array, None]:
    """Return the doubled operand and no residuals."""
    return operand * 2.0, None


def double_with_vjp_backward(residuals: None, cotangent: jax.Array) -> tuple[jax.Array]:
    """Return the doubled cotangent."""
    return (cotangent * 2.0,)


double_with_vjp.defvjp(double_with_vjp_forward, double_with_vjp_backward)


def read_primitive_names(function: Callable[[jax.Array], jax.Array]) -> set[str]:
    """Return the names of the primitives in the jaxpr of `function`."""
    jaxpr = make_jaxpr(function)(jnp.ones(3)).jaxpr
    return {eqn.primitive.name for eqn in jaxpr.eqns}


def test_registry_maps_primitive_names_to_handlers() -> None:
    """The registry maps primitive names to handlers.

    `PRIMITIVE_THREADERS` maps the name of a primitive with a body to its handler. The
    names are `cond`, `scan`, `while`, `remat2`, `custom_jvp_call` and
    `custom_vjp_call`. The registry does not contain a handler for `linear_solve_p`,
    because such handlers change the environment of the jaxpr.
    """
    assert dict(PRIMITIVE_THREADERS) == {
        "cond": thread_cond,
        "scan": thread_scan,
        "while": thread_while,
        "remat2": thread_remat,
        "custom_jvp_call": thread_custom_jvp_call,
        "custom_vjp_call": thread_custom_vjp_call,
    }


def test_registry_keys_are_the_names_of_the_primitives_in_a_jaxpr() -> None:
    """Registry keys are the names of primitives in a jaxpr.

    Each key of `PRIMITIVE_THREADERS` is the name that a primitive has in a jaxpr. The
    test traces one function for each handler and checks that the keys are a subset of
    the primitive names in these jaxprs. The interpreter looks up the handler with the
    name of the equation primitive.
    """
    names = set().union(
        read_primitive_names(create_cond_function),
        read_primitive_names(create_scan_function),
        read_primitive_names(create_while_function),
        read_primitive_names(create_remat_function),
        read_primitive_names(double_with_jvp),
        read_primitive_names(double_with_vjp),
    )
    assert set(PRIMITIVE_THREADERS) <= names
