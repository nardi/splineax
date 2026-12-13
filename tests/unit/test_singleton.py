"""Demonstrations for `splineax._singleton`."""

import jax

from splineax._singleton import Singleton


class Flag(Singleton):
    """A dataless flag that the tests use."""


class OtherFlag(Singleton):
    """A second dataless flag that the tests use."""


def test_subclass_has_one_shared_instance() -> None:
    """A `Singleton` subclass has one shared instance.

    A subclass of `Singleton` creates its instance one time. Each call to the class
    returns the same object. Another subclass has its own instance.
    """
    assert Flag() is Flag()
    assert Flag() is not OtherFlag()
    assert isinstance(Flag(), Singleton)


def test_flag_compares_only_with_itself() -> None:
    """A flag is equal only to itself.

    `Flag()` is equal to `Flag()` and different from `OtherFlag()`.
    """
    assert Flag() == Flag()
    assert Flag() != OtherFlag()


def test_flag_is_a_pytree_without_leaves() -> None:
    """A `Singleton` is a pytree without leaves.

    A `Singleton` is a static pytree, so `jax.tree_util.tree_leaves` returns an empty
    list. JAX returns the same instance when `jax.tree_util.tree_map` rebuilds a pytree
    that contains it.
    """
    assert jax.tree_util.tree_leaves(Flag()) == []
    rebuilt = jax.tree_util.tree_map(lambda leaf: leaf, {"flag": Flag()})
    assert rebuilt["flag"] is Flag()


def test_flag_keeps_the_structure_of_a_loop_carry() -> None:
    """A flag keeps the structure of a loop carry.

    A loop carry that contains a flag has the same structure after each step. The flag
    has no leaves, so `jax.lax.while_loop` accepts it in the carry. After three steps
    the carry contains the same flag.
    """
    _, flag = jax.lax.while_loop(
        lambda carry: carry[0] < 3, lambda carry: (carry[0] + 1, carry[1]), (0, Flag())
    )
    assert flag is Flag()
