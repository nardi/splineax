"""Demonstrations for `splineax._singleton`."""

import jax

from splineax._singleton import Singleton


class Flag(Singleton):
    """A dataless flag that the tests use."""


class OtherFlag(Singleton):
    """A second dataless flag that the tests use."""


def test_subclass_has_one_shared_instance() -> None:
    """A subclass of `Singleton` creates its instance one time.

    Each call of the class returns the same object, and another subclass has its own
    instance.
    """
    assert Flag() is Flag()
    assert Flag() is not OtherFlag()
    assert isinstance(Flag(), Singleton)


def test_flag_compares_only_with_itself() -> None:
    """A flag is equal to itself and different from another flag."""
    assert Flag() == Flag()
    assert Flag() != OtherFlag()


def test_flag_is_a_pytree_without_leaves() -> None:
    """A `Singleton` is a static pytree, so it has no leaves.

    JAX returns the same instance when it rebuilds the pytree.
    """
    assert jax.tree_util.tree_leaves(Flag()) == []
    rebuilt = jax.tree_util.tree_map(lambda leaf: leaf, {"flag": Flag()})
    assert rebuilt["flag"] is Flag()


def test_flag_keeps_the_structure_of_a_loop_carry() -> None:
    """A loop carry that contains a flag has the same structure after each step.

    The flag has no leaves, so `jax.lax.while_loop` accepts it in the carry.
    """
    _, flag = jax.lax.while_loop(
        lambda carry: carry[0] < 3, lambda carry: (carry[0] + 1, carry[1]), (0, Flag())
    )
    assert flag is Flag()
