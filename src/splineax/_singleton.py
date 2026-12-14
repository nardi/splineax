"""Contains `Singleton`, a base class for a dataless flag that has one shared instance.

A flag marks one case of a union and carries no data, so its class has no fields. Each
subclass of `Singleton` registers with JAX as a static pytree, so an instance has no
leaves and a loop carry that contains it keeps its structure. `Singleton.__new__` caches
the one instance of each subclass, so `Flag() is Flag()` holds and JAX returns that same
instance when it rebuilds a pytree, because the instance is the static node. The code
compares a value with `value == Flag()`.
"""

from typing import Self, cast

import jax

__all__ = ["Singleton"]

_instances: dict[type, "Singleton"] = {}


class Singleton:
    """Base class for a dataless flag with one shared instance.

    Define a flag with `class Flag(Singleton): ...` and an empty body. Compare a value
    with `value == Flag()`, which is true only for that flag.
    """

    def __init_subclass__(cls, **kwargs: object) -> None:
        """Register each subclass with JAX as a static pytree."""
        super().__init_subclass__(**kwargs)
        jax.tree_util.register_static(cls)

    def __new__(cls) -> Self:
        """Return the cached instance of `cls`, and create it on the first call."""
        instance = _instances.get(cls)
        if instance is None:
            instance = super().__new__(cls)
            _instances[cls] = instance
        return cast(Self, instance)
