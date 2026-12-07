"""Tests for the platform checks in `splineax._devices`."""

import jax
import jax.numpy as jnp
import pytest

from splineax._devices import ensure_device_platform


def test_ensure_device_platform_raises_the_message_on_another_platform() -> None:
    """`ensure_device_platform` raises with the given message on another platform."""
    platform = "cpu" if jax.default_backend() != "cpu" else "cuda"
    with pytest.raises(Exception, match="Not on the platform."):
        jax.block_until_ready(
            ensure_device_platform(jnp.ones(3), platform, "Not on the platform.")
        )
