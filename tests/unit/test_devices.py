"""Demonstrations for `splineax._devices`."""

import jax
import jax.numpy as jnp
import pytest

from splineax._devices import ensure_device_platform, is_cuda_backend_available


def test_ensure_device_platform_returns_the_arguments_on_the_platform() -> None:
    """`ensure_device_platform` returns the arguments on the right platform.

    The platform is `cuda` if the default backend of JAX is `gpu` and `cpu` otherwise. A
    call to `ensure_device_platform` with this platform returns the arguments unchanged.
    """
    platform = "cuda" if jax.default_backend() == "gpu" else "cpu"
    arguments = jnp.arange(3.0)
    result = ensure_device_platform(arguments, platform, "Wrong platform.")
    assert jnp.array_equal(result, arguments)


def test_ensure_device_platform_raises_the_message_on_another_platform() -> None:
    """`ensure_device_platform` raises on another platform.

    The test uses a platform that differs from the default backend of JAX. When the
    result is awaited, `ensure_device_platform` raises an exception that contains the
    given message.
    """
    platform = "cpu" if jax.default_backend() != "cpu" else "cuda"
    with pytest.raises(Exception, match="Not on the platform."):
        jax.block_until_ready(
            ensure_device_platform(jnp.ones(3), platform, "Not on the platform.")
        )


def test_ensure_device_platform_raises_under_jit() -> None:
    """`ensure_device_platform` also checks the platform inside `jax.jit`.

    The check runs when the computation runs, so a traced call raises as well. The test
    uses a platform that differs from the default backend of JAX and expects the given
    message.
    """
    platform = "cpu" if jax.default_backend() != "cpu" else "cuda"
    checked = jax.jit(lambda value: ensure_device_platform(value, platform, "Wrong."))
    with pytest.raises(Exception, match="Wrong."):
        jax.block_until_ready(checked(jnp.ones(3)))


def test_is_cuda_backend_available_matches_the_devices() -> None:
    """`is_cuda_backend_available` reports whether JAX has a CUDA device.

    The function returns true if `jax.devices` finds a CUDA device. It returns false if
    `jax.devices` raises a `RuntimeError`. A second call returns the same value.
    """
    try:
        expected = bool(jax.devices("cuda"))
    except RuntimeError:
        expected = False
    assert is_cuda_backend_available() is expected
    assert is_cuda_backend_available() is expected
