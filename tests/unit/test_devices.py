"""Tests for the platform checks in `splineax._devices`."""

import jax
import jax.numpy as jnp
import pytest

import splineax._devices as _devices_module
from splineax._devices import ensure_device_platform, is_cuda_backend_available


def test_ensure_device_platform_returns_the_arguments_on_the_platform() -> None:
    """`ensure_device_platform` returns its arguments unchanged on the platform of the
    default backend."""
    platform = "cuda" if is_cuda_backend_available() else "cpu"
    if jax.default_backend() not in {"cpu", "gpu"}:
        pytest.skip("The default backend is neither CPU nor GPU.")
    if jax.default_backend() == "gpu" and platform != "cuda":
        pytest.skip("The GPU is not a CUDA GPU.")
    result = ensure_device_platform((jnp.ones(3), jnp.zeros(2)), platform, "Wrong.")
    assert jnp.allclose(jax.block_until_ready(result[0]), 1.0)
    assert jnp.allclose(result[1], 0.0)


def test_ensure_device_platform_raises_the_message_on_another_platform() -> None:
    """`ensure_device_platform` raises with the given message on another platform."""
    platform = "cpu" if jax.default_backend() != "cpu" else "cuda"
    with pytest.raises(Exception, match="Not on the platform."):
        jax.block_until_ready(
            ensure_device_platform(jnp.ones(3), platform, "Not on the platform.")
        )


def test_is_cuda_backend_available_is_false_without_a_cuda_backend(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`is_cuda_backend_available` returns False when `jax.devices("cuda")` raises."""

    def raise_runtime_error(backend: str) -> list[jax.Device]:
        raise RuntimeError(f"Unknown backend {backend}.")

    is_cuda_backend_available.cache_clear()
    monkeypatch.setattr(_devices_module.jax, "devices", raise_runtime_error)
    try:
        assert is_cuda_backend_available() is False
    finally:
        is_cuda_backend_available.cache_clear()


def test_is_cuda_backend_available_is_true_with_a_cuda_device(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`is_cuda_backend_available` returns True when `jax.devices("cuda")` lists a
    device."""
    is_cuda_backend_available.cache_clear()
    monkeypatch.setattr(_devices_module.jax, "devices", lambda backend: ["device"])
    try:
        assert is_cuda_backend_available() is True
    finally:
        is_cuda_backend_available.cache_clear()
