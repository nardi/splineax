"""Tests for `SolveProfile` and `profile_solves` in `splineax._profiling._solve_profile`."""

from __future__ import annotations

from collections.abc import Callable

import equinox as eqx
import pytest
from jax.experimental.sparse import BCOO
from jaxtyping import Array

import splineax as splx
from splineax._profiling._record import ProfileRecord
from splineax._profiling._solve_profile import (
    SolveProfile,
    create_solve_profile,
    profile_solves,
)

from ..conftest import RIGHT_HAND_SIDE, SQUARE_MATRIX, list_operations


def _make_jitted_solve(indices: Array, shape: tuple[int, ...]) -> Callable[..., int]:
    """Return a jitted function that solves with `KLU` for an array of matrix values."""

    @eqx.filter_jit
    def solve(data: Array) -> int:
        operator = splx.BCOOLinearOperator(
            BCOO((data, indices), shape=shape, indices_sorted=True)
        )
        _, state = splx.linear_solve(operator, RIGHT_HAND_SIDE, splx.KLU())
        state.release()
        return state.shape[0]

    return solve


def _make_solve(
    indices: Array, shape: tuple[int, ...], *, enabled: bool = True
) -> Callable[..., tuple[int, SolveProfile | None]]:
    """Return the jitted solve of `_make_jitted_solve`, wrapped in `profile_solves`."""
    return profile_solves(enabled=enabled)(_make_jitted_solve(indices, shape))


def test_create_solve_profile_returns_an_empty_profile() -> None:
    """`create_solve_profile` returns a `SolveProfile` that contains no records.

    The profile collects records only while it is entered as a context manager.
    """
    profile = create_solve_profile()
    assert isinstance(profile, SolveProfile)
    assert profile.records == []


def test_profile_renders_its_sequences() -> None:
    """A `SolveProfile` renders as a tree of its sequences, and `str` uses the same text.

    A generic `init` starts a new sequence, so the records after it belong to it.
    """
    profile = create_solve_profile()
    profile.append_record(ProfileRecord("init"))
    profile.append_record(ProfileRecord("analyze", "KLU"))
    assert len(profile.sequences) == 1
    assert str(profile) == profile.render(color=False)
    assert "KLU.analyze" in str(profile)


def test_empty_block_records_nothing() -> None:
    """A profile with no solves in it collects no records and renders as empty."""
    profile = create_solve_profile()
    with profile:
        pass
    assert profile.records == []
    assert profile.sequences == []
    assert "empty" in profile.render(color=False)


@pytest.mark.cpu_only
def test_two_lineages_are_separate_sequences(enable_x64: None) -> None:
    """Two independent `init` ... `release` lineages in one block are two sequences."""
    operator = splx.BCOOLinearOperator(BCOO.fromdense(SQUARE_MATRIX))
    profile = create_solve_profile()
    with profile:
        _, first = splx.linear_solve(operator, RIGHT_HAND_SIDE, splx.KLU())
        first.release()
        _, second = splx.linear_solve(operator, RIGHT_HAND_SIDE, splx.KLU())
        second.release()
    assert len(profile.sequences) == 2
    assert all(sequence[0].operation == "init" for sequence in profile.sequences)


@pytest.mark.cpu_only
def test_profile_solves_returns_result_and_profile(enable_x64: None) -> None:
    """A default call returns `(result, profile)` with the records in the profile."""
    sparsity = BCOO.fromdense(SQUARE_MATRIX)
    solve = _make_solve(sparsity.indices, sparsity.shape)
    result, profile = solve(sparsity.data)
    assert result == SQUARE_MATRIX.shape[0]
    assert isinstance(profile, SolveProfile)
    assert "init" in list_operations(profile)


@pytest.mark.cpu_only
def test_profile_solves_enabled_false_skips_profiling(enable_x64: None) -> None:
    """A function decorated with `enabled=False` returns `(result, None)` and profiles
    nothing."""
    sparsity = BCOO.fromdense(SQUARE_MATRIX)
    solve = _make_solve(sparsity.indices, sparsity.shape, enabled=False)
    result, profile = solve(sparsity.data)
    assert result == SQUARE_MATRIX.shape[0]
    assert profile is None


@pytest.mark.cpu_only
def test_profile_solves_profiles_repeated_calls(enable_x64: None) -> None:
    """Calling a `profile_solves`-wrapped jitted function twice with the same input
    shape profiles both calls, not just the first. The first call compiles the function
    while its own profile is active, so the compiled executable carries profiling hooks.
    The second call, a cache hit, then correctly records into its own fresh profile
    rather than the first call's now-exited one."""
    sparsity = BCOO.fromdense(SQUARE_MATRIX)
    solve = _make_solve(sparsity.indices, sparsity.shape)

    _, profile1 = solve(sparsity.data)
    _, profile2 = solve(sparsity.data)

    assert profile1 is not None
    assert profile2 is not None
    assert profile1 is not profile2
    assert len(profile1.records) > 0
    assert len(profile2.records) > 0
    assert profile1.records is not profile2.records


@pytest.mark.cpu_only
def test_profile_solves_bare_decorator(enable_x64: None) -> None:
    """The bare `@profile_solves` form profiles like `@profile_solves()`."""
    sparsity = BCOO.fromdense(SQUARE_MATRIX)
    solve = profile_solves(_make_jitted_solve(sparsity.indices, sparsity.shape))
    result, profile = solve(sparsity.data)
    assert result == SQUARE_MATRIX.shape[0]
    assert isinstance(profile, SolveProfile)
    assert "init" in list_operations(profile)


@pytest.mark.cpu_only
def test_profile_solves_first_call_disabled_forfeits_profiling(
    enable_x64: None,
) -> None:
    """If the very first call for a shape goes through a wrapper with `enabled=False`,
    that shape's compiled executable never gets profiling hooks. A later call for the
    same shape through an enabled wrapper around the same jitted function then returns
    an empty profile. This is the one sharp edge `profile_solves` cannot remove,
    inherent to JAX compiling once per shape: always let the first call for a shape go
    through with profiling enabled if you might ever want to profile it."""
    sparsity = BCOO.fromdense(SQUARE_MATRIX)
    jitted = _make_jitted_solve(sparsity.indices, sparsity.shape)
    disabled = profile_solves(enabled=False)(jitted)
    enabled = profile_solves(jitted)

    # First call for this shape, so no profiling hooks are ever compiled into it.
    disabled(sparsity.data)
    # Same shape and same jitted function, so this is a cache hit against the executable
    # built above.
    _, profile = enabled(sparsity.data)
    assert profile is not None
    assert profile.records == []
