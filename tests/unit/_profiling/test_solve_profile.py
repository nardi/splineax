"""Tests for `SolveProfile` and `profile_solves` in `splineax._profiling`."""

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
    """A new solve profile is empty.

    `create_solve_profile` returns a `SolveProfile` that contains no records. The
    profile collects records only while it is entered as a context manager.
    """
    profile = create_solve_profile()
    assert isinstance(profile, SolveProfile)
    assert profile.records == []


def test_profile_renders_its_sequences() -> None:
    """A solve profile renders as a tree of sequences.

    A `SolveProfile` renders as a tree of sequences, and `str` returns the same text. A
    generic `init` starts a new sequence, so the records after it belong to it.
    """
    profile = create_solve_profile()
    profile.append_record(ProfileRecord("init"))
    profile.append_record(ProfileRecord("analyze", "KLU"))
    assert len(profile.sequences) == 1
    assert str(profile) == profile.render(color=False)
    assert "KLU.analyze" in str(profile)


def test_empty_block_records_nothing() -> None:
    """An empty profile block records nothing.

    A profile with no solves in it collects no records and has no sequences. It renders
    as empty.
    """
    profile = create_solve_profile()
    with profile:
        pass
    assert profile.records == []
    assert profile.sequences == []
    assert "empty" in profile.render(color=False)


@pytest.mark.cpu_only
def test_two_lineages_are_separate_sequences(enable_x64: None) -> None:
    """Independent solves form separate sequences.

    Two independent lineages in one block form two sequences. Each sequence starts with
    an `init`.
    """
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
    """A profiled function returns its result and a profile.

    A default call returns `(result, profile)` with the records in the profile. The
    profile contains an `init` record.
    """
    sparsity = BCOO.fromdense(SQUARE_MATRIX)
    solve = _make_solve(sparsity.indices, sparsity.shape)
    result, profile = solve(sparsity.data)
    assert result == SQUARE_MATRIX.shape[0]
    assert isinstance(profile, SolveProfile)
    assert "init" in list_operations(profile)


@pytest.mark.cpu_only
def test_profile_solves_enabled_false_skips_profiling(enable_x64: None) -> None:
    """A disabled profiler skips profiling.

    A function decorated with `enabled=False` returns `(result, None)` and profiles
    nothing.
    """
    sparsity = BCOO.fromdense(SQUARE_MATRIX)
    solve = _make_solve(sparsity.indices, sparsity.shape, enabled=False)
    result, profile = solve(sparsity.data)
    assert result == SQUARE_MATRIX.shape[0]
    assert profile is None


@pytest.mark.cpu_only
def test_profile_solves_profiles_repeated_calls(enable_x64: None) -> None:
    """Repeated calls each get a profile.

    Calling a `profile_solves` function that wraps a jitted function twice profiles both
    calls. Both calls use the same input shape. The first call compiles the function
    while its own profile is active, so the compiled executable has profiling callbacks.
    The second call is a cache hit and records into its own new profile, not into the
    first profile, which has already exited.
    """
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
    """The bare decorator profiles like the called form.

    The bare `@profile_solves` form profiles like `@profile_solves()`. It returns the
    result and a `SolveProfile` that contains an `init` record.
    """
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
    """A disabled first call prevents later profiling.

    A first call through `enabled=False` makes later calls return empty profiles. If the
    first call for a shape goes through a wrapper with `enabled=False`, the compiled
    executable for that shape has no profiling callbacks. A later call for the same
    shape through an enabled wrapper returns an empty profile. `profile_solves` cannot
    remove this limit, because JAX compiles once for each shape. To profile a shape, run
    the first call for it with profiling enabled.
    """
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


def test_repr_is_the_rendered_text() -> None:
    """The `repr` of a profile is the same text that `render` returns."""
    profile = splx.create_solve_profile()
    assert repr(profile) == profile.render()
