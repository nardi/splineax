"""Tests for the profile stack in `splineax._profiling._context`."""

from __future__ import annotations

import threading
from collections.abc import Callable

import equinox as eqx
import jax
import jax.numpy as jnp
import pytest
from jax.experimental.sparse import BCOO
from jaxtyping import Array

import splineax as splx
from splineax._profiling._context import (
    find_active_profile,
    find_callback_profile,
    pop_profile,
    profiling_active,
    push_profile,
)
from splineax._profiling._recording import record_operation

from ..conftest import RIGHT_HAND_SIDE, SQUARE_MATRIX


def _compile_probe_under(profile: splx.SolveProfile) -> Callable[[Array], Array]:
    """Compile a function that records one `probe` operation each time it runs.

    The function is traced while `profile` is entered, which is what puts the record
    into the traced program. The returned function can then be run on any thread, at any
    time.
    """

    def probe(value: Array) -> Array:
        return record_operation(value, "probe") + 1.0

    with profile:
        return jax.jit(probe).lower(jnp.zeros(())).compile()


def _run_on_another_thread(compiled: Callable[[Array], Array]) -> None:
    """Run `compiled` to completion on a new thread, which has no profile entered."""
    worker = threading.Thread(
        target=lambda: jax.block_until_ready(compiled(jnp.zeros(())))
    )
    worker.start()
    worker.join()


def test_push_and_pop_profile_change_the_active_profile() -> None:
    """`push_profile` and `pop_profile` change the active profile.

    `push_profile` makes a profile the active one, and `pop_profile` removes it. The
    profiles form a stack on each thread. The innermost profile is the active one.
    """
    outer = splx.create_solve_profile()
    inner = splx.create_solve_profile()
    push_profile(outer)
    push_profile(inner)
    assert find_active_profile() is inner
    pop_profile(inner)
    assert find_active_profile() is outer
    pop_profile(outer)
    assert find_active_profile() is None


def test_profiling_active_is_true_only_inside_a_profile() -> None:
    """`profiling_active` is true only inside a profile.

    `profiling_active` returns whether a profile is entered on this thread.
    """
    assert not profiling_active()
    with splx.create_solve_profile():
        assert profiling_active()
    assert not profiling_active()


def test_find_callback_profile_uses_the_profile_open_on_another_thread() -> None:
    """A callback lookup finds a profile open on another thread.

    `find_callback_profile` returns an open profile when the thread has none. A thread
    that entered no profile still finds the profile that another thread entered. The
    lookup returns None when no profile is open on any thread.
    """
    profile = splx.create_solve_profile()
    found: list[object] = []
    worker = threading.Thread(target=lambda: found.append(find_callback_profile()))
    assert find_callback_profile() is None
    with profile:
        worker.start()
        worker.join()
    assert found == [profile]


def test_no_active_profile_outside_context() -> None:
    """No profile is active outside a profile context.

    With no `SolveProfile` entered, there is no active profile, so nothing is recorded.
    """
    assert find_active_profile() is None
    with splx.create_solve_profile():
        assert find_active_profile() is not None
    assert find_active_profile() is None


def test_callback_on_another_thread_reaches_the_open_profile() -> None:
    """A callback on another thread reaches the open profile.

    A callback on a thread without a profile reaches the profile open elsewhere. XLA
    runs larger programs on threads of its own, so this case is the normal one for them,
    not an edge case.
    """
    profile = splx.create_solve_profile()
    compiled = _compile_probe_under(profile)
    with profile:
        _run_on_another_thread(compiled)
    assert [record.operation for record in profile.records] == ["probe"]


def test_callback_after_the_profile_closes_records_nothing() -> None:
    """A callback after the profile closes records nothing.

    Once the `with` block is over, no profile is open. A callback that fires later on
    any thread is dropped and does not reach the closed profile.
    """
    profile = splx.create_solve_profile()
    compiled = _compile_probe_under(profile)
    _run_on_another_thread(compiled)
    assert profile.records == []


def test_callback_prefers_the_profile_of_its_own_thread() -> None:
    """A callback prefers the profile of its own thread.

    A profile is open on another thread too. A callback that fires on a thread that has
    its own profile entered appends to that profile.
    """
    outer = splx.create_solve_profile()
    inner = splx.create_solve_profile()
    compiled = _compile_probe_under(inner)
    with outer:
        with inner:
            jax.block_until_ready(compiled(jnp.zeros(())))
    assert outer.records == []
    assert [record.operation for record in inner.records] == ["probe"]


@pytest.mark.cpu_only
def test_independent_profiles_do_not_cross_talk(enable_x64: None) -> None:
    """Independent profiles do not share records.

    A second profile, entered after the first exited, gets all the new records. The
    first profile keeps its record count.
    """
    operator = splx.BCOOLinearOperator(BCOO.fromdense(SQUARE_MATRIX))

    profile1 = splx.create_solve_profile()
    with profile1:
        _, state = splx.linear_solve(operator, RIGHT_HAND_SIDE, splx.KLU())
        state.release()
    first_count = len(profile1.records)
    assert first_count > 0

    profile2 = splx.create_solve_profile()
    with profile2:
        _, state = splx.linear_solve(operator, RIGHT_HAND_SIDE, splx.KLU())
        state.release()
    assert len(profile1.records) == first_count
    assert len(profile2.records) > 0


@pytest.mark.cpu_only
def test_reentering_same_profile_accumulates(enable_x64: None) -> None:
    """A profile that is entered again adds new records.

    If the same `SolveProfile` is entered again, it keeps its records and adds more.
    """
    operator = splx.BCOOLinearOperator(BCOO.fromdense(SQUARE_MATRIX))
    profile = splx.create_solve_profile()
    with profile:
        _, state = splx.linear_solve(operator, RIGHT_HAND_SIDE, splx.KLU())
        state.release()
    first_count = len(profile.records)
    with profile:
        _, state = splx.linear_solve(operator, RIGHT_HAND_SIDE, splx.KLU())
        state.release()
    assert len(profile.records) > first_count


@pytest.mark.cpu_only
def test_call_outside_block_after_entering_records_nothing_further(
    enable_x64: None,
) -> None:
    """A call after the profile exited records nothing.

    A compiled function called after its profile exited records nothing further. The
    callback in that compiled executable looks up the active profile each time it fires.
    It finds none and does nothing, so it does not append to a profile whose `with`
    block has closed.
    """
    sparsity = BCOO.fromdense(SQUARE_MATRIX)
    indices, shape = sparsity.indices, sparsity.shape

    @eqx.filter_jit
    def run(data: Array) -> int:
        operator = splx.BCOOLinearOperator(
            BCOO((data, indices), shape=shape, indices_sorted=True)
        )
        _, state = splx.linear_solve(operator, RIGHT_HAND_SIDE, splx.KLU())
        state.release()
        return state.shape[0]

    profile = splx.create_solve_profile()
    with profile:
        run(sparsity.data)
    first_count = len(profile.records)
    assert first_count > 0

    # Same shape, so this is a cache hit against the executable built above, and it runs
    # outside any profile.
    run(sparsity.data)
    assert len(profile.records) == first_count


@pytest.mark.cpu_only
def test_function_compiled_outside_context_records_nothing(enable_x64: None) -> None:
    """A function compiled outside a profile records nothing.

    A function compiled before a profile block records nothing when called inside it.
    Tracing happens at profile time, so the function emits no callbacks when it is later
    called inside the block. This is a documented limitation.
    """
    sparsity = BCOO.fromdense(SQUARE_MATRIX)
    indices, shape = sparsity.indices, sparsity.shape

    @eqx.filter_jit
    def run(data: Array) -> int:
        operator = splx.BCOOLinearOperator(
            BCOO((data, indices), shape=shape, indices_sorted=True)
        )
        _, state = splx.linear_solve(operator, RIGHT_HAND_SIDE, splx.KLU())
        state.release()
        return state.shape[0]

    # Compile (and run) once outside any profile, so the cached computation has no
    # callbacks.
    run(sparsity.data)
    profile = splx.create_solve_profile()
    with profile:
        run(sparsity.data)
    assert profile.records == []
