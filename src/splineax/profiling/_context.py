"""The profiles that are entered on each thread, and the lookup of the active profile.

A record callback looks up its profile when it fires, and a solver checks if a profile
is active when it traces. Both read the state in this module. `SolveProfile` changes it
when it is entered and exited.
"""

import threading
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from splineax.profiling._solve_profile import SolveProfile

_LOCAL = threading.local()
"""The state of each thread: the stack of profiles that the thread entered."""

_OPEN_PROFILES: list["SolveProfile"] = []
"""Every profile that is entered on any thread right now, in the order they were
entered."""

_OPEN_PROFILES_LOCK = threading.Lock()
"""Guards `_OPEN_PROFILES`, which every thread that enters or exits a profile
changes."""


def _read_profile_stack() -> list["SolveProfile"]:
    """Return the stack of profiles that this thread entered, and create it if
    needed."""
    stack = getattr(_LOCAL, "stack", None)
    if stack is None:
        stack = []
        _LOCAL.stack = stack
    return stack


def push_profile(profile: "SolveProfile") -> None:
    """Make `profile` the active profile on this thread, and mark it as open."""
    _read_profile_stack().append(profile)
    with _OPEN_PROFILES_LOCK:
        _OPEN_PROFILES.append(profile)


def pop_profile(profile: "SolveProfile") -> None:
    """Remove the active profile of this thread, and mark `profile` as closed."""
    _read_profile_stack().pop()
    with _OPEN_PROFILES_LOCK:
        _OPEN_PROFILES.remove(profile)


def find_active_profile() -> "SolveProfile | None":
    """Return the innermost open profile on this thread, or None when profiling is
    off."""
    stack = _read_profile_stack()
    return stack[-1] if stack else None


def find_callback_profile() -> "SolveProfile | None":
    """The profile a firing callback appends into, or None when no profile is open.

    A callback fires on the thread that runs the compiled program. That is the thread
    that entered the profile for a small program, but XLA can run a larger one on a
    thread of its own, where no profile is entered. This prefers the profile entered on
    the current thread and otherwise falls back to the most recently entered one that is
    still open. With several threads holding profiles at once, a callback on an XLA
    thread cannot tell which of them it belongs to, so it picks the latest.
    """
    profile = find_active_profile()
    if profile is not None:
        return profile
    with _OPEN_PROFILES_LOCK:
        return _OPEN_PROFILES[-1] if _OPEN_PROFILES else None


def profiling_active() -> bool:
    """Whether a `SolveProfile` is currently entered on this thread."""
    return bool(_read_profile_stack())
