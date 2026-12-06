"""Demonstrations for the deprecated names that `splineax` exports."""

import warnings

import pytest

import splineax

RENAMED_NAMES = [
    ("stateful_solve_transform", "thread_solver_state"),
    ("sparsity_pattern_tag", "create_sparsity_pattern_tag"),
    ("sparsity_coloring_tag", "create_sparsity_coloring_tag"),
    ("TrackingSolverState", "SolutionTrackingSolverState"),
    ("ReuseOptions", "FactorizationReuseOptions"),
]
"""Each deprecated top-level name with the name that replaces it."""


@pytest.mark.parametrize(("old_name", "new_name"), RENAMED_NAMES)
def test_deprecated_name_returns_the_renamed_object(
    old_name: str, new_name: str
) -> None:
    """A deprecated name warns and returns the renamed object.

    Reading the old name from `splineax` emits a `DeprecationWarning` that names the new
    name. The result is the object with the new name. The lookup is cached, so the test
    clears the cache before it reads the name.
    """
    splineax.__getattr__.cache_clear()
    with pytest.warns(DeprecationWarning, match=f"Use splineax.{new_name}"):
        old_object = getattr(splineax, old_name)
    assert old_object is getattr(splineax, new_name)


@pytest.mark.parametrize(("old_name", "new_name"), RENAMED_NAMES)
def test_deprecated_name_is_importable(old_name: str, new_name: str) -> None:
    """A `from splineax import` statement works for a deprecated name.

    The statement emits the same warning as a read of the attribute and binds the
    object with the new name.
    """
    splineax.__getattr__.cache_clear()
    namespace: dict[str, object] = {}
    with pytest.warns(DeprecationWarning, match=f"Use splineax.{new_name}"):
        exec(f"from splineax import {old_name}", namespace)
    assert namespace[old_name] is getattr(splineax, new_name)


def test_unknown_name_raises_attribute_error() -> None:
    """A name that is neither exported nor deprecated raises an `AttributeError`.

    The message contains the name that the test reads.
    """
    with pytest.raises(AttributeError, match="no_such_name"):
        getattr(splineax, "no_such_name")


def test_current_names_emit_no_warning() -> None:
    """The names in `dir(splineax)` emit no warning.

    The deprecated names are not in `dir(splineax)`, so a read of each listed name
    raises no warning, also under the filter that turns each warning into an error.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for name in dir(splineax):
            getattr(splineax, name)
