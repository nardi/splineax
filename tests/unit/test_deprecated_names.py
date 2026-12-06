"""Tests for the deprecated aliases of the renamed public names."""

import importlib
import warnings
from types import ModuleType

import pytest

_RENAMED_NAMES = [
    ("splineax", "stateful_solve_transform", "splineax", "thread_solver_state"),
    ("splineax", "sparsity_pattern_tag", "splineax", "create_sparsity_pattern_tag"),
    ("splineax", "sparsity_coloring_tag", "splineax", "create_sparsity_coloring_tag"),
    ("splineax", "TrackingSolverState", "splineax", "SolutionTrackingSolverState"),
    ("splineax", "ReuseOptions", "splineax", "FactorizationReuseOptions"),
    (
        "splineax.solvers",
        "operator_pattern_tag",
        "splineax.operators",
        "find_sparsity_pattern_tag",
    ),
    (
        "splineax.solvers",
        "sparsity_pattern_tag",
        "splineax.operators",
        "create_sparsity_pattern_tag",
    ),
    (
        "splineax.solvers",
        "TrackingSolverState",
        "splineax.solvers",
        "SolutionTrackingSolverState",
    ),
    (
        "splineax.solvers",
        "ReuseOptions",
        "splineax.solvers",
        "FactorizationReuseOptions",
    ),
    ("splineax.solvers", "ReorderingScheme", "splineax.solvers", "SpsolveReordering"),
    (
        "splineax.operators",
        "sparsity_coloring_tag",
        "splineax.operators",
        "create_sparsity_coloring_tag",
    ),
]
"""Each old name with its module, and the new name with the module that exports it."""


def _import_with_empty_deprecation_cache(module_name: str) -> ModuleType:
    """Import a module and clear the cache of its `__getattr__`.

    The cache holds each deprecated name after its first lookup, and a cached lookup
    emits no warning.
    """
    module = importlib.import_module(module_name)
    # The type of a module `__getattr__` has no `cache_clear`, so it is read by name.
    getattr(module.__getattr__, "cache_clear")()
    return module


@pytest.mark.parametrize(
    ("old_module", "old_name", "new_module", "new_name"), _RENAMED_NAMES
)
def test_deprecated_name_warns_and_returns_the_renamed_object(
    old_module: str, old_name: str, new_module: str, new_name: str
) -> None:
    """An old name emits a `DeprecationWarning` that names the new name, and returns
    the same object as the new name."""
    module = _import_with_empty_deprecation_cache(old_module)
    with pytest.warns(DeprecationWarning, match=new_name):
        old_object = getattr(module, old_name)
    assert old_object is getattr(importlib.import_module(new_module), new_name)


@pytest.mark.parametrize(
    ("old_module", "old_name", "new_module", "new_name"), _RENAMED_NAMES
)
def test_deprecated_name_is_importable(
    old_module: str, old_name: str, new_module: str, new_name: str
) -> None:
    """A `from ... import` statement of an old name works and emits the warning."""
    _import_with_empty_deprecation_cache(old_module)
    namespace: dict[str, object] = {}
    with pytest.warns(DeprecationWarning):
        exec(f"from {old_module} import {old_name}", namespace)
    new_object = getattr(importlib.import_module(new_module), new_name)
    assert namespace[old_name] is new_object


@pytest.mark.parametrize("module_name", ["splineax", "splineax.solvers"])
def test_unknown_name_raises_attribute_error(module_name: str) -> None:
    """A name that is not exported and not deprecated raises `AttributeError`."""
    module = importlib.import_module(module_name)
    with pytest.raises(AttributeError, match="no_such_name"):
        getattr(module, "no_such_name")


def test_current_names_emit_no_warning() -> None:
    """The new names and the names that kept their name emit no warning."""
    import splineax

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for name in dir(splineax):
            getattr(splineax, name)
