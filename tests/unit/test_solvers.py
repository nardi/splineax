"""Demonstrations for the solver options and the deprecated import paths below
`splineax.solvers`."""

import warnings

import pytest

import splineax
import splineax.solvers
from splineax.solvers import (
    CuDSSMatrixType,
    CuDSSMemory,
    CuDSSReordering,
    SpsolveReordering,
)


def test_solver_options_have_no_deprecation_warning() -> None:
    """The solver options emit no deprecation warning.

    The solver options are only at the path `splineax.solvers`, so reading them emits no
    warning. The test checks `CuDSSMatrixType`, `CuDSSMemory`, `CuDSSReordering` and
    `SpsolveReordering`. The top-level package does not export them.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        options = [CuDSSMatrixType, CuDSSMemory, CuDSSReordering, SpsolveReordering]
    assert not any(hasattr(splineax, option.__name__) for option in options)


@pytest.mark.parametrize(
    ("old_name", "new_name"),
    [
        ("KLU", "KLU"),
        ("linear_solve", "linear_solve"),
        ("sparse_indices_sorted", "sparse_indices_sorted"),
        ("sparsity_pattern_tag", "create_sparsity_pattern_tag"),
        ("operator_pattern_tag", "find_sparsity_pattern_tag"),
        ("TrackingSolverState", "SolutionTrackingSolverState"),
        ("ReuseOptions", "FactorizationReuseOptions"),
    ],
)
def test_deprecated_path_returns_the_top_level_object(
    old_name: str, new_name: str
) -> None:
    """A deprecated import path returns the top-level object.

    Reading a deprecated name from `splineax.operators` returns the object with the new
    name from `splineax`. The read emits a `DeprecationWarning` that tells the reader to
    use the new name. The lookup is cached, so the test clears the cache before it reads
    the name.
    """
    splineax.solvers.__getattr__.cache_clear()
    with pytest.warns(DeprecationWarning, match=f"Use splineax.{new_name}"):
        value = getattr(splineax.solvers, old_name)
    assert value is getattr(splineax, new_name)


def test_reordering_scheme_points_to_spsolve_reordering() -> None:
    """A deprecated name points to `SpsolveReordering`.

    `ReorderingScheme` is deprecated in favor of `SpsolveReordering` at this path.
    Reading it emits a `DeprecationWarning` that tells the reader to use
    `splineax.solvers.SpsolveReordering`. The read returns `SpsolveReordering`. The test
    clears the lookup cache before it reads the name.
    """
    splineax.solvers.__getattr__.cache_clear()
    with pytest.warns(
        DeprecationWarning, match="Use splineax.solvers.SpsolveReordering"
    ):
        value = splineax.solvers.ReorderingScheme
    assert value is SpsolveReordering
