"""Demonstrations for the deprecated import paths below `splineax.operators`."""

import pytest

import splineax
import splineax.operators


@pytest.mark.parametrize(
    ("old_name", "new_name"),
    [
        ("BCOOLinearOperator", "BCOOLinearOperator"),
        ("BCSRLinearOperator", "BCSRLinearOperator"),
        ("JacobianDirection", "JacobianDirection"),
        ("materialise_as_bcoo", "materialise_as_bcoo"),
        ("sparsity_coloring_tag", "create_sparsity_coloring_tag"),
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
    splineax.operators.__getattr__.cache_clear()
    with pytest.warns(DeprecationWarning, match=f"Use splineax.{new_name}"):
        value = getattr(splineax.operators, old_name)
    assert value is getattr(splineax, new_name)
