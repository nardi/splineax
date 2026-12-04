"""Demonstrations for `splineax._profiling._render`."""

import pytest

from splineax._profiling._record import ProfileRecord
from splineax._profiling._render import render_profile

_CREATED_CODE = "\033[33m"
"""The ANSI code that marks a new analysis or factorization."""

_REUSED_CODE = "\033[32m"
"""The ANSI code that marks a reused analysis or factorization."""

_DIM_CODE = "\033[2m"
"""The ANSI code that marks an operation that neither creates nor reuses."""

_RESET_CODE = "\033[0m"
"""The ANSI code that ends a colored text."""


def test_render_profile_draws_a_tree_without_color() -> None:
    """A profile renders as an indented tree.

    `render_profile` draws each sequence as an indented tree of records. A
    solver-specific record is nested one level under the generic records. The fields are
    in the display order, and the solver is a prefix of the operation.
    """
    sequences = [
        [
            ProfileRecord("init"),
            ProfileRecord(
                "factor",
                "KLU",
                inputs={"shape": (3, 3), "nse": 5},
                outputs={"reused": False, "rcond": 0.5},
            ),
        ]
    ]
    assert render_profile(sequences, color=False).splitlines() == [
        "solve profile",
        "sequence 0",
        "  init",
        "    KLU.factor[shape=(3, 3), nse=5] => (reused=False, rcond=5.000e-01)",
    ]


def test_render_profile_numbers_each_sequence() -> None:
    """Each sequence has a numbered header.

    `render_profile` writes one header for each sequence. The sequences are numbered
    from zero in the order that the function receives them.
    """
    sequences = [[ProfileRecord("init")], [ProfileRecord("init")]]
    lines = render_profile(sequences, color=False).splitlines()
    assert "sequence 0" in lines
    assert "sequence 1" in lines


def test_render_profile_marks_empty_profile() -> None:
    """An empty profile is marked as empty.

    `render_profile` shows that a profile with no sequences is empty.
    """
    assert render_profile([], color=False).splitlines() == [
        "solve profile",
        "  (empty)",
    ]


def test_render_profile_colors_created_and_reused_operations() -> None:
    """Created and reused operations have different colors.

    `render_profile` uses one color for a new factorization and one for a reuse. The
    header shows the color key only when the colors are on.
    """
    sequences = [
        [
            ProfileRecord("analyze", "KLU"),
            ProfileRecord("solve_with_numeric", "KLU"),
        ]
    ]
    text = render_profile(sequences, color=True)
    assert "key:" in text
    assert f"{_CREATED_CODE}KLU.analyze" in text
    assert f"{_REUSED_CODE}KLU.solve_with_numeric" in text
    assert "\033[" not in render_profile(sequences, color=False)


def test_render_profile_colors_an_update_by_its_outcome() -> None:
    """An update is colored by its outcome.

    `render_profile` colors a generic `update` by whether it reused the factorization.
    An `update` that rebuilt the factorization is created, and an `update` that reused
    it is reused.
    """
    reused = [[ProfileRecord("update", outputs={"outcome": "reused"})]]
    rebuilt = [[ProfileRecord("update", outputs={"outcome": "rebuilt"})]]
    assert _REUSED_CODE in render_profile(reused, color=True)
    assert _CREATED_CODE in render_profile(rebuilt, color=True)


def test_render_profile_leaves_out_empty_fields() -> None:
    """Empty fields are not shown.

    `render_profile` does not show a field with the value None. The records contain such
    a field when a value does not apply to the operation.
    """
    sequences = [[ProfileRecord("init", inputs={"shape": None, "nse": 4})]]
    assert "  init[nse=4]" in render_profile(sequences, color=False)


def test_render_profile_quotes_text_fields() -> None:
    """Text fields are quoted.

    `render_profile` quotes the text fields, so a value with spaces stays readable.
    """
    sequences = [[ProfileRecord("update", outputs={"reason": "pattern changed"})]]
    assert 'reason="pattern changed"' in render_profile(sequences, color=False)


def test_render_profile_decides_color_from_the_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Colors follow the environment by default.

    `render_profile` writes no colors when the argument `color` is None and `NO_COLOR`
    is set. The variable `NO_COLOR` has an effect only when the caller does not force
    the colors. The test runner does not use a terminal, so the colors are off in any
    case.
    """
    monkeypatch.setenv("NO_COLOR", "1")
    sequences = [[ProfileRecord("analyze", "KLU")]]
    assert "\033[" not in render_profile(sequences, color=None)


def test_render_profile_paints_the_color_key_in_the_header() -> None:
    """The header shows the color key in color.

    `render_profile` writes the first line `solve profile   key: created / reused` when
    the argument `color` is True. The word `created` has the created code and the word
    `reused` has the reused code. Each word ends with the reset code.
    """
    record = ProfileRecord("factor", "KLU", outputs={"reused": False})
    text = render_profile([[record]], color=True)
    assert text.splitlines()[0] == (
        "solve profile   key: "
        f"{_CREATED_CODE}created{_RESET_CODE} / {_REUSED_CODE}reused{_RESET_CODE}"
    )


def test_render_profile_dims_an_update_with_another_outcome() -> None:
    """An update with an unknown outcome is dim.

    `render_profile` uses the dim code for a generic `update` record when the outcome
    is neither `reused` nor `rebuilt`. The test uses the outcome `skipped`.
    """
    record = ProfileRecord("update", outputs={"outcome": "skipped"})
    text = render_profile([[record]], color=True)
    assert f"{_DIM_CODE}update" in text
    assert _CREATED_CODE not in text.split("\n", 1)[1]
    assert _REUSED_CODE not in text.split("\n", 1)[1]


@pytest.mark.parametrize(
    ("reused", "expected_code", "other_code"),
    [(False, _CREATED_CODE, _REUSED_CODE), (True, _REUSED_CODE, _CREATED_CODE)],
)
def test_render_profile_colors_a_refactor_by_its_reuse(
    reused: bool, expected_code: str, other_code: str
) -> None:
    """A refactor is colored by whether it reused a factorization.

    A `refactor` record of a solver is created if its output `reused` is false and
    reused if the output is true. The test checks the color code in the rendered text.
    """
    record = ProfileRecord("refactor", solver="KLU", outputs={"reused": reused})
    body = render_profile([[record]], color=True).split("\n", 1)[1]
    assert f"{expected_code}KLU.refactor" in body
    assert other_code not in body
