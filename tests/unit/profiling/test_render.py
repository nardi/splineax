"""Tests for the text rendering in `splineax.profiling._render`."""

from __future__ import annotations

import pytest

import splineax as splx
from splineax.profiling._render import (
    _CREATED,
    _DIM,
    _RESET,
    _REUSED,
    render_profile,
    select_record_color,
)


def test_update_with_another_outcome_is_dim() -> None:
    """An `update` record whose outcome is neither `reused` nor `rebuilt` is dim."""
    record = splx.ProfileRecord(operation="update", outputs={"outcome": "skipped"})
    assert select_record_color(record) == _DIM


def test_no_color_variable_turns_colors_off(monkeypatch: pytest.MonkeyPatch) -> None:
    """With `NO_COLOR` set and `color` left as None, the render has no ANSI codes."""
    monkeypatch.setenv("NO_COLOR", "1")
    text = render_profile([[splx.ProfileRecord(operation="init")]], color=None)
    assert "\033[" not in text
    assert "init" in text


def test_forced_color_paints_the_header_key() -> None:
    """With `color` set to True, the header shows the color key in ANSI codes."""
    record = splx.ProfileRecord(
        operation="factor", solver="KLU", outputs={"reused": False}
    )
    text = render_profile([[record]], color=True)
    assert text.splitlines()[0] == (
        f"solve profile   key: {_CREATED}created{_RESET} / {_REUSED}reused{_RESET}"
    )
