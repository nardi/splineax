"""Contains the code that renders a solve profile as text, with optional ANSI colors.

`SolveProfile` calls `render_profile` when it is converted to a string. The layout and
the colors are in this module, so that `_solve_profile.py` contains only the log and its
context manager.
"""

import os
import sys

from splineax._profiling._record import ProfileFields, ProfileRecord, ProfileValue

__all__ = ["render_profile"]

# ANSI colors for the pretty tree.
_RESET = "\033[0m"
_DIM = "\033[2m"
# Yellow: a new analysis or factorization.
_CREATED = "\033[33m"
# Green: an existing analysis or factorization is reused.
_REUSED = "\033[32m"
_BOLD = "\033[1m"

# The solver-specific operations that create a new analysis or factorization.
_CREATED_OPS = frozenset({"analyze", "reanalyze", "spsolve", "factorize"})
# The solver-specific operations that reuse an existing factorization.
_REUSED_OPS = frozenset(
    {
        "solve_with_numeric",
        "tsolve_with_numeric",
        "solve_stateful",
        "solve",
    }
)
# The floating-point output fields shown in scientific notation.
_SCI_FIELDS = frozenset({"rcond", "residual_norm", "threshold"})

# Free-text output fields, quoted so a space-joined line stays readable. The solvers
# record `rebuild` as a rebuild reason name.
_TEXT_FIELDS = frozenset({"reason", "note", "rebuild"})

# A fixed display order for fields, so that a line is the same for any dict order. The
# callback receives the runtime `dynamic` values in the sorted-key order that JAX uses.
_FIELD_ORDER = {
    field: index
    for index, field in enumerate(
        (
            "shape",
            "nse",
            "sparsity_hash",
            "transposed",
            "outcome",
            "reused",
            "rebuild",
            "rcond",
            "perturbed_pivots",
            "zero_pivot",
            "step",
            "residual_norm",
            "threshold",
            "converged",
            "note",
            "reason",
        )
    )
}


def select_record_color(record: ProfileRecord) -> str:
    """Return the color in which to render a record, by whether it creates a
    factorization or reuses one."""
    operation = record.operation
    if record.solver is None:
        if operation == "update":
            outcome = record.outputs.get("outcome")
            if outcome == "reused":
                return _REUSED
            if outcome == "rebuilt":
                return _CREATED
        return _DIM
    if operation in _CREATED_OPS:
        return _CREATED
    match operation:
        case "refactor" | "refactorize":
            return _CREATED if record.outputs.get("reused") is False else _REUSED
        case "factor":
            return _REUSED if record.outputs.get("reused") is True else _CREATED
        case _:
            return _REUSED if operation in _REUSED_OPS else _DIM


def _format_value(field: str, value: ProfileValue) -> str:
    """Format one field as `field=value`.

    The fields in `_SCI_FIELDS` use scientific notation, and the fields in
    `_TEXT_FIELDS` have quoted values.
    """
    if field in _SCI_FIELDS and isinstance(value, (int, float)):
        return f"{field}={value:.3e}"
    if field in _TEXT_FIELDS:
        return f'{field}="{value}"'
    return f"{field}={value}"


def _format_fields(fields: ProfileFields) -> str:
    """Format the fields that are not None as a comma-separated list, in the order that
    `_FIELD_ORDER` defines."""
    present = [(key, value) for key, value in fields.items() if value is not None]
    present.sort(key=lambda kv: _FIELD_ORDER.get(kv[0], len(_FIELD_ORDER)))
    return ", ".join(_format_value(key, value) for key, value in present)


def format_record(record: ProfileRecord) -> str:
    """Format a record as `solver.operation[inputs] => (outputs)`.

    The solver is left out for a generic operation, and empty inputs or outputs are left
    out as well.
    """
    name = (
        f"{record.solver}.{record.operation}"
        if record.solver is not None
        else record.operation
    )
    text = name
    inputs = _format_fields(record.inputs)
    if inputs:
        text += f"[{inputs}]"
    outputs = _format_fields(record.outputs)
    if outputs:
        text += f" => ({outputs})"
    return text


def _should_use_color(color: bool | None) -> bool:
    """Return `color` if it is set. With None, return whether the standard output is a
    terminal and `NO_COLOR` is not set."""
    if color is not None:
        return color
    if os.environ.get("NO_COLOR") is not None:
        return False
    return hasattr(sys.stdout, "isatty") and sys.stdout.isatty()


def render_profile(sequences: list[list[ProfileRecord]], color: bool | None) -> str:
    """Render the records in each sequence as an indented tree.

    `color` forces ANSI colors on or off. With None, colors are used when the standard
    output is a terminal and `NO_COLOR` is not set.
    """
    use_color = _should_use_color(color)

    def paint(text: str, code: str) -> str:
        return f"{code}{text}{_RESET}" if use_color else text

    # The color key only means anything in color, so show it only then.
    if use_color:
        header = (
            "solve profile   key: "
            + paint("created", _CREATED)
            + " / "
            + paint("reused", _REUSED)
        )
    else:
        header = "solve profile"
    lines = [header]
    if not sequences:
        lines.append("  (empty)")
        return "\n".join(lines)
    for index, sequence in enumerate(sequences):
        lines.append(paint(f"sequence {index}", _BOLD))
        for record in sequence:
            # Solver-specific operations nest one level under their generic operation.
            indent = "    " if record.solver is not None else "  "
            lines.append(
                indent + paint(format_record(record), select_record_color(record))
            )
    return "\n".join(lines)
