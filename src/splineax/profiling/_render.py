"""The text rendering of a solve profile, with optional ANSI colors.

`SolveProfile` calls `render_profile` when it is converted to a string. The layout and
the colors are in this module, so that `_solve_profile.py` contains only the log and its
context manager.
"""

import os
import sys

from splineax.profiling._record import ProfileFields, ProfileRecord, ProfileValue

# ANSI colors for the pretty tree. Kept tiny and dependency-free.
_RESET = "\033[0m"
_DIM = "\033[2m"
# Yellow: a factorization built anew.
_CREATED = "\033[33m"
# Green: an existing factorization reused.
_REUSED = "\033[32m"
_BOLD = "\033[1m"

# Solver-specific operations colored as building a factorization anew.
_CREATED_OPS = frozenset({"analyze", "reanalyze", "spsolve", "factorize"})
# Solver-specific operations colored as reusing an existing factorization.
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

# The rebuild-reason codes, shared by klujax and pardiso_mkl_jax (their RebuildReason
# enums use the same numbering). Rendered by name so a profile line reads
# `rebuild="none"` rather than `rebuild=0`. An unknown code falls back to the raw
# integer.
_REBUILD_REASON_NAMES = (
    "none",
    "evicted",
    "freed",
    "superseded",
    "dtype",
    "unknown",
    "stale",
)
# Free-text output fields, quoted so a space-joined line stays readable.
_TEXT_FIELDS = frozenset({"reason", "note"})

# A canonical display order for fields, so a line reads the same regardless of dict
# order (the runtime `dynamic` values come back from the callback in JAX's sorted-key
# order).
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
    """The color for a record, by whether it builds a factorization or reuses one."""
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
    if field in _SCI_FIELDS and isinstance(value, (int, float)):
        return f"{field}={value:.3e}"
    if (
        field == "rebuild"
        and isinstance(value, int)
        and 0 <= value < len(_REBUILD_REASON_NAMES)
    ):
        return f'{field}="{_REBUILD_REASON_NAMES[value]}"'
    if field in _TEXT_FIELDS:
        return f'{field}="{value}"'
    return f"{field}={value}"


def _format_fields(fields: ProfileFields) -> str:
    present = [(key, value) for key, value in fields.items() if value is not None]
    present.sort(key=lambda kv: _FIELD_ORDER.get(kv[0], len(_FIELD_ORDER)))
    return ", ".join(_format_value(key, value) for key, value in present)


def format_record(record: ProfileRecord) -> str:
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
    if color is not None:
        return color
    if os.environ.get("NO_COLOR") is not None:
        return False
    return hasattr(sys.stdout, "isatty") and sys.stdout.isatty()


def render_profile(sequences: list[list[ProfileRecord]], color: bool | None) -> str:
    """Render the records of each state sequence as an indented tree.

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
