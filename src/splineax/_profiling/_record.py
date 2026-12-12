"""Defines `ProfileRecord`, the record that describes one profiled operation.

It is a module of its own, so that `_render` and `_solve_profile` both use it and do not
import each other.
"""

import dataclasses
from collections.abc import Mapping

__all__ = ["ProfileRecord", "ProfileFields", "ProfileValue"]

ProfileValue = bool | int | float | str | tuple[int, ...] | list["ProfileValue"] | None
"""The value that one record field has.

A runtime array is converted to a Python scalar, or to a list if it has more than one
element. A field with the value None is not rendered.
"""

ProfileFields = Mapping[str, ProfileValue]
"""The input or output fields that a record has, by field name."""


@dataclasses.dataclass(frozen=True)
class ProfileRecord:
    """One recorded operation in a `SolveProfile`.

    `operation` is the operation name. A **generic** operation (`init`, `init_symbolic`,
    `update`, `compute`, `track`, `release`) has `solver` None. A **solver-specific**
    operation has `solver` set to the solver type, such as `KLU` or `Pardiso`, and
    `operation` set to the library function it ran (`analyze`, `factor`,
    `solve_with_numeric`, ...). `inputs` and `outputs` contain the fields rendered as
    `operation[inputs] => (outputs)`.
    """

    operation: str
    solver: str | None = None
    inputs: ProfileFields = dataclasses.field(default_factory=dict)
    outputs: ProfileFields = dataclasses.field(default_factory=dict)
