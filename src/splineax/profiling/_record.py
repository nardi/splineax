"""The record of one profiled operation.

It is a module of its own, so that `_render` and `_solve_profile` both use it and do not
import each other.
"""

import dataclasses
from collections.abc import Mapping
from typing import Any


@dataclasses.dataclass(frozen=True)
class ProfileRecord:
    """One recorded operation in a `SolveProfile`.

    `operation` is the operation name. A **generic** operation (`init`, `init_symbolic`,
    `update`, `compute`, `track`, `release`) has `solver` None. A **solver-specific**
    operation has `solver` set to the solver type (`KLU`, `Pardiso`, `Spsolve`,
    `IterativeRefinement`) and `operation` set to the library function it ran (`analyze`,
    `factor`, `solve_with_numeric`, ...). `inputs` and `outputs` hold the fields rendered as
    `operation[inputs] => (outputs)`.
    """

    operation: str
    solver: str | None = None
    inputs: Mapping[str, Any] = dataclasses.field(default_factory=dict)
    outputs: Mapping[str, Any] = dataclasses.field(default_factory=dict)
