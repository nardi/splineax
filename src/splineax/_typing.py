"""Type aliases for the `options` and `stats` dictionaries that Lineax passes to and from
a solver.

Lineax types these dictionaries as `dict[str, Any]`, and a solver has to accept the same
type. The aliases are in a module of their own, because more than one `splineax`
subpackage uses them.
"""

from typing import Any

__all__ = ["SolverOptions", "SolveStatistics"]

SolverOptions = dict[str, Any]
"""The `options` that a Lineax solve receives.

`lineax` types this as `dict[str, Any]` on `AbstractLinearSolver`, and a solver must
accept the keys that other solvers use, so the values cannot be narrower. The keys that
`splineax` reads are `preconditioner`, `y0` and `ir_nsteps`.
"""

SolveStatistics = dict[str, Any]
"""The statistics that a Lineax solve returns.

`lineax` types these as `dict[str, Any]`, and each solver chooses its own keys and
values. The `splineax` solvers add the key `diagnostics`, which has type
`SolverDiagnostics`. A `TypedDict` cannot narrow this type, because a `TypedDict` is not
assignable to the `dict[str, Any]` that `AbstractLinearSolver.compute` returns.
"""
