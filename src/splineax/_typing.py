"""Type aliases for the dictionaries that Lineax passes between a solve and its solver.

Lineax types these dictionaries as `dict[str, Any]`, and a solver has to accept the same
type. The aliases are in a module of their own, because more than one subpackage of
`splineax` uses them.
"""

from typing import Any

SolverOptions = dict[str, Any]
"""The `options` of a Lineax solve.

`lineax` types this as `dict[str, Any]` on `AbstractLinearSolver`, and a solver must
accept the keys of other solvers, so the values cannot be narrower. The keys that
`splineax` reads are `preconditioner`, `y0` and `ir_nsteps`.
"""

SolveStatistics = dict[str, Any]
"""The statistics that a Lineax solve returns.

`lineax` types these as `dict[str, Any]`, and each solver chooses its own keys and
values. The `splineax` solvers add `diagnostics` of type `SolverDiagnostics`. A
`TypedDict` cannot narrow this type, because a `TypedDict` is not assignable to the
`dict[str, Any]` that `AbstractLinearSolver.compute` returns.
"""
