"""Type aliases that more than one subpackage of `splineax` uses.

The aliases name the dictionaries that `lineax` passes between a solve and its solver.
`lineax` types them as `dict[str, Any]`, and a solver has to accept the same type.
"""

from typing import Any

SolverOptions = dict[str, Any]
"""The `options` of a `lineax` solve.

`lineax` types this as `dict[str, Any]` on `AbstractLinearSolver`, and a solver must
accept the keys of other solvers, so the values cannot be narrower. The keys that
`splineax` reads are `preconditioner`, `y0` and `ir_nsteps`.
"""

SolveStatistics = dict[str, Any]
"""The statistics that a `lineax` solve returns.

`lineax` types these as `dict[str, Any]`, and each solver chooses its own keys and
values. The solvers of `splineax` add `diagnostics`, a `SolverDiagnostics`.
"""
