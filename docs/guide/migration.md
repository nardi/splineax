# Migration from 0.4

Version 0.5.0 removes the names that version 0.4.3 deprecated, and it changes four
parts of the public API. If your code runs on 0.4.3 without a `DeprecationWarning`, only
the last four sections apply to it.

## Removed names

Version 0.4.3 renamed these names and kept the old names as deprecated aliases. Version
0.5.0 removes the old names.

| Old name | New name |
|---|---|
| `splineax.stateful_solve_transform` | [`splineax.thread_solver_state`][] |
| `splineax.sparsity_pattern_tag`, `splineax.solvers.sparsity_pattern_tag` | [`splineax.create_sparsity_pattern_tag`][] |
| `splineax.sparsity_coloring_tag`, `splineax.operators.sparsity_coloring_tag` | [`splineax.create_sparsity_coloring_tag`][] |
| `splineax.solvers.operator_pattern_tag` | [`splineax.find_sparsity_pattern_tag`][] |
| `splineax.TrackingSolverState`, `splineax.solvers.TrackingSolverState` | [`splineax.SolutionTrackingSolverState`][] |
| `splineax.ReuseOptions`, `splineax.solvers.ReuseOptions` | [`splineax.FactorizationReuseOptions`][] |
| `splineax.solvers.ReorderingScheme` | [`splineax.solvers.SpsolveReordering`][] |

## Removed import paths

Version 0.4.3 emitted a `DeprecationWarning` for each name that you imported from the
module `splineax.operators` or from `splineax.solvers`. Version 0.5.0 removes the module
`splineax.operators`. The module `splineax.solvers` contains only the option enums
`CuDSSMatrixType`, `CuDSSMemory`, `CuDSSReordering` and `SpsolveReordering`. Import each
other name from `splineax`, for example `splineax.KLU` and `splineax.BCOOLinearOperator`.

## Renamed reuse option

The `slow_fraction` option of
[`FactorizationReuseOptions`][splineax.FactorizationReuseOptions] is now
`refactor_next_step_fraction`. Its meaning and its default value `0.5` are the same. If
a solve with a stale factorization uses more than this fraction of `max_steps_stale`,
the next solve makes a new factorization.

## Symbolic `HybridState` operator

A state from `HybridDirectIterative.init_symbolic` has
[`SymbolicAnalysisOnly()`][splineax.SymbolicAnalysisOnly] as its `operator`. In 0.4, the
`operator` that such a state had was `None`. Replace a check such as
`state.operator is None` with `isinstance(state.operator, splx.SymbolicAnalysisOnly)`.

## Unreported diagnostics

A [`SolverDiagnostics`][splineax.SolverDiagnostics] field that the solver does not
report is [`NotReported()`][splineax.NotReported]. In 0.4, such a field was `None`.
`NotReported` has no pytree leaves, as `None` has none, so the diagnostics in a loop
carry keep their structure.

If you use a `NotReported` field as a boolean, it raises `TypeError`. In 0.4, a check
such as `if diagnostics.positive_definite:` was false for a field that the solver did
not report. Check the type of the field first:

```python
import splineax as splx

diagnostics = splx.SolverDiagnostics()
if isinstance(diagnostics.positive_definite, splx.NotReported):
    definite = None
else:
    definite = bool(diagnostics.positive_definite)
assert definite is None
```

## Tracked solver states

`splineax.linear_solve` and `thread_solver_state` call `track` on a solver state only if
the state has `diagnostics`, `track` and `release`, as
[`SolutionTrackingSolverState`][splineax.SolutionTrackingSolverState] requires. In 0.4,
a `track` method was sufficient. If the state that your own solver defines has `track`,
also give it `diagnostics` and `release`. A state that reports no diagnostics can return
`SolverDiagnostics()`.
