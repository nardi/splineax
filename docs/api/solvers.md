# Solvers

::: splineax.linear_solve

---

::: splineax.AutoSparseLinearSolver

---

::: splineax.KLU

---

::: splineax.Pardiso

---

::: splineax.CuDSS

---

::: splineax.Spsolve

---

::: splineax.HybridDirectIterative

---

::: splineax.IterativeOptions

---

::: splineax.SupportedIterativeOptions

---

::: splineax.RichardsonOptions

---

::: splineax.GMRESOptions

---

::: splineax.BiCGStabOptions

---

::: splineax.CGOptions

---

::: splineax.FactorizationReuseOptions

---

::: splineax.HybridSettings

---

::: splineax.HybridState

---

::: splineax.SymbolicAnalysisOnly

---

::: splineax.Richardson

---

::: splineax.IterativeRefinement

---

::: splineax.IterativeRefinementSettings

---

::: splineax.solvers.SpsolveReordering

---

::: splineax.solvers.CuDSSReordering

---

::: splineax.solvers.CuDSSMatrixType

---

::: splineax.solvers.CuDSSMemory

## Diagnostics

The values that a solver reports about its factorization, in `state.diagnostics` and in
`solution.stats["diagnostics"]`. See
[Factorization diagnostics](../guide/solvers.md#factorization-diagnostics).

::: splineax.SolverDiagnostics

---

::: splineax.NotReported

## Solver state threading

Threads a solver state through the `lineax.linear_solve` calls that a function makes, so
that its solves reuse a factorization. See [Transforming existing Lineax
code](../guide/transform.md).

::: splineax.thread_solver_state

## Sparsity tags

::: splineax.create_sparsity_pattern_tag

---

::: splineax.find_sparsity_pattern_tag

---

::: splineax.sparse_indices_sorted

## Protocols

The splineax solvers satisfy the `SparseLinearSolver` protocol structurally. It adds
`init_symbolic` to `StatefulSolver`, which does not refer to sparse matrices. The
stateful API is described in [Stateful solves](../guide/stateful.md).

::: splineax.SparseLinearSolver

---

::: splineax.StatefulSolver

---

::: splineax.SolutionTrackingSolverState

---

::: splineax.PerformanceWarning
