"""Contains functions that decide whether a direct solver can keep its symbolic
analysis.

A direct solver analyzes the matrix sparsity pattern once, and keeps the analysis for
each matrix with the same sparsity pattern. `KLU`, `Pardiso` and `CuDSS` can also keep
it for the transposed matrix. The functions in this module are shared by these solvers.
"""

from typing import Protocol, TypeVar

import equinox as eqx
import jax.numpy as jnp
from lineax import AbstractLinearOperator

from splineax._operators import (
    AlignedTranspose,
    ContentSparsityPatternTag,
    ReorderedTranspose,
    convert_to_sparse_operator,
    create_operator_from_sparsity_pattern,
    shares_values,
)
from splineax._profiling import record_operation
from splineax._singleton import Singleton
from splineax._solvers.direct._operation_records import collect_profile_inputs
from splineax._typing import SolverOptions

__all__ = [
    "SymbolicAnalysisOnly",
    "check_symbolic_analysis_reuse",
    "SymbolicAnalysisReusable",
    "SymbolicAnalysisNotReusable",
    "update_state_for_transposed_operator",
    "is_factorized_operator",
]


class SymbolicAnalysisReusable(Singleton):
    """The result that `check_symbolic_analysis_reuse` returns if the operator has the
    analyzed sparsity pattern."""


class SymbolicAnalysisNotReusable(eqx.Module):
    """The result that `check_symbolic_analysis_reuse` returns if the operator can have
    another sparsity pattern."""

    reason: str
    """The reason, which is recorded in a solve profile for the new analysis."""


def check_symbolic_analysis_reuse(
    state_tag: object | None, operator_tag: object | None
) -> SymbolicAnalysisReusable | SymbolicAnalysisNotReusable:
    """Return whether the analysis that a state with `state_tag` has applies to an
    operator with `tag`.

    The analysis applies only if the state and the operator have the same sparsity
    pattern tag.
    """
    if state_tag is None:
        return SymbolicAnalysisNotReusable("State has no sparsity tag")
    if operator_tag is None:
        return SymbolicAnalysisNotReusable("Operator has no sparsity tag")
    if state_tag != operator_tag:
        return SymbolicAnalysisNotReusable("Different sparsity tag")
    return SymbolicAnalysisReusable()


class SymbolicAnalysisOnly(Singleton):
    """The factorization field value in a solver state that has no matrix values.

    A state from `init_symbolic` has the analysis for a sparsity pattern, but no matrix
    values. A solve needs an `update` with an operator first. The class has no fields,
    so like `None` it has no pytree leaves.
    """


class NumericFactorization(Protocol):
    """The factorization field in a solver state that has matrix values."""

    @property
    def operator(self) -> AbstractLinearOperator:
        """The sparse operator that was factorized. `update` compares it with the new
        operator by identity."""
        ...


def is_factorized_operator(
    factorization: SymbolicAnalysisOnly | NumericFactorization,
    operator: AbstractLinearOperator,
) -> bool:
    """Return whether `operator` is the operator object that `factorization` has."""
    match factorization:
        case SymbolicAnalysisOnly():
            return False
        case _:
            return factorization.operator is operator


class TransposableState(Protocol):
    """The fields in a solver state that an update with a transposed operator reads."""

    @property
    def factorization(self) -> SymbolicAnalysisOnly | NumericFactorization: ...

    @property
    def transposed(self) -> bool: ...

    @property
    def sparsity_tag(self) -> object | None: ...

    @property
    def shape(self) -> tuple[int, ...]: ...


_TransposableStateT = TypeVar("_TransposableStateT", bound=TransposableState)


class TransposingSolver(Protocol[_TransposableStateT]):
    """A solver whose `transpose` keeps the factorization that a state has."""

    def transpose(
        self, state: _TransposableStateT, options: SolverOptions
    ) -> tuple[_TransposableStateT, SolverOptions]: ...

    def update(
        self,
        state: _TransposableStateT,
        operator: AbstractLinearOperator,
        options: SolverOptions,
    ) -> _TransposableStateT: ...


def update_state_for_transposed_operator(
    solver: TransposingSolver[_TransposableStateT],
    state: _TransposableStateT,
    operator: AbstractLinearOperator,
    tag: object | None,
    transpose: AlignedTranspose | ReorderedTranspose,
    options: SolverOptions,
    solver_name: str,
) -> _TransposableStateT:
    """Update `state` for an operator with the transposed analyzed sparsity pattern.

    `transpose` is the result that `compare_transposed_patterns` returns for the two
    tags. The transposed `operator` has the analyzed sparsity pattern. Thus
    `solver.update` receives the transposed `operator`, and the result is transposed,
    which keeps the analysis. The state is transposed without an `update` if `operator`
    has the values that the factorization in `state` uses. An example is an `operator`
    that is the transpose of the operator that `state` has.
    """
    operator_matrix = convert_to_sparse_operator(operator, solver_name)
    factorization = state.factorization
    if (
        isinstance(transpose, AlignedTranspose)
        and not isinstance(factorization, SymbolicAnalysisOnly)
        and shares_values(operator_matrix, factorization.operator)
    ):
        state = record_operation(
            state,
            "update",
            inputs=lambda: collect_profile_inputs(operator, tag, state.shape),
            outputs={
                "outcome": "transposed",
                "reason": "Transpose of the state's operator",
            },
        )
        return state if state.transposed else solver.transpose(state, {})[0]
    state_tag = state.sparsity_tag
    if isinstance(state_tag, ContentSparsityPatternTag):
        # The transposed operator is created from the sparsity pattern tag in `state`
        # and the values in `operator`, in the entry order that the tag defines. The
        # `BCOO` is marked as sorted if the tag entries are sorted, which a `BCOO` does
        # not keep after two transpositions.
        matrix_values = operator_matrix.matrix.data
        if isinstance(transpose, ReorderedTranspose):
            matrix_values = matrix_values[jnp.asarray(transpose.entry_order)]
        analyzed_operator = create_operator_from_sparsity_pattern(
            state_tag, matrix_values
        )
    else:
        # A tag without indices is used only if the entries have the same order.
        analyzed_operator = operator_matrix.transpose()
    # A transposed state solves with the transposed factorized matrix. Thus it is
    # transposed before the `update`, so that `update` gets the factorized matrix that
    # the state has.
    untransposed_state = solver.transpose(state, {})[0] if state.transposed else state
    updated_state = solver.update(untransposed_state, analyzed_operator, options)
    updated_state = record_operation(
        updated_state, "transpose", outputs={"reason": "Transposed sparsity tag"}
    )
    return solver.transpose(updated_state, {})[0]
