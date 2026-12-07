"""Reuse of the symbolic analysis of a direct solver.

A direct solver analyzes the sparsity pattern of a matrix once, and reuses the analysis
for each matrix with the same pattern. It can also reuse it for the transpose of the
matrix, through a transposed solve. The functions here decide whether an analysis can be
reused, and update a state for a transposed operator.
"""

from typing import Protocol, TypeVar

import equinox as eqx
import jax.numpy as jnp
from lineax import AbstractLinearOperator

from splineax._singleton import Singleton
from splineax._typing import SolverOptions
from splineax.operators._coercion import (
    convert_to_sparse_operator,
    create_operator_from_sparsity_pattern,
    shares_values,
)
from splineax.operators._sparsity_pattern_tags import ContentSparsityPatternTag
from splineax.operators._sparsity_patterns import (
    AlignedTranspose,
    ReorderedTranspose,
)
from splineax.profiling._recording import record_operation
from splineax.solvers.direct._operation_records import collect_profile_inputs


class SymbolicAnalysisReusable(Singleton):
    """The symbolic analysis of a state can be reused for an operator."""


class SymbolicAnalysisNotReusable(eqx.Module):
    """The symbolic analysis of a state cannot be reused for an operator."""

    reason: str
    """A short reason that a solve profile records for the new analysis."""


def check_symbolic_analysis_reuse(
    state_tag: object | None, operator_tag: object | None
) -> SymbolicAnalysisReusable | SymbolicAnalysisNotReusable:
    """Check if the analysis of a state with `state_tag` applies to an operator.

    `update` reuses a symbolic analysis only when the state and the new operator have the
    same sparsity pattern tag.
    """
    if state_tag is None:
        return SymbolicAnalysisNotReusable("State has no sparsity tag")
    if operator_tag is None:
        return SymbolicAnalysisNotReusable("Operator has no sparsity tag")
    if state_tag != operator_tag:
        return SymbolicAnalysisNotReusable("Different sparsity tag")
    return SymbolicAnalysisReusable()


class SymbolicAnalysisOnly(Singleton):
    """The factorization of a state that has only a symbolic analysis.

    A state from `init_symbolic` has the analysis of a sparsity pattern, but no matrix
    values. It is not solvable until `update` gives it an operator. The class has no
    fields, so like `None` it has no pytree leaves.
    """


class NumericFactorization(Protocol):
    """The part of a solvable state that holds the operator of its factorization."""

    @property
    def operator(self) -> AbstractLinearOperator:
        """The sparse operator of the factorization, compared by identity in `update`."""
        ...


def is_factorized_operator(
    factorization: SymbolicAnalysisOnly | NumericFactorization,
    operator: AbstractLinearOperator,
) -> bool:
    """Whether `factorization` was built on `operator` itself."""
    match factorization:
        case SymbolicAnalysisOnly():
            return False
        case _:
            return factorization.operator is operator


class TransposableState(Protocol):
    """The fields of a solver state that an update with a transposed operator reads."""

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
    """A solver whose `transpose` reuses the factorization of a state.

    `options` is the solver options dictionary of lineax, whose values depend on the solver.
    """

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
    """Update `state` for an operator whose pattern is the transpose of its analysis.

    `transpose` is the result of `compare_transposed_patterns` for the two tags. The
    transposed operator is the matrix the state analyzed, so the state is updated with
    that matrix through the solver's own `update` and then transposed. This reuses the
    analysis and the pivot order. An operator built on the state's own values, such as the
    transpose of the operator the state was built on, needs no update at all.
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
        # Build the state's matrix from the operator's values, in the state's entry order
        # and with the state's own tag. The tag knows whether its entries are sorted, which
        # a double transpose of a `BCOO` would forget.
        matrix_values = operator_matrix.matrix.data
        if isinstance(transpose, ReorderedTranspose):
            matrix_values = matrix_values[jnp.asarray(transpose.entry_order)]
        analyzed_operator = create_operator_from_sparsity_pattern(
            state_tag, matrix_values
        )
    else:
        # A tag without indices only supports entries that are already aligned.
        analyzed_operator = operator_matrix.transpose()
    # A transposed state solves the transpose of the matrix it factorized, so it is
    # transposed back before the update with that matrix.
    untransposed_state = solver.transpose(state, {})[0] if state.transposed else state
    updated_state = solver.update(untransposed_state, analyzed_operator, options)
    updated_state = record_operation(
        updated_state, "transpose", outputs={"reason": "Transposed sparsity tag"}
    )
    return solver.transpose(updated_state, {})[0]
