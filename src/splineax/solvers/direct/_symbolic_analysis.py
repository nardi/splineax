"""Reuse of the symbolic analysis of a direct solver.

A direct solver analyzes the sparsity pattern of a matrix once, and reuses the analysis
for each matrix with the same pattern. It can also reuse it for the transpose of the
matrix, through a transposed solve. The functions here decide whether an analysis can be
reused, and update a state for a transposed operator.
"""

from typing import Any, Protocol, TypeVar

import equinox as eqx
import jax.numpy as jnp
from lineax import AbstractLinearOperator

from splineax._profile import record_operation
from splineax.operators._coercion import (
    convert_to_sparse_operator,
    create_operator_from_sparsity_pattern,
    shares_values,
)
from splineax.operators._sparsity_pattern_tags import ContentSparsityPatternTag
from splineax.operators._sparsity_patterns import compare_transposed_patterns
from splineax.solvers.direct._operation_records import collect_profile_inputs


def check_symbolic_analysis_reuse(
    state_tag: object | None, operator_tag: object | None
) -> str | None:
    """Why a state's analysis cannot be reused for an operator, or None if it can.

    `update` reuses a symbolic analysis only when both the state and the new operator carry
    the same sparsity-pattern tag. This returns a short reason a solve profile can record when
    that fails, so a rebuilt-from-scratch analysis is motivated rather than mysterious.
    """
    if state_tag is None:
        return "State has no sparsity tag"
    if operator_tag is None:
        return "Operator has no sparsity tag"
    if state_tag != operator_tag:
        return "Different sparsity tag"
    return None


class SymbolicAnalysisOnly(eqx.Module):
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
    """A solver whose `transpose` can reuse the factorization of a state.

    `options` is the solver options dictionary of lineax, whose values depend on the solver.
    """

    def transposes_cheaply(self, state: _TransposableStateT) -> bool:
        """Whether `transpose` reuses the factorization and does not factorize again."""
        ...

    def transpose(
        self, state: _TransposableStateT, options: dict[str, Any]
    ) -> tuple[_TransposableStateT, dict[str, Any]]: ...

    def update(
        self,
        state: _TransposableStateT,
        operator: AbstractLinearOperator,
        options: dict[str, Any],
    ) -> _TransposableStateT: ...


def update_state_for_transposed_operator(
    solver: TransposingSolver[_TransposableStateT],
    state: _TransposableStateT,
    operator: AbstractLinearOperator,
    tag: object | None,
    options: dict[str, Any],
    solver_name: str,
) -> _TransposableStateT | None:
    """Fold in an operator whose pattern is the transpose of the state's analysis.

    Returns the updated state, or None when this does not apply and the caller should go on
    with its usual `update`. It applies when the solver reports `transposes_cheaply(state)`
    and the operator's tag is the transpose of the state's tag.

    The transposed operator is the matrix the state analyzed, so the state is folded with
    it through the solver's own `update` and then transposed. That reuses the analysis
    and the pivot order. An operator built on the state's own values, such as the transpose
    of the operator the state was built on, needs no update at all.
    """
    is_transpose, entry_order = compare_transposed_patterns(state.sparsity_tag, tag)
    if not is_transpose or not solver.transposes_cheaply(state):
        return None
    operator_matrix = convert_to_sparse_operator(operator, solver_name)
    factorization = state.factorization
    if (
        entry_order is None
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
        if entry_order is not None:
            matrix_values = matrix_values[jnp.asarray(entry_order)]
        analyzed_operator = create_operator_from_sparsity_pattern(
            state_tag, matrix_values
        )
    else:
        # A tag without indices only supports entries that are already aligned.
        analyzed_operator = operator_matrix.transpose()
    # A transposed state solves the transposed orientation of the matrix it factorized,
    # and the operator to fold in is that matrix.
    untransposed_state = solver.transpose(state, {})[0] if state.transposed else state
    updated_state = solver.update(untransposed_state, analyzed_operator, options)
    updated_state = record_operation(
        updated_state, "transpose", outputs={"reason": "Transposed sparsity tag"}
    )
    return solver.transpose(updated_state, {})[0]
