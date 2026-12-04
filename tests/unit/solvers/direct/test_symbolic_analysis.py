"""Tests for the symbolic analysis reuse in
`splineax.solvers.direct._symbolic_analysis`."""

from __future__ import annotations

import dataclasses
from typing import Any

import lineax as lx
import numpy as np
from jax.experimental.sparse import BCOO, BCSR

import splineax as splx
from splineax import BCOOLinearOperator, BCSRLinearOperator
from splineax.operators._sparsity_pattern_tags import (
    IdentitySparsityPatternTag,
    find_sparsity_pattern_tag,
)
from splineax.operators._sparsity_patterns import (
    AlignedTranspose,
    ReorderedTranspose,
    compare_transposed_patterns,
)
from splineax.solvers.direct._symbolic_analysis import (
    SymbolicAnalysisOnly,
    update_state_for_transposed_operator,
)
from tests.unit.conftest import (
    NONSYMMETRIC_MATRIX,
    create_tagged_operator,
    select_content_tag,
)


@dataclasses.dataclass(frozen=True)
class StubFactorization:
    """The numeric factorization of a stub state, which holds only its operator."""

    operator: lx.AbstractLinearOperator


@dataclasses.dataclass(frozen=True)
class StubState:
    """The fields of a solver state that the shared update reads."""

    factorization: SymbolicAnalysisOnly | StubFactorization
    transposed: bool
    sparsity_tag: object
    shape: tuple[int, ...]


class StubSolver:
    """A solver that records the operators of `update` and flips `transposed`."""

    def __init__(self) -> None:
        self.updates: list[lx.AbstractLinearOperator] = []

    def transpose(
        self, state: StubState, options: dict[str, Any]
    ) -> tuple[StubState, dict[str, Any]]:
        del options
        return dataclasses.replace(state, transposed=not state.transposed), {}

    def update(
        self,
        state: StubState,
        operator: lx.AbstractLinearOperator,
        options: dict[str, Any],
    ) -> StubState:
        del options
        self.updates.append(operator)
        return dataclasses.replace(state, factorization=StubFactorization(operator))


def state_built_on(operator: BCOOLinearOperator) -> StubState:
    """Create a `StubState` that is factorized for `operator`."""
    return StubState(
        StubFactorization(operator), False, select_content_tag(operator), (4, 4)
    )


def fold_in(
    solver: StubSolver, state: StubState, operator: lx.AbstractLinearOperator
) -> StubState:
    """Update `state` for `operator`, which has the transposed pattern of the state."""
    tag = find_sparsity_pattern_tag(operator)
    transpose = compare_transposed_patterns(state.sparsity_tag, tag)
    assert isinstance(transpose, (AlignedTranspose, ReorderedTranspose))
    return update_state_for_transposed_operator(
        solver, state, operator, tag, transpose, {}, "Stub"
    )


def test_the_state_is_updated_with_the_transposed_matrix_and_then_transposed() -> None:
    """The solver's `update` receives the matrix the state analyzed, built from the new
    operator's values, and the result is a transposed state."""
    operator = create_tagged_operator(NONSYMMETRIC_MATRIX)
    other_operator = create_tagged_operator(1.5 * NONSYMMETRIC_MATRIX)
    solver = StubSolver()
    updated_state = fold_in(
        solver, state_built_on(operator), other_operator.transpose()
    )
    (received,) = solver.updates
    np.testing.assert_allclose(received.as_matrix(), 1.5 * NONSYMMETRIC_MATRIX)
    assert updated_state.transposed


def test_values_in_another_order_reach_the_update_in_the_state_order() -> None:
    """An operator with the transposed pattern in another entry order is updated in the
    entry order of the state.
    """
    operator = create_tagged_operator(NONSYMMETRIC_MATRIX)
    stored = BCSR.fromdense((2.0 * NONSYMMETRIC_MATRIX).T)
    transposed_operator = BCSRLinearOperator(
        stored, tags=splx.create_sparsity_pattern_tag(stored)
    )
    solver = StubSolver()
    updated_state = fold_in(solver, state_built_on(operator), transposed_operator)
    (received,) = solver.updates
    np.testing.assert_allclose(received.as_matrix(), 2.0 * NONSYMMETRIC_MATRIX)
    assert find_sparsity_pattern_tag(received) == find_sparsity_pattern_tag(operator)
    assert updated_state.transposed


def test_the_transpose_of_the_state_operator_needs_no_update() -> None:
    """The transpose of the state operator gives a transposed state with no `update`."""
    operator = create_tagged_operator(NONSYMMETRIC_MATRIX)
    solver = StubSolver()
    updated_state = fold_in(solver, state_built_on(operator), operator.transpose())
    assert not solver.updates
    assert updated_state.transposed
    # A state that is transposed already is returned as it is.
    assert fold_in(solver, updated_state, operator.transpose()) is updated_state


def test_a_transposed_state_is_updated_in_its_own_orientation() -> None:
    """A transposed state is flipped back before its update, since the operator to fold
    in is the matrix it factorized."""
    operator = create_tagged_operator(NONSYMMETRIC_MATRIX)
    solver = StubSolver()
    transposed_state = dataclasses.replace(state_built_on(operator), transposed=True)
    updated_state = fold_in(
        solver,
        transposed_state,
        create_tagged_operator(2.0 * NONSYMMETRIC_MATRIX).transpose(),
    )
    assert updated_state.transposed
    assert len(solver.updates) == 1


def test_identity_pattern_state_is_updated_with_the_transposed_matrix() -> None:
    """A state with an identity pattern tag takes the transpose of the new operator's
    matrix in its own orientation, since an identity pattern has no entry order."""
    state_tag = IdentitySparsityPatternTag()
    operator = BCOOLinearOperator(
        BCOO.fromdense(NONSYMMETRIC_MATRIX),
        tags=frozenset({state_tag.transpose()}),
    )
    state = StubState(
        StubFactorization(create_tagged_operator(NONSYMMETRIC_MATRIX)),
        False,
        state_tag,
        (4, 4),
    )
    solver = StubSolver()
    updated_state = fold_in(solver, state, operator)
    (received,) = solver.updates
    np.testing.assert_allclose(received.as_matrix(), NONSYMMETRIC_MATRIX.T)
    assert updated_state.transposed
