"""Tests for the symbolic analysis reuse in
`splineax._solvers.direct._symbolic_analysis`."""

from __future__ import annotations

import dataclasses
from typing import Any

import jax.numpy as jnp
import lineax as lx
import numpy as np
from jax.experimental.sparse import BCOO, BCSR

import splineax as splx
from splineax import BCOOLinearOperator, BCSRLinearOperator
from splineax._operators import (
    AlignedTranspose,
    ReorderedTranspose,
    compare_transposed_patterns,
    find_sparsity_pattern_tag,
)
from splineax._solvers.direct._symbolic_analysis import (
    SymbolicAnalysisNotReusable,
    SymbolicAnalysisOnly,
    SymbolicAnalysisReusable,
    check_symbolic_analysis_reuse,
    is_factorized_operator,
    update_state_for_transposed_operator,
)

from ...conftest import (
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


def test_the_same_tag_allows_a_reuse_of_the_analysis() -> None:
    """An equal sparsity tag allows reuse of the analysis.

    `check_symbolic_analysis_reuse` returns `SymbolicAnalysisReusable` for one tag. Two
    operators with the same sparsity pattern have equal tags.
    """
    tag = select_content_tag(create_tagged_operator(NONSYMMETRIC_MATRIX))
    same_tag = select_content_tag(create_tagged_operator(2.0 * NONSYMMETRIC_MATRIX))
    result = check_symbolic_analysis_reuse(tag, same_tag)
    assert isinstance(result, SymbolicAnalysisReusable)


def test_different_tags_forbid_a_reuse_of_the_analysis() -> None:
    """A different sparsity tag forbids reuse of the analysis.

    `check_symbolic_analysis_reuse` forbids a reuse for tags that differ. The result is
    `SymbolicAnalysisNotReusable` with the reason "Different sparsity tag". A solve
    profile records this reason.
    """
    tag = select_content_tag(create_tagged_operator(NONSYMMETRIC_MATRIX))
    other_tag = select_content_tag(create_tagged_operator(jnp.eye(4)))
    result = check_symbolic_analysis_reuse(tag, other_tag)
    assert isinstance(result, SymbolicAnalysisNotReusable)
    assert result.reason == "Different sparsity tag"


def test_a_missing_tag_forbids_a_reuse_of_the_analysis() -> None:
    """A missing sparsity tag forbids reuse of the analysis.

    `check_symbolic_analysis_reuse` forbids a reuse for a missing tag. The result is
    `SymbolicAnalysisNotReusable`. The reason names the side that has no tag, which is
    the state or the operator.
    """
    tag = select_content_tag(create_tagged_operator(NONSYMMETRIC_MATRIX))
    without_state_tag = check_symbolic_analysis_reuse(None, tag)
    without_operator_tag = check_symbolic_analysis_reuse(tag, None)
    assert isinstance(without_state_tag, SymbolicAnalysisNotReusable)
    assert without_state_tag.reason == "State has no sparsity tag"
    assert isinstance(without_operator_tag, SymbolicAnalysisNotReusable)
    assert without_operator_tag.reason == "Operator has no sparsity tag"


def test_a_factorization_is_for_the_operator_object_it_has() -> None:
    """A factorization belongs to one operator object.

    `is_factorized_operator` compares the operator by identity. An equal operator that
    is another object is not the factorized operator.
    """
    operator = create_tagged_operator(NONSYMMETRIC_MATRIX)
    equal_operator = create_tagged_operator(NONSYMMETRIC_MATRIX)
    factorization = StubFactorization(operator)
    assert is_factorized_operator(factorization, operator)
    assert not is_factorized_operator(factorization, equal_operator)


def test_a_symbolic_analysis_has_no_factorized_operator() -> None:
    """A symbolic analysis has no factorized operator.

    `is_factorized_operator` returns `False` for `SymbolicAnalysisOnly`. A state from
    `init_symbolic` has no matrix values, so no operator is factorized.
    """
    operator = create_tagged_operator(NONSYMMETRIC_MATRIX)
    assert not is_factorized_operator(SymbolicAnalysisOnly(), operator)


def test_a_symbolic_state_is_updated_with_a_transposed_operator() -> None:
    """A symbolic state accepts a transposed operator.

    `update_state_for_transposed_operator` updates a state with only an analysis. A
    state with `SymbolicAnalysisOnly` has no factorized operator to share values with,
    so the solver `update` always runs. The updated state is transposed and has a
    numeric factorization.
    """
    operator = create_tagged_operator(NONSYMMETRIC_MATRIX)
    transposed_operator = create_tagged_operator(3.0 * NONSYMMETRIC_MATRIX).transpose()
    state = StubState(
        SymbolicAnalysisOnly(), False, select_content_tag(operator), (4, 4)
    )
    tag = find_sparsity_pattern_tag(transposed_operator)
    transpose = compare_transposed_patterns(state.sparsity_tag, tag)
    assert isinstance(transpose, (AlignedTranspose, ReorderedTranspose))
    solver = StubSolver()
    updated_state = update_state_for_transposed_operator(
        solver, state, transposed_operator, tag, transpose, {}, "Stub"
    )
    (received,) = solver.updates
    np.testing.assert_allclose(received.as_matrix(), 3.0 * NONSYMMETRIC_MATRIX)
    assert updated_state.transposed
    assert not isinstance(updated_state.factorization, SymbolicAnalysisOnly)


def test_the_state_is_updated_with_the_transposed_matrix_and_then_transposed() -> None:
    """A transposed operator updates the analyzed matrix.

    The `update` of the solver receives the analyzed matrix. The matrix is built from
    the values of the new operator, and the result is a transposed state.
    """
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
    """Values in another entry order reach the update in state order.

    An operator with the transposed pattern is updated in the entry order of the state.
    The operator has another entry order than the state. The matrix that the solver
    receives has the sparsity tag of the state operator.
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
    """The transpose of the state operator needs no update.

    The transpose of the state operator gives a transposed state with no `update`. A
    state that is transposed already is returned as it is.
    """
    operator = create_tagged_operator(NONSYMMETRIC_MATRIX)
    solver = StubSolver()
    updated_state = fold_in(solver, state_built_on(operator), operator.transpose())
    assert not solver.updates
    assert updated_state.transposed
    # A state that is transposed already is returned as it is.
    assert fold_in(solver, updated_state, operator.transpose()) is updated_state


def test_a_transposed_state_is_updated_in_its_own_orientation() -> None:
    """A transposed state keeps its orientation in an update.

    A transposed state is flipped back before its update. The operator to fold in is the
    matrix that the state factorized. The solver `update` runs once, and the result is a
    transposed state.
    """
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
    """An identity pattern state is updated with the transposed matrix.

    The tag of the state comes from `create_sparsity_pattern_tag` without an
    argument, so it has no entry order. The operator has the transposed tag.
    `update_state_for_transposed_operator` passes the transposed matrix to `update`.
    The updated state is transposed.
    """
    state_tag = splx.create_sparsity_pattern_tag()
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
