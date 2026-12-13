"""Tests for the matrix type selection in `splineax._solvers.direct.cudss._options`."""

from __future__ import annotations

import jax.numpy as jnp
import lineax as lx
import numpy as np
import pytest
from jax.experimental.sparse import BCOO

from splineax import (
    BCOOLinearOperator,
    CuDSS,
)
from splineax._solvers.direct.cudss._options import (
    MVIEW_FULL,
    REFACTORIZING_REORDERINGS,
    CuDSSMatrixType,
    CuDSSMemory,
    CuDSSReordering,
    select_matrix_type_id,
    select_matrix_type_id_for_sparsity_pattern,
)

from .....fake_cudss import FakeCuDSS
from ....conftest import (
    DEFINITE_MATRIX,
    INDEFINITE_MATRIX,
    SQUARE_MATRIX,
    create_bcoo_operator,
    create_symmetric_operator,
)
from ...conftest import SINGULAR_MATRIX, has_no_diagnostics, read_count
from .conftest import create_cudss_state


def test_mtype_id_general_for_untagged_operator() -> None:
    """An operator without tags has the matrix type ID of `CuDSSMatrixType.GENERAL`."""
    operator = BCOOLinearOperator(BCOO.fromdense(SQUARE_MATRIX))
    assert select_matrix_type_id(operator) == CuDSSMatrixType.GENERAL


def test_mtype_id_symmetric() -> None:
    """An operator with the symmetric tag has the matrix type ID of
    `CuDSSMatrixType.SYMMETRIC`.
    """
    symmetric_matrix = SQUARE_MATRIX + SQUARE_MATRIX.T
    operator = BCOOLinearOperator(BCOO.fromdense(symmetric_matrix), lx.symmetric_tag)
    assert select_matrix_type_id(operator) == CuDSSMatrixType.SYMMETRIC


def test_mtype_id_spd() -> None:
    """An operator with the symmetric and positive semidefinite tags has the matrix type
    ID of `CuDSSMatrixType.POSITIVE_DEFINITE`.
    """
    spd_matrix = SQUARE_MATRIX @ SQUARE_MATRIX.T + 10.0 * jnp.eye(4)
    operator = BCOOLinearOperator(
        BCOO.fromdense(spd_matrix),
        frozenset({lx.symmetric_tag, lx.positive_semidefinite_tag}),
    )
    assert select_matrix_type_id(operator) == CuDSSMatrixType.POSITIVE_DEFINITE


def test_a_sparsity_pattern_has_the_general_matrix_type() -> None:
    """`select_matrix_type_id_for_sparsity_pattern` returns the general type.

    A `BCOO` has no Lineax tags, so the general type is correct for each matrix.
    """
    sparsity = BCOO.fromdense(SQUARE_MATRIX)
    assert select_matrix_type_id_for_sparsity_pattern(sparsity) == 0


def test_a_sparsity_pattern_accepts_a_matrix_type_override() -> None:
    """`select_matrix_type_id_for_sparsity_pattern` returns an explicit `matrix_type`.

    The override applies to a bare sparsity pattern, which has no tags to read.
    """
    sparsity = BCOO.fromdense(SQUARE_MATRIX)
    identifier = select_matrix_type_id_for_sparsity_pattern(
        sparsity, matrix_type=CuDSSMatrixType.SYMMETRIC
    )
    assert identifier == 1


def test_an_operator_pattern_reads_the_tags() -> None:
    """`select_matrix_type_id_for_sparsity_pattern` reads the tags of an operator.

    An operator is a valid sparsity pattern, and its tags select the matrix type.
    """
    tags = frozenset({lx.symmetric_tag, lx.positive_semidefinite_tag})
    operator = create_symmetric_operator(DEFINITE_MATRIX, tags=tags)
    assert select_matrix_type_id_for_sparsity_pattern(operator) == 3
    assert select_matrix_type_id_for_sparsity_pattern(operator, diagnostics=True) == 1


def test_the_reordering_codes_are_the_cudss_codes() -> None:
    """`CuDSSReordering` has the codes that cuDSS defines.

    The codes are different from the codes of `SpsolveReordering`.
    """
    assert [reordering.value for reordering in CuDSSReordering] == [0, 1, 2, 3, 4, 5]
    assert CuDSSReordering.DEFAULT == 0


def test_only_colamd_reorderings_refactorize() -> None:
    """`REFACTORIZING_REORDERINGS` contains the reorderings that keep the pivots.

    For each other reordering, the cuDSS refactorization is the same as a new
    factorization.
    """
    assert REFACTORIZING_REORDERINGS == {
        CuDSSReordering.BTF_COLAMD,
        CuDSSReordering.COLAMD,
    }


def test_the_memory_codes_are_the_cudss_codes(fake_cudss: FakeCuDSS) -> None:
    """`CuDSSMemory` selects the memory that contains the factors.

    The solver passes the code of the memory to the analysis phase.
    """
    assert [memory.value for memory in CuDSSMemory] == [0, 1]
    operator = create_bcoo_operator(SQUARE_MATRIX)
    state = CuDSS(memory=CuDSSMemory.HYBRID).init(operator, {})
    state.release()
    assert state.token.memory_id == CuDSSMemory.HYBRID


def test_the_matrix_view_is_full(fake_cudss: FakeCuDSS) -> None:
    """`CuDSS` analyzes each matrix with the view `MVIEW_FULL`.

    The operators store both triangles of a symmetric matrix, so cuDSS reads both.
    """
    state = CuDSS().init(create_bcoo_operator(SQUARE_MATRIX), {})
    state.release()
    assert state.token.mview_id == MVIEW_FULL


@pytest.mark.parametrize(
    ("dense", "definite"),
    [(DEFINITE_MATRIX, True), (INDEFINITE_MATRIX, False), (SINGULAR_MATRIX, False)],
    ids=["definite", "indefinite", "singular"],
)
def test_cudss_psd_tag_is_factored_as_ldlt_to_report(
    dense: np.ndarray, definite: bool, fake_cudss: FakeCuDSS
) -> None:
    """Cholesky hides a singular matrix, so a positive semidefinite tag gets LDL^T when
    diagnostics are on, and reports the counts and definiteness like any symmetric
    one."""
    tags = frozenset({lx.symmetric_tag, lx.positive_semidefinite_tag})
    state = create_cudss_state(dense, tags)
    state.release()
    assert state.token.mtype_id == 1
    assert bool(state.diagnostics.positive_definite) == definite
    assert state.diagnostics.positive is not None


def test_cudss_psd_tag_still_uses_cholesky_without_diagnostics(
    fake_cudss: FakeCuDSS,
) -> None:
    """With the flag off, a positive semidefinite tag keeps the Cholesky type."""
    tags = frozenset({lx.symmetric_tag, lx.positive_semidefinite_tag})
    state = CuDSS().init(create_symmetric_operator(DEFINITE_MATRIX, tags=tags), {})
    state.release()
    assert state.token.mtype_id == 3
    assert has_no_diagnostics(state.diagnostics)


def test_cudss_matrix_type_overrides_the_tags(fake_cudss: FakeCuDSS) -> None:
    """An explicit type wins over the tags and over the diagnostics flag, and applies to
    an untagged operator and to a bare sparsity pattern."""
    psd = frozenset({lx.symmetric_tag, lx.positive_semidefinite_tag})
    operator = create_symmetric_operator(DEFINITE_MATRIX, tags=psd)
    for matrix_type, expected in [
        (CuDSSMatrixType.GENERAL, 0),
        (CuDSSMatrixType.SYMMETRIC, 1),
        (CuDSSMatrixType.POSITIVE_DEFINITE, 3),
    ]:
        solver = CuDSS(diagnostics=True, matrix_type=matrix_type)
        state = solver.init(operator, {})
        state.release()
        assert state.token.mtype_id == expected
    untagged = create_bcoo_operator(jnp.asarray(DEFINITE_MATRIX))
    state = CuDSS(diagnostics=True, matrix_type=CuDSSMatrixType.SYMMETRIC).init(
        untagged, {}
    )
    state.release()
    assert read_count(state.diagnostics.positive) == len(DEFINITE_MATRIX)
    sparsity = BCOO.fromdense(jnp.asarray(DEFINITE_MATRIX))
    state = CuDSS(matrix_type=CuDSSMatrixType.SYMMETRIC).init_symbolic(sparsity)
    state.release()
    assert state.token.mtype_id == 1
