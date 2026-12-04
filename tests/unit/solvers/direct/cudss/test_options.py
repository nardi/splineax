"""Tests for the matrix type selection in `splineax.solvers.direct.cudss._options`."""

from __future__ import annotations

import jax.numpy as jnp
import lineax as lx
import numpy as np
import pytest
from jax.experimental.sparse import BCOO

from splineax import (
    BCOOLinearOperator,
    CuDSS,
    NotReported,
)
from splineax.solvers import CuDSSMatrixType
from splineax.solvers.direct.cudss._options import select_matrix_type_id
from tests.fake_cudss import FakeCuDSS
from tests.unit.conftest import (
    DEFINITE_MATRIX,
    INDEFINITE_MATRIX,
    SQUARE_MATRIX,
    create_bcoo_operator,
    create_symmetric_operator,
)
from tests.unit.solvers.conftest import SINGULAR_MATRIX, has_no_diagnostics, read_count
from tests.unit.solvers.direct.cudss.conftest import create_cudss_state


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
    assert not isinstance(state.diagnostics.positive, NotReported)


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


def test_mtype_id_general_for_untagged_operator() -> None:
    """An operator without tags has the matrix type ID of `CuDSSMatrixType.GENERAL`."""
    operator = BCOOLinearOperator(BCOO.fromdense(SQUARE_MATRIX))
    assert select_matrix_type_id(operator) == 0


def test_mtype_id_symmetric() -> None:
    """An operator with the symmetric tag has the matrix type ID of
    `CuDSSMatrixType.SYMMETRIC`.
    """
    symmetric_matrix = SQUARE_MATRIX + SQUARE_MATRIX.T
    operator = BCOOLinearOperator(BCOO.fromdense(symmetric_matrix), lx.symmetric_tag)
    assert select_matrix_type_id(operator) == 1


def test_mtype_id_spd() -> None:
    """An operator with the symmetric and positive semidefinite tags has the matrix type
    ID of `CuDSSMatrixType.POSITIVE_DEFINITE`.
    """
    spd_matrix = SQUARE_MATRIX @ SQUARE_MATRIX.T + 10.0 * jnp.eye(4)
    operator = BCOOLinearOperator(
        BCOO.fromdense(spd_matrix),
        frozenset({lx.symmetric_tag, lx.positive_semidefinite_tag}),
    )
    assert select_matrix_type_id(operator) == 3


def test_init_symbolic_reads_the_matrix_type_from_an_operator(
    fake_cudss: FakeCuDSS,
) -> None:
    """`init_symbolic` reads the matrix type from the tags of an operator, so a
    symmetric operator is analyzed as LDL^T."""
    operator = create_symmetric_operator(DEFINITE_MATRIX)
    state = CuDSS().init_symbolic(operator, {})
    state.release()
    assert state.token.mtype_id == 1
