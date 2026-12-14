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
    NotReported,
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


class TestMatrixTypeSelection:
    """The tags of an operator select the cuDSS matrix type.

    An untagged operator is general, and a `matrix_type` argument overrides the tags.
    """

    def test_mtype_id_general_for_untagged_operator(
        self,
    ) -> None:
        """An untagged operator has the general matrix type.

        `select_matrix_type_id` returns the matrix type ID of `CuDSSMatrixType.GENERAL`
        for a `BCOOLinearOperator` without tags.
        """
        operator = BCOOLinearOperator(BCOO.fromdense(SQUARE_MATRIX))
        assert select_matrix_type_id(operator) == CuDSSMatrixType.GENERAL

    def test_mtype_id_symmetric(
        self,
    ) -> None:
        """A symmetric tag selects the symmetric matrix type.

        `select_matrix_type_id` returns the matrix type ID of
        `CuDSSMatrixType.SYMMETRIC` for a `BCOOLinearOperator` with the tag
        `lx.symmetric_tag`.
        """
        symmetric_matrix = SQUARE_MATRIX + SQUARE_MATRIX.T
        operator = BCOOLinearOperator(
            BCOO.fromdense(symmetric_matrix), lx.symmetric_tag
        )
        assert select_matrix_type_id(operator) == CuDSSMatrixType.SYMMETRIC

    def test_mtype_id_spd(
        self,
    ) -> None:
        """Symmetric and positive semidefinite tags select the definite type.

        `select_matrix_type_id` returns the matrix type ID of
        `CuDSSMatrixType.POSITIVE_DEFINITE` for a `BCOOLinearOperator` with the tags
        `lx.symmetric_tag` and `lx.positive_semidefinite_tag`.
        """
        spd_matrix = SQUARE_MATRIX @ SQUARE_MATRIX.T + 10.0 * jnp.eye(4)
        operator = BCOOLinearOperator(
            BCOO.fromdense(spd_matrix),
            frozenset({lx.symmetric_tag, lx.positive_semidefinite_tag}),
        )
        assert select_matrix_type_id(operator) == CuDSSMatrixType.POSITIVE_DEFINITE

    def test_a_sparsity_pattern_has_the_general_matrix_type(
        self,
    ) -> None:
        """A sparsity pattern has the general matrix type.

        `select_matrix_type_id_for_sparsity_pattern` returns the ID 0, which is the
        general type, for a `BCOO`. A `BCOO` has no Lineax tags, so the general type
        applies to each matrix.
        """
        sparsity = BCOO.fromdense(SQUARE_MATRIX)
        assert select_matrix_type_id_for_sparsity_pattern(sparsity) == 0

    def test_a_sparsity_pattern_accepts_a_matrix_type_override(
        self,
    ) -> None:
        """A sparsity pattern accepts a matrix type override.

        `select_matrix_type_id_for_sparsity_pattern` returns the ID 1 for a `BCOO` when
        `matrix_type` is `CuDSSMatrixType.SYMMETRIC`. The override applies to a bare
        sparsity pattern, which has no tags to read.
        """
        sparsity = BCOO.fromdense(SQUARE_MATRIX)
        identifier = select_matrix_type_id_for_sparsity_pattern(
            sparsity, matrix_type=CuDSSMatrixType.SYMMETRIC
        )
        assert identifier == 1

    def test_an_operator_pattern_reads_the_tags(
        self,
    ) -> None:
        """An operator pattern selects the matrix type from its tags.

        An operator is a valid sparsity pattern, and its tags select the matrix type.
        For an operator with the symmetric and positive semidefinite tags,
        `select_matrix_type_id_for_sparsity_pattern` returns 3. With `diagnostics=True`,
        it returns 1.
        """
        tags = frozenset({lx.symmetric_tag, lx.positive_semidefinite_tag})
        operator = create_symmetric_operator(DEFINITE_MATRIX, tags=tags)
        assert select_matrix_type_id_for_sparsity_pattern(operator) == 3
        assert (
            select_matrix_type_id_for_sparsity_pattern(operator, diagnostics=True) == 1
        )

    def test_cudss_matrix_type_overrides_the_tags(self, fake_cudss: FakeCuDSS) -> None:
        """An explicit matrix type overrides the tags.

        An explicit `matrix_type` takes priority over the tags and over the diagnostics
        flag. For an operator with positive semidefinite tags and `diagnostics=True`,
        the general, symmetric and positive definite types give the IDs 0, 1 and 3. The
        type also applies to an untagged operator, which then has the symmetric counts.
        It applies to a bare sparsity pattern passed to `init_symbolic` as well, which
        gets the ID 1.
        """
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

    def test_init_symbolic_reads_the_matrix_type_from_an_operator(
        self,
        fake_cudss: FakeCuDSS,
    ) -> None:
        """A symbolic initialization selects the matrix type from the tags.

        `init_symbolic` receives a symmetric operator. The token of the state has the
        matrix type ID 1, which is `CuDSSMatrixType.SYMMETRIC`.
        """
        operator = create_symmetric_operator(DEFINITE_MATRIX)
        state = CuDSS().init_symbolic(operator, {})
        state.release()
        assert state.token.mtype_id == 1


class TestPositiveDefiniteTags:
    """Diagnostics change the factorization of a positive definite matrix.

    With diagnostics, a positive definite matrix is factored as LDLT, so the inertia is
    known.
    """

    @pytest.mark.parametrize(
        ("dense", "definite"),
        [(DEFINITE_MATRIX, True), (INDEFINITE_MATRIX, False), (SINGULAR_MATRIX, False)],
        ids=["definite", "indefinite", "singular"],
    )
    def test_cudss_psd_tag_is_factored_as_ldlt_to_report(
        self, dense: np.ndarray, definite: bool, fake_cudss: FakeCuDSS
    ) -> None:
        """A positive semidefinite tag selects LDL^T when diagnostics are on.

        Given the symmetric and positive semidefinite tags and `diagnostics=True`, the
        token has the matrix type ID 1, which is LDL^T. Cholesky hides a singular
        matrix. LDL^T reports the counts and the definiteness, as for any symmetric
        matrix. The test checks `positive_definite` for a definite, an indefinite and a
        singular matrix. The `positive` count is not `None`.
        """
        tags = frozenset({lx.symmetric_tag, lx.positive_semidefinite_tag})
        state = create_cudss_state(dense, tags)
        state.release()
        assert state.token.mtype_id == 1
        assert bool(state.diagnostics.positive_definite) == definite
        assert not isinstance(state.diagnostics.positive, NotReported)

    def test_cudss_psd_tag_still_uses_cholesky_without_diagnostics(
        self,
        fake_cudss: FakeCuDSS,
    ) -> None:
        """Without diagnostics, a positive semidefinite tag keeps Cholesky.

        Given the symmetric and positive semidefinite tags and the diagnostics flag off,
        the token has the matrix type ID 3, which is Cholesky. The state has no
        diagnostics.
        """
        tags = frozenset({lx.symmetric_tag, lx.positive_semidefinite_tag})
        state = CuDSS().init(create_symmetric_operator(DEFINITE_MATRIX, tags=tags), {})
        state.release()
        assert state.token.mtype_id == 3
        assert has_no_diagnostics(state.diagnostics)


class TestOptionCodes:
    """The option enums contain the cuDSS codes.

    The reordering, memory and matrix view options map to the codes of the cuDSS
    library.
    """

    def test_the_reordering_codes_are_the_cudss_codes(
        self,
    ) -> None:
        """The reordering codes are the cuDSS codes.

        The values of `CuDSSReordering` are 0, 1, 2, 3, 4 and 5, in this order, and
        `CuDSSReordering.DEFAULT` is 0. These are the codes that cuDSS defines. They are
        different from the codes of `SpsolveReordering`.
        """
        assert [reordering.value for reordering in CuDSSReordering] == [
            0,
            1,
            2,
            3,
            4,
            5,
        ]
        assert CuDSSReordering.DEFAULT == 0

    def test_only_colamd_reorderings_refactorize(
        self,
    ) -> None:
        """Only the COLAMD reorderings refactorize.

        `REFACTORIZING_REORDERINGS` contains `CuDSSReordering.BTF_COLAMD` and
        `CuDSSReordering.COLAMD` and no other reordering. These reorderings keep the
        pivots. For each other reordering, the cuDSS refactorization is the same as a
        new factorization.
        """
        assert REFACTORIZING_REORDERINGS == {
            CuDSSReordering.BTF_COLAMD,
            CuDSSReordering.COLAMD,
        }

    def test_the_memory_codes_are_the_cudss_codes(self, fake_cudss: FakeCuDSS) -> None:
        """The memory codes are the cuDSS codes.

        `CuDSSMemory` selects the memory that contains the factors, and its values are 0
        and 1. The solver passes the code of the memory to the analysis phase. A state
        from `CuDSS` with `CuDSSMemory.HYBRID` has the `memory_id` `CuDSSMemory.HYBRID`
        in its token.
        """
        assert [memory.value for memory in CuDSSMemory] == [0, 1]
        operator = create_bcoo_operator(SQUARE_MATRIX)
        state = CuDSS(memory=CuDSSMemory.HYBRID).init(operator, {})
        state.release()
        assert state.token.memory_id == CuDSSMemory.HYBRID

    def test_the_matrix_view_is_full(self, fake_cudss: FakeCuDSS) -> None:
        """`CuDSS` analyzes each matrix with the full view.

        The token of a state from `CuDSS.init` has the `mview_id` `MVIEW_FULL`. The
        operators store both triangles of a symmetric matrix, so cuDSS reads both.
        """
        state = CuDSS().init(create_bcoo_operator(SQUARE_MATRIX), {})
        state.release()
        assert state.token.mview_id == MVIEW_FULL
