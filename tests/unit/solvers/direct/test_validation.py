"""Tests for the input checks in `splineax.solvers.direct._validation`."""

import jax.numpy as jnp
import lineax as lx
import pytest

from splineax.solvers.direct._symbolic_analysis import SymbolicAnalysisOnly
from splineax.solvers.direct._validation import (
    check_numeric_factorization,
    check_square_operator,
    check_square_sparsity_pattern,
)


def test_check_square_operator_accepts_a_square_operator() -> None:
    """`check_square_operator` returns without an error for a square operator."""
    check_square_operator(lx.MatrixLinearOperator(jnp.eye(3)), "KLU")


def test_check_square_operator_names_the_solver() -> None:
    """`check_square_operator` raises `ValueError` with the solver name for an operator
    that is not square."""
    operator = lx.MatrixLinearOperator(jnp.ones((2, 3)))
    with pytest.raises(ValueError, match="`Pardiso` may only be used"):
        check_square_operator(operator, "Pardiso")


def test_check_square_sparsity_pattern_accepts_a_square_shape() -> None:
    """`check_square_sparsity_pattern` returns without an error for a square shape."""
    check_square_sparsity_pattern((4, 4), "CuDSS")


def test_check_square_sparsity_pattern_names_the_solver_and_shape() -> None:
    """`check_square_sparsity_pattern` raises `ValueError` with the solver name and the
    shape for a sparsity pattern that is not square."""
    with pytest.raises(ValueError, match=r"`KLU.init_symbolic`.*\(2, 3\)"):
        check_square_sparsity_pattern((2, 3), "KLU")


def test_check_numeric_factorization_returns_the_factorization() -> None:
    """`check_numeric_factorization` returns a numeric factorization unchanged."""
    factorization = object()
    assert check_numeric_factorization(factorization, "KLU") is factorization


@pytest.mark.parametrize("factorization", [SymbolicAnalysisOnly(), None])
def test_check_numeric_factorization_rejects_a_symbolic_only_state(
    factorization: SymbolicAnalysisOnly | None,
) -> None:
    """`check_numeric_factorization` raises `ValueError` with the solver name for a
    symbolic-only state."""
    with pytest.raises(ValueError, match="`Spsolve` cannot solve"):
        check_numeric_factorization(factorization, "Spsolve")
