"""Tests for the input checks in `splineax.solvers.direct._validation`."""

import jax.numpy as jnp
import lineax as lx
import pytest

from splineax.solvers.direct._validation import (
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
