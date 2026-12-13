"""Demonstrations for `splineax._solvers.direct._validation`."""

from __future__ import annotations

import jax.numpy as jnp
import lineax as lx
import pytest

from splineax._solvers.direct._symbolic_analysis import SymbolicAnalysisOnly
from splineax._solvers.direct._validation import (
    check_numeric_factorization,
    check_square_operator,
    check_square_sparsity_pattern,
)


def test_a_square_operator_passes_the_check() -> None:
    """A square operator passes the check.

    `check_square_operator` returns without an error for a square operator. The check
    compares the input size and the output size.
    """
    operator = lx.MatrixLinearOperator(jnp.eye(3))
    assert check_square_operator(operator, "Stub") is None


def test_a_rectangular_operator_raises_an_error() -> None:
    """A rectangular operator raises an error.

    `check_square_operator` raises `ValueError` for a rectangular operator. The message
    names the solver.
    """
    operator = lx.MatrixLinearOperator(jnp.ones((2, 3)))
    with pytest.raises(ValueError, match="`Stub` may only be used"):
        check_square_operator(operator, "Stub")


def test_a_square_sparsity_pattern_passes_the_check() -> None:
    """A square sparsity pattern passes the check.

    `check_square_sparsity_pattern` returns without an error for a square shape. The
    check applies to the shape of the sparsity pattern in `init_symbolic`.
    """
    assert check_square_sparsity_pattern((4, 4), "Stub") is None


def test_a_rectangular_sparsity_pattern_raises_an_error() -> None:
    """A rectangular sparsity pattern raises an error.

    `check_square_sparsity_pattern` raises `ValueError` for a rectangular shape. The
    message names the solver and contains the shape.
    """
    with pytest.raises(ValueError, match=r"`Stub.init_symbolic`.*\(2, 3\)"):
        check_square_sparsity_pattern((2, 3), "Stub")


def test_a_numeric_factorization_is_returned_as_it_is() -> None:
    """A numeric factorization passes the check unchanged.

    `check_numeric_factorization` returns a factorization that has matrix values. The
    returned object is the argument.
    """
    factorization = object()
    assert check_numeric_factorization(factorization, "Stub") is factorization


@pytest.mark.parametrize("factorization", [SymbolicAnalysisOnly(), None])
def test_a_state_without_matrix_values_raises_an_error(
    factorization: SymbolicAnalysisOnly | None,
) -> None:
    """A state without matrix values raises an error.

    `check_numeric_factorization` raises `ValueError` for a state without values. A
    symbolic-only state and the `None` of a hybrid state have no matrix values, so the
    message asks for an `update` with an operator.
    """
    with pytest.raises(ValueError, match="cannot solve with a symbolic-only state"):
        check_numeric_factorization(factorization, "Stub")
