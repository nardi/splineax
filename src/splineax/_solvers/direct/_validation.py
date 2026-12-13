"""Contains checks that the direct solvers run on operators and solver states.

Each direct solver factorizes a square matrix, so it checks its input in `init` and
`init_symbolic`. Each one also needs matrix values to solve. The checks are in a shared
module, so that all direct solvers raise the same error messages.
"""

from typing import TypeVar

from lineax import AbstractLinearOperator

from splineax._solvers.direct._symbolic_analysis import SymbolicAnalysisOnly

__all__ = [
    "check_square_operator",
    "check_square_sparsity_pattern",
    "check_numeric_factorization",
]

FactorizationT = TypeVar("FactorizationT")
"""The type of the numeric factorization that a solver state has."""


def check_square_operator(operator: AbstractLinearOperator, solver_name: str) -> None:
    """Raise `ValueError` if `operator` is not square."""
    if operator.in_size() != operator.out_size():
        raise ValueError(
            f"`{solver_name}` may only be used for linear solves with square matrices."
        )


def check_square_sparsity_pattern(shape: tuple[int, ...], solver_name: str) -> None:
    """Raise `ValueError` if the sparsity pattern passed to `init_symbolic` is not
    square."""
    if shape[0] != shape[1]:
        raise ValueError(
            f"`{solver_name}.init_symbolic` requires a square matrix, but the sparsity "
            f"pattern has shape {shape}."
        )


def check_numeric_factorization(
    factorization: SymbolicAnalysisOnly | FactorizationT | None, solver_name: str
) -> FactorizationT:
    """Return `factorization`, or raise `ValueError` if the state has no matrix values.

    `None` is the operator that a `HybridState` has without matrix values.
    """
    match factorization:
        case SymbolicAnalysisOnly() | None:
            raise ValueError(
                f"`{solver_name}` cannot solve with a symbolic-only state. Call "
                "`update` with an operator first."
            )
        case _:
            return factorization
