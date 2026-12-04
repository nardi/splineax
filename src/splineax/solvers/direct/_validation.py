"""The checks of the inputs and states that each direct solver accepts.

Each direct solver factors a square matrix, so each one checks its input in `init` and
in `init_symbolic`. Each one also needs matrix values to solve. The checks are here so
that all solvers raise the same error message.
"""

from typing import TypeVar

from lineax import AbstractLinearOperator

from splineax.solvers.direct._symbolic_analysis import SymbolicAnalysisOnly

FactorizationT = TypeVar("FactorizationT")
"""The numeric factorization of a solvable state of the solver."""


def check_square_operator(operator: AbstractLinearOperator, solver_name: str) -> None:
    """Raise `ValueError` if `operator` is not square."""
    if operator.in_size() != operator.out_size():
        raise ValueError(
            f"`{solver_name}` may only be used for linear solves with square matrices."
        )


def check_square_sparsity_pattern(shape: tuple[int, ...], solver_name: str) -> None:
    """Raise `ValueError` if the sparsity pattern of `init_symbolic` is not square."""
    if shape[0] != shape[1]:
        raise ValueError(
            f"`{solver_name}.init_symbolic` requires a square matrix, but the sparsity "
            f"pattern has shape {shape}."
        )


def check_numeric_factorization(
    factorization: SymbolicAnalysisOnly | FactorizationT | None, solver_name: str
) -> FactorizationT:
    """Return `factorization`, or raise `ValueError` for a state without matrix values.

    `None` is the symbolic-only operator of a `HybridState`.
    """
    match factorization:
        case SymbolicAnalysisOnly() | None:
            raise ValueError(
                f"`{solver_name}` cannot solve with a symbolic-only state. Call "
                "`update` with an operator first."
            )
        case _:
            return factorization
