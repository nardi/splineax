"""The checks of the operators and sparsity patterns that each direct solver accepts.

Each direct solver factors a square matrix, so each one checks its input in `init` and in
`init_symbolic`. The checks are here so that all solvers raise the same error message.
"""

from lineax import AbstractLinearOperator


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
