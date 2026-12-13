"""Demonstrations for `splineax._typing`."""

import typing

from splineax._typing import SolverOptions, SolveStatistics


def test_solver_options_is_a_dictionary_with_string_keys() -> None:
    """A `SolverOptions` value is a dictionary from strings to any value.

    The keys that the solvers read are `preconditioner`, `y0` and `ir_nsteps`.
    """
    options: SolverOptions = {"y0": None, "ir_nsteps": 2}
    assert typing.get_origin(SolverOptions) is dict
    assert typing.get_args(SolverOptions) == (str, typing.Any)
    assert options["ir_nsteps"] == 2


def test_solve_statistics_is_a_dictionary_with_string_keys() -> None:
    """A `SolveStatistics` value is a dictionary from strings to any value.

    A solver chooses its own keys, such as `diagnostics`.
    """
    statistics: SolveStatistics = {"diagnostics": object()}
    assert typing.get_origin(SolveStatistics) is dict
    assert typing.get_args(SolveStatistics) == (str, typing.Any)
    assert "diagnostics" in statistics
