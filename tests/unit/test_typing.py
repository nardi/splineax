"""Demonstrations for `splineax._typing`."""

import typing

from splineax._typing import SolverOptions, SolveStatistics


def test_solver_options_is_a_dictionary_with_string_keys() -> None:
    """`SolverOptions` is a dictionary with string keys.

    A `SolverOptions` value is a dictionary from strings to any value. The solvers read
    the keys `preconditioner`, `y0` and `ir_nsteps`. The test checks that the origin of
    the type is `dict` and that the arguments are `str` and `typing.Any`.
    """
    options: SolverOptions = {"y0": None, "ir_nsteps": 2}
    assert typing.get_origin(SolverOptions) is dict
    assert typing.get_args(SolverOptions) == (str, typing.Any)
    assert options["ir_nsteps"] == 2


def test_solve_statistics_is_a_dictionary_with_string_keys() -> None:
    """`SolveStatistics` is a dictionary with string keys.

    A `SolveStatistics` value is a dictionary from strings to any value. A solver
    chooses its own keys, such as `diagnostics`. The test checks that the origin of the
    type is `dict` and that the arguments are `str` and `typing.Any`.
    """
    statistics: SolveStatistics = {"diagnostics": object()}
    assert typing.get_origin(SolveStatistics) is dict
    assert typing.get_args(SolveStatistics) == (str, typing.Any)
    assert "diagnostics" in statistics
