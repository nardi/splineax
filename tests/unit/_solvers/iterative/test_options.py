"""Demonstrations for `splineax._solvers.iterative._options`."""

from __future__ import annotations

import jax.numpy as jnp
import lineax as lx
import pytest

from splineax._solvers.iterative._options import (
    BiCGStabOptions,
    CGOptions,
    GMRESOptions,
    IterativeOptions,
    RichardsonOptions,
    SupportedIterativeOptions,
)
from splineax._solvers.iterative._richardson import Richardson


def test_richardson_options_build_a_richardson_solver() -> None:
    """`RichardsonOptions.build` creates `Richardson` with the tolerance and the steps.

    The options have a small number of steps, because each step is cheap and the
    iteration converges only if the factorization is close to the operator.
    """
    options = RichardsonOptions()

    solver = options.build(1e-8, 7)

    assert isinstance(solver, Richardson)
    assert solver.rtol == 1e-8
    assert solver.max_steps == 7
    assert (options.max_steps, options.max_steps_stale, options.max_restarts) == (
        10,
        3,
        0,
    )


def test_gmres_options_build_a_gmres_solver() -> None:
    """`GMRESOptions.build` creates `lineax.GMRES` with the restart settings."""
    options = GMRESOptions(restart=5, stagnation_iters=4)

    solver = options.build(1e-6, 30)

    assert isinstance(solver, lx.GMRES)
    assert solver.rtol == 1e-6
    assert solver.max_steps == 30
    assert solver.restart == 5
    assert solver.stagnation_iters == 4


def test_cg_options_build_a_cg_solver() -> None:
    """`CGOptions.build` creates `lineax.CG` with an absolute tolerance of zero."""
    solver = CGOptions().build(1e-6, 30)

    assert isinstance(solver, lx.CG)
    assert solver.rtol == 1e-6
    assert solver.atol == 0.0
    assert solver.max_steps == 30


def test_bicgstab_options_build_a_bicgstab_solver() -> None:
    """`BiCGStabOptions.build` creates `lineax.BiCGStab` without an absolute tolerance."""
    solver = BiCGStabOptions().build(1e-6, 30)

    assert isinstance(solver, lx.BiCGStab)
    assert solver.rtol == 1e-6
    assert solver.atol == 0.0
    assert solver.max_steps == 30


@pytest.mark.parametrize(
    "options",
    [RichardsonOptions(), GMRESOptions(), CGOptions(), BiCGStabOptions()],
    ids=["richardson", "gmres", "cg", "bicgstab"],
)
def test_each_option_class_satisfies_the_options_protocol(
    options: SupportedIterativeOptions,
) -> None:
    """Each option class satisfies `IterativeOptions`.

    Each class is also a `SupportedIterativeOptions`. The solver that an option class
    builds solves a system with a matrix close to the identity.
    """
    matrix = jnp.diag(jnp.array([0.8, 1.2]))
    solver = options.build(1e-6, 20)

    solution = lx.linear_solve(
        lx.MatrixLinearOperator(matrix, lx.positive_semidefinite_tag),
        jnp.array([0.8, 1.2]),
        solver,
    )

    assert isinstance(options, IterativeOptions)
    assert isinstance(options, SupportedIterativeOptions)
    assert jnp.allclose(solution.value, jnp.ones(2), atol=1e-5)
