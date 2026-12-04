"""Tests for the records that solves add to a profile, from
`splineax.profiling._recording`."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import lineax as lx
import pytest
from jax.experimental.sparse import BCOO
from jaxtyping import Array

import splineax as splx
from splineax.profiling._recording import record_operation
from tests.unit.conftest import (
    RIGHT_HAND_SIDE,
    SQUARE_MATRIX,
    OperatorFactory,
    create_chained_solves,
    list_operations,
    select_records,
)


def test_records_generic_operations(
    make_operator: OperatorFactory, solver: lx.AbstractLinearSolver
) -> None:
    """A solve inside the context opens with a generic `init`, runs a `compute`, and
    lands in a single state-sequence, for every backend."""
    operator = make_operator(SQUARE_MATRIX)
    profile = splx.create_solve_profile()
    with profile:
        _, state = splx.linear_solve(operator, RIGHT_HAND_SIDE, solver)
        state.release()
    ops = list_operations(profile)
    assert ops[0] == "init"
    assert "compute" in ops
    assert len(profile.sequences) == 1
    # A generic `init` carries no solver. The work under it does.
    assert select_records(profile, "init")[0].solver is None
    assert any(record.solver is not None for record in profile.records)


@pytest.mark.cpu_only
def test_profile_of_vmap_and_grad_plain_solve(enable_x64: None) -> None:
    """A plain solve under `jax.vmap`, `jax.grad`, `jax.jacfwd`, and `jax.jacrev` runs
    and records its operations, so the callbacks compose with batching and both
    autodiff modes."""
    sparsity = BCOO.fromdense(SQUARE_MATRIX)
    indices, shape = sparsity.indices, sparsity.shape

    def solve(data: Array, rhs: Array) -> Array:
        operator = splx.BCOOLinearOperator(
            BCOO((data, indices), shape=shape, indices_sorted=True)
        )
        solution, state = splx.linear_solve(operator, rhs, splx.KLU())
        return solution.value

    data = sparsity.data
    batched = jnp.stack([RIGHT_HAND_SIDE, 2 * RIGHT_HAND_SIDE])
    for name, fn in (
        ("vmap", jax.vmap(solve, in_axes=(None, 0))),
        ("grad", jax.grad(lambda d, b: solve(d, b).sum())),
        ("jacfwd", jax.jacfwd(solve)),
        ("jacrev", jax.jacrev(solve)),
    ):
        profile = splx.create_solve_profile()
        with profile:
            if name == "vmap":
                fn(data, batched)
            else:
                fn(data, RIGHT_HAND_SIDE)
        assert len(profile.records) > 0, f"{name} recorded nothing"


@pytest.mark.cpu_only
def test_records_under_jit(enable_x64: None) -> None:
    """Profiling works through `jax.jit`: every expected operation is recorded, and the
    operations that depend on each other are in the order of their dependencies."""
    sparsity = BCOO.fromdense(SQUARE_MATRIX)
    indices, shape = sparsity.indices, sparsity.shape

    @eqx.filter_jit
    def run(data: Array) -> int:
        operator = splx.BCOOLinearOperator(
            BCOO((data, indices), shape=shape, indices_sorted=True)
        )
        _, state = splx.linear_solve(operator, RIGHT_HAND_SIDE, splx.KLU())
        state.release()
        return state.shape[0]

    profile = splx.create_solve_profile()
    with profile:
        run(sparsity.data)
    ops = list_operations(profile)
    for expected in (
        "init",
        "analyze",
        "factor",
        "solve_with_numeric",
        "track",
        "release",
    ):
        assert expected in ops
    # Each operation depends on the previous one, so the order is fixed under `jit`.
    assert (
        ops.index("init")
        < ops.index("analyze")
        < ops.index("factor")
        < ops.index("solve_with_numeric")
        < ops.index("release")
    )


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    ("transform", "batch_rhs", "expected_ops", "fixed_order"),
    [
        (
            eqx.filter_jit,
            False,
            ["init", "compute", "track", "update", "compute", "track", "release"],
            True,
        ),
        (
            lambda fn: eqx.filter_jit(jax.vmap(fn, in_axes=(None, 0))),
            True,
            ["init", "compute", "track", "update", "compute", "track", "release"],
            True,
        ),
        # The tangent solves do not depend on the `track` of the primal solves, so their
        # place in the log is not defined.
        (
            lambda fn: eqx.filter_jit(jax.jacfwd(fn, argnums=1)),
            False,
            [
                "init",
                "compute",
                "compute",
                "track",
                "update",
                "compute",
                "compute",
                "track",
                "release",
            ],
            False,
        ),
        # The backward solves depend on nothing after the forward pass, so their place
        # in the log is not defined either.
        (
            lambda fn: eqx.filter_jit(jax.grad(fn, argnums=1)),
            False,
            [
                "init",
                "compute",
                "track",
                "update",
                "compute",
                "track",
                "release",
                "compute",
                "compute",
            ],
            False,
        ),
    ],
    ids=["jit", "vmap", "jacfwd", "grad"],
)
def test_generic_operations_in_program_order_under_transforms(
    enable_x64: None,
    transform: Callable[[Callable[[Array, Array], Array]], Callable[..., Any]],
    batch_rhs: bool,
    expected_ops: list[str],
    fixed_order: bool,
) -> None:
    """Under `jit`, `vmap`, `jacfwd`, and `grad`, the log has the generic operations of
    two chained solves. The primal operations are in the order of their dependencies.
    The derivative solves have no dependency on later operations, so the test compares
    only the operations of those logs."""
    sparsity = BCOO.fromdense(SQUARE_MATRIX)
    chained_solves = create_chained_solves(sparsity)
    rhs = (
        jnp.stack([RIGHT_HAND_SIDE, 2.0 * RIGHT_HAND_SIDE])
        if batch_rhs
        else RIGHT_HAND_SIDE
    )
    profile = splx.create_solve_profile()
    with profile:
        jax.block_until_ready(transform(chained_solves)(sparsity.data, rhs))
    generic_ops = [
        record.operation for record in profile.records if record.solver is None
    ]
    if fixed_order:
        assert generic_ops == expected_ops
    else:
        assert sorted(generic_ops) == sorted(expected_ops)


def test_dynamic_output_with_several_elements_records_a_list() -> None:
    """A dynamic output that holds several elements is recorded as a list of Python
    numbers."""
    profile = splx.create_solve_profile()
    with profile:
        result = record_operation(
            jnp.zeros(()), "probe", dynamic={"values": jnp.arange(3.0)}
        )
        jax.block_until_ready(result)
    assert profile.records[0].outputs["values"] == [0.0, 1.0, 2.0]


def test_carrier_without_arrays_returns_unchanged_and_records_nothing() -> None:
    """A carrier with no array leaves comes back as it was, and no record is added even
    with a profile active."""
    carrier = {"label": "text"}
    profile = splx.create_solve_profile()
    with profile:
        result = record_operation(carrier, "probe")
    assert result is carrier
    assert profile.records == []
