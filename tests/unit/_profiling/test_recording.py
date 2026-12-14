"""Tests for the records that solves add to a profile, from
`splineax._profiling._recording`."""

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
from splineax._profiling._record import ProfileFields
from splineax._profiling._recording import (
    EventRecord,
    compute_scope,
    hash_sparsity_pattern,
    record_event,
    record_operation,
)

from ..conftest import (
    RIGHT_HAND_SIDE,
    SQUARE_MATRIX,
    OperatorFactory,
    create_chained_solves,
    list_operations,
    select_records,
)


class TestRecordOperation:
    """`record_operation` writes a record to the active profile.

    The record contains the fields and the runtime values of the operation.
    """

    def test_record_operation_writes_a_record_with_its_fields(
        self,
    ) -> None:
        """An operation record contains the given fields.

        `record_operation` writes one record with the fields that the caller passes. The
        runtime values in `dynamic` are converted on the host and merged into the output
        fields. The call returns the carrier with the same values.
        """
        profile = splx.create_solve_profile()
        with profile:
            carrier = record_operation(
                jnp.ones(3),
                "factor",
                "KLU",
                inputs={"shape": (3, 3)},
                outputs={"reused": False},
                dynamic={"step": jnp.int32(2)},
            )
            jax.block_until_ready(carrier)
        assert carrier.tolist() == [1.0, 1.0, 1.0]
        (record,) = profile.records
        assert (record.operation, record.solver) == ("factor", "KLU")
        assert dict(record.inputs) == {"shape": (3, 3)}
        assert dict(record.outputs) == {"step": 2, "reused": False}

    def test_record_operation_builds_outputs_from_the_runtime_values(
        self,
    ) -> None:
        """An operation record can compute outputs from runtime values.

        `record_operation` calls a function in `outputs` with the converted values. The
        function runs on the host, so a field can depend on a runtime branch.
        """

        def double_count(values: ProfileFields) -> ProfileFields:
            return {"doubled": int(str(values["count"])) * 2}

        profile = splx.create_solve_profile()
        with profile:
            jax.block_until_ready(
                record_operation(
                    jnp.ones(2),
                    "update",
                    dynamic={"count": jnp.int32(3)},
                    outputs=double_count,
                )
            )
        assert profile.records[0].outputs["doubled"] == 6

    def test_record_operation_without_profile_returns_the_carrier(
        self,
    ) -> None:
        """A record call without an active profile adds nothing.

        `record_operation` returns the carrier unchanged when no profile is active. The
        traced program then contains no callback.
        """
        carrier = jnp.ones(3)
        assert record_operation(carrier, "factor") is carrier

    def test_record_operation_skips_a_false_condition(
        self,
    ) -> None:
        """A false condition suppresses the record.

        `record_operation` writes no record when `condition` is false at runtime. An
        operation that runs only for some values is recorded only when it runs.
        """
        profile = splx.create_solve_profile()
        with profile:
            jax.block_until_ready(
                record_operation(jnp.ones(2), "step", condition=jnp.bool_(False))
            )
            jax.block_until_ready(
                record_operation(jnp.ones(2), "step", condition=jnp.bool_(True))
            )
        assert list_operations(profile) == ["step"]

    def test_record_operation_under_vmap_writes_a_record_for_each_element(
        self,
    ) -> None:
        """A record call under `vmap` writes one record for each element.

        `record_operation` appends one record for each batch element under `jax.vmap`.
        The callback fires one time, and a runtime value that is batched gives one
        record for each of its elements.
        """
        profile = splx.create_solve_profile()

        def probe(value: Array) -> Array:
            return record_operation(value, "probe", dynamic={"value": value})

        with profile:
            jax.block_until_ready(jax.vmap(probe)(jnp.arange(3.0)))
        assert sorted(record.outputs["value"] for record in profile.records) == [
            0.0,
            1.0,
            2.0,
        ]

    def test_record_operation_records_a_list_for_several_elements(
        self,
    ) -> None:
        """A runtime value with several elements is recorded as a list.

        `record_operation` converts a value in `dynamic` that has three elements into a
        Python list of numbers. The record contains the list `[0.0, 1.0, 2.0]`.
        """
        profile = splx.create_solve_profile()
        with profile:
            result = record_operation(
                jnp.zeros(()), "probe", dynamic={"values": jnp.arange(3.0)}
            )
            jax.block_until_ready(result)
        assert profile.records[0].outputs["values"] == [0.0, 1.0, 2.0]

    def test_record_operation_without_arrays_records_nothing(
        self,
    ) -> None:
        """A carrier without arrays adds no record.

        `record_operation` returns a carrier that contains no array leaf unchanged. This
        holds when a profile is active. The profile contains no record, because a record
        needs an array to depend on.
        """
        carrier = {"label": "text"}
        profile = splx.create_solve_profile()
        with profile:
            result = record_operation(carrier, "probe")
        assert result is carrier
        assert profile.records == []


class TestRecordEvent:
    """`record_event` writes an event to the active profile.

    An `EventRecord` has optional fields that are empty by default.
    """

    def test_record_event_writes_the_events_in_order(
        self,
    ) -> None:
        """Events are recorded in order.

        `record_event` writes one record for each event, in the order of the arguments.
        The record needs no array to depend on. A function in `inputs` runs only when a
        profile is active.
        """
        calls: list[str] = []

        def read_inputs() -> dict[str, int]:
            calls.append("read")
            return {"nse": 4}

        events = (
            EventRecord("release"),
            EventRecord("track", "KLU", inputs=read_inputs, outputs={"note": "done"}),
        )
        record_event(*events)
        assert calls == []

        profile = splx.create_solve_profile()
        with profile:
            record_event(*events)
        assert list_operations(profile) == ["release", "track"]
        assert profile.records[1].solver == "KLU"
        assert dict(profile.records[1].inputs) == {"nse": 4}
        assert dict(profile.records[1].outputs) == {"note": "done"}
        assert calls == ["read"]

    def test_event_record_has_empty_optional_fields(
        self,
    ) -> None:
        """An event record has empty optional fields.

        An `EventRecord` has no solver, inputs or outputs unless the caller sets them.
        """
        event = EventRecord("release")
        assert event.solver is None
        assert event.inputs is None
        assert event.outputs is None


class TestScopesAndHashes:
    """Scopes and hashes group the records.

    `compute_scope` groups nested solves, and `hash_sparsity_pattern` identifies a
    pattern.
    """

    def test_compute_scope_records_one_compute_for_nested_solvers(
        self,
    ) -> None:
        """Nested solvers record one compute operation.

        `compute_scope` records the generic `compute` once for the outermost scope. A
        nested scope, such as the `compute` of an inner solver, adds no record.
        """
        profile = splx.create_solve_profile()
        with profile:
            with compute_scope(jnp.ones(2)) as outer:
                with compute_scope(outer) as inner:
                    jax.block_until_ready(inner)
            with compute_scope(jnp.ones(2)) as second:
                jax.block_until_ready(second)
        assert list_operations(profile) == ["compute", "compute"]

    def test_hash_sparsity_pattern_gives_equal_digests_for_equal_tags(
        self,
    ) -> None:
        """Equal sparsity patterns have equal digests.

        `hash_sparsity_pattern` returns the same short hex digest for equal tags. It
        returns None when there is no tag.
        """
        digest = hash_sparsity_pattern((1, 2, 3))
        assert digest is not None
        assert digest.startswith("0x")
        assert len(digest) == 7
        assert digest == hash_sparsity_pattern((1, 2, 3))
        assert hash_sparsity_pattern(None) is None


class TestSolveRecords:
    """A profile records the operations of a solve.

    The records are in the order of their dependencies, also under JAX transforms.
    """

    def test_records_generic_operations(
        self, make_operator: OperatorFactory, solver: lx.AbstractLinearSolver
    ) -> None:
        """A solve records generic operations for every backend.

        A solve inside the context opens with a generic `init` and runs a `compute`. The
        records form a single sequence. The generic `init` has no solver, and at least
        one other record has a solver.
        """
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
    def test_records_under_jit(self, enable_x64: None) -> None:
        """A profile records solves under `jit`.

        A solve under `jax.jit` records the operations `init`, `analyze`, `factor`,
        `solve_with_numeric`, `track` and `release`. Operations that depend on each
        other appear in the order of their dependencies.
        """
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
    def test_profile_of_vmap_and_grad_plain_solve(self, enable_x64: None) -> None:
        """A profile records solves under batching and differentiation.

        A plain solve under `jax.vmap`, `jax.grad`, `jax.jacfwd` and `jax.jacrev` runs
        and records its operations. This shows that the callbacks work with batching and
        with both autodiff modes.
        """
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
            # The tangent solves do not depend on the `track` of the primal solves, so
            # their place in the log is not defined.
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
            # The backward solves depend on nothing after the forward pass, so their
            # place in the log is not defined either.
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
        self,
        enable_x64: None,
        transform: Callable[[Callable[[Array, Array], Array]], Callable[..., Any]],
        batch_rhs: bool,
        expected_ops: list[str],
        fixed_order: bool,
    ) -> None:
        """Chained solves record generic operations under each transform.

        Two chained solves record their generic operations under `jit`, `vmap`, `jacfwd`
        and `grad`. The primal operations follow the order of their dependencies. The
        derivative solves have no dependency on later operations, so for them the test
        compares sorted operations.
        """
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
