"""Demonstrations for `splineax._profiling._record`."""

import dataclasses

import pytest

from splineax._profiling._record import ProfileFields, ProfileRecord, ProfileValue


def test_record_has_empty_fields_by_default() -> None:
    """A record has empty fields by default.

    A `ProfileRecord` with only an operation has no solver and no fields. A record with
    no solver describes a generic operation.
    """
    record = ProfileRecord(operation="init")
    assert record.operation == "init"
    assert record.solver is None
    assert record.inputs == {}
    assert record.outputs == {}


def test_record_stores_solver_and_fields() -> None:
    """A record stores its solver and fields.

    A `ProfileRecord` stores the solver type and the input and output fields. The fields
    are `ProfileFields`, a mapping from a field name to a `ProfileValue`.
    """
    inputs: ProfileFields = {"shape": (3, 3), "transposed": False}
    outputs: dict[str, ProfileValue] = {"rcond": 0.5, "note": None, "step": [1, 2]}
    record = ProfileRecord("factor", "KLU", inputs=inputs, outputs=outputs)
    assert record.solver == "KLU"
    assert record.inputs["shape"] == (3, 3)
    assert record.outputs["step"] == [1, 2]


def test_record_is_frozen() -> None:
    """A record cannot be changed.

    A `ProfileRecord` rejects the assignment of a field. The records in a profile are a
    log, so a record does not change after it is written.
    """
    record = ProfileRecord(operation="init")
    field_name = "operation"
    with pytest.raises(dataclasses.FrozenInstanceError):
        setattr(record, field_name, "compute")


def test_records_do_not_share_default_fields() -> None:
    """Records do not share default fields.

    Two records with default fields have separate field mappings. A change to the
    mapping of one record does not appear in the other record.
    """
    first = ProfileRecord(operation="init")
    second = ProfileRecord(operation="init")
    assert first.inputs is not second.inputs
    assert first.outputs is not second.outputs
