"""Demonstrations for `splineax._solvers.direct._refactorization`."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

import splineax as splx
from splineax._profiling import record_operation
from splineax._solvers.direct._refactorization import refactorize_or_factorize


def factorize_again() -> jax.Array:
    """Return the token that a new factorization creates, which is `-1.0` here."""
    return jnp.array(-1.0)


def test_stable_pivots_keep_the_refactorized_token() -> None:
    """Stable pivots keep the refactorized token.

    `refactorize_or_factorize` returns the refactorized token if the reciprocal
    condition number is above the floor. The previous pivots are still good for the new
    values. The record has the operation `refactor`, the solver `Stub`, the output
    `reused` set to `True` and a reason that contains "Pivots stable".
    """
    profile = splx.create_solve_profile()
    with profile:
        token = refactorize_or_factorize(
            jnp.array(1.0),
            jnp.array(0.5),
            factorize_again,
            record_operation,
            "refactor",
            "Stub",
        )
        token.block_until_ready()
    np.testing.assert_allclose(token, 1.0)
    (record,) = profile.records
    assert record.operation == "refactor"
    assert record.solver == "Stub"
    assert record.outputs["reused"] is True
    assert "Pivots stable" in str(record.outputs["reason"])


def test_a_small_reciprocal_condition_number_factorizes_again() -> None:
    """A small reciprocal condition number triggers a new factorization.

    `refactorize_or_factorize` returns the new factorization for a small `rcond`. A
    reciprocal condition number below the floor means that the previous pivots are
    unstable for the new values. The record has the output `reused` set to `False` and a
    reason that contains "Pivots unstable".
    """
    profile = splx.create_solve_profile()
    with profile:
        token = refactorize_or_factorize(
            jnp.array(1.0),
            jnp.array(1e-12),
            factorize_again,
            record_operation,
            "refactor",
            "Stub",
        )
        token.block_until_ready()
    np.testing.assert_allclose(token, -1.0)
    (record,) = profile.records
    assert record.outputs["reused"] is False
    assert "Pivots unstable" in str(record.outputs["reason"])


def test_a_failed_refactorization_factorizes_again() -> None:
    """A failed refactorization triggers a new factorization.

    `refactorize_or_factorize` factorizes again if the refactorization failed. The
    failure has priority over a large reciprocal condition number.
    """
    token = refactorize_or_factorize(
        jnp.array(1.0),
        jnp.array(0.5),
        factorize_again,
        record_operation,
        "refactor",
        "Stub",
        refactorization_succeeded=jnp.array(False),
    )
    np.testing.assert_allclose(token, -1.0)


def test_a_batch_with_one_unstable_index_factorizes_the_whole_batch() -> None:
    """One unstable batch index selects the new factorization.

    Under `jax.vmap`, one unstable batch index selects the new factorization. The choice
    reduces over the batch dimension, so the stable batch indices use the new
    factorization as well.
    """

    def choose(reciprocal_condition: jax.Array) -> jax.Array:
        return refactorize_or_factorize(
            jnp.array(1.0),
            reciprocal_condition,
            factorize_again,
            lambda carrier, operation, solver, **kwargs: carrier,
            "refactor",
            "Stub",
        )

    tokens = jax.vmap(choose)(jnp.array([0.5, 1e-12]))
    np.testing.assert_allclose(tokens, [-1.0, -1.0])


def test_the_dynamic_fields_reach_the_record() -> None:
    """Dynamic fields appear in the record.

    `refactorize_or_factorize` writes the extra values and their converted fields. The
    `convert_dynamic_fields` argument replaces the raw values by fields for the record.
    """
    profile = splx.create_solve_profile()
    with profile:
        token = refactorize_or_factorize(
            jnp.array(1.0),
            jnp.array(0.5),
            factorize_again,
            record_operation,
            "refactor",
            "Stub",
            dynamic={"status": jnp.array(3)},
            convert_dynamic_fields=lambda values: {"status_name": "three"},
        )
        token.block_until_ready()
    (record,) = profile.records
    assert record.outputs["status_name"] == "three"
