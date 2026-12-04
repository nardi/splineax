"""The choice between a refactorization and a new factorization in the direct solvers.

KLU and CuDSS can refactorize new values with the pivots of the last factorization. This
is faster than a new factorization, but the old pivots can be a poor fit for the new
values. Both solvers estimate the reciprocal condition number of the refactorized `U`
and factorize again when it is below the same floor. The floor and the choice are in
this module, so that the two solvers use the same rule.
"""

from collections.abc import Callable, Mapping
from typing import Protocol, TypeVar

import equinox.internal as eqxi
import jax
import jax.numpy as jnp
from jaxtyping import Array, Bool, Float

from splineax.profiling._record import ProfileFields

REFACTORIZATION_RCOND_FLOOR = 1e-8
"""Reciprocal condition estimate below which a refactorization is replaced.

The estimate is `min|Uii| / max|Uii|`, the ratio of the smallest to the largest
diagonal entry of `U`. It is a cheap lower bound on the reciprocal condition number of
`U`. A refactorization keeps the pivots that the previous factorization chose, so new
values can leave `U` badly scaled, which shows as a small ratio. The floor is
approximately the square root of the machine epsilon of double precision. A solve loses
approximately `-log10(rcond)` decimal digits, so at `1e-8` approximately 8 of 16 digits
of a double-precision solve are correct. Below the floor, the solver factorizes again,
which is always correct but slower.

The estimate reads only the diagonal of `U`, so it can miss growth in the off-diagonal
entries. An ill-conditioned matrix also gives a large residual after a new
factorization. The floor is thus a guard against degraded pivots, not a residual
guarantee. A caller that needs a small residual must check the residual."""

TokenT = TypeVar("TokenT")
"""The factorization token of the solver."""


class SolverOperationRecorder(Protocol):
    """A function that records an operation of one solver, such as `record_operation`.

    CuDSS passes its own function, which does not order the structure arrays of its
    token. KLU passes `record_operation`.
    """

    def __call__(
        self,
        carrier: TokenT,
        operation: str,
        solver: str,
        *,
        outputs: Callable[[ProfileFields], ProfileFields],
        dynamic: Mapping[str, Array],
    ) -> TokenT: ...


def refactorize_or_factorize(
    refactorized: TokenT,
    reciprocal_condition: Float[Array, "*right_hand_sides"],
    factorize: Callable[[], TokenT],
    record: SolverOperationRecorder,
    operation: str,
    solver: str,
    refactorization_succeeded: Bool[Array, "*right_hand_sides"] | bool = True,
    dynamic: Mapping[str, Array] | None = None,
    convert_dynamic_fields: Callable[[ProfileFields], ProfileFields] | None = None,
) -> TokenT:
    """Return `refactorized` if its pivots are stable, else the result of `factorize`.

    The pivots are stable when `refactorization_succeeded` is true and
    `reciprocal_condition` is above `REFACTORIZATION_RCOND_FLOOR`. The choice is
    recorded as `operation` of `solver` with `record`, together with the values in
    `dynamic`. `convert_dynamic_fields` receives these values on the host and returns
    the fields that replace them in the record, for example the name of a status code.
    """
    # Under `vmap` the status and condition are batched. The reduction over the batch
    # keeps the `cond` below a real branch, because a batched predicate turns it into a
    # select that runs `factorize` at every index. One unstable index sends the whole
    # batch to a new factorization, which is correct and not slower than that select.
    reuse_is_safe = eqxi.unvmap_all(
        jnp.all(refactorization_succeeded)
        & jnp.all(reciprocal_condition > REFACTORIZATION_RCOND_FLOOR)
    )
    floor = REFACTORIZATION_RCOND_FLOOR

    # Under `vmap` the cond becomes a select that runs both branches, so a record inside
    # a branch would fire for both. The flag of the chosen branch is a dynamic value of
    # one record outside the cond, and the host callback selects the reason.
    chosen = jax.lax.cond(reuse_is_safe, lambda: refactorized, factorize)
    return record(
        chosen,
        operation,
        solver,
        dynamic={
            "reused": reuse_is_safe,
            "rcond": reciprocal_condition,
            **(dynamic or {}),
        },
        outputs=lambda values: {
            "reason": (
                f"Pivots stable: no error and rcond > {floor:g}"
                if values["reused"]
                else f"Pivots unstable: error or rcond <= {floor:g}, factorized again"
            ),
            **(convert_dynamic_fields(values) if convert_dynamic_fields else {}),
        },
    )
