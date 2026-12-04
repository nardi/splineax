"""Contains the choice between a refactorization and a new factorization in `KLU` and
`CuDSS`.

`KLU` and `CuDSS` can refactorize new values with the pivots of the previous
factorization. This is faster than a new factorization, but the previous pivots can make
the factorization of the new values unstable. Both solvers estimate the reciprocal
condition number of the refactorized `U`, and factorize again if it is below
`REFACTORIZATION_RCOND_FLOOR`. The rule is in a shared module, so that both solvers use
the same floor.
"""

from collections.abc import Callable, Mapping
from typing import Protocol, TypeVar

import equinox.internal as eqxi
import jax
import jax.numpy as jnp
from jaxtyping import Array, Bool, Float

from splineax.profiling._record import ProfileFields

REFACTORIZATION_RCOND_FLOOR = 1e-8
"""The estimate of the reciprocal condition number below which a refactorization is
replaced by a new factorization.

The estimate is `min|Uii| / max|Uii|`, the ratio of the smallest to the largest diagonal
entry of `U`. It is a cheap lower bound on the reciprocal condition number of `U`. A
refactorization keeps the pivots of the previous factorization, so with new values the
ratio can be small. The floor is approximately the square root of the machine epsilon of
double precision. A solve loses approximately `-log10(rcond)` decimal digits, so at
`1e-8` approximately 8 of 16 digits of a double-precision solve are correct. Below the
floor, the solver factorizes again, which is always correct but slower.

The estimate reads only the diagonal of `U`, so it can miss growth in the off-diagonal
entries. An ill-conditioned matrix also gives a large residual after a new
factorization. Thus the floor detects unstable pivots, but it does not guarantee a small
residual. If you need a small residual, check the residual."""

TokenT = TypeVar("TokenT")
"""The type of the factorization token of the solver."""


class SolverOperationRecorder(Protocol):
    """A function that records an operation of one solver, such as `record_operation`.

    `CuDSS` passes its own function, which does not pass the CSR structure arrays of its
    token to `entangle` (see `cudss/_ordering.py`). `KLU` passes `record_operation`.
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
    """Return `refactorized` if its pivots are stable, and the result of `factorize`
    otherwise.

    The pivots are stable when `refactorization_succeeded` is true and
    `reciprocal_condition` is above `REFACTORIZATION_RCOND_FLOOR`. The choice is
    recorded as `operation` of `solver` with `record`, together with the values in
    `dynamic`. `convert_dynamic_fields` receives these values on the host and returns
    the fields that replace them in the record, for example the name of a status code.
    """
    # Under `jax.vmap`, the status and the condition estimate have a batch dimension.
    # With a batched predicate, `jax.lax.cond` would run `factorize` at each batch
    # index. Thus the predicate is reduced over the batch dimension, and one unstable
    # batch index factorizes the whole batch again. This costs no more than the
    # `jax.lax.cond` with a batched predicate.
    reuse_is_safe = eqxi.unvmap_all(
        jnp.all(refactorization_succeeded)
        & jnp.all(reciprocal_condition > REFACTORIZATION_RCOND_FLOOR)
    )
    floor = REFACTORIZATION_RCOND_FLOOR

    # Under `jax.vmap` with a batched predicate, `jax.lax.cond` runs both branches, so a
    # record in a branch would be made for both. Thus one record outside `jax.lax.cond`
    # has the flag of the selected branch, and the host callback selects the reason.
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
