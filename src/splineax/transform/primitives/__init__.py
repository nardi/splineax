"""Contains the handlers that thread a solver state through the JAX primitives that can
contain a solve.

Each handler binds one primitive again with the solver state leaves as additional
operands and outputs. `PRIMITIVE_THREADERS` maps each primitive name to its handler, for
each primitive with a body. The handlers for `linear_solve_p` are not in this map,
because they also change the `JaxprEnvironment` for the jaxpr.
"""

from collections.abc import Mapping

from splineax.transform._protocols import PrimitiveThreader

from ._autodiff import thread_custom_jvp_call as thread_custom_jvp_call
from ._autodiff import thread_custom_vjp_call as thread_custom_vjp_call
from ._autodiff import thread_remat as thread_remat
from ._control_flow import thread_cond as thread_cond
from ._control_flow import thread_scan as thread_scan
from ._control_flow import thread_while as thread_while
from ._linear_solve import thread_batched_linear_solve as thread_batched_linear_solve
from ._linear_solve import thread_linear_solve as thread_linear_solve

PRIMITIVE_THREADERS: Mapping[str, PrimitiveThreader] = {
    "cond": thread_cond,
    "scan": thread_scan,
    "while": thread_while,
    "remat2": thread_remat,
    "custom_jvp_call": thread_custom_jvp_call,
    "custom_vjp_call": thread_custom_vjp_call,
}
"""The handler for each primitive whose body can contain a solve, by primitive name."""
