"""Contains `thread_solver_state`, which is a code transformation that threads a solver
state through a function's `lineax.linear_solve` calls.

Each call to `lineax.linear_solve` without a solver state makes a new factorization.
`thread_solver_state` traces a function to a jaxpr, and runs each selected solve with
`splineax.linear_solve` and one solver state. Thus the solves can keep the symbolic
analysis and the factorization from earlier solves, without a change to the function.
The other modules in this package are the jaxpr interpreter that does the threading.
The package is private, and `splineax` re-exports `thread_solver_state`.
"""

from ._transform import thread_solver_state as thread_solver_state

__all__ = ["thread_solver_state"]
