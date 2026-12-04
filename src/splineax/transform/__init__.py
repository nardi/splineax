"""Contains `thread_solver_state`, which threads a solver state through a function that
calls `lineax.linear_solve`.

Each call of `lineax.linear_solve` without a solver state makes a new factorization.
`thread_solver_state` traces a function to a jaxpr, and runs each selected solve with
`splineax.linear_solve` and one solver state. Thus the solves can keep the symbolic
analysis and the factorization of earlier solves, without a change to the function. The
other modules of this package are the jaxpr interpreter that does the threading.
"""

from ._transform import thread_solver_state as thread_solver_state
