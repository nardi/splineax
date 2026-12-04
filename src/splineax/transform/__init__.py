"""`thread_solver_state`, which threads a solver state through code that calls
`lineax.linear_solve`.

Each call of `lineax.linear_solve` makes a new factorization. `thread_solver_state`
traces a function to a jaxpr and runs each selected solve through
`splineax.linear_solve` with one solver state. The solves can then reuse the symbolic
analysis and the factorization of earlier solves, without a change to the function.
"""

from ._transform import thread_solver_state as thread_solver_state
