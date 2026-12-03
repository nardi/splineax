"""The direct sparse solvers and the helpers that they share.

A direct solver factorizes the matrix and solves with the factors. Each solver wraps a
native library. The modules here also hold the steps that the solvers have in common,
such as the reuse of a symbolic analysis.
"""
