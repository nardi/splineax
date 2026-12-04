"""Contains the direct splineax solvers and the functions that they share.

A direct solver factorizes the matrix and solves with the factors. Each direct solver
calls a native library through a JAX extension. The steps that more than one direct
solver uses, such as the reuse of a symbolic analysis, are in separate modules of this
package.
"""
