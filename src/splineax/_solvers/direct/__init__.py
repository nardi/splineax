"""Contains the direct splineax solvers and the functions that they share.

A direct solver factorizes the matrix and solves with the factors. Each direct solver
calls a native library through a JAX extension. The steps that more than one direct
solver uses, such as symbolic analysis reuse, are in separate modules in this package.
The package re-exports the functions that `hybrid` uses, and the solver states that
`AutoSparseLinearSolver` uses.
"""

from ._klu import KLU as KLU
from ._klu import KLUState as KLUState
from ._pardiso import Pardiso as Pardiso
from ._pardiso import PardisoState as PardisoState
from ._pardiso import is_pardiso_available as is_pardiso_available
from ._spsolve import Spsolve as Spsolve
from ._spsolve import SpsolveReordering as SpsolveReordering
from ._spsolve import SpsolveState as SpsolveState
from ._symbolic_analysis import SymbolicAnalysisOnly as SymbolicAnalysisOnly
from ._symbolic_analysis import SymbolicAnalysisReusable as SymbolicAnalysisReusable
from ._symbolic_analysis import (
    check_symbolic_analysis_reuse as check_symbolic_analysis_reuse,
)
from ._validation import check_numeric_factorization as check_numeric_factorization
from .cudss import CuDSS as CuDSS
from .cudss import CuDSSMatrixType as CuDSSMatrixType
from .cudss import CuDSSMemory as CuDSSMemory
from .cudss import CuDSSReordering as CuDSSReordering
from .cudss import CuDSSState as CuDSSState
from .cudss import is_cudss_available as is_cudss_available

__all__ = [
    "KLU",
    "KLUState",
    "Pardiso",
    "PardisoState",
    "is_pardiso_available",
    "Spsolve",
    "SpsolveReordering",
    "SpsolveState",
    "SymbolicAnalysisOnly",
    "SymbolicAnalysisReusable",
    "check_symbolic_analysis_reuse",
    "check_numeric_factorization",
    "CuDSS",
    "CuDSSMatrixType",
    "CuDSSMemory",
    "CuDSSReordering",
    "CuDSSState",
    "is_cudss_available",
]
