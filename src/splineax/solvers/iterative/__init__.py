"""Contains the `Richardson` solver and the options for the iterative solvers that
`HybridDirectIterative` uses.

The package contains no factorization code. `HybridDirectIterative` in the `hybrid`
package combines these iterative solvers with a direct solver.
"""

from ._options import BiCGStabOptions as BiCGStabOptions
from ._options import CGOptions as CGOptions
from ._options import GMRESOptions as GMRESOptions
from ._options import IterativeOptions as IterativeOptions
from ._options import RichardsonOptions as RichardsonOptions
from ._options import SupportedIterativeOptions as SupportedIterativeOptions
from ._richardson import Richardson as Richardson
