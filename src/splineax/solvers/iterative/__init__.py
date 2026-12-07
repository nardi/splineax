"""Solvers that only iterate, and the options of the iterative solvers.

The package has no factorization code. The hybrid solver in `splineax.solvers.hybrid`
combines these solvers with a direct solver.
"""

from ._options import BiCGStabOptions as BiCGStabOptions
from ._options import CGOptions as CGOptions
from ._options import GMRESOptions as GMRESOptions
from ._options import IterativeOptions as IterativeOptions
from ._options import RichardsonOptions as RichardsonOptions
from ._options import SupportedIterativeOptions as SupportedIterativeOptions
from ._richardson import Richardson as Richardson
