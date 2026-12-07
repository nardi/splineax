"""Records of the operations of the direct solvers for a solve profile.

Each direct solver records its `init`, `update` and factorization steps with the same
inputs. They are collected here, so that a profile shows the same fields for each solver.
"""

from typing import Any

from splineax.operators._sparsity_patterns import read_concrete_sparsity_pattern
from splineax.profiling._recording import sparsity_hash


def collect_profile_inputs(
    pattern: Any,
    tag: object | None,
    shape: tuple[int, ...] | None = None,
) -> dict[str, Any]:
    """Build the `shape`/`nse`/`sparsity_hash` inputs a solve profile records for an operation.

    Reads the pattern's concrete indices (None under `jit`) for `nse`, and hashes `tag` for
    `sparsity_hash`. Meant to be called lazily (only when a profile is active), since reading
    the index array is not free.
    """
    indices, index_shape = read_concrete_sparsity_pattern(pattern)
    nse = None if indices is None else int(indices.shape[0])
    return {
        "shape": shape if shape is not None else index_shape,
        "nse": nse,
        "sparsity_hash": sparsity_hash(tag),
    }
