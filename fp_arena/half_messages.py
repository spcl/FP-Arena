# Copyright 2026 ETH Zurich and the FP-Arena authors. All rights reserved.
"""
float16 messages over MPI. MPI has no half type, so DaCe refuses to send one: move it as two bytes, and refuse
to reduce it, since MPI would add the bits as integers.

Delete this module once every supported DaCe has the type itself (dace-extended does from 1.2.1).
"""

from collections.abc import Callable
from typing import Any

import dace
from dace.dtypes import typeclass
from dace.libraries.comm import utils
from dace.libraries.comm.nodes.allreduce import ExpandAllreduceMPI
from dace.libraries.comm.nodes.reduce import ExpandReduceMPI
from dace.libraries.comm.nodes.reduce_scatter import ExpandReduceScatterMPI

# Whether DaCe already moves float16 messages.
taught = False


def refusing_half(expansion: Callable[..., Any]) -> Callable[..., Any]:
    """The MPI expansion of a reduction, refusing float16 data."""

    def expand(node: Any, state: dace.SDFGState, sdfg: dace.SDFG, *args: Any, **kwargs: Any) -> Any:
        for edge in state.all_edges(node):
            if edge.data.data is not None and sdfg.arrays[edge.data.data].dtype.base_type == dace.float16:
                raise NotImplementedError(f"{node.label}: MPI cannot reduce float16")
        return expansion(node, state, sdfg, *args, **kwargs)

    return expand


def register() -> None:
    """Teach DaCe's MPI nodes float16; idempotent."""
    global taught
    if taught:
        return
    taught = True
    original = utils.MPI_DDT

    def mpi_type(dtype: typeclass) -> str:
        return "MPI_UINT16_T" if dtype == dace.float16 else original(dtype)

    utils.MPI_DDT = mpi_type
    for reduction in (ExpandAllreduceMPI, ExpandReduceMPI, ExpandReduceScatterMPI):
        reduction.expansion = staticmethod(refusing_half(reduction.expansion))
