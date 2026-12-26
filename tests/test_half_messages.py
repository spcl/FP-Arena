# Copyright 2026 ETH Zurich and the FP-Arena authors. All rights reserved.
"""float16 messages over MPI: every bit pattern arrives, and a reduction is refused."""

import os
import shutil
import subprocess
import sys

import dace
import numpy as np
import pytest
from dace.libraries.comm.nodes import Allreduce, Alltoall, BlockGather, Reduce, ReduceScatter

import fp_arena  # noqa: F401  (importing teaches DaCe the type)

PATTERNS = 2**16


def message_sdfg(node: dace.sdfg.nodes.LibraryNode, dtype: dace.typeclass = dace.float16) -> dace.SDFG:
    sdfg = dace.SDFG(f"half_{node.label}")
    sdfg.add_array("A", [PATTERNS], dtype)
    sdfg.add_array("B", [PATTERNS], dtype)
    state = sdfg.add_state()
    state.add_node(node)
    state.add_edge(state.add_read("A"), None, node, "_inbuffer", dace.Memlet(f"A[0:{PATTERNS}]"))
    state.add_edge(node, "_outbuffer", state.add_write("B"), None, dace.Memlet(f"B[0:{PATTERNS}]"))
    if isinstance(node, Reduce):
        sdfg.add_scalar("root", dace.int32)
        state.add_edge(state.add_read("root"), None, node, "_root", dace.Memlet("root[0]"))
    return sdfg


def exchange_every_pattern() -> None:
    """Run under mpirun: rank r sends its half of the patterns, shifted by r, to every rank."""
    from mpi4py import MPI  # needs a launcher
    from dace.sdfg.utils import distributed_compile

    if not MPI.Is_initialized():  # dace-extended may have done it
        MPI.Init()
    comm = MPI.COMM_WORLD
    size, rank = comm.Get_size(), comm.Get_rank()
    sent = [np.roll(np.arange(PATTERNS, dtype=np.uint16), r) for r in range(size)]
    received = np.zeros(PATTERNS, np.float16)
    exchange = distributed_compile(message_sdfg(Alltoall("exchange")), comm)
    exchange(A=sent[rank].view(np.float16).copy(), B=received)
    chunk = PATTERNS // size
    expected = np.concatenate([values[rank * chunk : (rank + 1) * chunk] for values in sent])
    np.testing.assert_array_equal(received.view(np.uint16), expected)
    MPI.Finalize()


def test_a_message_carries_float16_as_two_bytes() -> None:
    sdfg = message_sdfg(Alltoall("exchange"))
    sdfg.expand_library_nodes()
    (tasklet,) = [n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, dace.sdfg.nodes.Tasklet)]
    assert tasklet.code.as_string.count("MPI_UINT16_T") == 2


@pytest.mark.parametrize("reduction", [Allreduce, Reduce, ReduceScatter])
def test_a_float16_reduction_is_refused(reduction: type) -> None:
    with pytest.raises(NotImplementedError, match="cannot reduce float16"):
        message_sdfg(reduction("total")).expand_library_nodes()


@pytest.mark.parametrize("grids", [["_gather_grid"], ["_gather_grid", "_reduce_grid"]])
def test_a_block_gather_is_refused_only_where_it_reduces(grids: list[str]) -> None:
    sdfg = dace.SDFG(f"half_block_gather_{len(grids)}")
    sdfg.add_array("A", [4], dace.float16)
    sdfg.add_array("B", [8], dace.float16)
    subarray = sdfg.add_subarray(dace.float16, [8], [4])
    state = sdfg.add_state()
    node = BlockGather("gather")
    state.add_node(node)
    state.add_edge(state.add_read("A"), None, node, "_inp_buffer", dace.Memlet("A[0:4]"))
    state.add_edge(node, "_out_buffer", state.add_write("B"), None, dace.Memlet("B[0:8]"))
    for connector, name in [("_subarray", subarray), *((grid, sdfg.add_pgrid([2])) for grid in grids)]:
        node.add_in_connector(connector)
        state.add_edge(state.add_read(name), None, node, connector, dace.Memlet(f"{name}[0]"))
    if "_reduce_grid" in grids:
        with pytest.raises(NotImplementedError, match="cannot reduce float16"):
            sdfg.expand_library_nodes()
    else:
        sdfg.expand_library_nodes()


def test_a_float32_reduction_still_expands() -> None:
    sdfg = message_sdfg(Allreduce("total"), dace.float32)
    sdfg.expand_library_nodes()
    assert any("MPI_FLOAT" in n.code.as_string for n, _ in sdfg.all_nodes_recursive()
               if isinstance(n, dace.sdfg.nodes.Tasklet))


@pytest.mark.mpi
def test_every_float16_pattern_arrives() -> None:
    launcher = shutil.which("mpirun")
    assert launcher is not None, "the mpi tests need mpirun"
    command = [launcher, "-n", "2", "--oversubscribe", sys.executable, __file__]
    ran = subprocess.run(command, env=dict(os.environ, MPI4PY_RC_INITIALIZE="0"), capture_output=True, text=True, timeout=300)
    assert ran.returncode == 0, ran.stdout + ran.stderr


if __name__ == "__main__":
    exchange_every_pattern()
