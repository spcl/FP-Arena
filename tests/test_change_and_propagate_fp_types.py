# Copyright 2026 ETH Zurich and the FP-Arena authors. All rights reserved.
# DaCe annotations name symbols and sizes (dace.float64[N, 8]): valid DaCe, not type expressions.
# pyright: reportInvalidTypeForm=false, reportGeneralTypeIssues=false
import re

import dace
import numpy as np
import pytest
from dace.libraries.comm.nodes import Irecv, Isend
from dace.libraries.standard.nodes import FillLibraryNode
from dace.properties import CodeBlock
from dace.sdfg import nodes
from dace.sdfg import utils as sdfg_utils
from dace.sdfg.state import ConditionalBlock, ControlFlowRegion, LoopRegion, ReturnBlock
from dace.transformation.dataflow import MapFusion

import fp_arena
from fp_arena.corpus.heat3d import heat3d_kernel
from fp_arena.dtypes import mpfr
from fp_arena.search.retarget import apply_target
from fp_arena.transformations.change_and_propagate_fp_types import (
    DEFAULT_PROMOTION_RULES,
    change_and_propagate_fp_types,
)


def _tasklet_chain(
    n_states: int, transient_intermediates: bool = True
) -> tuple[dace.SDFG, list[str]]:
    """
    Build an SDFG with a linear chain of states:
      A -> [T0 -> B0] -> [T1 -> B1] -> ... -> [T_{n-1} -> B_{n-1}]
    Returns (sdfg, 'A', 'B0', ..., 'B_{n-1}').
    """
    sdfg = dace.SDFG("chain")
    sdfg.add_array("A", [1], dace.float32, transient=False)
    arr_names = ["A"]
    states = []
    prev_name = "A"
    for i in range(n_states):
        out_name = f"B{i}"
        sdfg.add_array(
            out_name,
            [1],
            dace.float32,
            transient=(transient_intermediates and i < n_states - 1),
        )
        arr_names.append(out_name)
        s = sdfg.add_state(f"s{i}")
        states.append(s)
        if i > 0:
            sdfg.add_edge(states[-2], s, dace.InterstateEdge())
        t = s.add_tasklet(f"t{i}", {"x"}, {"y"}, "y = x")
        s.add_edge(s.add_read(prev_name), None, t, "x", dace.Memlet(f"{prev_name}[0]"))
        s.add_edge(t, "y", s.add_write(out_name), None, dace.Memlet(f"{out_name}[0]"))
        prev_name = out_name
    return sdfg, arr_names


def _const_sdfg(
    tasklet_code: str,
    dtype: dace.dtypes.typeclass = dace.float32,
    language: dace.Language = dace.Language.Python,
) -> dace.SDFG:
    """A -> t('x' -> 'y', tasklet_code) -> B, both non-transient, same dtype."""
    sdfg = dace.SDFG("const_test")
    sdfg.add_array("A", [1], dtype, transient=False)
    sdfg.add_array("B", [1], dtype, transient=False)
    s = sdfg.add_state("s")
    t = s.add_tasklet("t", {"x"}, {"y"}, tasklet_code, language=language)
    s.add_edge(s.add_read("A"), None, t, "x", dace.Memlet("A[0]"))
    s.add_edge(t, "y", s.add_write("B"), None, dace.Memlet("B[0]"))
    return sdfg


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def test_transient_intermediate_propagates() -> None:
    """Type propagates from a non-transient input through a transient intermediate to the output."""
    sdfg = dace.SDFG("test")
    sdfg.add_array("A", [1], dace.float32, transient=False)
    sdfg.add_array("B", [1], dace.float32, transient=True)
    sdfg.add_array("C", [1], dace.float32, transient=False)

    s1 = sdfg.add_state("s1")
    s2 = sdfg.add_state("s2")
    sdfg.add_edge(s1, s2, dace.InterstateEdge())

    t1 = s1.add_tasklet("t1", {"a"}, {"b"}, "b = a")
    s1.add_edge(s1.add_read("A"), None, t1, "a", dace.Memlet("A[0]"))
    s1.add_edge(t1, "b", s1.add_write("B"), None, dace.Memlet("B[0]"))

    t2 = s2.add_tasklet("t2", {"b"}, {"c"}, "c = b")
    s2.add_edge(s2.add_read("B"), None, t2, "b", dace.Memlet("B[0]"))
    s2.add_edge(t2, "c", s2.add_write("C"), None, dace.Memlet("C[0]"))

    change_and_propagate_fp_types(sdfg, {"A": dace.float16})

    # Transient intermediate should be promoted to f16.
    assert sdfg.arrays["B"].dtype == dace.float16, sdfg.arrays["B"].dtype

    # Non-transient interface: external type preserved (f32), internal casted array exists.
    assert sdfg.arrays["A"].dtype == dace.float32
    assert sdfg.arrays["C"].dtype == dace.float32
    assert "fp_casted_A_float16" in sdfg.arrays
    assert "fp_casted_C_float16" in sdfg.arrays
    assert sdfg.arrays["fp_casted_A_float16"].dtype == dace.float16
    assert sdfg.arrays["fp_casted_C_float16"].dtype == dace.float16

    sdfg.validate()
    # sdfg.compile() TO


def test_unpreserved_interface_takes_the_new_type() -> None:
    """``preserve_interface=False``: the arguments themselves change type, no cast wrapper is added, and
    the program computes on the caller's fp16 data."""
    sdfg = dace.SDFG("unpreserved")
    sdfg.add_array("A", [4], dace.float32)
    sdfg.add_array("B", [4], dace.float32)
    state = sdfg.add_state("s")
    state.add_mapped_tasklet(
        "twice",
        {"i": "0:4"},
        {"a": dace.Memlet("A[i]")},
        "b = 2 * a",
        {"b": dace.Memlet("B[i]")},
        external_edges=True,
    )

    change_and_propagate_fp_types(sdfg, {"A": dace.float16}, preserve_interface=False)

    assert sdfg.arrays["A"].dtype == dace.float16
    assert sdfg.arrays["B"].dtype == dace.float16
    assert not any(name.startswith("fp_casted_") for name in sdfg.arrays)
    a = np.arange(4, dtype=np.float16)
    b = np.zeros(4, dtype=np.float16)
    sdfg(A=a, B=b)
    np.testing.assert_array_equal(b, 2 * a)


def test_all_nontransient_interface_preserved() -> None:
    """All non-transient: all arrays get cast wrappers, none change dtype externally."""
    sdfg = dace.SDFG("test_state_order")
    sdfg.add_array("A", [1], dace.float32)
    sdfg.add_array("B", [1], dace.float32)
    sdfg.add_array("C", [1], dace.float32)

    # States added in reverse alphabetical order to exercise topological sort.
    state_C = sdfg.add_state("state_C")
    state_B = sdfg.add_state("state_B")
    state_A = sdfg.add_state("state_A")
    sdfg.add_edge(state_A, state_B, dace.InterstateEdge())
    sdfg.add_edge(state_B, state_C, dace.InterstateEdge())

    ta = state_A.add_tasklet("ta", {"a"}, {"b"}, "b = a")
    state_A.add_edge(state_A.add_read("A"), None, ta, "a", dace.Memlet("A[0]"))
    state_A.add_edge(ta, "b", state_A.add_write("B"), None, dace.Memlet("B[0]"))

    tc = state_C.add_tasklet("tc", {"b"}, {"c"}, "c = b")
    state_C.add_edge(state_C.add_read("B"), None, tc, "b", dace.Memlet("B[0]"))
    state_C.add_edge(tc, "c", state_C.add_write("C"), None, dace.Memlet("C[0]"))

    change_and_propagate_fp_types(sdfg, {"A": dace.float16})

    # All are non-transient: external types preserved.
    assert sdfg.arrays["A"].dtype == dace.float32
    assert sdfg.arrays["B"].dtype == dace.float32
    assert sdfg.arrays["C"].dtype == dace.float32
    # Casted versions exist for the changed arrays.
    assert "fp_casted_A_float16" in sdfg.arrays
    assert "fp_casted_C_float16" in sdfg.arrays

    sdfg.validate()
    sdfg.compile()


def test_mixed_precision_promotes() -> None:
    """When a f16 and f32 array feed the same tasklet, the output is f32"""
    sdfg = dace.SDFG("mixed")
    sdfg.add_array("A", [1], dace.float32, transient=False)
    sdfg.add_array("D", [1], dace.float32, transient=False)
    sdfg.add_array("E", [1], dace.float32, transient=True)

    s = sdfg.add_state("s")
    t = s.add_tasklet("t", dict.fromkeys(("a", "d")), {"e"}, "e = a + d")
    s.add_edge(s.add_read("A"), None, t, "a", dace.Memlet("A[0]"))
    s.add_edge(s.add_read("D"), None, t, "d", dace.Memlet("D[0]"))
    s.add_edge(t, "e", s.add_write("E"), None, dace.Memlet("E[0]"))

    change_and_propagate_fp_types(sdfg, {"A": dace.float16})

    # D stays f32, A is demoted to f16; their mix promotes E to f32.
    assert sdfg.arrays["E"].dtype == dace.float32, sdfg.arrays["E"].dtype

    sdfg.validate()
    sdfg.compile()


def test_map_passthrough() -> None:
    """Type flows through MapEntry and MapExit connectors."""
    sdfg = dace.SDFG("map_test")
    sdfg.add_array("A", [4], dace.float32, transient=False)
    sdfg.add_array("B", [4], dace.float32, transient=True)

    s = sdfg.add_state("s")
    me, mx = s.add_map("m", {"i": "0:4"})
    t = s.add_tasklet("t", {"a"}, {"b"}, "b = a * 2.0;", language=dace.Language.CPP)

    a_an = s.add_read("A")
    b_an = s.add_write("B")
    me.add_in_connector("IN_A")
    me.add_out_connector("OUT_A")
    mx.add_in_connector("IN_B")
    mx.add_out_connector("OUT_B")

    s.add_edge(a_an, None, me, "IN_A", dace.Memlet("A[0:4]"))
    s.add_edge(me, "OUT_A", t, "a", dace.Memlet("A[i]"))
    s.add_edge(t, "b", mx, "IN_B", dace.Memlet("B[i]"))
    s.add_edge(mx, "OUT_B", b_an, None, dace.Memlet("B[0:4]"))

    change_and_propagate_fp_types(sdfg, {"A": dace.float16})

    assert sdfg.arrays["B"].dtype == dace.float16, sdfg.arrays["B"].dtype

    sdfg.validate()
    sdfg.compile()


def _conditional_write_sdfg(
    n: int = 8, dtype: dace.dtypes.typeclass = dace.float64
) -> dace.SDFG:
    """
    ``B[i] = 3*A[i] where A[i] < 0.5``, in the shape the DaCe frontend lowers a
    boolean-masked assignment (``B[I] = ...``) to: the tasklet performs the
    write itself, so its output memlet is dynamic.
    """
    sdfg = dace.SDFG("cond_write")
    sdfg.add_array("A", [n], dtype, transient=False)
    sdfg.add_array("B", [n], dtype, transient=False)

    s = sdfg.add_state("s")
    me, mx = s.add_map("m", {"i": f"0:{n}"})
    t = s.add_tasklet("cond", {"a"}, {"b"}, "if a < 0.5:\n    b = 3.0 * a")
    me.add_in_connector("IN_A")
    me.add_out_connector("OUT_A")
    mx.add_in_connector("IN_B")
    mx.add_out_connector("OUT_B")

    s.add_edge(s.add_read("A"), None, me, "IN_A", dace.Memlet(f"A[0:{n}]"))
    s.add_edge(me, "OUT_A", t, "a", dace.Memlet("A[i]"))
    s.add_edge(t, "b", mx, "IN_B", dace.Memlet("B[i]", dynamic=True))
    s.add_edge(mx, "OUT_B", s.add_write("B"), None, dace.Memlet(f"B[0:{n}]"))
    return sdfg


def test_conditional_write_connector_stays_a_pointer() -> None:
    """
    A dynamic output memlet means the tasklet writes the container itself, so
    codegen emits no copy-out; the connector must stay a pointer or the write
    is silently dropped.
    """
    sdfg = _conditional_write_sdfg()
    change_and_propagate_fp_types(sdfg, {"A": dace.float32})

    tasklet = next(
        n
        for s in sdfg.states()
        for n in s.nodes()
        if isinstance(n, dace.nodes.Tasklet) and n.label == "cond"
    )
    assert isinstance(tasklet.out_connectors["b"], dace.dtypes.pointer), (
        tasklet.out_connectors["b"]
    )
    assert tasklet.out_connectors["b"].base_type == dace.float32

    sdfg.validate()


def test_conditional_write_survives_retyping() -> None:
    """End to end: the masked write still happens after a precision change."""

    n = 8
    sdfg = _conditional_write_sdfg(n)
    change_and_propagate_fp_types(sdfg, {"A": dace.float32})
    # B is non-transient, so the fp32 computation happens on an internal
    # transient and the fp64 interface is preserved.
    assert sdfg.arrays["fp_casted_B_float32"].dtype == dace.float32
    assert sdfg.arrays["B"].dtype == dace.float64

    A = np.arange(n, dtype=np.float64) / (n - 1)
    B = np.zeros(n, dtype=np.float64)
    sdfg(A=A, B=B)
    np.testing.assert_allclose(B, np.where(A < 0.5, 3.0 * A, 0.0), rtol=1e-6)


def test_conditional_block_states_are_visited() -> None:
    """
    The states inside a ConditionalBlock's branches are retyped too. Its branches
    are not nodes of a graph, so they cannot be visited by a topological sort.
    """
    sdfg = dace.SDFG("cond_block")
    sdfg.add_array("A", [1], dace.float64, transient=False)
    sdfg.add_array("B", [1], dace.float64, transient=False)
    sdfg.add_array("T", [1], dace.float64, transient=True)
    sdfg.add_symbol("flag", dace.int32)
    first = sdfg.add_state("first", is_start_block=True)
    t = first.add_tasklet("copy", {"x"}, {"y"}, "y = x")
    first.add_edge(first.add_read("A"), None, t, "x", dace.Memlet("A[0]"))
    first.add_edge(t, "y", first.add_write("T"), None, dace.Memlet("T[0]"))

    cond = ConditionalBlock("cond")
    sdfg.add_node(cond)
    sdfg.add_edge(first, cond, dace.InterstateEdge())
    branch = ControlFlowRegion("branch", sdfg=sdfg)
    cond.add_branch(CodeBlock("flag > 0"), branch)
    inner = branch.add_state("inner", is_start_block=True)
    t2 = inner.add_tasklet("twice", {"x"}, {"y"}, "y = 2 * x")
    inner.add_edge(inner.add_read("T"), None, t2, "x", dace.Memlet("T[0]"))
    inner.add_edge(t2, "y", inner.add_write("B"), None, dace.Memlet("B[0]"))
    sdfg.validate()

    change_and_propagate_fp_types(sdfg, {"A": dace.float32})
    assert sdfg.arrays["T"].dtype == dace.float32
    assert t2.in_connectors["x"] == dace.float32
    sdfg.validate()


def test_reduce_node() -> None:
    """Type propagates through a Reduce library node."""
    sdfg = dace.SDFG("reduce_test")
    sdfg.add_array("A", [4], dace.float32, transient=False)
    sdfg.add_scalar("S", dace.float32, transient=True)

    s = sdfg.add_state("s")
    reduce_node = s.add_reduce("lambda a, b: a + b", axes=[0], identity=0)
    # spcl's dace adds no connectors to a Reduce; DaCe extended does.
    reduce_node.add_in_connector("_in")
    reduce_node.add_out_connector("_out")
    s.add_edge(s.add_read("A"), None, reduce_node, "_in", dace.Memlet("A[0:4]"))
    s.add_edge(reduce_node, "_out", s.add_write("S"), None, dace.Memlet("S"))

    change_and_propagate_fp_types(sdfg, {"A": dace.float16})

    assert sdfg.arrays["S"].dtype == dace.float16, sdfg.arrays["S"].dtype

    sdfg.validate()
    sdfg.compile()


def test_initial_type_pinned() -> None:
    """An array listed in initial_types keeps that type even if higher-precision data flows into it."""
    sdfg = dace.SDFG("pinned")
    sdfg.add_array("A", [1], dace.float64, transient=False)
    sdfg.add_array("B", [1], dace.float32, transient=True)

    s = sdfg.add_state("s")
    t = s.add_tasklet("t", {"a"}, {"b"}, "b = a")
    s.add_edge(s.add_read("A"), None, t, "a", dace.Memlet("A[0]"))
    s.add_edge(t, "b", s.add_write("B"), None, dace.Memlet("B[0]"))

    # Even though A is f64, B must stay f16.
    change_and_propagate_fp_types(sdfg, {"A": dace.float64, "B": dace.float16})

    assert sdfg.arrays["B"].dtype == dace.float16, sdfg.arrays["B"].dtype

    sdfg.validate()
    sdfg.compile()


def test_long_chain_convergence() -> None:
    """Fixpoint converges for a longer state chain without hitting the iteration cap."""
    sdfg, arr_names = _tasklet_chain(n_states=5, transient_intermediates=True)

    change_and_propagate_fp_types(sdfg, {"A": dace.float16})

    for name in arr_names[1:-1]:  # B0..B3 are transient intermediates
        assert sdfg.arrays[name].dtype == dace.float16, (
            f"{name}: {sdfg.arrays[name].dtype}"
        )

    sdfg.validate()
    sdfg.compile()


def test_unconnected_array_unchanged() -> None:
    """Arrays with no data-flow path from initial_types are not modified."""
    sdfg = dace.SDFG("unconnected")
    sdfg.add_array("A", [1], dace.float32, transient=False)
    sdfg.add_array("B", [1], dace.float32, transient=True)
    sdfg.add_array("X", [1], dace.float64, transient=False)  # not connected to A

    s1 = sdfg.add_state("s1")
    s2 = sdfg.add_state("s2")
    sdfg.add_edge(s1, s2, dace.InterstateEdge())

    t1 = s1.add_tasklet("t1", {"a"}, {"b"}, "b = a")
    s1.add_edge(s1.add_read("A"), None, t1, "a", dace.Memlet("A[0]"))
    s1.add_edge(t1, "b", s1.add_write("B"), None, dace.Memlet("B[0]"))

    # s2 works on X independently.
    t2 = s2.add_tasklet("t2", {"x"}, {"y"}, "y = x")
    s2.add_edge(s2.add_read("X"), None, t2, "x", dace.Memlet("X[0]"))
    s2.add_edge(t2, "y", s2.add_write("X"), None, dace.Memlet("X[0]"))

    change_and_propagate_fp_types(sdfg, {"A": dace.float16})

    assert sdfg.arrays["B"].dtype == dace.float16
    assert sdfg.arrays["X"].dtype == dace.float64  # unchanged

    sdfg.validate()
    sdfg.compile()


def test_interface_copy_in_also_for_outputs() -> None:
    """Output-only arrays get a copy-in too: the kernel may overwrite them
    only partially, and untouched regions must round-trip the caller's
    pre-call contents (the pass cannot prove a full overwrite)."""

    sdfg = dace.SDFG("output_only")
    sdfg.add_array("A", [1], dace.float32, transient=False)
    sdfg.add_array("B", [2], dace.float32, transient=False)

    s = sdfg.add_state("s")
    t = s.add_tasklet("t", {}, {"b"}, "b = 1.0;", language=dace.Language.CPP)
    # B[0] is written; B[1] is never touched. A is not used.
    s.add_edge(t, "b", s.add_write("B"), None, dace.Memlet("B[0]"))

    change_and_propagate_fp_types(sdfg, {"B": dace.float16})

    # B is non-transient and changed: external B stays f32, casted version is f16.
    assert sdfg.arrays["B"].dtype == dace.float32
    casted_name = "fp_casted_B_float16"
    assert casted_name in sdfg.arrays

    copy_in = next((st for st in sdfg.states() if st.label == "copy_in"), None)
    assert copy_in is not None, "changed interface arrays must be copied in"

    sdfg.validate()

    # The unwritten element survives (round-tripped through f16).
    B = np.array([-3.0, 0.5], dtype=np.float32)
    sdfg(A=np.zeros(1, dtype=np.float32), B=B)
    np.testing.assert_allclose(B, [1.0, 0.5])


def test_interface_copies_survive_simplify() -> None:
    """The fusion barriers keep the copy-in and copy-out states apart from the
    kernel through a later simplify (the timers time each phase by its state)."""
    sdfg = _const_sdfg("y = x * 2.0", dtype=dace.float64)
    change_and_propagate_fp_types(sdfg, {"A": dace.float32, "B": dace.float32})
    sdfg.simplify()

    labels = {st.label for st in sdfg.states()}
    assert "copy_in" in labels
    assert any(label.startswith("copy_out") for label in labels)
    assert len(labels) == 3


def test_requires_two_fixpoint_passes() -> None:
    """
    Verify that the fixpoint loop runs at least two passes. In the first pass, B is promoted to f32 due to the write from E; in the second pass, C is promoted to f32 due to the read from B.
    """
    sdfg = dace.SDFG("two_pass_required")
    sdfg.add_array("A", [1], dace.float32, transient=False)
    sdfg.add_array("E", [1], dace.float32, transient=False)
    sdfg.add_array("B", [1], dace.float32, transient=True)
    sdfg.add_array("C", [1], dace.float32, transient=True)

    s1 = sdfg.add_state("s1")
    s2 = sdfg.add_state("s2")
    s3 = sdfg.add_state("s3")
    sdfg.add_edge(s1, s2, dace.InterstateEdge())
    sdfg.add_edge(s2, s3, dace.InterstateEdge())

    # S1: A -> B
    t1 = s1.add_tasklet("t1", {"a"}, {"b"}, "b = a")
    s1.add_edge(s1.add_read("A"), None, t1, "a", dace.Memlet("A[0]"))
    s1.add_edge(t1, "b", s1.add_write("B"), None, dace.Memlet("B[0]"))

    # S2: B -> C  (visited before S3 promotes B to f32)
    t2 = s2.add_tasklet("t2", {"b"}, {"c"}, "c = b")
    s2.add_edge(s2.add_read("B"), None, t2, "b", dace.Memlet("B[0]"))
    s2.add_edge(t2, "c", s2.add_write("C"), None, dace.Memlet("C[0]"))

    # S3: E(f32) -> B  (second write; promotes B from f16 to f32)
    t3 = s3.add_tasklet("t3", {"e"}, {"b"}, "b = e")
    s3.add_edge(s3.add_read("E"), None, t3, "e", dace.Memlet("E[0]"))
    s3.add_edge(t3, "b", s3.add_write("B"), None, dace.Memlet("B[0]"))

    change_and_propagate_fp_types(sdfg, {"A": dace.float16})

    # B is written by both S1(f16) and S3(f32) -> promoted to f32.
    assert sdfg.arrays["B"].dtype == dace.float32, (
        f"B should be f32 (promoted), got {sdfg.arrays['B'].dtype}"
    )
    # C reads from B; only correct after the second pass propagates B=f32 into S2.
    assert sdfg.arrays["C"].dtype == dace.float32, (
        f"C should be f32 (requires two passes), got {sdfg.arrays['C'].dtype} — "
        "this failure means the fixpoint loop ran only once"
    )

    sdfg.validate()
    sdfg.compile()


def test_three_level_lattice() -> None:
    """With three precision levels, each array takes the widest (join) of its producers."""
    sdfg = dace.SDFG("three_level")
    sdfg.add_array("A", [1], dace.float32, transient=False)  # pinned f16
    sdfg.add_array("B", [1], dace.float32, transient=False)  # source f32
    sdfg.add_array("C", [1], dace.float64, transient=False)  # source f64
    sdfg.add_array("AB", [1], dace.float32, transient=True)  # join(f16, f32) = f32
    sdfg.add_array("AC", [1], dace.float32, transient=True)  # join(f16, f64) = f64
    sdfg.add_array("ABC", [1], dace.float32, transient=True)  # join(f32, f64) = f64

    s = sdfg.add_state("s")
    ab = s.add_access("AB")

    t1 = s.add_tasklet("t1", dict.fromkeys(("a", "b")), {"o"}, "o = a + b")
    s.add_edge(s.add_read("A"), None, t1, "a", dace.Memlet("A[0]"))
    s.add_edge(s.add_read("B"), None, t1, "b", dace.Memlet("B[0]"))
    s.add_edge(t1, "o", ab, None, dace.Memlet("AB[0]"))

    t2 = s.add_tasklet("t2", dict.fromkeys(("a", "c")), {"o"}, "o = a + c")
    s.add_edge(s.add_read("A"), None, t2, "a", dace.Memlet("A[0]"))
    s.add_edge(s.add_read("C"), None, t2, "c", dace.Memlet("C[0]"))
    s.add_edge(t2, "o", s.add_write("AC"), None, dace.Memlet("AC[0]"))

    t3 = s.add_tasklet("t3", dict.fromkeys(("ab", "c")), {"o"}, "o = ab + c")
    s.add_edge(ab, None, t3, "ab", dace.Memlet("AB[0]"))
    s.add_edge(s.add_read("C"), None, t3, "c", dace.Memlet("C[0]"))
    s.add_edge(t3, "o", s.add_write("ABC"), None, dace.Memlet("ABC[0]"))

    change_and_propagate_fp_types(sdfg, {"A": dace.float16})

    assert sdfg.arrays["AB"].dtype == dace.float32, sdfg.arrays["AB"].dtype
    assert sdfg.arrays["AC"].dtype == dace.float64, sdfg.arrays["AC"].dtype
    assert sdfg.arrays["ABC"].dtype == dace.float64, sdfg.arrays["ABC"].dtype

    sdfg.validate()
    sdfg.compile()


def test_cyclic_dependency_terminates() -> None:
    """A dependency cycle that no seed reaches keeps original precision and terminates."""
    sdfg = dace.SDFG("cycle")
    sdfg.add_array("P", [1], dace.float64, transient=False)
    sdfg.add_array("Q", [1], dace.float64, transient=False)

    s1 = sdfg.add_state("s1")
    s2 = sdfg.add_state("s2")
    sdfg.add_edge(s1, s2, dace.InterstateEdge())

    t1 = s1.add_tasklet("t1", {"q"}, {"p"}, "p = q")
    s1.add_edge(s1.add_read("Q"), None, t1, "q", dace.Memlet("Q[0]"))
    s1.add_edge(t1, "p", s1.add_write("P"), None, dace.Memlet("P[0]"))

    t2 = s2.add_tasklet("t2", {"p"}, {"q"}, "q = p")
    s2.add_edge(s2.add_read("P"), None, t2, "p", dace.Memlet("P[0]"))
    s2.add_edge(t2, "q", s2.add_write("Q"), None, dace.Memlet("Q[0]"))

    change_and_propagate_fp_types(sdfg, {})

    assert sdfg.arrays["P"].dtype == dace.float64, sdfg.arrays["P"].dtype
    assert sdfg.arrays["Q"].dtype == dace.float64, sdfg.arrays["Q"].dtype

    sdfg.validate()
    sdfg.compile()


def test_end_to_end_float32_runs() -> None:
    """Full pipeline: transform (f64->f32), compile, run, and check numerics."""

    n = 8
    sdfg = dace.SDFG("e2e_f32")
    sdfg.add_array("A", [n], dace.float64, transient=False)
    sdfg.add_array("B", [n], dace.float64, transient=True)
    sdfg.add_array("C", [n], dace.float64, transient=False)

    s1 = sdfg.add_state("s1")
    s2 = sdfg.add_state("s2")
    sdfg.add_edge(s1, s2, dace.InterstateEdge())

    for st, src, dst in [(s1, "A", "B"), (s2, "B", "C")]:
        me, mx = st.add_map("m", {"i": f"0:{n}"})
        t = st.add_tasklet(
            "t", {"x"}, {"y"}, "y = x * 2.0;", language=dace.Language.CPP
        )
        me.add_in_connector(f"IN_{src}")
        me.add_out_connector(f"OUT_{src}")
        mx.add_in_connector(f"IN_{dst}")
        mx.add_out_connector(f"OUT_{dst}")
        st.add_edge(
            st.add_read(src), None, me, f"IN_{src}", dace.Memlet(f"{src}[0:{n}]")
        )
        st.add_edge(me, f"OUT_{src}", t, "x", dace.Memlet(f"{src}[i]"))
        st.add_edge(t, "y", mx, f"IN_{dst}", dace.Memlet(f"{dst}[i]"))
        st.add_edge(
            mx, f"OUT_{dst}", st.add_write(dst), None, dace.Memlet(f"{dst}[0:{n}]")
        )

    change_and_propagate_fp_types(sdfg, {"A": dace.float32})
    sdfg.validate()

    assert sdfg.arrays["B"].dtype == dace.float32, sdfg.arrays["B"].dtype
    assert sdfg.arrays["A"].dtype == dace.float64
    assert sdfg.arrays["C"].dtype == dace.float64

    A = np.arange(n, dtype=np.float64)
    C = np.zeros(n, dtype=np.float64)
    sdfg(A=A, C=C)
    np.testing.assert_allclose(C, A * 4.0)


def test_default_rules_used_and_not_merged() -> None:
    """promotion_rules=None falls back to DEFAULT_PROMOTION_RULES; an explicit
    dict is used as-is, so omitting a needed pair still raises."""

    def _build() -> dace.SDFG:
        sdfg = dace.SDFG("default_rules")
        sdfg.add_array("A", [1], dace.float64, transient=False)  # pinned f16
        sdfg.add_array("B", [1], dace.float64, transient=False)  # source f64
        sdfg.add_array("C", [1], dace.float64, transient=True)  # join(f16, f64)

        s = sdfg.add_state("s")
        t = s.add_tasklet("t", dict.fromkeys(("a", "b")), {"c"}, "c = a + b")
        s.add_edge(s.add_read("A"), None, t, "a", dace.Memlet("A[0]"))
        s.add_edge(s.add_read("B"), None, t, "b", dace.Memlet("B[0]"))
        s.add_edge(t, "c", s.add_write("C"), None, dace.Memlet("C[0]"))
        return sdfg

    # No rules -> defaults apply -> join(f16, f64) = f64.
    sdfg = _build()
    change_and_propagate_fp_types(sdfg, {"A": dace.float16})
    assert sdfg.arrays["C"].dtype == dace.float64, sdfg.arrays["C"].dtype
    assert frozenset({dace.float16, dace.float64}) in DEFAULT_PROMOTION_RULES
    sdfg.validate()

    # An explicit dict missing {f16, f64}
    sdfg = _build()
    incomplete = {frozenset({dace.float16, dace.float32}): dace.float32}
    with pytest.raises(ValueError):
        change_and_propagate_fp_types(sdfg, {"A": dace.float16}, incomplete)


def test_end_to_end_demoted_written_array_runs() -> None:
    """A *written* array is demoted below the precision of the f64 computation that produces it.

    Chain A(f64) -> B -> C with B pinned to f32. The producer of B reads A (f64),
    so its tasklet computes in f64 but must store into the f32 array B.
    """

    n = 8
    sdfg = dace.SDFG("e2e_demoted_write")
    sdfg.add_array("A", [n], dace.float64, transient=False)
    sdfg.add_array("B", [n], dace.float64, transient=True)
    sdfg.add_array("C", [n], dace.float64, transient=False)

    s1 = sdfg.add_state("s1")
    s2 = sdfg.add_state("s2")
    sdfg.add_edge(s1, s2, dace.InterstateEdge())

    for st, src, dst in [(s1, "A", "B"), (s2, "B", "C")]:
        me, mx = st.add_map("m", {"i": f"0:{n}"})
        t = st.add_tasklet(
            "t", {"x"}, {"y"}, "y = x * 2.0;", language=dace.Language.CPP
        )
        me.add_in_connector(f"IN_{src}")
        me.add_out_connector(f"OUT_{src}")
        mx.add_in_connector(f"IN_{dst}")
        mx.add_out_connector(f"OUT_{dst}")
        st.add_edge(
            st.add_read(src), None, me, f"IN_{src}", dace.Memlet(f"{src}[0:{n}]")
        )
        st.add_edge(me, f"OUT_{src}", t, "x", dace.Memlet(f"{src}[i]"))
        st.add_edge(t, "y", mx, f"IN_{dst}", dace.Memlet(f"{dst}[i]"))
        st.add_edge(
            mx, f"OUT_{dst}", st.add_write(dst), None, dace.Memlet(f"{dst}[0:{n}]")
        )

    # Demote only the WRITTEN intermediate B; A stays f64, so the producer of B
    # computes in f64 and must store into an f32 array (the heat3d crash pattern).
    change_and_propagate_fp_types(sdfg, {"B": dace.float32})
    sdfg.validate()

    assert sdfg.arrays["B"].dtype == dace.float32, sdfg.arrays["B"].dtype
    assert sdfg.arrays["A"].dtype == dace.float64

    A = np.arange(1, n + 1, dtype=np.float64)
    C = np.zeros(n, dtype=np.float64)
    sdfg(A=A, C=C)

    # B = (f32)(A*2); C = (f32)(B*2). Small integers are exact in f32, so C == A*4.
    b_ref = (A * 2.0).astype(np.float32)
    c_ref = (b_ref.astype(np.float64) * 2.0).astype(np.float32).astype(np.float64)
    np.testing.assert_allclose(C, c_ref, rtol=1e-6)
    np.testing.assert_allclose(C, A * 4.0, rtol=1e-6)


def test_boundary_cast_inserted_for_fusion() -> None:
    """Regression: a fused map with mixed precision compiles via a map-boundary cast."""

    M = dace.symbol("M")

    @dace.program
    def prog(A: dace.float64[M], B: dace.float64[M]) -> None:
        B[:] = A * 2.0
        A[:] = B * 3.0

    # Fuse the two statements through a transient holding B's value.
    sdfg = prog.to_sdfg(simplify=True)
    sdfg.apply_transformations_repeated(MapFusion)

    # fp16 transient written into fp32 B -> a cast must be inserted.
    change_and_propagate_fp_types(
        sdfg, {"A": dace.float16, "B": dace.float32}, DEFAULT_PROMOTION_RULES
    )
    sdfg.validate()
    casts = [
        n.label
        for s in sdfg.states()
        for n in s.nodes()
        if isinstance(n, nodes.Tasklet) and "map_fusion_B_to_B" in n.label
    ]
    assert casts, "expected a cast on the fused transient's write into B"

    csdfg = sdfg.compile()
    A = np.full(4, 3.0, dtype=np.float64)
    B = np.zeros(4, dtype=np.float64)
    csdfg(A=A, B=B, M=4)
    # B = A*2 = 6, A = B*3 = 18 (exact in fp16/fp32).
    np.testing.assert_allclose(B, 6.0)
    np.testing.assert_allclose(A, 18.0)


def test_constant_type_default_leaves_literals_untouched() -> None:
    """Without constant_type (the default), float literals are emitted as-is."""
    sdfg = _const_sdfg("y = x + 0.5")
    change_and_propagate_fp_types(sdfg, {})
    code = sdfg.generate_code()[0].clean_code
    assert "0.5" in code
    assert "float(0.5)" not in code, code


def test_constant_type_casts_float_literals() -> None:
    """constant_type wraps every float literal in a functional cast to that type."""
    sdfg = _const_sdfg("y = x + 0.5")
    change_and_propagate_fp_types(sdfg, {}, constant_type=dace.float32)
    code = sdfg.generate_code()[0].clean_code
    assert "float(0.5)" in code, code

    sdfg.validate()
    sdfg.compile()


def test_constant_type_leaves_int_literals() -> None:
    """Only float literals are cast; integer literals are left alone."""
    sdfg = _const_sdfg("y = x * 2 + 0.5")
    change_and_propagate_fp_types(sdfg, {}, constant_type=dace.float32)
    code = sdfg.generate_code()[0].clean_code
    assert "float(0.5)" in code, code
    assert "float(2)" not in code, code


def test_constant_type_only_touches_python_tasklets() -> None:
    """A C++ tasklet's constants are left untouched (only Python bodies are rewritten)."""
    sdfg = _const_sdfg("y = x + 0.5;", language=dace.Language.CPP)
    change_and_propagate_fp_types(sdfg, {}, constant_type=dace.float32)
    code = sdfg.generate_code()[0].clean_code
    assert "0.5" in code
    assert "float(0.5)" not in code, code


def _literal_flow_sdfg(first_code: str, with_input: bool) -> dace.SDFG:
    """[A ->] t1(first_code -> y) -> T (transient) -> t2 (v = u) -> B, all float64."""
    sdfg = dace.SDFG("literal_flow")
    sdfg.add_array("A", [1], dace.float64, transient=False)
    sdfg.add_array("T", [1], dace.float64, transient=True)
    sdfg.add_array("B", [1], dace.float64, transient=False)
    s = sdfg.add_state("s")
    t1 = s.add_tasklet("t1", {"x"} if with_input else set(), {"y"}, first_code)
    if with_input:
        s.add_edge(s.add_read("A"), None, t1, "x", dace.Memlet("A[0]"))
    tmp = s.add_access("T")
    s.add_edge(t1, "y", tmp, None, dace.Memlet("T[0]"))
    t2 = s.add_tasklet("t2", {"u"}, {"v"}, "v = u")
    s.add_edge(tmp, None, t2, "u", dace.Memlet("T[0]"))
    s.add_edge(t2, "v", s.add_write("B"), None, dace.Memlet("B[0]"))
    return sdfg


@pytest.mark.parametrize(
    "code, with_input", [("y = x * 0.5", True), ("y = 275.0", False)]
)
def test_wider_constant_type_widens_what_literals_flow_into(
    code: str, with_input: bool
) -> None:
    """An mpfr literal cannot be stored in a double: data it flows into widens."""
    mpfr128 = mpfr(128)
    sdfg = _literal_flow_sdfg(code, with_input)
    change_and_propagate_fp_types(sdfg, {}, constant_type=mpfr128)
    assert sdfg.arrays["T"].dtype == mpfr128
    # The interface keeps its type; the output is cast back.
    assert sdfg.arrays["A"].dtype == dace.float64
    assert sdfg.arrays["B"].dtype == dace.float64


def test_narrower_constant_type_leaves_what_literals_flow_into() -> None:
    """A float32 literal fits a double, so double data it is combined with keeps its type."""
    sdfg = _literal_flow_sdfg("y = x * 0.5", with_input=True)
    change_and_propagate_fp_types(sdfg, {}, constant_type=dace.float32)
    assert sdfg.arrays["T"].dtype == dace.float64


def test_literal_only_transient_takes_constant_type() -> None:
    """A transient only a literal writes is a constant: it takes the constant type,
    and the interface output is cast back."""
    sdfg = _literal_flow_sdfg("y = 275.0", with_input=False)
    change_and_propagate_fp_types(sdfg, {}, constant_type=dace.float32)
    assert sdfg.arrays["T"].dtype == dace.float32
    assert sdfg.arrays["B"].dtype == dace.float64


def test_literal_only_transient_stays_double_without_constant_type() -> None:
    """Without the constants knob a literal is a double, and so is what it writes."""
    sdfg = _literal_flow_sdfg("y = 275.0", with_input=False)
    change_and_propagate_fp_types(sdfg, {"B": dace.float32})
    assert sdfg.arrays["T"].dtype == dace.float64


def test_constant_type_propagates_through_nested_control_flow() -> None:
    """Literal discovery and type propagation include states inside a LoopRegion."""
    sdfg = dace.SDFG("nested_literal_flow_sentinel")
    for name in ("A", "B"):
        sdfg.add_array(name, [1], dace.float64, transient=False)
    sdfg.add_array("T", [1], dace.float64, transient=True)
    sdfg.add_symbol("K", dace.int64)
    loop = LoopRegion("loop", "k < K", "k", "k = 0", "k = k + 1")
    sdfg.add_node(loop, is_start_block=True)
    body = loop.add_state("body", is_start_block=True)
    literal = body.add_tasklet("literal", {"x"}, {"y"}, "y = x * 0.5")
    body.add_edge(body.add_read("A"), None, literal, "x", dace.Memlet("A[0]"))
    tmp = body.add_access("T")
    body.add_edge(literal, "y", tmp, None, dace.Memlet("T[0]"))
    copy = body.add_tasklet("copy", {"u"}, {"v"}, "v = u")
    body.add_edge(tmp, None, copy, "u", dace.Memlet("T[0]"))
    body.add_edge(copy, "v", body.add_write("B"), None, dace.Memlet("B[0]"))

    constant = mpfr(128)
    change_and_propagate_fp_types(sdfg, {}, constant_type=constant)
    assert sdfg.arrays["T"].dtype == constant
    assert "dace.mpfr128(0.5)" in literal.code.as_string
    sdfg.validate()


def _symbol_sdfg() -> dace.SDFG:
    """Symbols from a literal (c), from literals via c (e), and copying A[0] (d)."""
    sdfg = dace.SDFG("symbol_origins")
    sdfg.add_array("A", [1], dace.float64, transient=False)
    sdfg.add_array("B", [1], dace.float64, transient=False)
    s0 = sdfg.add_state("s0")
    s1 = sdfg.add_state("s1")
    s2 = sdfg.add_state("s2")
    sdfg.add_edge(s0, s1, dace.InterstateEdge(assignments={"c": "0.5", "d": "A[0]"}))
    sdfg.add_edge(s1, s2, dace.InterstateEdge(assignments={"e": "c * 2.0"}))
    t = s2.add_tasklet("t", {"x"}, {"y"}, "y = x * c + d + e")
    s2.add_edge(s2.add_read("A"), None, t, "x", dace.Memlet("A[0]"))
    s2.add_edge(t, "y", s2.add_write("B"), None, dace.Memlet("B[0]"))
    return sdfg


def test_constant_type_lowers_literal_symbols_but_not_data_copies() -> None:
    """The constants knob retypes symbols computed from literals; a symbol that
    copies an array element is data and keeps its type."""
    sdfg = _symbol_sdfg()
    change_and_propagate_fp_types(sdfg, {}, constant_type=dace.float32)
    assert sdfg.symbols["c"] == dace.float32
    assert sdfg.symbols["e"] == dace.float32
    assert sdfg.symbols["d"] == dace.float64


def test_wider_constant_type_retypes_every_float_symbol() -> None:
    """An MPFR constant type (a reference) puts every float symbol at that precision."""
    mpfr128 = mpfr(128)
    sdfg = _symbol_sdfg()
    change_and_propagate_fp_types(sdfg, {}, constant_type=mpfr128)
    for name in ("c", "d", "e"):
        assert sdfg.symbols[name] == mpfr128, name


def _assigned_types(sdfg: dace.SDFG) -> dict[str, dace.dtypes.typeclass]:
    """The type code generation gives each symbol assigned on an interstate edge."""
    types = {}
    for e in sdfg.all_interstate_edges():
        types.update(e.data.new_symbols(sdfg, sdfg.symbols))
    return types


def test_literal_symbols_stay_double_without_constant_type() -> None:
    """Without the constants knob, literal symbols are doubles; a symbol copying
    an array element follows that array."""
    sdfg = _symbol_sdfg()
    change_and_propagate_fp_types(sdfg, {"A": dace.float32, "B": dace.float32})
    assert sdfg.symbols["c"] == dace.float64
    assert sdfg.symbols["e"] == dace.float64
    assert sdfg.symbols["d"] == dace.float32


def test_symbols_end_to_end_float32() -> None:
    """With the arrays and the constants at float32, every symbol is a float and
    the tasklet computes in float32."""
    sdfg = _symbol_sdfg()
    change_and_propagate_fp_types(
        sdfg, {"A": dace.float32, "B": dace.float32}, constant_type=dace.float32
    )
    assigned = _assigned_types(sdfg)
    for name in ("c", "d", "e"):
        assert sdfg.symbols[name] == dace.float32, name
        assert assigned[name] == dace.float32, name

    A = np.array([0.1], dtype=np.float64)
    B = np.zeros(1, dtype=np.float64)
    sdfg(A=A, B=B)
    x = np.float32(0.1)
    ref = x * np.float32(0.5) + x + np.float32(1.0)
    np.testing.assert_array_equal(B, np.float64(ref))


def _two_definition_sdfg() -> dace.SDFG:
    """``d`` is assigned from A[0] and later from C[0]; the tasklet reads ``d``."""
    sdfg = dace.SDFG("two_definitions")
    for name in ("A", "B", "C"):
        sdfg.add_array(name, [1], dace.float64, transient=False)
    s0, s1, s2 = (sdfg.add_state(f"s{i}") for i in range(3))
    sdfg.add_edge(s0, s1, dace.InterstateEdge(assignments={"d": "A[0]"}))
    sdfg.add_edge(s1, s2, dace.InterstateEdge(assignments={"d": "C[0]"}))
    t = s2.add_tasklet("t", {"x"}, {"y"}, "y = x * d")
    s2.add_edge(s2.add_read("A"), None, t, "x", dace.Memlet("A[0]"))
    s2.add_edge(t, "y", s2.add_write("B"), None, dace.Memlet("B[0]"))
    return sdfg


@pytest.mark.parametrize(
    "c_type, expected", [(dace.float64, dace.float64), (dace.float32, dace.float32)]
)
def test_symbol_takes_join_of_its_definitions(
    c_type: dace.dtypes.typeclass, expected: dace.dtypes.typeclass
) -> None:
    """A symbol assigned in several places is the join of what each definition reads."""
    sdfg = _two_definition_sdfg()
    pins = {"A": dace.float32, "B": dace.float32}
    if c_type == dace.float32:
        pins["C"] = dace.float32
    change_and_propagate_fp_types(sdfg, pins)
    assert sdfg.symbols["d"] == expected


def test_double_symbol_widens_the_tasklet_reading_it() -> None:
    """A float32 input combined with a double symbol is computed in double; the
    input is cast up and the result cast back down into the pinned output."""
    sdfg = _two_definition_sdfg()
    change_and_propagate_fp_types(sdfg, {"A": dace.float32, "B": dace.float32})
    assert sdfg.symbols["d"] == dace.float64
    (t,) = [
        n
        for n, _ in sdfg.all_nodes_recursive()
        if isinstance(n, nodes.Tasklet) and n.label == "t"
    ]
    assert t.in_connectors["x"] == dace.float64
    assert t.out_connectors["y"] == dace.float64

    A = np.array([0.1], dtype=np.float64)
    B = np.zeros(1, dtype=np.float64)
    C = np.array([3.0], dtype=np.float64)
    sdfg(A=A, B=B, C=C)
    np.testing.assert_array_equal(
        B, np.float64(np.float32(np.float64(np.float32(0.1)) * 3.0))
    )


def _nested_symbol_sdfg(outer_value: str) -> dace.SDFG:
    """Outer ``d = A[0]`` and interface symbol ``alpha``; a nested SDFG computes
    ``Y = X * s`` with inner symbol ``s`` mapped from *outer_value*."""
    inner = dace.SDFG("inner")
    inner.add_symbol("s", dace.float64)
    inner.add_array("X", [1], dace.float64, transient=False)
    inner.add_array("Y", [1], dace.float64, transient=False)
    ist = inner.add_state("compute")
    t = ist.add_tasklet("t", {"x"}, {"y"}, "y = x * s")
    ist.add_edge(ist.add_read("X"), None, t, "x", dace.Memlet("X[0]"))
    ist.add_edge(t, "y", ist.add_write("Y"), None, dace.Memlet("Y[0]"))

    sdfg = dace.SDFG("nested_symbol")
    sdfg.add_symbol("alpha", dace.float64)
    sdfg.add_array("A", [1], dace.float64, transient=False)
    sdfg.add_array("B", [1], dace.float64, transient=False)
    s0 = sdfg.add_state("s0")
    s1 = sdfg.add_state("s1")
    sdfg.add_edge(s0, s1, dace.InterstateEdge(assignments={"d": "A[0]"}))
    nsdfg = s1.add_nested_sdfg(inner, {"X"}, {"Y"}, symbol_mapping={"s": outer_value})
    s1.add_edge(s1.add_read("A"), None, nsdfg, "X", dace.Memlet("A[0]"))
    s1.add_edge(nsdfg, "Y", s1.add_write("B"), None, dace.Memlet("B[0]"))
    return sdfg


def test_nested_symbol_follows_its_mapping() -> None:
    """An inner symbol mapped from a symbol that copies a float32 array is float32."""
    sdfg = _nested_symbol_sdfg("d")
    inner = next(sd for sd in sdfg.all_sdfgs_recursive() if sd.name == "inner")
    change_and_propagate_fp_types(sdfg, {"A": dace.float32, "B": dace.float32})
    assert sdfg.symbols["d"] == dace.float32
    assert inner.symbols["s"] == dace.float32

    A = np.array([0.1], dtype=np.float64)
    B = np.zeros(1, dtype=np.float64)
    sdfg(A=A, B=B, alpha=2.0)
    x = np.float32(0.1)
    np.testing.assert_array_equal(B, np.float64(x * x))


def test_interface_symbol_lowered_through_a_copy() -> None:
    """A float interface symbol keeps its type in the signature; the body reads a
    copy at the constant type, also through a nested-SDFG mapping."""
    sdfg = _nested_symbol_sdfg("alpha")
    inner = next(sd for sd in sdfg.all_sdfgs_recursive() if sd.name == "inner")
    change_and_propagate_fp_types(
        sdfg, {"A": dace.float32, "B": dace.float32}, constant_type=dace.float32
    )
    assert sdfg.symbols["alpha"] == dace.float64
    assert sdfg.arglist()["alpha"].dtype == dace.float64
    assert sdfg.symbols["alpha_float32"] == dace.float32
    assert _assigned_types(sdfg)["alpha_float32"] == dace.float32
    (nsdfg,) = [
        n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, nodes.NestedSDFG)
    ]
    assert str(nsdfg.symbol_mapping["s"]) == "alpha_float32"
    assert inner.symbols["s"] == dace.float32

    A = np.array([0.1], dtype=np.float64)
    B = np.zeros(1, dtype=np.float64)
    sdfg(A=A, B=B, alpha=0.3)
    np.testing.assert_array_equal(B, np.float64(np.float32(0.1) * np.float32(0.3)))


def test_interface_symbol_stays_double_without_constant_type() -> None:
    sdfg = _nested_symbol_sdfg("alpha")
    inner = next(sd for sd in sdfg.all_sdfgs_recursive() if sd.name == "inner")
    change_and_propagate_fp_types(sdfg, {"A": dace.float32, "B": dace.float32})
    assert "alpha_float32" not in sdfg.symbols
    assert inner.symbols["s"] == dace.float64


def test_literal_in_interstate_min_takes_constant_type() -> None:
    """A symbol defined by min() of a literal and float32 data takes the constant
    type."""
    sdfg = dace.SDFG("interstate_min")
    sdfg.add_array("A", [1], dace.float64, transient=False)
    sdfg.add_array("B", [1], dace.float64, transient=False)
    s0, s1 = sdfg.add_state("s0"), sdfg.add_state("s1")
    sdfg.add_edge(s0, s1, dace.InterstateEdge(assignments={"m": "min(0.1, A[0])"}))
    t = s1.add_tasklet("t", {"x"}, {"y"}, "y = x * m")
    s1.add_edge(s1.add_read("A"), None, t, "x", dace.Memlet("A[0]"))
    s1.add_edge(t, "y", s1.add_write("B"), None, dace.Memlet("B[0]"))

    change_and_propagate_fp_types(
        sdfg, {"A": dace.float32, "B": dace.float32}, constant_type=dace.float32
    )
    assert sdfg.symbols["m"] == dace.float32
    assert _assigned_types(sdfg)["m"] == dace.float32

    A = np.array([0.5])
    B = np.zeros(1)
    sdfg(A=A, B=B)
    assert B[0] == np.float64(np.float32(0.5) * np.float32(0.1))


def test_literal_in_nested_control_flow_takes_constant_type() -> None:
    """A symbol defined from a literal on a nested SDFG's interstate edge takes the
    constant type too."""
    inner = dace.SDFG("inner_min")
    inner.add_array("x", [1], dace.float64)
    inner.add_array("y", [1], dace.float64)
    s0, s1 = inner.add_state("s0"), inner.add_state("s1")
    inner.add_edge(s0, s1, dace.InterstateEdge(assignments={"m": "min(x[0], 0.1)"}))
    t = s1.add_tasklet("t", {}, {"o"}, "o = m")
    s1.add_edge(t, "o", s1.add_write("y"), None, dace.Memlet("y[0]"))

    sdfg = dace.SDFG("outer_min")
    sdfg.add_array("A", [1], dace.float64)
    sdfg.add_array("B", [1], dace.float64)
    state = sdfg.add_state()
    nsdfg = state.add_nested_sdfg(inner, {"x"}, {"y"})
    state.add_edge(state.add_read("A"), None, nsdfg, "x", dace.Memlet("A[0]"))
    state.add_edge(nsdfg, "y", state.add_write("B"), None, dace.Memlet("B[0]"))

    change_and_propagate_fp_types(
        sdfg, {"A": dace.float32, "B": dace.float32}, constant_type=dace.float32
    )
    sdfg.validate()
    A = np.ones(1)
    B = np.zeros(1)
    sdfg(A=A, B=B)
    assert B[0] == np.float64(np.float32(0.1))


def _scalar_input_program() -> dace.SDFG:
    n = 8

    @dace.program
    def prog(A: dace.float64[n], B: dace.float64[n], s: dace.float64) -> None:
        B[:] = A * s

    return prog.to_sdfg(simplify=True)


def test_scalar_input_takes_constant_type() -> None:
    """A read-only float scalar input is a constant: it is lowered through an
    internal copy, and the interface keeps its type."""
    sdfg = _scalar_input_program()
    change_and_propagate_fp_types(
        sdfg, {"A": dace.float32, "B": dace.float32}, constant_type=dace.float32
    )
    assert sdfg.arrays["s"].dtype == dace.float64
    assert not sdfg.arrays["s"].transient
    assert sdfg.arrays["fp_casted_s_float32"].dtype == dace.float32

    rng = np.random.default_rng(0)
    A = rng.random(8)
    B = np.zeros(8)
    sdfg(A=A, B=B, s=0.1)
    ref = A.astype(np.float32) * np.float32(0.1)
    np.testing.assert_array_equal(B, ref.astype(np.float64))


def test_explicit_pin_beats_constant_type_for_scalars() -> None:
    sdfg = _scalar_input_program()
    change_and_propagate_fp_types(
        sdfg,
        {"A": dace.float32, "B": dace.float32, "s": dace.float64},
        constant_type=dace.float32,
    )
    assert sdfg.arrays["s"].dtype == dace.float64
    assert not any(name.startswith("fp_casted_s") for name in sdfg.arrays)


def test_written_and_unread_scalars_are_not_constants() -> None:
    """A scalar the program writes is an output, and an unread one is unused:
    neither is lowered by the constant type."""
    sdfg = dace.SDFG("scalar_kinds")
    sdfg.add_array("A", [1], dace.float64, transient=False)
    sdfg.add_scalar("out", dace.float64, transient=False)
    sdfg.add_scalar("unused", dace.float64, transient=False)
    st = sdfg.add_state("s")
    t = st.add_tasklet("t", {"x"}, {"y"}, "y = x * 0.5")
    st.add_edge(st.add_read("A"), None, t, "x", dace.Memlet("A[0]"))
    st.add_edge(t, "y", st.add_write("out"), None, dace.Memlet("out[0]"))
    change_and_propagate_fp_types(sdfg, {}, constant_type=dace.float32)
    assert sdfg.arrays["out"].dtype == dace.float64
    assert sdfg.arrays["unused"].dtype == dace.float64
    assert not any(name.startswith("fp_casted_") for name in sdfg.arrays)


def _fill_sdfg() -> dace.SDFG:
    """``T`` is filled with a constant, then ``B = A + T``."""
    sdfg = dace.SDFG("fill_constant")
    sdfg.add_array("A", [4], dace.float64, transient=False)
    sdfg.add_array("B", [4], dace.float64, transient=False)
    sdfg.add_array("T", [4], dace.float64, transient=True)
    s0 = sdfg.add_state("fill")
    fill = FillLibraryNode("fill_T", value=2)
    s0.add_node(fill)
    s0.add_edge(
        fill,
        FillLibraryNode.OUTPUT_CONNECTOR_NAME,
        s0.add_write("T"),
        None,
        dace.Memlet("T[0:4]"),
    )
    s1 = sdfg.add_state_after(s0, "add")
    s1.add_mapped_tasklet(
        "add",
        {"i": "0:4"},
        {"a": dace.Memlet("A[i]"), "t": dace.Memlet("T[i]")},
        "b = a + t",
        {"b": dace.Memlet("B[i]")},
        external_edges=True,
    )
    return sdfg


@pytest.mark.parametrize(
    "constant_type, expected", [(None, dace.float64), (dace.float32, dace.float32)]
)
def test_constant_fill_takes_constant_type(
    constant_type: dace.dtypes.typeclass | None, expected: dace.dtypes.typeclass
) -> None:
    """A transient a constant Fill writes is a constant: double without the
    constants knob, the constant type with it."""
    sdfg = _fill_sdfg()
    change_and_propagate_fp_types(
        sdfg, {"A": dace.float32, "B": dace.float32}, constant_type=constant_type
    )
    assert sdfg.arrays["T"].dtype == expected

    A = np.array([0.1, 0.2, 0.3, 0.4])
    B = np.zeros(4)
    sdfg(A=A, B=B)
    np.testing.assert_allclose(B, A + 2.0, rtol=1e-6)


def test_constant_type_end_to_end_float32_precision() -> None:
    """The constant is evaluated in the requested precision at runtime."""

    n = 64

    @dace.program
    def prog(A: dace.float64[n], B: dace.float64[n]) -> None:
        B[:] = A + 0.1

    sdfg = prog.to_sdfg(simplify=True)
    change_and_propagate_fp_types(
        sdfg, {"A": dace.float32, "B": dace.float32}, constant_type=dace.float32
    )
    code = sdfg.generate_code()[0].clean_code
    assert "float(0.1)" in code, code

    rng = np.random.default_rng(0)
    A = rng.random(n).astype(np.float64)
    B = np.zeros(n, dtype=np.float64)
    sdfg(A=A, B=B)

    # Generated code adds the f32 constant to the f32 input in f32 arithmetic.
    ref = (A.astype(np.float32) + np.float32(0.1)).astype(np.float64)
    np.testing.assert_array_equal(B, ref)


def test_heat3d_no_fp64_in_generated_code() -> None:
    """heat3d (fp_arena/corpus/heat3d.py) lowered from fp64 to fp16: the generated
    C++ contains fp64 only at the preserved A/B interface."""

    sdfg = heat3d_kernel.to_sdfg(simplify=True)
    change_and_propagate_fp_types(
        sdfg,
        {"A": dace.float16, "B": dace.float16},
        constant_type=dace.float16,
    )
    sdfg.validate()

    code_objects = sdfg.generate_code()

    # The computation is in fp16.
    assert any("dace::float16" in co.clean_code for co in code_objects), (
        "expected dace::float16 in the generated code"
    )

    # fp64 only on interface lines: A/B references and interface cast tasklets.
    allowed = re.compile(r"\b[AB]\b|\bdouble\s+_out;|=\s*double\(_in\)")
    leaks = [
        f"[{co.title}] {line.strip()}"
        for co in code_objects
        for line in co.clean_code.splitlines()
        if "double" in line and not allowed.search(line)
    ]
    assert not leaks, "fp64 leaked into the computation:\n" + "\n".join(leaks)


def test_direct_copy_cast_inserted() -> None:
    """
    A direct AccessNode->AccessNode copy between differently-typed arrays
    is replaced by an elementwise cast map, including subset copies with
    different src/dst offsets.
    """

    n = 6
    sdfg = dace.SDFG("copy_cast")
    sdfg.add_array("A", [n], dace.float64, transient=False)
    sdfg.add_array("B", [n], dace.float64, transient=False)

    s = sdfg.add_state("s")
    # Copy A[1:4] into B[2:5] (offsets differ on the two sides).
    mem = dace.Memlet(
        data="A",
        subset=dace.subsets.Range([(1, 3, 1)]),
        other_subset=dace.subsets.Range([(2, 4, 1)]),
    )
    s.add_edge(s.add_read("A"), None, s.add_write("B"), None, mem)

    change_and_propagate_fp_types(sdfg, {"A": dace.float64, "B": dace.float32})
    sdfg.validate()

    casts = [
        node.label
        for st in sdfg.states()
        for node in st.nodes()
        if isinstance(node, nodes.Tasklet) and node.label.startswith("cast_copy_")
    ]
    assert casts, "expected a cast map on the mixed-dtype direct copy"

    A = np.arange(1, n + 1, dtype=np.float64) * 1.1
    B = np.zeros(n, dtype=np.float64)
    sdfg(A=A, B=B)

    ref = np.zeros(n)
    ref[2:5] = A[1:4].astype(np.float32)
    np.testing.assert_allclose(B, ref, rtol=1e-7)


def test_direct_copy_cast_degenerate_dims() -> None:
    """Copies whose degenerate (size-1) dimensions do not line up positionally
    -- a row copied into a column, and a rank-changing single element -- pair
    the non-degenerate dimensions instead of zipping dims positionally."""

    n = 4
    sdfg = dace.SDFG("copy_cast_degenerate")
    sdfg.add_array("A", [n, n], dace.float64, transient=False)
    sdfg.add_array("B", [n, n], dace.float64, transient=False)
    sdfg.add_array("C", [n], dace.float64, transient=False)

    s = sdfg.add_state("s")
    # Row A[1, 0:n] into column B[0:n, 2]: degenerate dims transposed.
    s.add_edge(
        s.add_read("A"),
        None,
        s.add_write("B"),
        None,
        dace.Memlet(
            data="A",
            subset=dace.subsets.Range([(1, 1, 1), (0, n - 1, 1)]),
            other_subset=dace.subsets.Range([(0, n - 1, 1), (2, 2, 1)]),
        ),
    )
    # Rank-changing single element A[3, 3] -> C[1].
    s2 = sdfg.add_state_after(s, "s2")
    s2.add_edge(
        s2.add_read("A"),
        None,
        s2.add_write("C"),
        None,
        dace.Memlet(
            data="A",
            subset=dace.subsets.Range([(3, 3, 1), (3, 3, 1)]),
            other_subset=dace.subsets.Range([(1, 1, 1)]),
        ),
    )

    change_and_propagate_fp_types(
        sdfg, {"A": dace.float64, "B": dace.float32, "C": dace.float32}
    )
    sdfg.validate()

    A = (np.arange(n * n, dtype=np.float64) * 1.1).reshape(n, n).copy()
    B = np.zeros((n, n), dtype=np.float64)
    C = np.zeros(n, dtype=np.float64)
    sdfg(A=A, B=B, C=C)

    ref_b = np.zeros((n, n))
    ref_b[0:n, 2] = A[1, 0:n].astype(np.float32)
    np.testing.assert_allclose(B, ref_b, rtol=1e-7)
    ref_c = np.zeros(n)
    ref_c[1] = np.float32(A[3, 3])
    np.testing.assert_allclose(C, ref_c, rtol=1e-7)


# ---------------------------------------------------------------------------
# NestedSDFG tests
# ---------------------------------------------------------------------------


def test_nested_uniform_pin_no_boundary_casts() -> None:
    """Pinning both outer arrays retypes the nested level through the boundary,
    without inserting any cast at the NestedSDFG boundary (unification), and
    the result is numerically correct through the preserved fp64 interface."""

    @dace.program
    def _inner_double(x: dace.float64[8], y: dace.float64[8]) -> None:
        for i in dace.map[0:8]:
            y[i] = x[i] * 2.0

    @dace.program
    def prog(a: dace.float64[8], b: dace.float64[8]) -> None:
        _inner_double(a, b)

    sdfg = prog.to_sdfg(simplify=False)
    nsdfg = next(
        n for st in sdfg.states() for n in st.nodes() if isinstance(n, nodes.NestedSDFG)
    )

    change_and_propagate_fp_types(sdfg, {"a": dace.float32, "b": dace.float32})
    sdfg.validate()

    # Inner arrays (named x/y, not a/b) follow the outer pins via unification.
    assert nsdfg.sdfg.arrays["x"].dtype == dace.float32
    assert nsdfg.sdfg.arrays["y"].dtype == dace.float32
    # Interface preserved at the root.
    assert sdfg.arrays["a"].dtype == dace.float64
    assert sdfg.arrays["b"].dtype == dace.float64

    # No casts at any nested level; root casts only in copy_in/copy_out.
    inner_casts = [
        n.label
        for sd in sdfg.all_sdfgs_recursive()
        if sd is not sdfg
        for st in sd.states()
        for n in st.nodes()
        if isinstance(n, nodes.Tasklet) and n.label.startswith("cast_")
    ]
    assert not inner_casts, inner_casts
    outer_casts_elsewhere = [
        n.label
        for st in sdfg.states()
        if not st.label.startswith(("copy_in", "copy_out"))
        for n in st.nodes()
        if isinstance(n, nodes.Tasklet) and n.label.startswith("cast_")
    ]
    assert not outer_casts_elsewhere, outer_casts_elsewhere

    a = np.arange(1, 9, dtype=np.float64)
    b = np.zeros(8, dtype=np.float64)
    sdfg(a=a, b=b)
    np.testing.assert_allclose(b, a * 2.0)


def test_nested_pin_propagates_through_boundary() -> None:
    """A single outer pin flows into the nested computation and back out to
    the (unpinned) outer output through the out-connector."""

    @dace.program
    def _inner_double(x: dace.float64[8], y: dace.float64[8]) -> None:
        for i in dace.map[0:8]:
            y[i] = x[i] * 2.0

    @dace.program
    def prog(a: dace.float64[8], b: dace.float64[8]) -> None:
        _inner_double(a, b)

    sdfg = prog.to_sdfg(simplify=False)
    nsdfg = next(
        n for st in sdfg.states() for n in st.nodes() if isinstance(n, nodes.NestedSDFG)
    )

    change_and_propagate_fp_types(sdfg, {"a": dace.float16})
    sdfg.validate()

    # x is unified with a (pinned); y derives f16 from x; b is unified with y.
    assert nsdfg.sdfg.arrays["x"].dtype == dace.float16
    assert nsdfg.sdfg.arrays["y"].dtype == dace.float16
    assert sdfg.arrays["fp_casted_b_float16"].dtype == dace.float16

    a = np.arange(1, 9, dtype=np.float64)
    b = np.zeros(8, dtype=np.float64)
    sdfg(a=a, b=b)
    np.testing.assert_allclose(b, a * 2.0)  # small ints: exact in fp16


def test_nested_inout_connector() -> None:
    """An in-place update (inout connector) unifies the inner array with both
    the outer input and output; the update runs at the pinned precision."""

    @dace.program
    def _inner_acc(x: dace.float64[8]) -> None:
        for i in dace.map[0:8]:
            x[i] = x[i] + 1.0

    @dace.program
    def prog(a: dace.float64[8]) -> None:
        _inner_acc(a)

    sdfg = prog.to_sdfg(simplify=False)
    nsdfg = next(
        n for st in sdfg.states() for n in st.nodes() if isinstance(n, nodes.NestedSDFG)
    )
    assert nsdfg.in_connectors.keys() & nsdfg.out_connectors.keys() == {"x"}

    change_and_propagate_fp_types(sdfg, {"a": dace.float32})
    sdfg.validate()

    assert nsdfg.sdfg.arrays["x"].dtype == dace.float32
    assert sdfg.arrays["a"].dtype == dace.float64  # interface preserved

    a = np.arange(1, 9, dtype=np.float64)
    sdfg(a=a)
    np.testing.assert_allclose(a, np.arange(2, 10, dtype=np.float64))


def test_nested_mixed_precision_promotes() -> None:
    """f16 and f32 outer pins meeting inside a nested SDFG promote its output
    (and the unified outer output) to f32."""

    @dace.program
    def _inner_add(x: dace.float64[8], y: dace.float64[8], z: dace.float64[8]) -> None:
        for i in dace.map[0:8]:
            z[i] = x[i] + y[i]

    @dace.program
    def prog(a: dace.float64[8], b: dace.float64[8], c: dace.float64[8]) -> None:
        _inner_add(a, b, c)

    sdfg = prog.to_sdfg(simplify=False)
    nsdfg = next(
        n for st in sdfg.states() for n in st.nodes() if isinstance(n, nodes.NestedSDFG)
    )

    change_and_propagate_fp_types(sdfg, {"a": dace.float16, "b": dace.float32})
    sdfg.validate()

    assert nsdfg.sdfg.arrays["x"].dtype == dace.float16
    assert nsdfg.sdfg.arrays["y"].dtype == dace.float32
    assert nsdfg.sdfg.arrays["z"].dtype == dace.float32, nsdfg.sdfg.arrays["z"].dtype
    assert sdfg.arrays["fp_casted_c_float32"].dtype == dace.float32


def test_nested_two_levels() -> None:
    """Pins propagate through two levels of nesting."""

    @dace.program
    def _lvl2(x: dace.float64[8]) -> None:
        for i in dace.map[0:8]:
            x[i] = x[i] * 2.0

    @dace.program
    def _lvl1(x: dace.float64[8]) -> None:
        _lvl2(x)

    @dace.program
    def prog(a: dace.float64[8]) -> None:
        _lvl1(a)

    sdfg = prog.to_sdfg(simplify=False)

    change_and_propagate_fp_types(sdfg, {"a": dace.float32})
    sdfg.validate()

    # The frontend adds a wrapper level per call; regardless of depth, no
    # fp64 array may survive anywhere below the root.
    inner_sdfgs = [sd for sd in sdfg.all_sdfgs_recursive() if sd is not sdfg]
    assert len(inner_sdfgs) >= 2
    leaks = [
        (sd.name, name)
        for sd in inner_sdfgs
        for name, desc in sd.arrays.items()
        if desc.dtype == dace.float64
    ]
    assert not leaks, leaks

    a = np.arange(1, 9, dtype=np.float64)
    sdfg(a=a)
    np.testing.assert_allclose(a, np.arange(1, 9, dtype=np.float64) * 2.0)


def test_nested_constant_type_reaches_inner_tasklets() -> None:
    """constant_type rewrites float literals inside nested Python tasklets."""

    @dace.program
    def _inner_double(x: dace.float64[8], y: dace.float64[8]) -> None:
        for i in dace.map[0:8]:
            y[i] = x[i] * 2.0

    @dace.program
    def prog(a: dace.float64[8], b: dace.float64[8]) -> None:
        _inner_double(a, b)

    sdfg = prog.to_sdfg(simplify=False)

    change_and_propagate_fp_types(
        sdfg, {"a": dace.float32, "b": dace.float32}, constant_type=dace.float32
    )

    # The literal lives in the deepest nesting level (the frontend adds a
    # wrapper level per call), so search every level below the root.
    inner_code = "\n".join(
        n.code.as_string
        for sd in sdfg.all_sdfgs_recursive()
        if sd is not sdfg
        for st in sd.states()
        for n in st.nodes()
        if isinstance(n, nodes.Tasklet) and n.language == dace.Language.Python
    )
    assert "dace.float32(2.0)" in inner_code, inner_code
    sdfg.validate()


def test_shared_nested_sdfg_rejected() -> None:
    """One inner SDFG object referenced by two NestedSDFG nodes must be
    rejected, not silently retyped at both call sites."""
    inner = dace.SDFG("shared_inner")
    inner.add_array("x", [1], dace.float64, transient=False)
    inner.add_array("y", [1], dace.float64, transient=False)
    ist = inner.add_state("s")
    it = ist.add_tasklet("t", {"xi"}, {"yo"}, "yo = xi")
    ist.add_edge(ist.add_read("x"), None, it, "xi", dace.Memlet("x[0]"))
    ist.add_edge(it, "yo", ist.add_write("y"), None, dace.Memlet("y[0]"))

    outer = dace.SDFG("shared_outer")
    for name in ("a", "b", "c"):
        outer.add_array(name, [1], dace.float64, transient=False)
    st = outer.add_state("s")
    for src, dst in (("a", "b"), ("b", "c")):
        node = st.add_nested_sdfg(inner, {"x"}, {"y"})
        st.add_edge(st.add_read(src), None, node, "x", dace.Memlet(f"{src}[0]"))
        st.add_edge(node, "y", st.add_write(dst), None, dace.Memlet(f"{dst}[0]"))

    with pytest.raises(NotImplementedError, match="referenced by more than one"):
        change_and_propagate_fp_types(outer, {"a": dace.float32})


def _doubling_maps(
    names: list[str], n: int = 8, dtype: dace.dtypes.typeclass = dace.float64
) -> dace.SDFG:
    """A chain of one-map states, each ``dst[i] = src[i] * 2.0``, over *names*.

    The first and last array are non-transient, the rest transient.
    """
    sdfg = dace.SDFG("doubling")
    for i, name in enumerate(names):
        sdfg.add_array(name, [n], dtype, transient=0 < i < len(names) - 1)
    prev_state = None
    for src, dst in zip(names, names[1:]):
        st = sdfg.add_state(f"s_{src}_{dst}")
        if prev_state is not None:
            sdfg.add_edge(prev_state, st, dace.InterstateEdge())
        prev_state = st
        me, mx = st.add_map("m", {"i": f"0:{n}"})
        t = st.add_tasklet("t", {"x"}, {"y"}, "y = x * 2.0")
        me.add_in_connector(f"IN_{src}")
        me.add_out_connector(f"OUT_{src}")
        mx.add_in_connector(f"IN_{dst}")
        mx.add_out_connector(f"OUT_{dst}")
        st.add_edge(
            st.add_read(src), None, me, f"IN_{src}", dace.Memlet(f"{src}[0:{n}]")
        )
        st.add_edge(me, f"OUT_{src}", t, "x", dace.Memlet(f"{src}[i]"))
        st.add_edge(t, "y", mx, f"IN_{dst}", dace.Memlet(f"{dst}[i]"))
        st.add_edge(
            mx, f"OUT_{dst}", st.add_write(dst), None, dace.Memlet(f"{dst}[0:{n}]")
        )
    return sdfg


def test_narrowing_write_becomes_an_explicit_cast() -> None:
    """A tasklet that computes in f64 but stores into an f32 array keeps the
    narrowing in a cast tasklet of its own, not inside the body."""

    n = 8
    sdfg = _doubling_maps(["A", "B", "C"], n=n)
    change_and_propagate_fp_types(sdfg, {"B": dace.float32})
    sdfg.validate()

    # The body now writes an f64 transient; a cast tasklet stores it into B.
    assert sdfg.arrays["B"].dtype == dace.float32
    assert "B_at_float64" in sdfg.arrays, sorted(sdfg.arrays)
    assert sdfg.arrays["B_at_float64"].dtype == dace.float64
    assert sdfg.arrays["B_at_float64"].transient

    tasklets = [
        (s, n_)
        for s in sdfg.states()
        for n_ in s.nodes()
        if isinstance(n_, nodes.Tasklet)
    ]
    bodies = [
        n_
        for s, n_ in tasklets
        if any(e.data.data == "B_at_float64" for e in s.out_edges(n_))
    ]
    assert len(bodies) == 1, [n_.label for n_ in bodies]
    assert bodies[0].out_connectors["y"] == dace.float64

    casts = [n_ for _, n_ in tasklets if n_.label == "cast_B_at_float64_to_B"]
    assert len(casts) == 1, [n_.label for _, n_ in tasklets]
    assert "float32" in casts[0].code.as_string, casts[0].code.as_string

    # Rounding happens exactly where it did before: once, on the store into B.
    A = np.arange(1, n + 1, dtype=np.float64) / 3.0
    C = np.zeros(n, dtype=np.float64)
    sdfg(A=A, C=C)
    b_ref = (A * 2.0).astype(np.float32)
    c_ref = (b_ref.astype(np.float64) * 2.0).astype(np.float32)
    np.testing.assert_array_equal(C, c_ref.astype(np.float64))


def test_widening_write_also_becomes_an_explicit_cast() -> None:
    """A pin *above* the computation's precision is spliced out too: the body
    still evaluates at the join of what it reads, and the widening to the
    destination is its own node (a tile op may not widen on the store either)."""

    sdfg = _doubling_maps(["A", "B"])
    change_and_propagate_fp_types(sdfg, {"A": dace.float16, "B": dace.float64})
    sdfg.validate()

    assert sdfg.arrays["B_at_float16"].dtype == dace.float16
    bodies = [
        n_
        for s in sdfg.states()
        for n_ in s.nodes()
        if isinstance(n_, nodes.Tasklet) and n_.label == "t"
    ]
    assert len(bodies) == 1
    assert bodies[0].out_connectors["y"] == dace.float16


def test_mixed_operands_are_cast_to_the_join() -> None:
    """Two arrays of different precision feeding one tasklet: the narrower
    operand is widened by a cast node, so the body reads a single dtype."""

    n = 8
    sdfg = dace.SDFG("mixed_operands")
    for name in ("A", "B", "C"):
        sdfg.add_array(name, [n], dace.float64, transient=False)

    st = sdfg.add_state("s")
    me, mx = st.add_map("m", {"i": f"0:{n}"})
    t = st.add_tasklet("t", dict.fromkeys(("x", "y")), {"z"}, "z = x + y")
    for src in ("A", "B"):
        me.add_in_connector(f"IN_{src}")
        me.add_out_connector(f"OUT_{src}")
        st.add_edge(
            st.add_read(src), None, me, f"IN_{src}", dace.Memlet(f"{src}[0:{n}]")
        )
    mx.add_in_connector("IN_C")
    mx.add_out_connector("OUT_C")
    st.add_edge(me, "OUT_A", t, "x", dace.Memlet("A[i]"))
    st.add_edge(me, "OUT_B", t, "y", dace.Memlet("B[i]"))
    st.add_edge(t, "z", mx, "IN_C", dace.Memlet("C[i]"))
    st.add_edge(mx, "OUT_C", st.add_write("C"), None, dace.Memlet(f"C[0:{n}]"))

    # A f16, B f32 -> the body computes in f32 (the join), A is cast up to it.
    change_and_propagate_fp_types(sdfg, {"A": dace.float16, "B": dace.float32})
    sdfg.validate()

    body = next(
        n_
        for s in sdfg.states()
        for n_ in s.nodes()
        if isinstance(n_, nodes.Tasklet) and n_.label == "t"
    )
    assert body.in_connectors["x"] == dace.float32, body.in_connectors
    assert body.in_connectors["y"] == dace.float32, body.in_connectors
    assert body.out_connectors["z"] == dace.float32, body.out_connectors


@pytest.mark.extended
def test_narrowing_write_survives_gpu_vectorization() -> None:
    """Regression (heat3d 'overrides' search): DaCe's GPU vectorizer turns a
    tasklet into a typed tile op, whose operands may only widen to the output
    dtype. An implicit narrowing inside the body fails its validation."""

    sdfg = _doubling_maps(["A", "B", "C"])
    change_and_propagate_fp_types(sdfg, {"B": dace.float32})
    apply_target(sdfg, "gpu", gpu_block_size=(256, 1, 1), gpu_vectorize=True)
    sdfg.validate()


def _half_ternary_sdfg() -> dace.SDFG:
    """``y = x if x > 0 else 0.5`` with x retyped to half: a half arm beside a double literal."""
    sdfg = dace.SDFG("half_ternary")
    sdfg.add_array("A", [8], dace.float64)
    sdfg.add_array("B", [8], dace.float64)
    sdfg.add_state().add_mapped_tasklet(
        "t",
        {"i": "0:8"},
        {"x": dace.Memlet("A[i]")},
        "y = x if x > 0 else 0.5",
        {"y": dace.Memlet("B[i]")},
        external_edges=True,
    )
    change_and_propagate_fp_types(sdfg, {"A": dace.float16, "B": dace.float16})
    return sdfg


def test_half_ternary_arms_are_cast() -> None:
    """``k ? half : double`` is ambiguous in CUDA, so both arms are cast to their common type."""
    sdfg = _half_ternary_sdfg()
    body = next(
        n
        for s in sdfg.states()
        for n in s.nodes()
        if isinstance(n, nodes.Tasklet) and n.label == "t"
    )
    assert "dace.float64(x)" in body.code.as_string, body.code.as_string
    assert "dace.float64(0.5)" in body.code.as_string, body.code.as_string


@pytest.mark.gpu
def test_half_ternary_compiles_on_gpu() -> None:
    sdfg = _half_ternary_sdfg()
    apply_target(sdfg, "gpu", gpu_block_size=(256, 1, 1))
    sdfg.compile()


_VN = 8


@dace.program
def _double_row(x: dace.float64[_VN], y: dace.float64[_VN]) -> None:
    y[:] = x * 2.0


@dace.program
def _row_views(A: dace.float64[_VN, _VN], B: dace.float64[_VN, _VN]) -> None:
    for i in range(_VN):
        _double_row(A[i], B[i])
    B[1] = A[2, :] + B[3]


def _assert_views_intact(sdfg: dace.SDFG) -> int:
    """Every View is still bound to a container of its own dtype."""
    n_views = 0
    for sd in sdfg.all_sdfgs_recursive():
        for st in sd.states():
            for node in st.data_nodes():
                if not isinstance(sd.arrays[node.data], dace.data.View):
                    continue
                viewed = sdfg_utils.get_view_node(st, node)
                assert viewed is not None, node.data
                assert sd.arrays[viewed.data].dtype == sd.arrays[node.data].dtype
                n_views += 1
    return n_views


def test_frontend_views_follow_viewed_array() -> None:
    """Row slices passed to a nested program become Views; they must take the
    precision of the array they view, not get a cast of their own."""
    sdfg = _row_views.to_sdfg(simplify=False)
    assert any(
        isinstance(d, dace.data.View)
        for sd in sdfg.all_sdfgs_recursive()
        for d in sd.arrays.values()
    )

    change_and_propagate_fp_types(sdfg, {"A": dace.float32})
    sdfg.validate()
    assert _assert_views_intact(sdfg) > 0

    A = np.random.rand(_VN, _VN)
    B = np.zeros((_VN, _VN))
    ref = A * 2.0
    ref[1] = A[2] + ref[3]
    sdfg(A=A, B=B)
    np.testing.assert_allclose(B, ref, rtol=1e-6)


def test_write_through_view_into_pinned_array() -> None:
    """A float64 result written through a View into a float32-pinned array is
    narrowed by a cast before the View; the View edge itself stays a View."""
    n = 8
    sdfg = dace.SDFG("write_view")
    sdfg.add_array("A", [n], dace.float64, transient=False)
    sdfg.add_array("C", [2, n], dace.float64, transient=False)
    sdfg.add_view("v", [n], dace.float64)
    st = sdfg.add_state("s")
    me, mx = st.add_map("m", {"i": f"0:{n}"})
    t = st.add_tasklet("t", {"x"}, {"y"}, "y = x * 2.0")
    me.add_in_connector("IN_A")
    me.add_out_connector("OUT_A")
    mx.add_in_connector("IN_v")
    mx.add_out_connector("OUT_v")
    v = st.add_access("v")
    st.add_edge(st.add_read("A"), None, me, "IN_A", dace.Memlet(f"A[0:{n}]"))
    st.add_edge(me, "OUT_A", t, "x", dace.Memlet("A[i]"))
    st.add_edge(t, "y", mx, "IN_v", dace.Memlet("v[i]"))
    st.add_edge(mx, "OUT_v", v, None, dace.Memlet(f"v[0:{n}]"))
    st.add_edge(v, None, st.add_write("C"), None, dace.Memlet(f"C[1, 0:{n}]"))

    change_and_propagate_fp_types(sdfg, {"C": dace.float32})
    sdfg.validate()

    assert sdfg.arrays["v"].dtype == dace.float32
    assert sdfg.arrays["A"].dtype == dace.float64
    assert _assert_views_intact(sdfg) == 1

    A = np.random.rand(n)
    C = np.random.rand(2, n)
    ref = C.copy()
    ref[1] = A * 2.0
    sdfg(A=A, C=C)
    np.testing.assert_allclose(C, ref, rtol=1e-6)


def test_reinterpreting_view_rejected() -> None:
    """A View whose dtype differs from its viewed array reinterprets memory;
    the pass refuses to pick one precision for both."""
    sdfg = dace.SDFG("reinterpret_view")
    sdfg.add_array("A", [4], dace.float64, transient=False)
    sdfg.add_array("B", [1], dace.float32, transient=False)
    sdfg.add_view("v", [4], dace.float32)
    st = sdfg.add_state("s")
    v = st.add_access("v")
    t = st.add_tasklet("t", {"x"}, {"y"}, "y = x")
    st.add_edge(st.add_read("A"), None, v, None, dace.Memlet("A[0:4]"))
    st.add_edge(v, None, t, "x", dace.Memlet("v[0]"))
    st.add_edge(t, "y", st.add_write("B"), None, dace.Memlet("B[0]"))

    with pytest.raises(ValueError, match="disagree on dtype"):
        change_and_propagate_fp_types(sdfg, {})


def test_reference_rejected() -> None:
    sdfg = dace.SDFG("reference")
    sdfg.add_array("A", [4], dace.float64, transient=False)
    sdfg.add_reference("r", [4], dace.float64)
    sdfg.add_state("s")

    with pytest.raises(NotImplementedError, match="Reference descriptor"):
        change_and_propagate_fp_types(sdfg, {"A": dace.float32})


def _product_sdfg(n: int) -> dace.SDFG:
    """C = A * B elementwise, all fp64 and non-transient, through a transient T."""
    sdfg = dace.SDFG("storage_only_product")
    for name in ("A", "B", "C"):
        sdfg.add_array(name, [n], dace.float64)
    sdfg.add_transient("T", [n], dace.float64)
    first = sdfg.add_state("mul")
    first.add_mapped_tasklet(
        "mul",
        {"i": f"0:{n}"},
        {"a": dace.Memlet("A[i]"), "b": dace.Memlet("B[i]")},
        "t = a * b",
        {"t": dace.Memlet("T[i]")},
        external_edges=True,
    )
    second = sdfg.add_state_after(first, "copy")
    second.add_mapped_tasklet(
        "copy",
        {"i": f"0:{n}"},
        {"t": dace.Memlet("T[i]")},
        "c = t",
        {"c": dace.Memlet("C[i]")},
        external_edges=True,
    )
    return sdfg


def test_storage_only_computes_at_the_original_type() -> None:
    """Inputs stored as fp16, product computed and kept in fp64."""
    n = 64
    sdfg = _product_sdfg(n)
    change_and_propagate_fp_types(
        sdfg, {"A": dace.float16, "B": dace.float16}, storage_only=True
    )
    sdfg.validate()

    assert sdfg.arrays["fp_casted_A_float16"].dtype == dace.float16
    assert sdfg.arrays["T"].dtype == dace.float64
    assert sdfg.arrays["C"].dtype == dace.float64

    rng = np.random.default_rng(0)
    A = rng.uniform(1.0, 2.0, n)
    B = rng.uniform(1.0, 2.0, n)
    C = np.zeros(n)
    sdfg(A=A, B=B, C=C)
    A16 = A.astype(np.float16)
    B16 = B.astype(np.float16)
    np.testing.assert_array_equal(C, A16.astype(np.float64) * B16.astype(np.float64))
    # An fp16 product would round: the check above tells the two apart.
    assert not np.array_equal(C, (A16 * B16).astype(np.float64))


def test_storage_only_rounds_stores() -> None:
    """A pinned output is rounded on store; the transient feeding it stays fp64."""
    n = 64
    sdfg = _product_sdfg(n)
    change_and_propagate_fp_types(sdfg, {"C": dace.float16}, storage_only=True)
    sdfg.validate()
    assert sdfg.arrays["T"].dtype == dace.float64

    rng = np.random.default_rng(1)
    A = rng.uniform(1.0, 2.0, n)
    B = rng.uniform(1.0, 2.0, n)
    C = np.zeros(n)
    sdfg(A=A, B=B, C=C)
    np.testing.assert_array_equal(C, (A * B).astype(np.float16).astype(np.float64))


def test_storage_only_rejects_library_node_on_retyped_data() -> None:
    """A Reduce would read the fp16 array in place and sum at fp16."""
    sdfg = dace.SDFG("storage_only_reduce")
    sdfg.add_array("A", [4], dace.float64)
    sdfg.add_scalar("S", dace.float64, transient=True)
    s = sdfg.add_state("s")
    reduce_node = s.add_reduce("lambda a, b: a + b", axes=[0], identity=0)
    # spcl's dace adds no connectors to a Reduce; DaCe extended does.
    reduce_node.add_in_connector("_in")
    reduce_node.add_out_connector("_out")
    s.add_edge(s.add_read("A"), None, reduce_node, "_in", dace.Memlet("A[0:4]"))
    s.add_edge(reduce_node, "_out", s.add_write("S"), None, dace.Memlet("S"))

    with pytest.raises(NotImplementedError, match="storage_only"):
        change_and_propagate_fp_types(sdfg, {"A": dace.float16}, storage_only=True)


def test_float16sr_widens_with_double() -> None:
    """float16sr joined with fp64 gives float64sr."""
    n = 8
    sdfg = _product_sdfg(n)
    change_and_propagate_fp_types(sdfg, {"A": fp_arena.float16sr})
    assert sdfg.arrays["T"].dtype == fp_arena.float64sr


def test_float16sr_end_to_end() -> None:
    """Pinned float16sr inputs: the product is a half within one half ulp of the exact one."""
    n = 64
    sdfg = _product_sdfg(n)
    change_and_propagate_fp_types(
        sdfg, {"A": fp_arena.float16sr, "B": fp_arena.float16sr}
    )
    assert sdfg.arrays["T"].dtype == fp_arena.float16sr

    rng = np.random.default_rng(2)
    A = rng.uniform(1.0, 2.0, n).astype(np.float16).astype(np.float64)
    B = rng.uniform(1.0, 2.0, n).astype(np.float16).astype(np.float64)
    C = np.zeros(n)
    sdfg(A=A, B=B, C=C)
    exact = A * B
    np.testing.assert_array_equal(C, C.astype(np.float16).astype(np.float64))
    assert np.all(np.abs(C - exact) < np.spacing(exact.astype(np.float16)))


_MN = 64


def _mixed_storage_sdfg() -> dace.SDFG:
    """T = A * B in its own tasklet (reads only A and B), then D = T + C * alpha; all fp64."""
    sdfg = dace.SDFG("mixed_storage")
    for name in ("A", "B", "C", "D"):
        sdfg.add_array(name, [_MN], dace.float64)
    sdfg.add_scalar("alpha", dace.float64)
    sdfg.add_transient("T", [_MN], dace.float64)
    first = sdfg.add_state("product")
    first.add_mapped_tasklet(
        "product",
        {"i": f"0:{_MN}"},
        {"a": dace.Memlet("A[i]"), "b": dace.Memlet("B[i]")},
        "t = a * b",
        {"t": dace.Memlet("T[i]")},
        external_edges=True,
    )
    second = sdfg.add_state_after(first, "axpy")
    second.add_mapped_tasklet(
        "axpy",
        {"i": f"0:{_MN}"},
        {
            "t": dace.Memlet("T[i]"),
            "c": dace.Memlet("C[i]"),
            "s": dace.Memlet("alpha[0]"),
        },
        "d = t + c * s",
        {"d": dace.Memlet("D[i]")},
        external_edges=True,
    )
    return sdfg


def _mixed_storage_args() -> dict[str, np.ndarray | float]:
    """fp16 A and fp32 B on [1, 2): A*B needs 35 bits, so it is exact in fp64 but not in fp32."""
    rng = np.random.default_rng(3)
    return {
        "A": rng.uniform(1.0, 2.0, _MN).astype(np.float16),
        "B": rng.uniform(1.0, 2.0, _MN).astype(np.float32),
        "C": rng.integers(0, 8, _MN).astype(np.float64),
        "alpha": 2.0,
        "D": np.zeros(_MN),
    }


def test_mixed_storage_inputs_compute_in_fp64() -> None:
    """A stored as fp16, B as fp32, C as fp64; scalars and every operation stay fp64."""
    sdfg = _mixed_storage_sdfg()
    change_and_propagate_fp_types(
        sdfg,
        {"A": dace.float16, "B": dace.float32},
        storage_only=True,
        preserve_interface=False,
    )
    sdfg.validate()
    assert sdfg.arrays["A"].dtype == dace.float16
    assert sdfg.arrays["B"].dtype == dace.float32
    for name, desc in sdfg.arrays.items():
        if name not in ("A", "B"):
            assert desc.dtype == dace.float64, (name, desc.dtype)

    args = _mixed_storage_args()
    sdfg(**args)
    A64 = np.asarray(args["A"], dtype=np.float64)
    B64 = np.asarray(args["B"], dtype=np.float64)
    # Every intermediate is exact in fp64, so the result is too.
    np.testing.assert_array_equal(args["D"], A64 * B64 + args["C"] * 2.0)
    fp32_product = (
        np.asarray(args["A"], dtype=np.float32) * np.asarray(args["B"])
    ).astype(np.float64)
    assert not np.array_equal(args["D"], fp32_product + args["C"] * 2.0)


if __name__ == "__main__":
    test_transient_intermediate_propagates()
    test_all_nontransient_interface_preserved()
    test_mixed_precision_promotes()
    test_map_passthrough()
    test_conditional_write_connector_stays_a_pointer()
    test_conditional_write_survives_retyping()
    test_reduce_node()
    test_initial_type_pinned()
    test_long_chain_convergence()
    test_unconnected_array_unchanged()
    test_interface_copy_in_also_for_outputs()
    test_interface_copies_survive_simplify()
    test_requires_two_fixpoint_passes()
    test_three_level_lattice()
    test_cyclic_dependency_terminates()
    test_end_to_end_float32_runs()
    test_default_rules_used_and_not_merged()
    test_end_to_end_demoted_written_array_runs()
    test_boundary_cast_inserted_for_fusion()
    test_constant_type_default_leaves_literals_untouched()
    test_constant_type_casts_float_literals()
    test_constant_type_leaves_int_literals()
    test_constant_type_only_touches_python_tasklets()
    test_constant_type_end_to_end_float32_precision()
    test_narrower_constant_type_leaves_what_literals_flow_into()
    test_literal_only_transient_takes_constant_type()
    test_literal_only_transient_stays_double_without_constant_type()
    test_literal_symbols_stay_double_without_constant_type()
    test_symbols_end_to_end_float32()
    test_double_symbol_widens_the_tasklet_reading_it()
    test_nested_symbol_follows_its_mapping()
    test_interface_symbol_lowered_through_a_copy()
    test_interface_symbol_stays_double_without_constant_type()
    test_scalar_input_takes_constant_type()
    test_explicit_pin_beats_constant_type_for_scalars()
    test_written_and_unread_scalars_are_not_constants()
    test_heat3d_no_fp64_in_generated_code()
    test_end_to_end_demoted_written_array_runs()
    test_direct_copy_cast_inserted()
    test_direct_copy_cast_degenerate_dims()
    test_nested_uniform_pin_no_boundary_casts()
    test_nested_pin_propagates_through_boundary()
    test_nested_inout_connector()
    test_nested_mixed_precision_promotes()
    test_nested_two_levels()
    test_nested_constant_type_reaches_inner_tasklets()
    test_shared_nested_sdfg_rejected()
    test_narrowing_write_becomes_an_explicit_cast()
    test_widening_write_also_becomes_an_explicit_cast()
    test_mixed_operands_are_cast_to_the_join()
    test_narrowing_write_survives_gpu_vectorization()
    test_half_ternary_arms_are_cast()
    test_half_ternary_compiles_on_gpu()
    test_frontend_views_follow_viewed_array()
    test_write_through_view_into_pinned_array()
    test_reinterpreting_view_rejected()
    test_reference_rejected()
    test_storage_only_computes_at_the_original_type()
    test_storage_only_rounds_stores()
    test_storage_only_rejects_library_node_on_retyped_data()
    test_float16sr_widens_with_double()
    test_float16sr_end_to_end()
    test_mixed_storage_inputs_compute_in_fp64()
    print("All tests passed.")


def _halo_exchange_sdfg() -> dace.SDFG:
    """Pack A into a send buffer, Isend it, Irecv into a receive buffer, unpack into B (ICON's halo pattern)."""
    sdfg = dace.SDFG("halo_exchange")
    sdfg.add_array("A", [4], dace.float64)
    sdfg.add_array("B", [4], dace.float64)
    sdfg.add_array("send_buf", [4], dace.float64, transient=True)
    sdfg.add_array("recv_buf", [4], dace.float64, transient=True)
    for name in ("peer", "tag"):
        sdfg.add_scalar(name, dace.int32)
    sdfg.add_array("requests", [2], dace.dtypes.opaque("MPI_Request"), transient=True)
    state = sdfg.add_state("exchange")
    state.add_mapped_tasklet(
        "pack",
        {"i": "0:4"},
        {"a": dace.Memlet("A[i]")},
        "s = 2 * a",
        {"s": dace.Memlet("send_buf[i]")},
        external_edges=True,
    )
    send_buf = next(n for n in state.data_nodes() if n.data == "send_buf")
    send = Isend("send")
    recv = Irecv("recv")
    state.add_edge(send_buf, None, send, "_buffer", dace.Memlet("send_buf[0:4]"))
    for node, (dest, tag) in ((send, ("_dest", "_tag")), (recv, ("_src", "_tag"))):
        state.add_edge(state.add_read("peer"), None, node, dest, dace.Memlet("peer[0]"))
        state.add_edge(state.add_read("tag"), None, node, tag, dace.Memlet("tag[0]"))
    state.add_edge(send, "_request", state.add_write("requests"), None, dace.Memlet("requests[0]"))
    state.add_edge(recv, "_request", state.add_write("requests"), None, dace.Memlet("requests[1]"))
    recv_buf = state.add_write("recv_buf")
    state.add_edge(recv, "_buffer", recv_buf, None, dace.Memlet("recv_buf[0:4]"))
    unpack = sdfg.add_state_after(state, "unpack")
    unpack.add_mapped_tasklet(
        "unpack",
        {"i": "0:4"},
        {"r": dace.Memlet("recv_buf[i]")},
        "b = r",
        {"b": dace.Memlet("B[i]")},
        external_edges=True,
    )
    return sdfg


def test_receive_buffer_takes_the_type_of_the_matching_send() -> None:
    """A peer sends what its send buffer holds, so the receive buffer must hold the same type.

    The receive buffer has no producer in the dataflow graph (the Irecv writes it), so without merging it with
    the send buffer it kept float64 while the send buffer became float32: the generated code sent MPI_FLOAT and
    received MPI_DOUBLE (ICON solve_nh klon_fp32, ault job 940181).
    """
    sdfg = _halo_exchange_sdfg()
    change_and_propagate_fp_types(sdfg, {"A": dace.float32})
    assert sdfg.arrays["send_buf"].dtype == dace.float32
    assert sdfg.arrays["recv_buf"].dtype == dace.float32


# 1 + 2^-11 + 2^-40: float rounding drops the last bit and leaves a tie, so going through float gives 1.0.
_TWICE_ROUNDED = 1 + 2**-11 + 2**-40


def _mapped_scalar_copies(name: str, body: str, sum_into_s: bool) -> dace.SDFG:
    """A -> MapEntry -> t -> tasklet -> u -> MapExit -> B, or -> S[0] with a Sum."""
    sdfg = dace.SDFG(name)
    sdfg.add_array("A", [4], dace.float64)
    out = "S" if sum_into_s else "B"
    sdfg.add_array(out, [1 if sum_into_s else 4], dace.float64)
    for scalar in ("t", "u"):
        sdfg.add_scalar(scalar, dace.float64, transient=True)
    state = sdfg.add_state()
    entry, exit_ = state.add_map("m", {"i": "0:4"})
    t, u = state.add_access("t"), state.add_access("u")
    tasklet = state.add_tasklet("t", {"a"}, {"b"}, body)
    state.add_memlet_path(state.add_read("A"), entry, t, memlet=dace.Memlet("A[i]"))
    state.add_edge(t, None, tasklet, "a", dace.Memlet("t[0]"))
    state.add_edge(tasklet, "b", u, None, dace.Memlet("u[0]"))
    write = dace.Memlet("S[0]", wcr="lambda x, y: x + y") if sum_into_s else dace.Memlet("B[i]")
    state.add_memlet_path(u, exit_, state.add_write(out), memlet=write)
    return sdfg


def test_cast_at_a_map_exit_keeps_the_write_conflict_resolution() -> None:
    """Reproducer (never remove): the cast between scalar u and S dropped the Sum, so S held one element."""
    sdfg = _mapped_scalar_copies("map_exit_wcr", "b = a", sum_into_s=True)
    change_and_propagate_fp_types(sdfg, {"u": dace.float32, "S": dace.float64})
    sdfg.validate()
    S = np.zeros(1)
    sdfg(A=np.arange(1.0, 5.0), S=S)
    assert S[0] == 10.0


def test_pin_propagates_through_copies_at_map_boundaries() -> None:
    """Reproducer (never remove): t (fed by a MapEntry) and B (fed by u -> MapExit) counted as sources
    and stayed float64."""
    sdfg = _mapped_scalar_copies("map_boundary_copies", "b = a * a", sum_into_s=False)
    change_and_propagate_fp_types(sdfg, {"A": dace.float32})
    sdfg.validate()
    for name in ("t", "u", "fp_casted_B_float32"):
        assert sdfg.arrays[name].dtype == dace.float32, name
    assert sdfg.arrays["B"].dtype == dace.float64, "the interface keeps its type"
    A, B = np.array([1.1, 2.0, 3.0, 4.0]), np.zeros(4)
    sdfg(A=A, B=B)
    np.testing.assert_array_equal(B, (A.astype(np.float32) ** 2).astype(np.float64))


@pytest.mark.parametrize("param", ["i", "_i0"])
def test_cast_of_a_row_copied_inside_a_map_is_elementwise(param: str) -> None:
    """Reproducer (never remove): the copy A[i, 0:4] -> row got one scalar cast, so B held garbage. Its
    elementwise map over ``_i0`` then captured an outer ``_i0``."""
    sdfg = dace.SDFG("row_copy_in_map")
    sdfg.add_array("A", [3, 4], dace.float64)
    sdfg.add_array("B", [3, 4], dace.float64)
    sdfg.add_transient("row", [4], dace.float64)
    state = sdfg.add_state()
    entry, exit_ = state.add_map("m", {param: "0:3"})
    row = state.add_access("row")
    state.add_memlet_path(state.add_read("A"), entry, row, memlet=dace.Memlet(f"A[{param}, 0:4]"))
    state.add_memlet_path(row, exit_, state.add_write("B"), memlet=dace.Memlet(f"B[{param}, 0:4]"))
    change_and_propagate_fp_types(
        sdfg, {"A": dace.float64, "row": dace.float32, "B": dace.float64}
    )
    sdfg.validate()
    A, B = np.arange(12.0).reshape(3, 4) * 1.1, np.zeros((3, 4))
    sdfg(A=A, B=B)
    np.testing.assert_array_equal(B, A.astype(np.float32).astype(np.float64))


def test_conditional_accumulation_adds_only_the_values_written() -> None:
    """Reproducer (never remove): the cast after a dynamic Sum write also ran when the condition was
    false and added an uninitialized or stale value."""
    sdfg = dace.SDFG("conditional_sum")
    sdfg.add_array("A", [4], dace.float64)
    sdfg.add_array("S", [1], dace.float64)
    sdfg.add_state().add_mapped_tasklet(
        "t",
        {"i": "0:4"},
        {"a": dace.Memlet("A[i]")},
        "if a > 2.0:\n    b = a",
        {"b": dace.Memlet("S[0]", wcr="lambda x, y: x + y", dynamic=True)},
        external_edges=True,
    )
    change_and_propagate_fp_types(sdfg, {"A": dace.float64, "S": dace.float32})
    S = np.zeros(1)
    sdfg(A=np.array([5.0, 1.0, 1.0, 6.0]), S=S)
    assert S[0] == 11.0


def test_double_to_half_cast_rounds_once() -> None:
    """Reproducer (never remove): ``dace.float16(_in)`` rounded double -> float -> half and stored 1.0."""
    sdfg = _doubling_maps(["A", "B"])
    change_and_propagate_fp_types(sdfg, {"A": dace.float64, "B": dace.float16})
    B = np.zeros(8)
    sdfg(A=np.full(8, _TWICE_ROUNDED / 2), B=B)
    np.testing.assert_array_equal(B, np.float64(np.float16(_TWICE_ROUNDED)))


def test_half_literal_rounds_once() -> None:
    """Reproducer (never remove): the literal in ``dace.float16(<literal>)`` was rounded to float first."""
    sdfg = _literal_flow_sdfg(f"y = {_TWICE_ROUNDED!r}", with_input=False)
    change_and_propagate_fp_types(sdfg, {}, constant_type=dace.float16)
    literals = [
        n.code.as_string
        for n, _ in sdfg.all_nodes_recursive()
        if isinstance(n, nodes.Tasklet) and "1.0009765625)" in n.code.as_string
    ]
    assert literals, "the literal has to sit on the half grid already"


@pytest.mark.gpu
def test_double_to_half_cast_rounds_once_on_gpu() -> None:
    """Reproducer (never remove): ``dace::half`` does not exist in CUDA code, so the cast did not compile."""
    sdfg = _doubling_maps(["A", "B", "C"], n=512)
    change_and_propagate_fp_types(sdfg, {"B": dace.float16})
    apply_target(sdfg, "gpu", gpu_block_size=(256, 1, 1))
    C = np.zeros(512)
    sdfg(A=np.full(512, _TWICE_ROUNDED / 2), C=C)
    np.testing.assert_array_equal(C, 2 * np.float64(np.float16(_TWICE_ROUNDED)))


def _increment(state: dace.SDFGState) -> None:
    """``A[0] += 1`` in ``state``."""
    t = state.add_tasklet("t", {"x"}, {"y"}, "y = x + 1.0")
    state.add_edge(state.add_read("A"), None, t, "x", dace.Memlet("A[0]"))
    state.add_edge(t, "y", state.add_write("A"), None, dace.Memlet("A[0]"))


def _increment_sdfg(name: str) -> tuple[dace.SDFG, dace.SDFGState]:
    sdfg = dace.SDFG(name)
    sdfg.add_array("A", [1], dace.float64)
    sdfg.add_symbol("i", dace.int32)
    body = sdfg.add_state("body", is_start_block=True)
    _increment(body)
    return sdfg, body


@pytest.mark.parametrize("exit_edge", [True, False])
def test_interface_copies_run_once_around_a_loop(exit_edge: bool) -> None:
    """Reproducer (never remove): a loop back to the start state copied the argument in again, and a
    program that ends because no condition holds never copied it out."""
    sdfg, body = _increment_sdfg("loop_from_the_start")
    latch = sdfg.add_state("latch")
    sdfg.add_edge(body, latch, dace.InterstateEdge(assignments={"i": "i + 1"}))
    sdfg.add_edge(latch, body, dace.InterstateEdge("i < 3"))
    if exit_edge:
        sdfg.add_edge(latch, sdfg.add_state("end"), dace.InterstateEdge("i >= 3"))
    change_and_propagate_fp_types(sdfg, {"A": dace.float32})
    # One edge into the exit state is added, and only where the conditions do not cover every case
    assert sdfg.out_degree(latch) == 2
    A = np.zeros(1)
    sdfg(A=A, i=0)
    assert A[0] == 3.0


def test_interface_symbols_are_lowered_once_before_a_loop() -> None:
    """Reproducer (never remove): a loop back to the start state reset the lowered symbol to its argument."""
    sdfg = dace.SDFG("symbol_loop")
    sdfg.add_array("B", [1], dace.float64)
    sdfg.add_symbol("x", dace.float64)
    sdfg.add_symbol("i", dace.int32)
    body, end = sdfg.add_state("body", is_start_block=True), sdfg.add_state("end")
    sdfg.add_edge(body, body, dace.InterstateEdge("i < 3", {"x": "x + 1.0", "i": "i + 1"}))
    sdfg.add_edge(body, end, dace.InterstateEdge("i >= 3"))
    t = end.add_tasklet("t", {}, {"y"}, "y = x")
    end.add_edge(t, "y", end.add_write("B"), None, dace.Memlet("B[0]"))
    change_and_propagate_fp_types(sdfg, {}, constant_type=dace.float32)
    B = np.zeros(1)
    sdfg(B=B, x=1.0, i=0)
    assert B[0] == 4.0


@pytest.mark.parametrize("k", [0, 1])
def test_outputs_are_copied_out_before_a_return(k: int) -> None:
    """Reproducer (never remove): a program left through a ReturnBlock never wrote its outputs back."""
    sdfg, body = _increment_sdfg("early_return")
    sdfg.add_symbol("k", dace.int32)
    choice = ConditionalBlock("choice")
    sdfg.add_node(choice)
    branch = ControlFlowRegion("branch", sdfg=sdfg)
    branch.add_node(ReturnBlock("leave"), is_start_block=True)
    choice.add_branch(CodeBlock("k > 0"), branch)
    sdfg.add_edge(body, choice, dace.InterstateEdge())
    last = sdfg.add_state("last")
    _increment(last)
    sdfg.add_edge(choice, last, dace.InterstateEdge())
    change_and_propagate_fp_types(sdfg, {"A": dace.float32})
    A = np.zeros(1)
    sdfg(A=A, k=k, i=0)
    assert A[0] == 2.0 - k


def test_states_of_an_unstructured_loop_are_lowered() -> None:
    """Reproducer (never remove): the topological order skipped a block whose back-edge source was unvisited,
    so its tasklets computed at the storage type."""
    sdfg = dace.SDFG("unstructured_loop")
    sdfg.add_array("A", [1], dace.float64)
    sdfg.add_array("B", [1], dace.float64)
    sdfg.add_symbol("i", dace.int32)
    init, body, latch, end = (sdfg.add_state(name) for name in ("init", "body", "latch", "end"))
    t = body.add_tasklet("t", {"x"}, {"y"}, "y = x * x")
    body.add_edge(body.add_read("A"), None, t, "x", dace.Memlet("A[0]"))
    body.add_edge(t, "y", body.add_write("B"), None, dace.Memlet("B[0]"))
    sdfg.add_edge(init, body, dace.InterstateEdge())
    sdfg.add_edge(body, latch, dace.InterstateEdge(assignments={"i": "i + 1"}))
    sdfg.add_edge(latch, body, dace.InterstateEdge("i < 3"))
    sdfg.add_edge(latch, end, dace.InterstateEdge("i >= 3"))
    change_and_propagate_fp_types(sdfg, {"A": dace.float32}, storage_only=True)
    B = np.zeros(1)
    sdfg(A=np.array([1 + 1e-4]), B=B, i=0)
    assert B[0] == float(np.float32(1 + 1e-4)) ** 2


@pytest.mark.parametrize("nested", [False, True])
def test_half_symbol_rounds_once(nested: bool) -> None:
    """Reproducer (never remove): ``float16(<double>)`` on an interstate edge, or in the symbol mapping of a
    nested SDFG, went through float."""
    value = repr(_TWICE_ROUNDED)
    if nested:
        sdfg = _nested_symbol_sdfg(value)
    else:
        sdfg = dace.SDFG("half_symbol")
        sdfg.add_array("B", [1], dace.float64)
        first, second = sdfg.add_state(), sdfg.add_state()
        sdfg.add_edge(first, second, dace.InterstateEdge(assignments={"c": value}))
        t = second.add_tasklet("t", {}, {"y"}, "y = c")
        second.add_edge(t, "y", second.add_write("B"), None, dace.Memlet("B[0]"))
    change_and_propagate_fp_types(sdfg, {}, constant_type=dace.float16)
    B = np.zeros(1)
    sdfg(B=B, **({"A": np.ones(1), "alpha": 1.0} if nested else {}))
    assert B[0] == np.float16(_TWICE_ROUNDED)


@pytest.mark.parametrize("store", ["conditional", "augmented", "pointer"])
def test_half_store_of_a_tasklet_that_keeps_its_connector_rounds_once(store: str) -> None:
    """Reproducer (never remove): a conditional write and a write through a pointer get no cast tasklet, and
    their assignment converted double -> float -> half."""
    sdfg = dace.SDFG(f"half_store_{store}")
    sdfg.add_array("A", [4], dace.float64)
    sdfg.add_array("B", [4], dace.float64)
    state = sdfg.add_state()
    if store == "conditional":
        state.add_mapped_tasklet(
            "t",
            {"i": "0:4"},
            {"a": dace.Memlet("A[i]")},
            "if a > 0.0:\n    b = 2.0 * a",
            {"b": dace.Memlet("B[i]", dynamic=True)},
            external_edges=True,
        )
    else:
        code = "b[0] = 0.0\nb[0] += 2.0 * a[0]" if store == "augmented" else "b[0] = 2.0 * a[0]"
        t = state.add_tasklet("t", {"a"}, {"b"}, code)
        state.add_edge(state.add_read("A"), None, t, "a", dace.Memlet("A[0:4]"))
        state.add_edge(t, "b", state.add_write("B"), None, dace.Memlet("B[0:4]"))
    change_and_propagate_fp_types(sdfg, {"A": dace.float64, "B": dace.float16})
    B = np.zeros(4)
    sdfg(A=np.array([_TWICE_ROUNDED / 2, -1.0, -1.0, -1.0]), B=B)
    np.testing.assert_array_equal(B, [np.float16(_TWICE_ROUNDED), 0, 0, 0])
