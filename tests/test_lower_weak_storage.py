# Copyright 2026 ETH Zurich and the FP-Arena authors. All rights reserved.
"""Placement, numerics and rejections of the weak-storage lowering."""

from typing import cast

import dace
import numpy as np
import pytest
from dace.libraries.standard import Reduce
from dace.sdfg import nodes

from fp_arena.transformations import lower_weak_storage

N = 8

# DaCe passes type classes where its signatures annotate typeclass instances.
FP16 = cast(dace.dtypes.typeclass, dace.float16)
FP32 = cast(dace.dtypes.typeclass, dace.float32)
FP64 = cast(dace.dtypes.typeclass, dace.float64)


# All cast tasklets of a state.
def _casts(state) -> list[nodes.Tasklet]:
    return [
        node
        for node in state.nodes()
        if isinstance(node, nodes.Tasklet) and node.label.startswith("cast_")
    ]


# All nodes reachable from *start* following outgoing edges.
def _reachable(state, start) -> set:
    seen = set()
    stack = [start]
    while stack:
        current = stack.pop()
        for edge in state.out_edges(current):
            if edge.dst not in seen:
                seen.add(edge.dst)
                stack.append(edge.dst)
    return seen


# Asserts *node* sits inside the map: dominated by *entry*, dominating *exit*.
def _assert_inside_map(state, entry, node, exit_) -> None:
    assert state.scope_dict()[node] is entry
    assert node in _reachable(state, entry)
    assert exit_ in _reachable(state, node)


# A mapped ``c = a * b`` over A, B -> C with the given descriptor types.
def _mapped_mul(name: str, input_type, output_type):
    sdfg = dace.SDFG(name)
    sdfg.add_array("A", [N], input_type)
    sdfg.add_array("B", [N], input_type)
    sdfg.add_array("C", [N], output_type)
    state = sdfg.add_state("s")
    tasklet, entry, exit_ = state.add_mapped_tasklet(
        "mul",
        {"i": f"0:{N}"},
        {"a": dace.Memlet("A[i]"), "b": dace.Memlet("B[i]")},
        "c = a * b",
        {"c": dace.Memlet("C[i]")},
        external_edges=True,
    )
    return sdfg, state, tasklet, entry, exit_


# Compiles and runs *sdfg*, returning the arrays it filled.
def _run(sdfg: dace.SDFG, **arrays) -> None:
    sdfg.validate()
    sdfg(**arrays)


# ---------------------------------------------------------------------------
# Placement
# ---------------------------------------------------------------------------


def test_read_casts_are_inside_the_map():
    sdfg, state, _, entry, exit_ = _mapped_mul("lower_weak_place_read", FP16, FP64)
    lower_weak_storage(
        sdfg,
        {"A": FP16, "B": FP16},
        {"A": FP64, "B": FP64},
    )
    casts = _casts(state)
    assert len(casts) == 2
    for cast_tasklet in casts:
        _assert_inside_map(state, entry, cast_tasklet, exit_)


def test_write_cast_is_inside_the_map():
    sdfg, state, _, entry, exit_ = _mapped_mul("lower_weak_place_write", FP64, FP16)
    lower_weak_storage(sdfg, {"C": FP16}, {"C": FP64})
    casts = _casts(state)
    assert len(casts) == 1
    _assert_inside_map(state, entry, casts[0], exit_)


def test_cast_lands_in_the_innermost_map():
    sdfg = dace.SDFG("lower_weak_place_nested")
    sdfg.add_array("A", [N], FP16)
    sdfg.add_array("C", [N], FP64)
    state = sdfg.add_state("s")
    outer, outer_exit = state.add_map("outer", {"i": f"0:{N}"})
    inner, inner_exit = state.add_map("inner", {"j": "0:1"})
    tasklet = state.add_tasklet("t", {"a"}, {"c"}, "c = a * 2.0")
    for entry, exit_ in ((outer, outer_exit), (inner, inner_exit)):
        entry.add_in_connector("IN_A")
        entry.add_out_connector("OUT_A")
        exit_.add_in_connector("IN_C")
        exit_.add_out_connector("OUT_C")
    state.add_edge(state.add_read("A"), None, outer, "IN_A", dace.Memlet(f"A[0:{N}]"))
    state.add_edge(outer, "OUT_A", inner, "IN_A", dace.Memlet("A[i]"))
    state.add_edge(inner, "OUT_A", tasklet, "a", dace.Memlet("A[i]"))
    state.add_edge(tasklet, "c", inner_exit, "IN_C", dace.Memlet("C[i]"))
    state.add_edge(inner_exit, "OUT_C", outer_exit, "IN_C", dace.Memlet("C[i]"))
    state.add_edge(
        outer_exit, "OUT_C", state.add_write("C"), None, dace.Memlet(f"C[0:{N}]")
    )

    lower_weak_storage(sdfg, {"A": FP16}, {"A": FP64})

    casts = _casts(state)
    assert len(casts) == 1
    assert state.scope_dict()[casts[0]] is inner


def test_strong_edges_get_no_cast():
    sdfg, state, _, _, _ = _mapped_mul("lower_weak_place_strong", FP64, FP64)
    nodes_before = len(state.nodes())
    edges_before = len(state.edges())
    lower_weak_storage(sdfg, {})
    assert len(state.nodes()) == nodes_before
    assert len(state.edges()) == edges_before
    assert not _casts(state)


def test_weak_to_weak_copy_gets_no_cast():
    sdfg = dace.SDFG("lower_weak_place_copy_weak")
    sdfg.add_array("A", [N], FP16)
    sdfg.add_array("B", [N], FP16)
    state = sdfg.add_state("s")
    state.add_edge(
        state.add_read("A"), None, state.add_write("B"), None, dace.Memlet(f"A[0:{N}]")
    )
    lower_weak_storage(sdfg, {"A": FP16, "B": FP16})
    assert not _casts(state)


# ---------------------------------------------------------------------------
# Numerics
# ---------------------------------------------------------------------------


def test_fp16_stored_inputs_multiply_in_fp64():
    sdfg, _, _, _, _ = _mapped_mul("lower_weak_num_mul", FP16, FP64)
    lower_weak_storage(
        sdfg,
        {"A": FP16, "B": FP16},
        {"A": FP64, "B": FP64},
    )
    rng = np.random.default_rng(0)
    a = rng.standard_normal(N).astype(np.float16)
    b = rng.standard_normal(N).astype(np.float16)
    c = np.zeros(N, dtype=np.float64)
    _run(sdfg, A=a, B=b, C=c)
    np.testing.assert_array_equal(c, a.astype(np.float64) * b.astype(np.float64))


def test_weak_output_rounds_on_store():
    sdfg = dace.SDFG("lower_weak_num_store")
    sdfg.add_array("A", [N], FP64)
    sdfg.add_array("C", [N], FP16)
    state = sdfg.add_state("s")
    state.add_mapped_tasklet(
        "scale",
        {"i": f"0:{N}"},
        {"a": dace.Memlet("A[i]")},
        "c = a * 1.7 + 0.01",
        {"c": dace.Memlet("C[i]")},
        external_edges=True,
    )
    lower_weak_storage(sdfg, {"C": FP16}, {"C": FP64})
    rng = np.random.default_rng(1)
    a = rng.standard_normal(N)
    c = np.zeros(N, dtype=np.float16)
    _run(sdfg, A=a, C=c)
    np.testing.assert_array_equal(c, (a * 1.7 + 0.01).astype(np.float16))


def test_weak_to_strong_copy_upcasts():
    sdfg = dace.SDFG("lower_weak_num_copy_up")
    sdfg.add_array("A", [N], FP16)
    sdfg.add_array("B", [N], FP64)
    state = sdfg.add_state("s")
    state.add_edge(
        state.add_read("A"), None, state.add_write("B"), None, dace.Memlet(f"A[0:{N}]")
    )
    lower_weak_storage(sdfg, {"A": FP16})
    rng = np.random.default_rng(2)
    a = rng.standard_normal(N).astype(np.float16)
    b = np.zeros(N, dtype=np.float64)
    _run(sdfg, A=a, B=b)
    np.testing.assert_array_equal(b, a.astype(np.float64))


def test_strong_to_weak_copy_rounds():
    sdfg = dace.SDFG("lower_weak_num_copy_down")
    sdfg.add_array("A", [N], FP64)
    sdfg.add_array("B", [N], FP16)
    state = sdfg.add_state("s")
    state.add_edge(
        state.add_read("A"), None, state.add_write("B"), None, dace.Memlet(f"A[0:{N}]")
    )
    lower_weak_storage(sdfg, {"B": FP16})
    rng = np.random.default_rng(3)
    a = rng.standard_normal(N)
    b = np.zeros(N, dtype=np.float16)
    _run(sdfg, A=a, B=b)
    np.testing.assert_array_equal(b, a.astype(np.float16))


def test_offset_copy_uses_both_subsets():
    sdfg = dace.SDFG("lower_weak_num_offset")
    sdfg.add_array("A", [N], FP16)
    sdfg.add_array("B", [N], FP64)
    state = sdfg.add_state("s")
    state.add_edge(
        state.add_read("A"),
        None,
        state.add_write("B"),
        None,
        dace.Memlet(f"A[2:{N}]", other_subset=f"0:{N - 2}"),
    )
    lower_weak_storage(sdfg, {"A": FP16})
    a = np.arange(N, dtype=np.float16)
    b = np.zeros(N, dtype=np.float64)
    _run(sdfg, A=a, B=b)
    expected = np.zeros(N, dtype=np.float64)
    expected[: N - 2] = a[2:].astype(np.float64)
    np.testing.assert_array_equal(b, expected)


def test_mixed_weak_widths():
    sdfg = dace.SDFG("lower_weak_num_mixed")
    sdfg.add_array("A", [N], FP16)
    sdfg.add_array("B", [N], FP32)
    sdfg.add_array("C", [N], FP32)
    state = sdfg.add_state("s")
    state.add_mapped_tasklet(
        "mul",
        {"i": f"0:{N}"},
        {"a": dace.Memlet("A[i]"), "b": dace.Memlet("B[i]")},
        "c = a * b",
        {"c": dace.Memlet("C[i]")},
        external_edges=True,
    )
    lower_weak_storage(
        sdfg,
        {"A": FP16, "B": FP32, "C": FP32},
        {"A": FP64, "B": FP64, "C": FP64},
    )
    rng = np.random.default_rng(4)
    a = rng.standard_normal(N).astype(np.float16)
    b = rng.standard_normal(N).astype(np.float32)
    c = np.zeros(N, dtype=np.float32)
    _run(sdfg, A=a, B=b, C=c)
    np.testing.assert_array_equal(
        c, (a.astype(np.float64) * b.astype(np.float64)).astype(np.float32)
    )


def test_weak_descriptor_becomes_base_type():
    sdfg = dace.SDFG("lower_weak_num_desc")
    sdfg.add_array("A", [N], FP16)
    sdfg.add_array("B", [N], FP64)
    state = sdfg.add_state("s")
    state.add_edge(
        state.add_read("A"), None, state.add_write("B"), None, dace.Memlet(f"A[0:{N}]")
    )
    lower_weak_storage(sdfg, {"A": FP16})
    assert sdfg.arrays["A"].dtype == FP16


# ---------------------------------------------------------------------------
# Rejections
# ---------------------------------------------------------------------------


def test_rejects_library_node():
    sdfg = dace.SDFG("lower_weak_rej_lib")
    sdfg.add_array("A", [N], FP16)
    sdfg.add_array("B", [1], FP64)
    state = sdfg.add_state("s")
    reduce = Reduce("reduce", wcr="lambda x, y: x + y", axes=[0])
    state.add_node(reduce)
    state.add_edge(state.add_read("A"), None, reduce, "in_0", dace.Memlet(f"A[0:{N}]"))
    state.add_edge(reduce, "out", state.add_write("B"), None, dace.Memlet("B[0]"))
    with pytest.raises(NotImplementedError, match="library node"):
        lower_weak_storage(sdfg, {"A": FP16})


def test_rejects_wcr():
    sdfg = dace.SDFG("lower_weak_rej_wcr")
    sdfg.add_array("A", [N], FP64)
    sdfg.add_array("B", [N], FP16)
    state = sdfg.add_state("s")
    tasklet = state.add_tasklet("acc", {"x"}, {"y"}, "y = x + 1")
    state.add_edge(state.add_read("A"), None, tasklet, "x", dace.Memlet("A[i]"))
    state.add_edge(
        tasklet,
        "y",
        state.add_write("B"),
        None,
        dace.Memlet("B[i]", wcr="lambda x, y: x + y"),
    )
    with pytest.raises(NotImplementedError, match="write-conflict"):
        lower_weak_storage(sdfg, {"B": FP16})


def test_rejects_dynamic_memlet():
    sdfg = dace.SDFG("lower_weak_rej_dyn")
    sdfg.add_array("A", [N], FP16)
    sdfg.add_array("B", [N], FP64)
    state = sdfg.add_state("s")
    tasklet = state.add_tasklet("t", {"x"}, {"y"}, "y = x")
    state.add_edge(
        state.add_read("A"), None, tasklet, "x", dace.Memlet("A[i]", dynamic=True)
    )
    state.add_edge(tasklet, "y", state.add_write("B"), None, dace.Memlet("B[i]"))
    with pytest.raises(NotImplementedError, match="dynamic"):
        lower_weak_storage(sdfg, {"A": FP16})


def test_rejects_same_edge_read_and_written():
    sdfg = dace.SDFG("lower_weak_rej_same")
    sdfg.add_array("A", [N], FP16)
    state = sdfg.add_state("s")
    state.add_edge(
        state.add_read("A"), None, state.add_access("A"), None, dace.Memlet(f"A[0:{N}]")
    )
    with pytest.raises(NotImplementedError, match="both read and written"):
        lower_weak_storage(sdfg, {"A": FP16})


def test_rejects_weak_view_of_strong_container():
    sdfg = dace.SDFG("lower_weak_rej_view")
    sdfg.add_array("A", [N], FP16)
    sdfg.add_view("V", [N], FP16)
    state = sdfg.add_state("s")
    state.add_edge(
        state.add_read("A"), None, state.add_access("V"), None, dace.Memlet(f"A[0:{N}]")
    )
    with pytest.raises(ValueError, match="weak View"):
        lower_weak_storage(sdfg, {"V": FP16})


def test_rejects_unknown_container():
    sdfg = dace.SDFG("lower_weak_rej_unknown")
    sdfg.add_array("A", [N], FP16)
    with pytest.raises(ValueError, match="not found"):
        lower_weak_storage(sdfg, {"Z": FP16})


def test_rejects_compute_type_without_storage():
    sdfg = dace.SDFG("lower_weak_rej_compute")
    sdfg.add_array("A", [N], FP16)
    with pytest.raises(ValueError, match="not a weak storage array"):
        lower_weak_storage(sdfg, {}, {"A": FP64})
