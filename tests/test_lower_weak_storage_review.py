# Copyright 2026 ETH Zurich and the FP-Arena authors. All rights reserved.
"""Cold-start adversarial review tests for ``lower_weak_storage``.

Derived from the design (``FP-ARENA-weak-storage-design.md``, section 2) and
the module's public docstrings, before reading the implementer's test suite.
"""

import dace
import networkx as nx
import numpy as np
import pytest
from dace.libraries.standard import CopyLibraryNode
from dace.sdfg import nodes

from fp_arena.transformations.lower_weak_storage import lower_weak_storage

F16 = dace.float16
F32 = dace.float32
F64 = dace.float64


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _casts(state):
    return [
        node for node in state.nodes() if isinstance(node, nodes.Tasklet) and node.label.startswith("cast")
    ]


def _only_cast(state):
    found = _casts(state)
    assert len(found) == 1, [cast.label for cast in found]
    return found[0]


def _assert_inside_map(state, node, entry, exit_node):
    """The cast must live in the map: dominated by the entry, dominating the exit."""
    graph = state.nx
    assert node in nx.descendants(graph, entry), f"{node} is not dominated by {entry}"
    assert exit_node in nx.descendants(graph, node), f"{node} does not dominate {exit_node}"


def _mapped_read_sdfg(depth=1, conn=F64, storage=F16, compute=F64):
    """A (weak) -> [depth nested maps] -> tasklet -> B (strong)."""
    sdfg = dace.SDFG(f"read_depth{depth}")
    sdfg.add_array("A", [4], storage)
    sdfg.add_array("B", [4], compute)
    state = sdfg.add_state("s")
    maps = []
    for level in range(depth):
        entry, exit_node = state.add_map(f"m{level}", {"i": "0:4"})
        entry.add_in_connector("IN_A")
        entry.add_out_connector("OUT_A")
        exit_node.add_in_connector("IN_B")
        exit_node.add_out_connector("OUT_B")
        maps.append((entry, exit_node))
    tasklet = state.add_tasklet("t", {"a"}, {"b"}, f"b = dace.{compute.to_string()}(a)")
    tasklet.in_connectors["a"] = conn
    tasklet.out_connectors["b"] = compute
    read = state.add_read("A")
    write = state.add_write("B")
    state.add_edge(read, None, maps[0][0], "IN_A", dace.Memlet("A[i]"))
    for level in range(depth - 1):
        state.add_edge(maps[level][0], "OUT_A", maps[level + 1][0], "IN_A", dace.Memlet("A[i]"))
        state.add_edge(maps[level + 1][1], "OUT_B", maps[level][1], "IN_B", dace.Memlet("B[i]"))
    state.add_edge(maps[-1][0], "OUT_A", tasklet, "a", dace.Memlet("A[i]"))
    state.add_edge(tasklet, "b", maps[-1][1], "IN_B", dace.Memlet("B[i]"))
    state.add_edge(maps[0][1], "OUT_B", write, None, dace.Memlet("B[i]"))
    return sdfg, state, maps, tasklet


def _mapped_write_sdfg(depth=1, conn=F64, storage=F16, compute=F64):
    """X (strong) -> [depth nested maps] -> tasklet -> B (weak)."""
    sdfg = dace.SDFG(f"write_depth{depth}")
    sdfg.add_array("X", [4], compute)
    sdfg.add_array("B", [4], storage)
    state = sdfg.add_state("s")
    maps = []
    for level in range(depth):
        entry, exit_node = state.add_map(f"m{level}", {"i": "0:4"})
        entry.add_in_connector("IN_X")
        entry.add_out_connector("OUT_X")
        exit_node.add_in_connector("IN_B")
        exit_node.add_out_connector("OUT_B")
        maps.append((entry, exit_node))
    tasklet = state.add_tasklet("t", {"x"}, {"b"}, f"b = dace.{compute.to_string()}(x)")
    tasklet.in_connectors["x"] = compute
    tasklet.out_connectors["b"] = conn
    read = state.add_read("X")
    write = state.add_write("B")
    state.add_edge(read, None, maps[0][0], "IN_X", dace.Memlet("X[i]"))
    for level in range(depth - 1):
        state.add_edge(maps[level][0], "OUT_X", maps[level + 1][0], "IN_X", dace.Memlet("X[i]"))
        state.add_edge(maps[level + 1][1], "OUT_B", maps[level][1], "IN_B", dace.Memlet("B[i]"))
    state.add_edge(maps[-1][0], "OUT_X", tasklet, "x", dace.Memlet("X[i]"))
    state.add_edge(tasklet, "b", maps[-1][1], "IN_B", dace.Memlet("B[i]"))
    state.add_edge(maps[0][1], "OUT_B", write, None, dace.Memlet("B[i]"))
    return sdfg, state, maps, tasklet


# ---------------------------------------------------------------------------
# Placement
# ---------------------------------------------------------------------------


def test_read_cast_inside_map():
    sdfg, state, maps, _ = _mapped_read_sdfg()
    lower_weak_storage(sdfg, {"A": F16})
    cast = _only_cast(state)
    _assert_inside_map(state, cast, *maps[0])
    assert cast.in_connectors["_in"] == F16
    assert cast.out_connectors["_out"] == F64
    assert sdfg.arrays["A"].dtype == F16
    sdfg.validate()


def test_write_cast_inside_map():
    sdfg, state, maps, _ = _mapped_write_sdfg()
    lower_weak_storage(sdfg, {"B": F16})
    cast = _only_cast(state)
    _assert_inside_map(state, cast, *maps[0])
    assert cast.in_connectors["_in"] == F64
    assert cast.out_connectors["_out"] == F16
    assert sdfg.arrays["B"].dtype == F16
    sdfg.validate()


def test_two_nested_maps_cast_in_innermost():
    sdfg, state, maps, _ = _mapped_read_sdfg(depth=2)
    lower_weak_storage(sdfg, {"A": F16})
    cast = _only_cast(state)
    _assert_inside_map(state, cast, *maps[1])
    assert state.scope_dict()[cast] is maps[1][0]
    sdfg.validate()


def test_three_nested_maps_cast_in_innermost():
    sdfg, state, maps, _ = _mapped_read_sdfg(depth=3)
    lower_weak_storage(sdfg, {"A": F16})
    cast = _only_cast(state)
    _assert_inside_map(state, cast, *maps[2])
    assert state.scope_dict()[cast] is maps[2][0]
    sdfg.validate()


def test_access_node_inside_outer_map_cast_in_inner_map():
    """The innermost-scope rule: the weak container node sits in the outer map."""
    sdfg = dace.SDFG("access_in_outer")
    sdfg.add_array("A", [4], F16)
    sdfg.add_array("B", [4], F64)
    state = sdfg.add_state("s")
    outer, outer_exit = state.add_map("outer", {"i": "0:4"})
    inner, inner_exit = state.add_map("inner", {"j": "0:4"})
    outer.add_out_connector("OUT_A")
    inner.add_in_connector("IN_A")
    inner.add_out_connector("OUT_A")
    inner_exit.add_in_connector("IN_B")
    outer_exit.add_in_connector("IN_B")
    outer_exit.add_out_connector("OUT_B")
    tasklet = state.add_tasklet("t", {"a"}, {"b"}, "b = dace.float64(a)")
    tasklet.in_connectors["a"] = F64
    tasklet.out_connectors["b"] = F64
    weak_node = state.add_read("A")
    write = state.add_write("B")
    state.add_edge(outer, "OUT_A", weak_node, None, dace.Memlet("A[i]"))
    state.add_edge(weak_node, None, inner, "IN_A", dace.Memlet("A[i]"))
    state.add_edge(inner, "OUT_A", tasklet, "a", dace.Memlet("A[i]"))
    state.add_edge(tasklet, "b", inner_exit, "IN_B", dace.Memlet("B[i]"))
    state.add_edge(inner_exit, "OUT_B", outer_exit, "IN_B", dace.Memlet("B[i]"))
    state.add_edge(outer_exit, "OUT_B", write, None, dace.Memlet("B[i]"))
    lower_weak_storage(sdfg, {"A": F16})
    cast = _only_cast(state)
    _assert_inside_map(state, cast, inner, inner_exit)
    assert state.scope_dict()[cast] is inner


def test_two_reads_of_same_weak_array_get_two_casts():
    sdfg = dace.SDFG("two_reads")
    sdfg.add_array("A", [4], F16)
    sdfg.add_array("B", [4], F64)
    sdfg.add_array("C", [4], F64)
    state = sdfg.add_state("s")
    entry, exit_node = state.add_map("m", {"i": "0:4"})
    entry.add_in_connector("IN_A")
    entry.add_out_connector("OUT_A")
    exit_node.add_in_connector("IN_B")
    exit_node.add_out_connector("OUT_B")
    exit_node.add_in_connector("IN_C")
    exit_node.add_out_connector("OUT_C")
    first = state.add_tasklet("t1", {"a"}, {"b"}, "b = a")
    first.in_connectors["a"] = F64
    first.out_connectors["b"] = F64
    second = state.add_tasklet("t2", {"a"}, {"c"}, "c = a")
    second.in_connectors["a"] = F64
    second.out_connectors["c"] = F64
    read = state.add_read("A")
    write_b = state.add_write("B")
    write_c = state.add_write("C")
    state.add_edge(read, None, entry, "IN_A", dace.Memlet("A[i]"))
    state.add_edge(entry, "OUT_A", first, "a", dace.Memlet("A[i]"))
    state.add_edge(entry, "OUT_A", second, "a", dace.Memlet("A[i]"))
    state.add_edge(first, "b", exit_node, "IN_B", dace.Memlet("B[i]"))
    state.add_edge(second, "c", exit_node, "IN_C", dace.Memlet("C[i]"))
    state.add_edge(exit_node, "OUT_B", write_b, None, dace.Memlet("B[i]"))
    state.add_edge(exit_node, "OUT_C", write_c, None, dace.Memlet("C[i]"))
    lower_weak_storage(sdfg, {"A": F16})
    found = _casts(state)
    assert len(found) == 2, [cast.label for cast in found]
    graph = state.nx
    for tasklet in (first, second):
        ancestors = nx.ancestors(graph, tasklet)
        assert sum(1 for cast in found if cast in ancestors) == 1


def test_strong_to_strong_copy_untouched():
    sdfg = dace.SDFG("strong_copy")
    sdfg.add_array("A", [4], F32)
    sdfg.add_array("B", [4], F64)
    state = sdfg.add_state("s")
    state.add_edge(state.add_read("A"), None, state.add_write("B"), None, dace.Memlet("A[0:4] -> B[0:4]"))
    before = state.number_of_nodes()
    lower_weak_storage(sdfg, {})
    assert _casts(state) == []
    assert state.number_of_nodes() == before


def test_weak_to_weak_copy_untouched_but_lowered():
    sdfg = dace.SDFG("weak_copy")
    sdfg.add_array("A", [4], F16)
    sdfg.add_array("B", [4], F16)
    state = sdfg.add_state("s")
    state.add_edge(state.add_read("A"), None, state.add_write("B"), None, dace.Memlet("A[0:4] -> B[0:4]"))
    lower_weak_storage(sdfg, {"A": F16, "B": F16})
    assert _casts(state) == []
    assert sdfg.arrays["A"].dtype == F16
    assert sdfg.arrays["B"].dtype == F16


def test_weak_tasklet_roundtrip_no_cast():
    sdfg = dace.SDFG("weak_roundtrip")
    sdfg.add_array("A", [4], F16)
    sdfg.add_array("B", [4], F16)
    state = sdfg.add_state("s")
    tasklet, _, _ = state.add_mapped_tasklet(
        "t",
        {"i": "0:4"},
        {"a": dace.Memlet("A[i]")},
        "b = a",
        {"b": dace.Memlet("B[i]")},
        external_edges=True,
    )
    tasklet.in_connectors["a"] = F16
    tasklet.out_connectors["b"] = F16
    lower_weak_storage(sdfg, {"A": F16, "B": F16})
    assert _casts(state) == []


# ---------------------------------------------------------------------------
# Direction
# ---------------------------------------------------------------------------


def test_read_upcasts_to_connector_type():
    sdfg, state, _, tasklet = _mapped_read_sdfg(conn=F64)
    lower_weak_storage(sdfg, {"A": F16})
    cast = _only_cast(state)
    assert cast.in_connectors["_in"] == F16
    assert cast.out_connectors["_out"] == F64
    assert tasklet.in_connectors["a"] == F64


def test_read_upcasts_to_compute_type_and_updates_connector():
    sdfg, state, _, tasklet = _mapped_read_sdfg(conn=F16, compute=F64)
    lower_weak_storage(sdfg, {"A": F16}, {"A": F64})
    cast = _only_cast(state)
    assert cast.in_connectors["_in"] == F16
    assert cast.out_connectors["_out"] == F64
    assert tasklet.in_connectors["a"] == F64


def test_read_uses_join_of_other_inputs():
    sdfg = dace.SDFG("join_inputs")
    sdfg.add_array("A", [4], F16)
    sdfg.add_array("S", [4], F32)
    sdfg.add_array("C", [4], F32)
    state = sdfg.add_state("s")
    tasklet, _, _ = state.add_mapped_tasklet(
        "t",
        {"i": "0:4"},
        {"a": dace.Memlet("A[i]"), "s": dace.Memlet("S[i]")},
        "c = a + s",
        {"c": dace.Memlet("C[i]")},
        external_edges=True,
    )
    tasklet.in_connectors["a"] = F16
    tasklet.in_connectors["s"] = F32
    tasklet.out_connectors["c"] = F32
    lower_weak_storage(sdfg, {"A": F16})
    cast = _only_cast(state)
    assert cast.in_connectors["_in"] == F16
    assert cast.out_connectors["_out"] == F32
    assert tasklet.in_connectors["a"] == F32


def test_write_downcasts_to_storage():
    sdfg, state, _, tasklet = _mapped_write_sdfg(conn=F64)
    lower_weak_storage(sdfg, {"B": F16})
    cast = _only_cast(state)
    assert cast.in_connectors["_in"] == F64
    assert cast.out_connectors["_out"] == F16
    assert tasklet.out_connectors["b"] == F64


def test_copy_upcast_inserts_cast_map():
    sdfg = dace.SDFG("copy_up")
    sdfg.add_array("A", [4], F16)
    sdfg.add_array("B", [4], F64)
    state = sdfg.add_state("s")
    state.add_edge(state.add_read("A"), None, state.add_write("B"), None, dace.Memlet("A[0:4] -> B[0:4]"))
    lower_weak_storage(sdfg, {"A": F16})
    cast = _only_cast(state)
    assert cast.in_connectors["_in"] == F16
    assert cast.out_connectors["_out"] == F64
    entry = next(n for n in state.nodes() if isinstance(n, nodes.MapEntry))
    exit_node = next(n for n in state.nodes() if isinstance(n, nodes.MapExit))
    _assert_inside_map(state, cast, entry, exit_node)
    sdfg.validate()


def test_copy_downcast_inserts_cast_map():
    sdfg = dace.SDFG("copy_down")
    sdfg.add_array("A", [4], F64)
    sdfg.add_array("B", [4], F16)
    state = sdfg.add_state("s")
    state.add_edge(state.add_read("A"), None, state.add_write("B"), None, dace.Memlet("A[0:4] -> B[0:4]"))
    lower_weak_storage(sdfg, {"B": F16})
    cast = _only_cast(state)
    assert cast.in_connectors["_in"] == F64
    assert cast.out_connectors["_out"] == F16
    sdfg.validate()


def test_copy_upcast_offset_subsets_numeric():
    sdfg = dace.SDFG("copy_up_offset")
    sdfg.add_array("A", [8], F16)
    sdfg.add_array("B", [8], F64)
    state = sdfg.add_state("s")
    state.add_edge(state.add_read("A"), None, state.add_write("B"), None, dace.Memlet("A[2:6] -> B[1:5]"))
    lower_weak_storage(sdfg, {"A": F16})
    sdfg.validate()
    compiled = sdfg.compile()
    values = np.array([0.5, -1.25, 2.0, 3.5, -4.0, 0.125, 7.0, -0.75], dtype=np.float16)
    out = np.zeros(8, dtype=np.float64)
    compiled(A=values, B=out)
    expected = np.zeros(8, dtype=np.float64)
    expected[1:5] = values[2:6].astype(np.float64)
    np.testing.assert_array_equal(out, expected)


def test_copy_downcast_offset_subsets_numeric():
    sdfg = dace.SDFG("copy_down_offset")
    sdfg.add_array("A", [8], F64)
    sdfg.add_array("B", [8], F16)
    state = sdfg.add_state("s")
    state.add_edge(state.add_read("A"), None, state.add_write("B"), None, dace.Memlet("A[2:6] -> B[1:5]"))
    lower_weak_storage(sdfg, {"B": F16})
    sdfg.validate()
    compiled = sdfg.compile()
    values = np.array([0.1, -1.3, 2.7, 3.14159, -4.0, 0.333, 7.0, -0.75], dtype=np.float64)
    out = np.zeros(8, dtype=np.float16)
    compiled(A=values, B=out)
    expected = np.zeros(8, dtype=np.float16)
    expected[1:5] = values[2:6].astype(np.float16)
    np.testing.assert_array_equal(out, expected)


# ---------------------------------------------------------------------------
# Numerics
# ---------------------------------------------------------------------------


def test_fp16_storage_fp64_compute_product():
    sdfg = dace.SDFG("f16_store_f64_compute")
    sdfg.add_array("A", [4], F16)
    sdfg.add_array("B", [4], F16)
    sdfg.add_array("C", [4], F64)
    state = sdfg.add_state("s")
    tasklet, _, _ = state.add_mapped_tasklet(
        "mul",
        {"i": "0:4"},
        {"a": dace.Memlet("A[i]"), "b": dace.Memlet("B[i]")},
        "c = a * b",
        {"c": dace.Memlet("C[i]")},
        external_edges=True,
    )
    tasklet.in_connectors["a"] = F16
    tasklet.in_connectors["b"] = F16
    tasklet.out_connectors["c"] = F64
    lower_weak_storage(sdfg, {"A": F16, "B": F16}, {"A": F64, "B": F64})
    assert len(_casts(state)) == 2
    compiled = sdfg.compile()
    a = np.array([1.0009765625, 300.0, -2.5, 0.333251953125], dtype=np.float16)
    b = np.array([1.0009765625, 300.0, 4.0, 3.0], dtype=np.float16)
    c = np.zeros(4, dtype=np.float64)
    compiled(A=a, B=b, C=c)
    np.testing.assert_array_equal(c, a.astype(np.float64) * b.astype(np.float64))


def test_weak_input_does_not_narrow():
    sdfg = dace.SDFG("no_narrow")
    sdfg.add_array("A", [4], F16)
    sdfg.add_array("C", [4], F64)
    state = sdfg.add_state("s")
    tasklet, _, _ = state.add_mapped_tasklet(
        "square",
        {"i": "0:4"},
        {"a": dace.Memlet("A[i]")},
        "c = a * a",
        {"c": dace.Memlet("C[i]")},
        external_edges=True,
    )
    tasklet.in_connectors["a"] = F16
    tasklet.out_connectors["c"] = F64
    lower_weak_storage(sdfg, {"A": F16}, {"A": F64})
    compiled = sdfg.compile()
    a = np.array([1.0009765625, 300.0, 0.5, -2.5], dtype=np.float16)
    c = np.zeros(4, dtype=np.float64)
    compiled(A=a, C=c)
    np.testing.assert_array_equal(c, a.astype(np.float64) ** 2)


def test_mixed_weak_inputs_do_not_narrow_the_wider_one():
    """A wide weak input must not be downcast to a narrower weak sibling's width."""
    sdfg = dace.SDFG("mixed_weak_inputs")
    sdfg.add_array("A", [4], F32)  # wide weak, first in sorted edge order
    sdfg.add_array("B", [4], F16)  # narrow weak
    sdfg.add_array("C", [4], F32)
    state = sdfg.add_state("s")
    tasklet, _, _ = state.add_mapped_tasklet(
        "add",
        {"i": "0:4"},
        {"a": dace.Memlet("A[i]"), "b": dace.Memlet("B[i]")},
        "c = a + b",
        {"c": dace.Memlet("C[i]")},
        external_edges=True,
    )
    tasklet.in_connectors["a"] = F32
    tasklet.in_connectors["b"] = F16
    tasklet.out_connectors["c"] = F32
    lower_weak_storage(sdfg, {"A": F32, "B": F16})
    assert tasklet.in_connectors["a"] == F32
    compiled = sdfg.compile()
    a = np.array([1.0009765625 + 0.00048828125, 0.5, 3.0, -2.0], dtype=np.float32)
    b = np.array([1.0, 1.0, 1.0, 1.0], dtype=np.float16)
    c = np.zeros(4, dtype=np.float32)
    compiled(A=a, B=b, C=c)
    np.testing.assert_array_equal(c, (a.astype(np.float64) + b.astype(np.float64)).astype(np.float32))


def test_mixed_weak_outputs_do_not_narrow_the_wider_one():
    """A wide weak output must not be downcast to a narrower weak sibling's width."""
    sdfg = dace.SDFG("mixed_weak_outputs")
    sdfg.add_array("X", [4], F16)
    sdfg.add_array("A", [4], F32)  # wide weak, first in sorted edge order
    sdfg.add_array("B", [4], F16)  # narrow weak
    state = sdfg.add_state("s")
    entry, exit_node = state.add_map("m", {"i": "0:4"})
    entry.add_in_connector("IN_X")
    entry.add_out_connector("OUT_X")
    for name in ("A", "B"):
        exit_node.add_in_connector(f"IN_{name}")
        exit_node.add_out_connector(f"OUT_{name}")
    tasklet = state.add_tasklet("t", {"x": F16}, {"a": F32, "b": F16}, "a = x * 1.5; b = x")
    state.add_edge(state.add_read("X"), None, entry, "IN_X", dace.Memlet("X[i]"))
    state.add_edge(entry, "OUT_X", tasklet, "x", dace.Memlet("X[i]"))
    state.add_edge(tasklet, "a", exit_node, "IN_A", dace.Memlet("A[i]"))
    state.add_edge(tasklet, "b", exit_node, "IN_B", dace.Memlet("B[i]"))
    state.add_edge(exit_node, "OUT_A", state.add_write("A"), None, dace.Memlet("A[i]"))
    state.add_edge(exit_node, "OUT_B", state.add_write("B"), None, dace.Memlet("B[i]"))
    lower_weak_storage(sdfg, {"A": F32, "B": F16})
    assert tasklet.out_connectors["a"] == F32
    compiled = sdfg.compile()
    x = np.array([1.0009765625, 3.0, 5.0, 7.0], dtype=np.float16)
    a = np.zeros(4, dtype=np.float32)
    b = np.zeros(4, dtype=np.float16)
    compiled(X=x, A=a, B=b)
    np.testing.assert_array_equal(a, (x.astype(np.float64) * 1.5).astype(np.float32))


def test_weak_output_rounds_on_store():
    sdfg = dace.SDFG("weak_store")
    sdfg.add_array("X", [4], F64)
    sdfg.add_array("B", [4], F16)
    state = sdfg.add_state("s")
    tasklet, _, _ = state.add_mapped_tasklet(
        "store",
        {"i": "0:4"},
        {"x": dace.Memlet("X[i]")},
        "b = x",
        {"b": dace.Memlet("B[i]")},
        external_edges=True,
    )
    tasklet.in_connectors["x"] = F64
    tasklet.out_connectors["b"] = F64
    lower_weak_storage(sdfg, {"B": F16})
    compiled = sdfg.compile()
    x = np.array([0.1, 1.0 + 2**-11, 1000.0, -3.14159], dtype=np.float64)
    b = np.zeros(4, dtype=np.float16)
    compiled(X=x, B=b)
    np.testing.assert_array_equal(b, x.astype(np.float16))


def test_write_connector_widened_to_compute_type():
    """The producer connector must carry the value the store rounds, not the storage type."""
    sdfg = dace.SDFG("wide_write")
    sdfg.add_array("X", [4], F64)
    sdfg.add_array("C", [4], F16)
    state = sdfg.add_state("s")
    entry, exit_node = state.add_map("m", {"i": "0:4"})
    entry.add_in_connector("IN_X")
    entry.add_out_connector("OUT_X")
    exit_node.add_in_connector("IN_C")
    exit_node.add_out_connector("OUT_C")
    tasklet = state.add_tasklet("t", {"x"}, {"v"}, "v = x * x")
    tasklet.in_connectors["x"] = F64
    tasklet.out_connectors["v"] = F16
    read = state.add_read("X")
    write = state.add_write("C")
    state.add_edge(read, None, entry, "IN_X", dace.Memlet("X[i]"))
    state.add_edge(entry, "OUT_X", tasklet, "x", dace.Memlet("X[i]"))
    state.add_edge(tasklet, "v", exit_node, "IN_C", dace.Memlet("C[i]"))
    state.add_edge(exit_node, "OUT_C", write, None, dace.Memlet("C[i]"))
    lower_weak_storage(sdfg, {"C": F16})
    assert tasklet.out_connectors["v"] == F64
    cast = _only_cast(state)
    assert cast.in_connectors["_in"] == F64
    assert cast.out_connectors["_out"] == F16
    sdfg.validate()


def test_strong_weak_strong_roundtrip_rounds_once():
    # A value that double rounding (f64 -> f32 -> f16) would round differently.
    value = 1 + 2**-11 + 2**-24
    assert np.float16(np.float32(value)) != np.float16(value)
    sdfg = dace.SDFG("roundtrip")
    sdfg.add_array("X", [1], F64)
    sdfg.add_array("A", [1], F16, transient=True)
    sdfg.add_array("Y", [1], F64)
    first = sdfg.add_state("first")
    second = sdfg.add_state("second")
    sdfg.add_edge(first, second, dace.InterstateEdge())
    down, _, _ = first.add_mapped_tasklet(
        "down",
        {"i": "0:1"},
        {"x": dace.Memlet("X[i]")},
        "a = x",
        {"a": dace.Memlet("A[i]")},
        external_edges=True,
    )
    down.in_connectors["x"] = F64
    down.out_connectors["a"] = F64
    up, _, _ = second.add_mapped_tasklet(
        "up",
        {"i": "0:1"},
        {"a": dace.Memlet("A[i]")},
        "y = a",
        {"y": dace.Memlet("Y[i]")},
        external_edges=True,
    )
    up.in_connectors["a"] = F64
    up.out_connectors["y"] = F64
    lower_weak_storage(sdfg, {"A": F16})
    compiled = sdfg.compile()
    y = np.zeros(1, dtype=np.float64)
    compiled(X=np.array([value], dtype=np.float64), Y=y)
    assert y[0] == np.float64(np.float16(value))


# ---------------------------------------------------------------------------
# Correctness traps
# ---------------------------------------------------------------------------


def test_dynamic_memlet_rejected():
    sdfg = dace.SDFG("dynamic")
    sdfg.add_array("A", [4], F16)
    sdfg.add_array("B", [4], F64)
    state = sdfg.add_state("s")
    tasklet = state.add_tasklet("t", {"a"}, {"b"}, "b = a")
    tasklet.in_connectors["a"] = F64
    tasklet.out_connectors["b"] = F64
    memlet = dace.Memlet("A[0:4]")
    memlet.dynamic = True
    state.add_edge(state.add_read("A"), None, tasklet, "a", memlet)
    state.add_edge(tasklet, "b", state.add_write("B"), None, dace.Memlet("B[0:4]"))
    with pytest.raises(NotImplementedError):
        lower_weak_storage(sdfg, {"A": F16})


def test_wcr_rejected():
    sdfg = dace.SDFG("wcr")
    sdfg.add_array("X", [4], F64)
    sdfg.add_array("B", [4], F16)
    state = sdfg.add_state("s")
    entry, exit_node = state.add_map("m", {"i": "0:4"})
    entry.add_in_connector("IN_X")
    entry.add_out_connector("OUT_X")
    exit_node.add_in_connector("IN_B")
    exit_node.add_out_connector("OUT_B")
    tasklet = state.add_tasklet("t", {"x"}, {"v"}, "v = x")
    tasklet.in_connectors["x"] = F64
    tasklet.out_connectors["v"] = F64
    state.add_edge(state.add_read("X"), None, entry, "IN_X", dace.Memlet("X[i]"))
    state.add_edge(entry, "OUT_X", tasklet, "x", dace.Memlet("X[i]"))
    wcr_memlet = dace.Memlet("B[i]", wcr="lambda cur, new: cur + new")
    state.add_edge(tasklet, "v", exit_node, "IN_B", wcr_memlet)
    state.add_edge(exit_node, "OUT_B", state.add_write("B"), None, dace.Memlet("B[i]"))
    with pytest.raises(NotImplementedError):
        lower_weak_storage(sdfg, {"B": F16})


def test_same_container_read_and_write_rejected():
    sdfg = dace.SDFG("same_edge")
    sdfg.add_array("A", [4], F16)
    state = sdfg.add_state("s")
    state.add_edge(state.add_read("A"), None, state.add_write("A"), None, dace.Memlet("A[0:4]"))
    with pytest.raises(NotImplementedError):
        lower_weak_storage(sdfg, {"A": F16})


def test_library_node_rejected():
    sdfg = dace.SDFG("lib_direct")
    sdfg.add_array("A", [4], F16)
    sdfg.add_array("B", [4], F16)
    state = sdfg.add_state("s")
    library = CopyLibraryNode("cpy")
    state.add_node(library)
    state.add_edge(state.add_read("A"), None, library, "_cpy_in", dace.Memlet("A[0:4]"))
    state.add_edge(library, "_cpy_out", state.add_write("B"), None, dace.Memlet("B[0:4]"))
    with pytest.raises(NotImplementedError):
        lower_weak_storage(sdfg, {"A": F16, "B": F16})


def test_library_node_inside_map_rejected():
    sdfg = dace.SDFG("lib_in_map")
    sdfg.add_array("A", [4], F16)
    sdfg.add_array("B", [4], F16)
    state = sdfg.add_state("s")
    entry, exit_node = state.add_map("m", {"i": "0:4"})
    entry.add_in_connector("IN_A")
    entry.add_out_connector("OUT_A")
    exit_node.add_in_connector("IN_B")
    exit_node.add_out_connector("OUT_B")
    library = CopyLibraryNode("cpy")
    state.add_node(library)
    state.add_edge(state.add_read("A"), None, entry, "IN_A", dace.Memlet("A[i]"))
    state.add_edge(entry, "OUT_A", library, "_cpy_in", dace.Memlet("A[i]"))
    state.add_edge(library, "_cpy_out", exit_node, "IN_B", dace.Memlet("B[i]"))
    state.add_edge(exit_node, "OUT_B", state.add_write("B"), None, dace.Memlet("B[i]"))
    with pytest.raises(NotImplementedError):
        lower_weak_storage(sdfg, {"A": F16, "B": F16})


def test_whole_subset_into_tasklet_rejected():
    sdfg = dace.SDFG("whole_subset")
    sdfg.add_array("A", [4], F16)
    sdfg.add_array("B", [4], F64)
    state = sdfg.add_state("s")
    tasklet = state.add_tasklet("t", {"a"}, {"b"}, "b = a")
    tasklet.in_connectors["a"] = F64
    tasklet.out_connectors["b"] = F64
    state.add_edge(state.add_read("A"), None, tasklet, "a", dace.Memlet("A[0:4]"))
    state.add_edge(tasklet, "b", state.add_write("B"), None, dace.Memlet("B[0:4]"))
    with pytest.raises(NotImplementedError):
        lower_weak_storage(sdfg, {"A": F16})


def test_view_of_weak_container_is_unified():
    sdfg = dace.SDFG("view_weak")
    sdfg.add_array("A", [4], F16)
    sdfg.add_view("V", [4], F16)
    sdfg.add_array("B", [4], F64)
    state = sdfg.add_state("s")
    read_a = state.add_read("A")
    read_v = state.add_read("V")
    state.add_edge(read_a, None, read_v, None, dace.Memlet("A[0:4]"))
    tasklet = state.add_tasklet("t", {"v"}, {"b"}, "b = dace.float64(v)")
    tasklet.in_connectors["v"] = F64
    tasklet.out_connectors["b"] = F64
    state.add_edge(read_v, None, tasklet, "v", dace.Memlet("V[0]"))
    state.add_edge(tasklet, "b", state.add_write("B"), None, dace.Memlet("B[0]"))
    lower_weak_storage(sdfg, {"A": F16})
    assert sdfg.arrays["V"].dtype == F16
    cast = _only_cast(state)
    assert cast.in_connectors["_in"] == F16
    assert cast.out_connectors["_out"] == F64


def test_weak_view_of_strong_container_rejected():
    sdfg = dace.SDFG("weak_view")
    sdfg.add_array("A", [4], F16)
    sdfg.add_view("V", [4], F16)
    sdfg.add_array("B", [4], F64)
    state = sdfg.add_state("s")
    read_a = state.add_read("A")
    read_v = state.add_read("V")
    state.add_edge(read_a, None, read_v, None, dace.Memlet("A[0:4]"))
    tasklet = state.add_tasklet("t", {"v"}, {"b"}, "b = v")
    tasklet.in_connectors["v"] = F16
    tasklet.out_connectors["b"] = F64
    state.add_edge(read_v, None, tasklet, "v", dace.Memlet("V[0]"))
    state.add_edge(tasklet, "b", state.add_write("B"), None, dace.Memlet("B[0]"))
    with pytest.raises(ValueError):
        lower_weak_storage(sdfg, {"V": F16})


def test_untouched_weak_array_descriptor_is_lowered():
    sdfg = dace.SDFG("untouched")
    sdfg.add_array("A", [4], F32)
    lower_weak_storage(sdfg, {"A": F16})
    assert sdfg.arrays["A"].dtype == F16


def test_compute_type_for_non_weak_array_rejected():
    sdfg = dace.SDFG("bad_compute")
    sdfg.add_array("A", [4], F16)
    with pytest.raises(ValueError):
        lower_weak_storage(sdfg, {"A": F16}, {"A": F64, "other": F64})


def test_unknown_weak_array_rejected():
    sdfg = dace.SDFG("unknown")
    with pytest.raises(ValueError):
        lower_weak_storage(sdfg, {"missing": F16})
