# Copyright 2026 ETH Zurich and the FP-Arena authors. All rights reserved.
"""Placement, numerics and rejections of the storage-only lowering."""

import copy
from typing import Any, cast

import dace
import numpy as np
import pytest
from dace.libraries.comm.nodes import Alltoall, Recv, Send
from dace.libraries.standard import CopyLibraryNode, Reduce
from dace.sdfg import nodes

from fp_arena import storage_only
from fp_arena.transformations import lower_storage_only

# DaCe passes type classes where its signatures annotate typeclass instances.
F16 = cast(dace.dtypes.typeclass, dace.float16)
F32 = cast(dace.dtypes.typeclass, dace.float32)
F64 = cast(dace.dtypes.typeclass, dace.float64)


# All cast tasklets of a state.
def casts(state: Any) -> list[nodes.Tasklet]:
    return [
        node
        for node in state.nodes()
        if isinstance(node, nodes.Tasklet) and node.label.startswith("cast")
    ]


# The single cast tasklet of a state.
def only_cast(state: Any) -> nodes.Tasklet:
    found = casts(state)
    assert len(found) == 1, [node.label for node in found]
    return found[0]


# All nodes reachable from *start* along outgoing edges.
def reachable(state: Any, start: Any) -> set[Any]:
    seen: set[Any] = set()
    stack = [start]
    while stack:
        for edge in state.out_edges(stack.pop()):
            if edge.dst not in seen:
                seen.add(edge.dst)
                stack.append(edge.dst)
    return seen


# Asserts *node* sits directly in the map of *entry* and *exit_*.
def assert_inside_map(state: Any, node: Any, entry: Any, exit_: Any) -> None:
    assert state.scope_dict()[node] is entry
    assert node in reachable(state, entry)
    assert exit_ in reachable(state, node)


# ``X -> [depth nested maps] -> tasklet -> Y``: X is the storage-only F16 array
# when *read*, else Y is; the tasklet's connectors and the other array are F64.
def nested_map_sdfg(depth: int, read: bool) -> tuple[Any, Any, list[Any], Any]:
    sdfg = dace.SDFG(f"nested_{'read' if read else 'write'}_{depth}")
    sdfg.add_array("X", [4], F16 if read else F64)
    sdfg.add_array("Y", [4], F64 if read else F16)
    state = sdfg.add_state("s")
    maps = []
    for level in range(depth):
        entry, exit_ = state.add_map(f"m{level}", {f"i{level}": "0:4"})
        entry.add_in_connector("IN_X")
        entry.add_out_connector("OUT_X")
        exit_.add_in_connector("IN_Y")
        exit_.add_out_connector("OUT_Y")
        maps.append((entry, exit_))
    index = f"i{depth - 1}"
    tasklet = state.add_tasklet("t", {"x": F64}, {"y": F64}, "y = x")
    state.add_edge(state.add_read("X"), None, maps[0][0], "IN_X", dace.Memlet("X[0:4]"))
    state.add_edge(maps[0][1], "OUT_Y", state.add_write("Y"), None, dace.Memlet("Y[0:4]"))
    for level in range(depth - 1):
        state.add_edge(maps[level][0], "OUT_X", maps[level + 1][0], "IN_X", dace.Memlet("X[0:4]"))
        state.add_edge(maps[level + 1][1], "OUT_Y", maps[level][1], "IN_Y", dace.Memlet("Y[0:4]"))
    state.add_edge(maps[-1][0], "OUT_X", tasklet, "x", dace.Memlet(f"X[{index}]"))
    state.add_edge(tasklet, "y", maps[-1][1], "IN_Y", dace.Memlet(f"Y[{index}]"))
    return sdfg, state, maps, tasklet


# A mapped tasklet over arrays of the given types, with explicit connector types.
def mapped_tasklet_sdfg(
    name: str,
    inputs: dict[str, Any],
    outputs: dict[str, Any],
    code: str,
) -> tuple[Any, Any, Any]:
    sdfg = dace.SDFG(name)
    for conn, dtype in {**inputs, **outputs}.items():
        sdfg.add_array(conn.upper(), [4], dtype)
    state = sdfg.add_state("s")
    tasklet, _, _ = state.add_mapped_tasklet(
        "t",
        {"i": "0:4"},
        {conn: dace.Memlet(f"{conn.upper()}[i]") for conn in inputs},
        code,
        {conn: dace.Memlet(f"{conn.upper()}[i]") for conn in outputs},
        external_edges=True,
    )
    for conn, dtype in inputs.items():
        tasklet.in_connectors[conn] = dtype
    for conn, dtype in outputs.items():
        tasklet.out_connectors[conn] = dtype
    return sdfg, state, tasklet


# ``A -> B`` as one direct copy edge.
def copy_sdfg(name: str, src_type: Any, dst_type: Any, memlet: str) -> tuple[Any, Any]:
    sdfg = dace.SDFG(name)
    sdfg.add_array("A", [8], src_type)
    sdfg.add_array("B", [8], dst_type)
    state = sdfg.add_state("s")
    state.add_edge(state.add_read("A"), None, state.add_write("B"), None, dace.Memlet(memlet))
    return sdfg, state


# ---------------------------------------------------------------------------
# Placement
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("depth", [1, 2, 3])
def test_read_cast_sits_in_the_innermost_map(depth: int) -> None:
    sdfg, state, maps, tasklet = nested_map_sdfg(depth, read=True)
    lower_storage_only(sdfg, {"X": F16})
    cast_node = only_cast(state)
    assert_inside_map(state, cast_node, *maps[-1])
    assert cast_node.in_connectors["_in"] == F16
    assert cast_node.out_connectors["_out"] == F64
    assert tasklet.in_connectors["x"] == F64
    sdfg.validate()


@pytest.mark.parametrize("depth", [1, 2])
def test_write_cast_sits_in_the_innermost_map(depth: int) -> None:
    sdfg, state, maps, tasklet = nested_map_sdfg(depth, read=False)
    lower_storage_only(sdfg, {"Y": F16})
    cast_node = only_cast(state)
    assert_inside_map(state, cast_node, *maps[-1])
    assert cast_node.in_connectors["_in"] == F64
    assert cast_node.out_connectors["_out"] == F16
    assert tasklet.out_connectors["y"] == F64
    sdfg.validate()


def test_storage_only_node_in_the_outer_map_is_cast_in_the_inner_map() -> None:
    sdfg = dace.SDFG("access_in_outer")
    sdfg.add_array("A", [4], F16)
    sdfg.add_array("B", [4], F64)
    state = sdfg.add_state("s")
    outer, outer_exit = state.add_map("outer", {"i": "0:4"})
    inner, inner_exit = state.add_map("inner", {"j": "0:4"})
    outer.add_in_connector("IN_A")
    outer.add_out_connector("OUT_A")
    inner.add_in_connector("IN_A")
    inner.add_out_connector("OUT_A")
    inner_exit.add_in_connector("IN_B")
    outer_exit.add_in_connector("IN_B")
    outer_exit.add_out_connector("OUT_B")
    tasklet = state.add_tasklet("t", {"a": F64}, {"b": F64}, "b = a")
    stored = state.add_read("A")
    state.add_edge(state.add_read("A"), None, outer, "IN_A", dace.Memlet("A[0:4]"))
    state.add_edge(outer, "OUT_A", stored, None, dace.Memlet("A[i]"))
    state.add_edge(stored, None, inner, "IN_A", dace.Memlet("A[i]"))
    state.add_edge(inner, "OUT_A", tasklet, "a", dace.Memlet("A[i]"))
    state.add_edge(tasklet, "b", inner_exit, "IN_B", dace.Memlet("B[i]"))
    state.add_edge(inner_exit, "OUT_B", outer_exit, "IN_B", dace.Memlet("B[i]"))
    state.add_edge(outer_exit, "OUT_B", state.add_write("B"), None, dace.Memlet("B[i]"))
    lower_storage_only(sdfg, {"A": F16})
    assert_inside_map(state, only_cast(state), inner, inner_exit)


def test_each_reader_of_one_read_gets_its_own_cast() -> None:
    sdfg = dace.SDFG("two_readers")
    for name, dtype in (("A", F16), ("B", F64), ("C", F64)):
        sdfg.add_array(name, [4], dtype)
    state = sdfg.add_state("s")
    entry, exit_ = state.add_map("m", {"i": "0:4"})
    entry.add_in_connector("IN_A")
    entry.add_out_connector("OUT_A")
    state.add_edge(state.add_read("A"), None, entry, "IN_A", dace.Memlet("A[0:4]"))
    readers = []
    for name in ("B", "C"):
        reader = state.add_tasklet(f"t{name}", {"a": F64}, {"o": F64}, "o = a")
        exit_.add_in_connector(f"IN_{name}")
        exit_.add_out_connector(f"OUT_{name}")
        state.add_edge(entry, "OUT_A", reader, "a", dace.Memlet("A[i]"))
        state.add_edge(reader, "o", exit_, f"IN_{name}", dace.Memlet(f"{name}[i]"))
        state.add_edge(exit_, f"OUT_{name}", state.add_write(name), None, dace.Memlet(f"{name}[0:4]"))
        readers.append(reader)
    lower_storage_only(sdfg, {"A": F16})
    found = casts(state)
    assert len(found) == 2
    for reader in readers:
        assert sum(reader in reachable(state, node) for node in found) == 1


def test_sdfg_without_storage_only_containers_is_untouched() -> None:
    sdfg, state, _ = mapped_tasklet_sdfg("strong", {"a": F64}, {"c": F64}, "c = a")
    nodes_before, edges_before = state.number_of_nodes(), state.number_of_edges()
    lower_storage_only(sdfg, {})
    assert (state.number_of_nodes(), state.number_of_edges()) == (nodes_before, edges_before)


def test_copy_between_storage_only_containers_gets_no_cast() -> None:
    sdfg, state = copy_sdfg("copy_stored", F16, F16, "A[0:8] -> B[0:8]")
    lower_storage_only(sdfg, {"A": F16, "B": F16})
    assert not casts(state)


def test_tasklet_computing_at_the_storage_type_gets_no_cast() -> None:
    sdfg, state, _ = mapped_tasklet_sdfg("at_storage", {"a": F16}, {"b": F16}, "b = a")
    lower_storage_only(sdfg, {"A": F16, "B": F16})
    assert not casts(state)


# ---------------------------------------------------------------------------
# Compute types
# ---------------------------------------------------------------------------


def test_given_compute_type_widens_the_read_connector() -> None:
    sdfg, state, tasklet = mapped_tasklet_sdfg("compute", {"a": F16}, {"b": F64}, "b = a")
    lower_storage_only(sdfg, {"A": F16}, {"A": F64})
    assert only_cast(state).out_connectors["_out"] == F64
    assert tasklet.in_connectors["a"] == F64


def test_read_computes_at_the_join_of_the_strong_inputs() -> None:
    sdfg, state, tasklet = mapped_tasklet_sdfg(
        "join", {"a": F16, "s": F32}, {"c": F32}, "c = a + s"
    )
    lower_storage_only(sdfg, {"A": F16})
    assert only_cast(state).out_connectors["_out"] == F32
    assert tasklet.in_connectors["a"] == F32


def test_write_connector_widens_to_the_compute_type() -> None:
    sdfg, state, tasklet = mapped_tasklet_sdfg("wide_write", {"x": F64}, {"v": F16}, "v = x * x")
    lower_storage_only(sdfg, {"V": F16})
    assert tasklet.out_connectors["v"] == F64
    assert only_cast(state).in_connectors["_in"] == F64
    sdfg.validate()


def test_storage_types_default_to_the_storage_only_descriptors() -> None:
    sdfg, state, _ = mapped_tasklet_sdfg(
        "default", {"a": storage_only(F16)}, {"b": F64}, "b = a"
    )
    sdfg.arrays["A"].dtype = storage_only(F16)
    lower_storage_only(sdfg)
    assert sdfg.arrays["A"].dtype == F16
    assert only_cast(state).in_connectors["_in"] == F16


def test_untouched_storage_only_descriptor_takes_its_storage_type() -> None:
    sdfg = dace.SDFG("untouched")
    sdfg.add_array("A", [4], F32)
    lower_storage_only(sdfg, {"A": F16})
    assert sdfg.arrays["A"].dtype == F16


# ---------------------------------------------------------------------------
# Numerics
# ---------------------------------------------------------------------------


def test_fp16_stored_inputs_multiply_in_fp64() -> None:
    sdfg, state, _ = mapped_tasklet_sdfg(
        "mul", {"a": F16, "b": F16}, {"c": F64}, "c = a * b"
    )
    lower_storage_only(sdfg, {"A": F16, "B": F16}, {"A": F64, "B": F64})
    assert len(casts(state)) == 2
    a = np.array([1.0009765625, 300.0, -2.5, 0.333251953125], dtype=np.float16)
    b = np.array([1.0009765625, 300.0, 4.0, 3.0], dtype=np.float16)
    c = np.zeros(4, dtype=np.float64)
    sdfg(A=a, B=b, C=c)
    np.testing.assert_array_equal(c, a.astype(np.float64) * b.astype(np.float64))


def test_storage_only_output_rounds_on_store() -> None:
    sdfg, _, _ = mapped_tasklet_sdfg("store", {"x": F64}, {"b": F64}, "b = x")
    lower_storage_only(sdfg, {"B": F16})
    x = np.array([0.1, 1.0 + 2**-11, 1000.0, -3.14159], dtype=np.float64)
    b = np.zeros(4, dtype=np.float16)
    sdfg(X=x, B=b)
    np.testing.assert_array_equal(b, x.astype(np.float16))


def test_mixed_storage_widths_compute_at_the_compute_type() -> None:
    sdfg, _, _ = mapped_tasklet_sdfg(
        "mixed", {"a": F32, "b": F32}, {"c": F32}, "c = a * b"
    )
    sdfg.arrays["A"].dtype = F16
    lower_storage_only(
        sdfg, {"A": F16, "B": F32, "C": F32}, {"A": F64, "B": F64, "C": F64}
    )
    rng = np.random.default_rng(4)
    a = rng.standard_normal(4).astype(np.float16)
    b = rng.standard_normal(4).astype(np.float32)
    c = np.zeros(4, dtype=np.float32)
    sdfg(A=a, B=b, C=c)
    np.testing.assert_array_equal(
        c, (a.astype(np.float64) * b.astype(np.float64)).astype(np.float32)
    )


def test_wide_storage_only_input_is_not_narrowed_to_a_narrow_sibling() -> None:
    sdfg, _, tasklet = mapped_tasklet_sdfg(
        "wide_input", {"a": F32, "b": F16}, {"c": F32}, "c = a + b"
    )
    lower_storage_only(sdfg, {"A": F32, "B": F16})
    assert tasklet.in_connectors["a"] == F32
    a = np.array([1.0009765625 + 0.00048828125, 0.5, 3.0, -2.0], dtype=np.float32)
    b = np.ones(4, dtype=np.float16)
    c = np.zeros(4, dtype=np.float32)
    sdfg(A=a, B=b, C=c)
    np.testing.assert_array_equal(c, (a.astype(np.float64) + b).astype(np.float32))


def test_wide_storage_only_output_is_not_narrowed_to_a_narrow_sibling() -> None:
    sdfg, _, tasklet = mapped_tasklet_sdfg(
        "wide_output", {"x": F16}, {"a": F32, "b": F16}, "a = x * 1.5; b = x"
    )
    lower_storage_only(sdfg, {"A": F32, "B": F16})
    assert tasklet.out_connectors["a"] == F32
    x = np.array([1.0009765625, 3.0, 5.0, 7.0], dtype=np.float16)
    a = np.zeros(4, dtype=np.float32)
    b = np.zeros(4, dtype=np.float16)
    sdfg(X=x, A=a, B=b)
    np.testing.assert_array_equal(a, (x.astype(np.float64) * 1.5).astype(np.float32))


def test_copy_upcast_is_an_elementwise_map_over_offset_subsets() -> None:
    sdfg, state = copy_sdfg("copy_up", F16, F64, "A[2:6] -> B[1:5]")
    lower_storage_only(sdfg, {"A": F16})
    cast_node = only_cast(state)
    entry = next(node for node in state.nodes() if isinstance(node, nodes.MapEntry))
    assert_inside_map(state, cast_node, entry, state.exit_node(entry))
    values = np.array([0.5, -1.25, 2.0, 3.5, -4.0, 0.125, 7.0, -0.75], dtype=np.float16)
    out = np.zeros(8, dtype=np.float64)
    sdfg(A=values, B=out)
    expected = np.zeros(8, dtype=np.float64)
    expected[1:5] = values[2:6]
    np.testing.assert_array_equal(out, expected)


def test_copy_downcast_rounds_over_offset_subsets() -> None:
    sdfg, _ = copy_sdfg("copy_down", F64, F16, "A[2:6] -> B[1:5]")
    lower_storage_only(sdfg, {"B": F16})
    values = np.array([0.1, -1.3, 2.7, 3.14159, -4.0, 0.333, 7.0, -0.75], dtype=np.float64)
    out = np.zeros(8, dtype=np.float16)
    sdfg(A=values, B=out)
    expected = np.zeros(8, dtype=np.float16)
    expected[1:5] = values[2:6].astype(np.float16)
    np.testing.assert_array_equal(out, expected)


def test_strong_storage_strong_roundtrip_rounds_once() -> None:
    # A value that double rounding (f64 -> f32 -> f16) would round differently.
    value = 1 + 2**-11 + 2**-24
    assert np.float16(np.float32(value)) != np.float16(value)
    sdfg = dace.SDFG("roundtrip")
    sdfg.add_array("X", [1], F64)
    sdfg.add_array("A", [1], F16, transient=True)
    sdfg.add_array("Y", [1], F64)
    first = sdfg.add_state("first")
    second = sdfg.add_state_after(first, "second")
    down, _, _ = first.add_mapped_tasklet(
        "down", {"i": "0:1"}, {"x": dace.Memlet("X[i]")}, "a = x",
        {"a": dace.Memlet("A[i]")}, external_edges=True,
    )
    down.in_connectors["x"] = F64
    down.out_connectors["a"] = F64
    up, _, _ = second.add_mapped_tasklet(
        "up", {"i": "0:1"}, {"a": dace.Memlet("A[i]")}, "y = a",
        {"y": dace.Memlet("Y[i]")}, external_edges=True,
    )
    up.in_connectors["a"] = F64
    up.out_connectors["y"] = F64
    lower_storage_only(sdfg, {"A": F16})
    y = np.zeros(1, dtype=np.float64)
    sdfg(X=np.array([value], dtype=np.float64), Y=y)
    assert y[0] == np.float64(np.float16(value))


def test_copy_into_an_offset_inside_a_map_keeps_the_offset() -> None:
    """Reproducer (never remove): the cast of the copy A[i] -> x[2] dropped the [2] and wrote x[0]."""
    sdfg = dace.SDFG("offset_in_map")
    sdfg.add_array("A", [4], F16)
    sdfg.add_array("B", [4], F64)
    sdfg.add_transient("x", [3], F64)
    state = sdfg.add_state()
    entry, exit_ = state.add_map("m", {"i": "0:4"})
    entry.add_in_connector("IN_A")
    entry.add_out_connector("OUT_A")
    x = state.add_access("x")
    tasklet = state.add_tasklet("t", {"a": F64}, {"b": F64}, "b = a")
    state.add_edge(state.add_read("A"), None, entry, "IN_A", dace.Memlet("A[0:4]"))
    state.add_edge(entry, "OUT_A", x, None, dace.Memlet("A[i] -> x[2]"))
    state.add_edge(x, None, tasklet, "a", dace.Memlet("x[2]"))
    state.add_memlet_path(
        tasklet, exit_, state.add_write("B"), src_conn="b", memlet=dace.Memlet("B[i]")
    )
    lower_storage_only(sdfg, {"A": F16})
    a, b = np.arange(1, 5, dtype=np.float16), np.zeros(4)
    sdfg(A=a, B=b)
    np.testing.assert_array_equal(b, a.astype(np.float64))


def test_view_of_a_storage_only_container_is_cast_like_its_container() -> None:
    sdfg = dace.SDFG("view_stored")
    sdfg.add_array("A", [4], F16)
    sdfg.add_view("V", [4], F16)
    sdfg.add_array("B", [4], F64)
    state = sdfg.add_state("s")
    view = state.add_read("V")
    state.add_edge(state.add_read("A"), None, view, None, dace.Memlet("A[0:4]"))
    tasklet = state.add_tasklet("t", {"v": F64}, {"b": F64}, "b = v")
    state.add_edge(view, None, tasklet, "v", dace.Memlet("V[0]"))
    state.add_edge(tasklet, "b", state.add_write("B"), None, dace.Memlet("B[0]"))
    lower_storage_only(sdfg, {"A": F16})
    assert only_cast(state).in_connectors["_in"] == F16


# ---------------------------------------------------------------------------
# Rejections
# ---------------------------------------------------------------------------


def test_library_node_on_a_storage_only_container_is_rejected() -> None:
    sdfg = dace.SDFG("library")
    sdfg.add_array("A", [4], F16)
    sdfg.add_array("B", [1], F64)
    state = sdfg.add_state("s")
    reduce = Reduce("reduce", wcr="lambda x, y: x + y", axes=[0])
    state.add_node(reduce)
    state.add_edge(state.add_read("A"), None, reduce, "in_0", dace.Memlet("A[0:4]"))
    state.add_edge(reduce, "out", state.add_write("B"), None, dace.Memlet("B[0]"))
    with pytest.raises(NotImplementedError, match="library node"):
        lower_storage_only(sdfg, {"A": F16})


def test_message_between_a_storage_only_and_a_strong_buffer_is_rejected() -> None:
    """Reproducer (never remove): the types were compared before A took float16, so an exchange of
    float16 with float64 elements was accepted."""
    sdfg = dace.SDFG("mixed_message")
    sdfg.add_array("A", [4], F64)
    sdfg.add_array("B", [4], F64)
    state = sdfg.add_state("s")
    exchange = Alltoall("exchange")
    state.add_node(exchange)
    state.add_edge(state.add_read("A"), None, exchange, "_inbuffer", dace.Memlet("A[0:4]"))
    state.add_edge(exchange, "_outbuffer", state.add_write("B"), None, dace.Memlet("B[0:4]"))
    with pytest.raises(NotImplementedError, match="library node"):
        lower_storage_only(sdfg, {"A": F16})


def test_library_node_inside_a_map_is_rejected() -> None:
    sdfg = dace.SDFG("library_in_map")
    sdfg.add_array("A", [4], F16)
    sdfg.add_array("B", [4], F16)
    state = sdfg.add_state("s")
    entry, exit_ = state.add_map("m", {"i": "0:4"})
    entry.add_in_connector("IN_A")
    entry.add_out_connector("OUT_A")
    exit_.add_in_connector("IN_B")
    exit_.add_out_connector("OUT_B")
    library = CopyLibraryNode("cpy")
    state.add_node(library)
    state.add_edge(state.add_read("A"), None, entry, "IN_A", dace.Memlet("A[0:4]"))
    state.add_edge(entry, "OUT_A", library, "_cpy_in", dace.Memlet("A[i]"))
    state.add_edge(library, "_cpy_out", exit_, "IN_B", dace.Memlet("B[i]"))
    state.add_edge(exit_, "OUT_B", state.add_write("B"), None, dace.Memlet("B[0:4]"))
    with pytest.raises(NotImplementedError, match="library node"):
        lower_storage_only(sdfg, {"A": F16, "B": F16})


def test_write_conflict_resolution_is_rejected() -> None:
    sdfg, state, _ = mapped_tasklet_sdfg("wcr", {"x": F64}, {"b": F64}, "b = x")
    for edge in state.edges():
        if edge.data.data == "B":
            edge.data.wcr = "lambda cur, new: cur + new"
    with pytest.raises(NotImplementedError, match="write-conflict"):
        lower_storage_only(sdfg, {"B": F16})


def test_dynamic_memlet_is_rejected() -> None:
    sdfg, state, _ = mapped_tasklet_sdfg("dynamic", {"a": F64}, {"b": F64}, "b = a")
    for edge in state.edges():
        if edge.data.data == "A":
            edge.data.dynamic = True
    with pytest.raises(NotImplementedError, match="dynamic"):
        lower_storage_only(sdfg, {"A": F16})


def test_container_read_and_written_on_one_edge_is_rejected() -> None:
    sdfg = dace.SDFG("same_edge")
    sdfg.add_array("A", [4], F16)
    state = sdfg.add_state("s")
    state.add_edge(state.add_read("A"), None, state.add_write("A"), None, dace.Memlet("A[0:4]"))
    with pytest.raises(NotImplementedError, match="both read and written"):
        lower_storage_only(sdfg, {"A": F16})


def test_whole_subset_read_into_a_tasklet_is_rejected() -> None:
    sdfg = dace.SDFG("whole_subset")
    sdfg.add_array("A", [4], F16)
    sdfg.add_array("B", [4], F64)
    state = sdfg.add_state("s")
    tasklet = state.add_tasklet("t", {"a": F64}, {"b": F64}, "b = a")
    state.add_edge(state.add_read("A"), None, tasklet, "a", dace.Memlet("A[0:4]"))
    state.add_edge(tasklet, "b", state.add_write("B"), None, dace.Memlet("B[0:4]"))
    with pytest.raises(NotImplementedError, match="whole subset"):
        lower_storage_only(sdfg, {"A": F16})


def test_storage_only_view_of_a_strong_container_is_rejected() -> None:
    sdfg = dace.SDFG("view_of_strong")
    sdfg.add_array("A", [4], F16)
    sdfg.add_view("V", [4], F16)
    state = sdfg.add_state("s")
    state.add_edge(state.add_read("A"), None, state.add_access("V"), None, dace.Memlet("A[0:4]"))
    with pytest.raises(ValueError, match="storage-only View"):
        lower_storage_only(sdfg, {"V": F16})


def test_unknown_container_is_rejected() -> None:
    with pytest.raises(ValueError, match="not found"):
        lower_storage_only(dace.SDFG("unknown"), {"Z": F16})


def test_compute_type_of_a_strong_container_is_rejected() -> None:
    sdfg = dace.SDFG("compute_of_strong")
    sdfg.add_array("A", [4], F16)
    with pytest.raises(ValueError, match="not a storage-only array"):
        lower_storage_only(sdfg, {}, {"A": F64})


# ---------------------------------------------------------------------------
# Reproducers
# ---------------------------------------------------------------------------

#: float32 storage rounds its square, float64 does not.
INEXACT = np.float32(1 + 1e-4)


def test_untyped_connectors_compute_at_the_original_type() -> None:
    """Reproducer (never remove): connectors without a type fell back to the storage type."""
    sdfg = dace.SDFG("untyped_connectors")
    sdfg.add_array("A", [4], F64)
    sdfg.add_array("N", [4], dace.int32)
    sdfg.add_array("B", [4], F64)
    sdfg.add_state().add_mapped_tasklet(
        "t",
        {"i": "0:4"},
        {"a": dace.Memlet("A[i]"), "n": dace.Memlet("N[i]")},
        "b = a * a * n",
        {"b": dace.Memlet("B[i]")},
        external_edges=True,
    )
    lower_storage_only(sdfg, {"A": F32})
    b = np.zeros(4)
    sdfg(A=np.full(4, INEXACT), N=np.full(4, 3, np.int32), B=b)
    np.testing.assert_array_equal(b, float(INEXACT) ** 2 * 3)


def test_untyped_whole_subset_access_is_rejected() -> None:
    """Reproducer (never remove): an untyped connector over a whole subset computed at the storage type."""
    sdfg = dace.SDFG("untyped_subset")
    sdfg.add_array("A", [4], F64)
    sdfg.add_array("B", [4], F64)
    state = sdfg.add_state("s")
    tasklet = state.add_tasklet("t", {"a"}, {"b"}, "b[0] = a[0] * a[1]")
    state.add_edge(state.add_read("A"), None, tasklet, "a", dace.Memlet("A[0:4]"))
    state.add_edge(tasklet, "b", state.add_write("B"), None, dace.Memlet("B[0:4]"))
    with pytest.raises(NotImplementedError, match="whole subset"):
        lower_storage_only(sdfg, {"A": F32})


def test_control_flow_reads_compute_at_the_original_type() -> None:
    """Reproducer (never remove): an interstate edge read the container at its storage type."""
    sdfg = dace.SDFG("control_flow_read")
    sdfg.add_array("A", [1], F64)
    sdfg.add_array("B", [1], F64)
    first, second = sdfg.add_state(), sdfg.add_state()
    sdfg.add_edge(first, second, dace.InterstateEdge(assignments={"sq": "A[0] * A[0]"}))
    tasklet = second.add_tasklet("t", {}, {"b": F64}, "b = sq")
    second.add_edge(tasklet, "b", second.add_write("B"), None, dace.Memlet("B[0]"))
    lower_storage_only(sdfg, {"A": F32})
    b = np.zeros(1)
    sdfg(A=np.array([INEXACT]), B=b)
    assert b[0] == float(INEXACT) ** 2


def test_message_with_one_lowered_end_is_rejected() -> None:
    """Reproducer (never remove): a half buffer was sent into a double one, which received garbage."""
    sdfg = dace.SDFG("one_lowered_end")
    for name in ("peer", "tag"):
        sdfg.add_scalar(name, dace.int32)
    send_state = sdfg.add_state()
    recv_state = sdfg.add_state_after(send_state)
    for state, node, peer in ((send_state, Send("send"), "_dest"), (recv_state, Recv("recv"), "_src")):
        state.add_node(node)
        state.add_edge(state.add_read("peer"), None, node, peer, dace.Memlet("peer[0]"))
        state.add_edge(state.add_read("tag"), None, node, "_tag", dace.Memlet("tag[0]"))
    for name in ("A", "B"):
        sdfg.add_array(name, [4], F64)
    send, recv = send_state.sink_nodes()[0], recv_state.sink_nodes()[0]
    send_state.add_edge(send_state.add_read("A"), None, send, "_buffer", dace.Memlet("A[0:4]"))
    recv_state.add_edge(recv, "_buffer", recv_state.add_write("B"), None, dace.Memlet("B[0:4]"))
    with pytest.raises(ValueError, match="MPI message disagree"):
        lower_storage_only(copy.deepcopy(sdfg), {"A": F16})
    lower_storage_only(sdfg, {"A": F16, "B": F16})


def test_store_beside_a_strong_half_input_rounds_once() -> None:
    """Reproducer (never remove): a strong half input hid the double -> half store, which rounded twice."""
    sdfg, state, _ = mapped_tasklet_sdfg(
        "half_input_store", {"h": F16}, {"b": F64}, "b = h * (1.0 + 2.0**-11 + 2.0**-40)"
    )
    lower_storage_only(sdfg, {"B": F16})
    assert only_cast(state).in_connectors["_in"] == F64
    b = np.zeros(4, np.float16)
    sdfg(H=np.ones(4, np.float16), B=b)
    np.testing.assert_array_equal(b, np.float16(1 + 2**-11 + 2**-40))
