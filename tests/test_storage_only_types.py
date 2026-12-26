# Copyright 2026 ETH Zurich and the FP-Arena authors. All rights reserved.
# pyright: reportInvalidTypeForm=false
"""Storage-only types: promotion join, pin locations, and lowering errors.

A storage-only type is the identity of the promotion join, its descriptor allocates
like ``base``, and every use computes at the join of the other (strong)
inputs, or at the site's original type when there is no other input.
"""

import dace
import numpy as np
import pytest
from dace.dtypes import json_to_typeclass, typeclass
from dace.libraries.comm.nodes import Allreduce, Alltoall

from fp_arena.dtypes import StorageOnly, float16sr, float32sr, mpfr, sfloat_e5m2, storage_only
from fp_arena.transformations.change_and_propagate_fp_types import (
    DEFAULT_PROMOTION_RULES,
    _is_fp,
    _promote,
    change_and_propagate_fp_types,
)


def _product_sdfg(n: int, name: str) -> dace.SDFG:
    """C = A * B elementwise, all fp64 and non-transient, through transient T."""
    sdfg = dace.SDFG(name)
    for arr in ("A", "B", "C"):
        sdfg.add_array(arr, [n], dace.float64)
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


# ---------------------------------------------------------------------------
# Promotion: storage-only is the identity of the join.
# ---------------------------------------------------------------------------


def test_storage_only_plus_strong_both_orders() -> None:
    """storage_only(X) join T == T whichever side the storage-only type is on."""
    rules = DEFAULT_PROMOTION_RULES
    assert _promote(storage_only(dace.float16), dace.float64, rules) == dace.float64
    assert _promote(dace.float64, storage_only(dace.float16), rules) == dace.float64
    assert _promote(storage_only(dace.float32), dace.float32, rules) == dace.float32
    assert _promote(dace.float32, storage_only(dace.float32), rules) == dace.float32
    assert _promote(storage_only(dace.float64), dace.float16, rules) == dace.float16
    assert _promote(storage_only(dace.float16), dace.float16, rules) == dace.float16


def test_storage_only_plus_storage_only_wider_and_narrower() -> None:
    """storage_only(X) join storage_only(Y) == storage_only(X join Y), so width still matters."""
    rules = DEFAULT_PROMOTION_RULES
    assert _promote(storage_only(dace.float16), storage_only(dace.float32), rules) == storage_only(
        dace.float32
    )
    assert _promote(storage_only(dace.float32), storage_only(dace.float16), rules) == storage_only(
        dace.float32
    )
    assert _promote(storage_only(dace.float16), storage_only(dace.float16), rules) == storage_only(
        dace.float16
    )
    result = _promote(storage_only(dace.float16), storage_only(dace.float32), rules)
    assert isinstance(result, StorageOnly)


def test_storage_only_plus_none_is_storage_only() -> None:
    """storage_only(X) join None == storage_only(X): a lone storage-only input stays storage-only."""
    rules = DEFAULT_PROMOTION_RULES
    assert _promote(storage_only(dace.float16), None, rules) == storage_only(dace.float16)
    assert _promote(None, storage_only(dace.float16), rules) == storage_only(dace.float16)


def test_storage_only_of_sr_type() -> None:
    """A storage-only wrapper around an SR type recurses: identity still holds."""
    rules = DEFAULT_PROMOTION_RULES
    assert _is_fp(storage_only(float16sr))
    assert _promote(storage_only(float16sr), dace.float64, rules) == dace.float64
    assert _promote(dace.float64, storage_only(float16sr), rules) == dace.float64
    assert _promote(storage_only(float16sr), storage_only(float32sr), rules) == storage_only(float32sr)
    assert _promote(storage_only(float16sr), storage_only(float16sr), rules) == storage_only(float16sr)


def test_storage_only_of_mpfr() -> None:
    """A storage-only wrapper around mpfr: strong decides, wider mpfr wins."""
    rules = DEFAULT_PROMOTION_RULES
    low = mpfr(64)
    high = mpfr(128)
    assert _is_fp(storage_only(low))
    assert _promote(storage_only(low), dace.float64, rules) == dace.float64
    assert _promote(dace.float64, storage_only(low), rules) == dace.float64
    joined = _promote(storage_only(low), storage_only(high), rules)
    assert isinstance(joined, StorageOnly)
    assert joined.base.precision == 128


def test_three_way_join_storage_only_in_middle() -> None:
    """Folding strong-storage-only-strong must equal folding without the storage-only type."""
    rules = DEFAULT_PROMOTION_RULES

    def fold(types: list[typeclass]) -> typeclass | None:
        acc: typeclass | None = None
        for dtype in types:
            acc = _promote(acc, dtype, rules)
        return acc

    assert fold([dace.float32, storage_only(dace.float16), dace.float64]) == dace.float64
    assert fold([storage_only(dace.float16), dace.float16, dace.float64]) == dace.float64
    assert fold([dace.float64, storage_only(dace.float32), dace.float16]) == dace.float64
    assert fold([storage_only(dace.float16), storage_only(dace.float32)]) == storage_only(dace.float32)
    assert fold([storage_only(dace.float16)]) == storage_only(dace.float16)


def test_storage_only_plus_non_float_ignored_at_use() -> None:
    """An integer input contributes no compute type next to a storage-only pin."""
    sdfg = dace.SDFG("storage_only_int_use")
    sdfg.add_array("A", [1], dace.float64)
    sdfg.add_array("I", [1], dace.int32)
    sdfg.add_array("B", [1], dace.float64)
    state = sdfg.add_state("s")
    tasklet = state.add_tasklet("t", {"a", "i"}, {"b"}, "b = a + i")
    state.add_edge(state.add_read("A"), None, tasklet, "a", dace.Memlet("A[0]"))
    state.add_edge(state.add_read("I"), None, tasklet, "i", dace.Memlet("I[0]"))
    state.add_edge(tasklet, "b", state.add_write("B"), None, dace.Memlet("B[0]"))
    change_and_propagate_fp_types(
        sdfg, {"A": storage_only(dace.float16)}, storage_only=True
    )
    sdfg.validate()
    assert sdfg.arrays["B"].dtype == dace.float64
    A = np.full(1, 1.5)
    I = np.ones(1, dtype=np.int32)
    B = np.zeros(1)
    sdfg(A=A, I=I, B=B)
    np.testing.assert_array_equal(B, np.full(1, 2.5))


# ---------------------------------------------------------------------------
# Descriptor semantics: the descriptor takes storage-only.base, never a StorageOnly.
# ---------------------------------------------------------------------------


def test_storage_only_pin_computes_at_the_original_type() -> None:
    """A, B stored as fp16 through a storage-only pin: the product is computed in fp64."""
    n = 64
    sdfg = _product_sdfg(n, "storage_only_pin_product")
    change_and_propagate_fp_types(
        sdfg, {"A": storage_only(dace.float16), "B": storage_only(dace.float16)}, storage_only=True
    )
    sdfg.validate()

    assert sdfg.arrays["fp_casted_A_float16"].dtype == dace.float16
    assert sdfg.arrays["fp_casted_B_float16"].dtype == dace.float16
    assert sdfg.arrays["T"].dtype == dace.float64
    assert sdfg.arrays["C"].dtype == dace.float64
    # The storage-only descriptors are lowered to their base type.
    assert not any(isinstance(desc.dtype, StorageOnly) for desc in sdfg.arrays.values())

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


def test_use_without_strong_input_computes_at_original_type() -> None:
    """A lone storage-only input must not drag the use down to the storage type."""
    sdfg = dace.SDFG("storage_only_lone_input")
    sdfg.add_array("A", [1], dace.float64)
    sdfg.add_array("B", [1], dace.float64)
    state = sdfg.add_state("s")
    tasklet = state.add_tasklet("t", {"a"}, {"b"}, "b = a + 1e-8")
    state.add_edge(state.add_read("A"), None, tasklet, "a", dace.Memlet("A[0]"))
    state.add_edge(tasklet, "b", state.add_write("B"), None, dace.Memlet("B[0]"))
    change_and_propagate_fp_types(
        sdfg, {"A": storage_only(dace.float16)}, storage_only=True
    )
    sdfg.validate()
    assert sdfg.arrays["B"].dtype == dace.float64
    A = np.ones(1)
    B = np.zeros(1)
    sdfg(A=A, B=B)
    # fp16 compute would round 1 + 1e-8 back to 1.
    assert B[0] == 1.0 + 1e-8
    assert B[0] != 1.0


def test_three_way_sdfg_storage_only_in_middle_computes_wide() -> None:
    """storage-only f16 + strong f32 + strong f64 computes at f64, not f32."""
    n = 4
    sdfg = dace.SDFG("storage_only_middle_three_way")
    sdfg.add_array("A", [n], dace.float64)
    sdfg.add_array("B", [n], dace.float32)
    sdfg.add_array("C", [n], dace.float64)
    sdfg.add_array("D", [n], dace.float64)
    state = sdfg.add_state("s")
    state.add_mapped_tasklet(
        "add3",
        {"i": f"0:{n}"},
        {
            "a": dace.Memlet("A[i]"),
            "b": dace.Memlet("B[i]"),
            "c": dace.Memlet("C[i]"),
        },
        "t = a + b + c",
        {"t": dace.Memlet("D[i]")},
        external_edges=True,
    )
    change_and_propagate_fp_types(
        sdfg, {"A": storage_only(dace.float16)}, storage_only=True
    )
    sdfg.validate()
    assert sdfg.arrays["D"].dtype == dace.float64
    A = np.full(n, 1.0)
    B = np.full(n, 0.5, dtype=np.float32)
    C = np.full(n, 1e-8)
    D = np.zeros(n)
    sdfg(A=A, B=B, C=C, D=D)
    expected = (np.float64(1.0) + np.float64(np.float32(0.5))) + np.float64(1e-8)
    np.testing.assert_array_equal(D, np.full(n, expected))
    # An f32 computation would round 1.5 + 1e-8 back to 1.5.
    assert not np.array_equal(D, np.full(n, 1.5))


# ---------------------------------------------------------------------------
# storage_only pin locations.
# ---------------------------------------------------------------------------


def test_storage_only_input_computes_at_the_join_of_the_other_inputs() -> None:
    """A storage-only fp16 input (fp64 original) next to an fp32 input: the use computes in fp32,
    the join of the strong inputs, not at A's fp64 original."""
    n = 8
    sdfg = dace.SDFG("storage_only_join_of_strong_inputs")
    sdfg.add_array("A", [n], dace.float64)
    sdfg.add_array("B", [n], dace.float32)
    sdfg.add_array("T", [n], dace.float64, transient=True)
    state = sdfg.add_state("s")
    state.add_mapped_tasklet(
        "mul",
        {"i": f"0:{n}"},
        {"a": dace.Memlet("A[i]"), "b": dace.Memlet("B[i]")},
        "t = a * b",
        {"t": dace.Memlet("T[i]")},
        external_edges=True,
    )
    change_and_propagate_fp_types(sdfg, {"A": storage_only(dace.float16)}, storage_only=True)
    (mul,) = [
        node
        for st in sdfg.states()
        for node in st.nodes()
        if isinstance(node, dace.nodes.Tasklet) and node.label == "mul"
    ]
    assert mul.in_connectors["a"] == dace.float32
    assert mul.in_connectors["b"] == dace.float32
    assert mul.out_connectors["t"] == dace.float32


def test_storage_only_output_pin_rounds_on_store() -> None:
    """A storage-only output rounds on store; the transient feeding it stays wide."""
    n = 64
    sdfg = _product_sdfg(n, "storage_only_output_pin")
    change_and_propagate_fp_types(
        sdfg, {"C": storage_only(dace.float16)}, storage_only=True
    )
    sdfg.validate()
    for name, desc in sdfg.arrays.items():
        assert not isinstance(desc.dtype, StorageOnly), name
    assert sdfg.arrays["T"].dtype == dace.float64
    rng = np.random.default_rng(1)
    A = rng.uniform(1.0, 2.0, n)
    B = rng.uniform(1.0, 2.0, n)
    C = np.zeros(n)
    sdfg(A=A, B=B, C=C)
    np.testing.assert_array_equal(C, (A * B).astype(np.float16).astype(np.float64))


def test_storage_only_transient_pin() -> None:
    """A storage-only pin on a transient rounds the stored value, not the compute."""
    n = 64
    sdfg = _product_sdfg(n, "storage_only_transient_pin")
    change_and_propagate_fp_types(
        sdfg, {"T": storage_only(dace.float16)}, storage_only=True
    )
    sdfg.validate()
    assert sdfg.arrays["T"].dtype == dace.float16
    assert "fp_casted_A_float16" not in sdfg.arrays
    rng = np.random.default_rng(2)
    A = rng.uniform(1.0, 2.0, n)
    B = rng.uniform(1.0, 2.0, n)
    C = np.zeros(n)
    sdfg(A=A, B=B, C=C)
    np.testing.assert_array_equal(C, (A * B).astype(np.float16).astype(np.float64))


def test_storage_only_scalar_pin() -> None:
    """A storage-only pin on a scalar stores the base type and computes wide."""
    sdfg = dace.SDFG("storage_only_scalar")
    sdfg.add_array("A", [1], dace.float64)
    sdfg.add_array("B", [1], dace.float64)
    sdfg.add_scalar("S", dace.float64, transient=True)
    state = sdfg.add_state("s")
    first = state.add_tasklet("t1", {"a"}, {"s"}, "s = a * 3")
    state.add_edge(state.add_read("A"), None, first, "a", dace.Memlet("A[0]"))
    state.add_edge(first, "s", state.add_write("S"), None, dace.Memlet("S"))
    second = state.add_tasklet("t2", {"s"}, {"b"}, "b = s + 0.5")
    state.add_edge(state.add_read("S"), None, second, "s", dace.Memlet("S"))
    state.add_edge(second, "b", state.add_write("B"), None, dace.Memlet("B[0]"))
    change_and_propagate_fp_types(
        sdfg, {"S": storage_only(dace.float32)}, storage_only=True
    )
    sdfg.validate()
    assert sdfg.arrays["S"].dtype == dace.float32
    A = np.array([1.1])
    B = np.zeros(1)
    sdfg(A=A, B=B)
    stored = np.float32(A[0] * 3).astype(np.float64)
    assert B[0] == stored + 0.5


def test_storage_only_pin_without_interface_preservation_takes_base() -> None:
    """preserve_interface=False: the argument itself takes the base type."""
    sdfg = _product_sdfg(8, "storage_only_no_interface")
    change_and_propagate_fp_types(
        sdfg,
        {"A": storage_only(dace.float16)},
        storage_only=True,
        preserve_interface=False,
    )
    sdfg.validate()
    assert sdfg.arrays["A"].dtype == dace.float16
    assert not isinstance(sdfg.arrays["A"].dtype, StorageOnly)
    assert "fp_casted_A_float16" not in sdfg.arrays


def test_storage_only_requires_storage_only() -> None:
    sdfg = _product_sdfg(8, "storage_only_requires_storage_only")
    with pytest.raises(ValueError, match="storage_only=True"):
        change_and_propagate_fp_types(sdfg, {"A": storage_only(dace.float16)})
    with pytest.raises(ValueError, match="storage-only"):
        change_and_propagate_fp_types(
            _product_sdfg(8, "storage_only_constant_type"), {}, constant_type=storage_only(dace.float16)
        )


def test_preexisting_storage_only_descriptor_without_storage_only_raises() -> None:
    """An SDFG already holding a StorageOnly descriptor requires storage_only=True."""
    sdfg = _product_sdfg(8, "storage_only_preexisting")
    sdfg.arrays["A"].dtype = storage_only(dace.float16)
    with pytest.raises(ValueError, match="storage_only"):
        change_and_propagate_fp_types(sdfg, {})


def test_lone_storage_only_descriptor_use_must_not_compute_storage_only() -> None:
    """A use reading only a storage-only descriptor has no strong input to join: the
    pass must reject it loudly instead of stamping a StorageOnly compute type on the
    tasklet (an unrepresentable C++ type that only fails at codegen)."""
    sdfg = dace.SDFG("lone_storage_only_descriptor")
    sdfg.add_array("A", [4], dace.float64)
    sdfg.add_array("B", [4], dace.float64)
    state = sdfg.add_state("s")
    tasklet = state.add_tasklet("t", {"a"}, {"b"}, "b = a")
    state.add_edge(state.add_read("A"), None, tasklet, "a", dace.Memlet("A[0]"))
    state.add_edge(tasklet, "b", state.add_write("B"), None, dace.Memlet("B[0]"))
    sdfg.arrays["A"].dtype = storage_only(dace.float16)
    with pytest.raises((ValueError, NotImplementedError)):
        change_and_propagate_fp_types(sdfg, {}, storage_only=True)


def test_control_flow_read_of_a_storage_only_container_raises() -> None:
    """A storage-only descriptor read in an interstate condition has no compute type to
    decode to: casting to its base would silently compute narrow."""
    sdfg = dace.SDFG("storage_only_control_flow")
    sdfg.add_array("A", [1], dace.float64)
    sdfg.add_array("B", [1], dace.float64)
    first = sdfg.add_state("first", is_start_block=True)
    second = sdfg.add_state("second")
    tasklet = first.add_tasklet("t", {"b"}, {"c"}, "c = b")
    first.add_edge(first.add_read("B"), None, tasklet, "b", dace.Memlet("B[0]"))
    first.add_edge(tasklet, "c", first.add_write("B"), None, dace.Memlet("B[0]"))
    sdfg.add_edge(first, second, dace.InterstateEdge(condition="A[0] > 0.0"))
    sdfg.arrays["A"].dtype = storage_only(dace.float16)
    with pytest.raises(ValueError, match="control flow reads storage-only"):
        change_and_propagate_fp_types(sdfg, {}, storage_only=True)


# ---------------------------------------------------------------------------
# A library node must never silently compute narrow.
# ---------------------------------------------------------------------------


def _exchange_sdfg(node: dace.sdfg.nodes.LibraryNode) -> dace.SDFG:
    sdfg = dace.SDFG(f"storage_only_{node.label}")
    sdfg.add_array("A", [4], dace.float64, transient=True)
    sdfg.add_array("B", [4], dace.float64, transient=True)
    state = sdfg.add_state("s")
    state.add_node(node)
    state.add_edge(state.add_read("A"), None, node, "_inbuffer", dace.Memlet("A[0:4]"))
    state.add_edge(node, "_outbuffer", state.add_write("B"), None, dace.Memlet("B[0:4]"))
    return sdfg


def test_mpi_exchange_moves_storage_only_data() -> None:
    """An Alltoall between two arrays of one storage type moves the narrow bytes as they are."""
    sdfg = _exchange_sdfg(Alltoall("exchange"))
    pins = {"A": storage_only(dace.float16), "B": storage_only(dace.float16)}
    change_and_propagate_fp_types(sdfg, pins, storage_only=True)
    assert sdfg.arrays["A"].dtype == sdfg.arrays["B"].dtype == dace.float16


_GN = 16


@dace.program
def _product(A: dace.float64[_GN, _GN], B: dace.float64[_GN, _GN], C: dace.float64[_GN, _GN]) -> None:
    C[:] = A @ B


def test_write_conflict_resolution_accumulates_at_the_compute_type() -> None:
    """A pure GEMM adds into a float64 accumulator and stores the float16 result once."""
    n = _GN
    sdfg = _product.to_sdfg()
    while found := [
        (node, state)
        for node, state in sdfg.all_nodes_recursive()
        if isinstance(node, dace.sdfg.nodes.LibraryNode)
    ]:
        for node, state in found:
            node.expand(state, "pure" if "pure" in node.implementations else None)
    pins = {name: storage_only(dace.float16) for name in ("A", "B", "C")}
    change_and_propagate_fp_types(sdfg, pins, storage_only=True)
    accumulators = [
        desc.dtype
        for sd in sdfg.all_sdfgs_recursive()
        for name, desc in sd.arrays.items()
        if name.endswith("_acc")
    ]
    assert accumulators == [dace.float64]

    rng = np.random.default_rng(0)
    a, b = rng.random((n, n)), rng.random((n, n))
    c = np.zeros((n, n))
    sdfg(A=a, B=b, C=c)
    a16, b16 = a.astype(np.float16).astype(np.float64), b.astype(np.float16).astype(np.float64)
    np.testing.assert_allclose(c, (a16 @ b16).astype(np.float16), rtol=1e-3)


def test_mpi_reduction_over_storage_only_data_raises() -> None:
    """An Allreduce sums, so it would compute at the storage type."""
    sdfg = _exchange_sdfg(Allreduce("sum"))
    pins = {"A": storage_only(dace.float16), "B": storage_only(dace.float16)}
    with pytest.raises(NotImplementedError, match="storage_only"):
        change_and_propagate_fp_types(sdfg, pins, storage_only=True)


def test_library_node_reading_storage_only_data_raises() -> None:
    """A Reduce over storage-only data would sum in place at the narrow type."""
    sdfg = dace.SDFG("storage_only_reduce")
    sdfg.add_array("A", [4], dace.float64)
    sdfg.add_scalar("S", dace.float64, transient=True)
    state = sdfg.add_state("s")
    reduce_node = state.add_reduce(
        "lambda a, b: a + b", axes=[0], identity=0
    )
    reduce_node.add_in_connector("_in")
    reduce_node.add_out_connector("_out")
    state.add_edge(
        state.add_read("A"), None, reduce_node, "_in", dace.Memlet("A[0:4]")
    )
    state.add_edge(
        reduce_node, "_out", state.add_write("S"), None, dace.Memlet("S")
    )
    with pytest.raises(NotImplementedError, match="storage_only"):
        change_and_propagate_fp_types(
            sdfg, {"A": storage_only(dace.float16)}, storage_only=True
        )


# ---------------------------------------------------------------------------
# JSON roundtrip, equality, forwarding, _is_fp.
# ---------------------------------------------------------------------------


def test_json_roundtrip() -> None:
    """The descriptor serializes as {"type": "storage_only", "base": ...}."""
    assert storage_only(dace.float16).to_json() == {
        "type": "storage_only",
        "base": dace.float16.to_json(),
    }
    assert StorageOnly.from_json(storage_only(dace.float16).to_json()) == storage_only(dace.float16)
    assert json_to_typeclass(storage_only(dace.float32).to_json()) == storage_only(dace.float32)
    with pytest.raises(TypeError):
        StorageOnly.from_json({"type": "float16"})
    for dtype in (dace.float16, float16sr, sfloat_e5m2, mpfr(128)):
        clone = dace.serialize.loads(dace.serialize.dumps(storage_only(dtype)))
        assert clone == storage_only(dtype)
        assert clone is storage_only(dtype)  # the factory is cached


@pytest.mark.parametrize(
    "dtype",
    [mpfr(64), *(storage_only(base) for base in (dace.float16, dace.bfloat16, float32sr, sfloat_e5m2, mpfr(64)))],
    ids=str,
)
def test_an_sdfg_keeps_its_types_through_json(dtype: typeclass) -> None:
    """Reproducer (never remove): a saved SDFG lost the storage_only wrapper, and one with an mpfr array did not
    load."""
    sdfg = dace.SDFG("saved")
    sdfg.add_array("A", [4], dtype)
    sdfg.add_scalar("s", dtype, transient=True)
    loaded = dace.SDFG.from_json(sdfg.to_json())
    assert loaded.arrays["A"].dtype == loaded.arrays["s"].dtype == dtype


def test_eq_hash_and_cached_factory() -> None:
    """Equality and hashing are by base; the factory is cached per base."""
    assert storage_only(dace.float16) is storage_only(dace.float16)
    assert StorageOnly(dace.float16) == storage_only(dace.float16)
    assert storage_only(dace.float16) != storage_only(dace.float32)
    assert storage_only(dace.float16) != dace.float16
    assert (storage_only(dace.float16) == "storage_only_float16") is False
    assert hash(storage_only(dace.float16)) == hash(storage_only(dace.float16))
    assert len({storage_only(dace.float16), storage_only(dace.float16), storage_only(dace.float32)}) == 2
    table = {storage_only(dace.float16): 1}
    assert table[storage_only(dace.float16)] == 1


def test_field_forwarding_matches_base() -> None:
    """type/bytes/ctype/as_ctypes/as_numpy_dtype mirror the base. ``dtype`` is the type itself, as for DaCe's types."""
    base = dace.float16
    wrapper = storage_only(base)
    assert wrapper.base is base
    assert wrapper.type is base.type
    assert wrapper.bytes == base.bytes
    assert base.dtype is base and wrapper.dtype is wrapper, "DaCe serializes dtype: the base would lose the wrapper"
    assert wrapper.ctype == base.ctype
    assert wrapper.ctype_unaligned == base.ctype_unaligned
    assert wrapper.as_ctypes() == base.as_ctypes()
    assert wrapper.as_numpy_dtype() == base.as_numpy_dtype()
    assert wrapper.to_string() == f"storage_only_{base.to_string()}"


def test_is_fp_accepts_storage_only_recursively() -> None:
    """StorageOnly of a float is fp; storage-only of a non-float is not."""
    assert _is_fp(storage_only(dace.float16))
    assert _is_fp(storage_only(dace.float32))
    assert _is_fp(storage_only(dace.float64))
    assert _is_fp(storage_only(float16sr))
    assert _is_fp(storage_only(mpfr(64)))
    assert _is_fp(storage_only(sfloat_e5m2))
    assert not _is_fp(storage_only(dace.int32))
    assert not _is_fp(None)
    assert not _is_fp(dace.int32)
