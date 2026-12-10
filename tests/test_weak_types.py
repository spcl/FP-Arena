# Copyright 2026 ETH Zurich and the FP-Arena authors. All rights reserved.
"""Weak storage types: promotion, JSON, and storage-only retyping."""

import dace
import numpy as np
import pytest

import fp_arena
from fp_arena import weak
from fp_arena.dtypes import Weak
from fp_arena.transformations.change_and_propagate_fp_types import (
    DEFAULT_PROMOTION_RULES,
    _is_fp,
    _promote,
    change_and_propagate_fp_types,
)


def test_promotion_weak_is_the_join_identity() -> None:
    """A weak type contributes nothing to a join with a strong type, on either side."""
    assert (
        _promote(weak(dace.float16), dace.float64, DEFAULT_PROMOTION_RULES)
        == dace.float64
    )
    assert (
        _promote(dace.float64, weak(dace.float16), DEFAULT_PROMOTION_RULES)
        == dace.float64
    )
    assert (
        _promote(weak(dace.float16), dace.float16, DEFAULT_PROMOTION_RULES)
        == dace.float16
    )


def test_promotion_two_weak_types_join_their_bases() -> None:
    joined = _promote(weak(dace.float16), weak(dace.float32), DEFAULT_PROMOTION_RULES)
    assert isinstance(joined, Weak)
    assert joined == weak(dace.float32)


def test_promotion_weak_with_none_keeps_weak() -> None:
    assert _promote(weak(dace.float16), None, DEFAULT_PROMOTION_RULES) == weak(
        dace.float16
    )
    assert _promote(None, weak(dace.float16), DEFAULT_PROMOTION_RULES) == weak(
        dace.float16
    )


def test_weak_factory_is_cached_and_forwards_its_base() -> None:
    w = weak(dace.float16)
    assert w is weak(dace.float16)
    assert w.base is dace.float16
    assert w.type is dace.float16.type
    assert w.bytes == dace.float16.bytes
    assert w.dtype == dace.float16.dtype
    assert w.ctype == dace.float16.ctype
    assert w.ctype_unaligned == dace.float16.ctype_unaligned
    assert w.as_ctypes() == dace.float16.as_ctypes()
    assert w.as_numpy_dtype() == dace.float16.as_numpy_dtype()
    assert w.to_string() == "weak_float16"


def test_weak_json_roundtrip() -> None:
    for w in (weak(dace.float16), weak(fp_arena.float16sr), weak(fp_arena.sfloat_e5m2)):
        clone = dace.serialize.loads(dace.serialize.dumps(w))
        assert clone == w
        assert clone is w  # the factory is cached


def test_is_fp_accepts_weak() -> None:
    assert _is_fp(weak(dace.float16))
    assert _is_fp(weak(fp_arena.sfloat_e5m2))
    assert not _is_fp(weak(dace.int32))
    assert not _is_fp(None)


def _product_sdfg(n: int, name: str) -> dace.SDFG:
    """C = A * B elementwise, all fp64 and non-transient, through a transient T."""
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


def test_weak_requires_storage_only() -> None:
    sdfg = _product_sdfg(8, "weak_requires_storage_only")
    with pytest.raises(ValueError, match="storage_only=True"):
        change_and_propagate_fp_types(sdfg, {"A": weak(dace.float16)})
    with pytest.raises(ValueError, match="storage-only"):
        change_and_propagate_fp_types(
            _product_sdfg(8, "weak_constant_type"), {}, constant_type=weak(dace.float16)
        )


def test_weak_storage_only_computes_at_the_original_type() -> None:
    """A, B stored as fp16 through a weak pin: the product is computed in fp64."""
    n = 64
    sdfg = _product_sdfg(n, "weak_storage_only_product")
    change_and_propagate_fp_types(
        sdfg, {"A": weak(dace.float16), "B": weak(dace.float16)}, storage_only=True
    )
    sdfg.validate()

    assert sdfg.arrays["fp_casted_A_float16"].dtype == dace.float16
    assert sdfg.arrays["fp_casted_B_float16"].dtype == dace.float16
    assert sdfg.arrays["T"].dtype == dace.float64
    assert sdfg.arrays["C"].dtype == dace.float64
    # The weak descriptors are lowered to their base type.
    assert not any(isinstance(desc.dtype, Weak) for desc in sdfg.arrays.values())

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


def test_weak_input_computes_at_the_join_of_the_other_inputs() -> None:
    """A weak fp16 input (fp64 original) next to an fp32 input: the use computes in fp32,
    the join of the strong inputs, not at A's fp64 original."""
    n = 8
    sdfg = dace.SDFG("weak_join_of_strong_inputs")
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
    change_and_propagate_fp_types(sdfg, {"A": weak(dace.float16)}, storage_only=True)
    (mul,) = [
        node
        for st in sdfg.states()
        for node in st.nodes()
        if isinstance(node, dace.nodes.Tasklet) and node.label == "mul"
    ]
    assert mul.in_connectors["a"] == dace.float32
    assert mul.in_connectors["b"] == dace.float32
    assert mul.out_connectors["t"] == dace.float32


def test_control_flow_read_of_a_weak_container_raises() -> None:
    """A weak descriptor read in an interstate condition has no compute type to
    decode to: casting to its base would silently compute narrow."""
    sdfg = dace.SDFG("weak_control_flow")
    sdfg.add_array("A", [1], dace.float64)
    sdfg.add_array("B", [1], dace.float64)
    first = sdfg.add_state("first", is_start_block=True)
    second = sdfg.add_state("second")
    tasklet = first.add_tasklet("t", {"b"}, {"c"}, "c = b")
    first.add_edge(first.add_read("B"), None, tasklet, "b", dace.Memlet("B[0]"))
    first.add_edge(tasklet, "c", first.add_write("B"), None, dace.Memlet("B[0]"))
    sdfg.add_edge(first, second, dace.InterstateEdge(condition="A[0] > 0.0"))
    sdfg.arrays["A"].dtype = weak(dace.float16)
    with pytest.raises(ValueError, match="control flow reads weak"):
        change_and_propagate_fp_types(sdfg, {}, storage_only=True)
