# Copyright 2026 ETH Zurich and the FP-Arena authors. All rights reserved.
"""Weak storage types: promotion join, pin locations, and lowering errors.

A weak type is the identity of the promotion join, its descriptor allocates
like ``base``, and every use computes at the join of the other (strong)
inputs, or at the site's original type when there is no other input.
"""

import dace
import numpy as np
import pytest
from dace.dtypes import json_to_typeclass, typeclass

import fp_arena  # noqa: F401  (importing registers the types into DaCe)
from fp_arena.dtypes import Weak, float16sr, float32sr, mpfr, weak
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
# Promotion: weak is the identity of the join.
# ---------------------------------------------------------------------------


def test_weak_plus_strong_both_orders() -> None:
    """weak(X) join T == T whichever side the weak type is on."""
    rules = DEFAULT_PROMOTION_RULES
    assert _promote(weak(dace.float16), dace.float64, rules) == dace.float64
    assert _promote(dace.float64, weak(dace.float16), rules) == dace.float64
    assert _promote(weak(dace.float32), dace.float32, rules) == dace.float32
    assert _promote(dace.float32, weak(dace.float32), rules) == dace.float32
    assert _promote(weak(dace.float64), dace.float16, rules) == dace.float16


def test_weak_plus_weak_wider_and_narrower() -> None:
    """weak(X) join weak(Y) == weak(X join Y), so width still matters."""
    rules = DEFAULT_PROMOTION_RULES
    assert _promote(weak(dace.float16), weak(dace.float32), rules) == weak(
        dace.float32
    )
    assert _promote(weak(dace.float32), weak(dace.float16), rules) == weak(
        dace.float32
    )
    assert _promote(weak(dace.float16), weak(dace.float16), rules) == weak(
        dace.float16
    )
    result = _promote(weak(dace.float16), weak(dace.float32), rules)
    assert isinstance(result, Weak)


def test_weak_plus_none_is_weak() -> None:
    """weak(X) join None == weak(X): a lone weak input stays weak."""
    rules = DEFAULT_PROMOTION_RULES
    assert _promote(weak(dace.float16), None, rules) == weak(dace.float16)
    assert _promote(None, weak(dace.float16), rules) == weak(dace.float16)


def test_weak_of_sr_type() -> None:
    """A weak wrapper around an SR type recurses: identity still holds."""
    rules = DEFAULT_PROMOTION_RULES
    assert _is_fp(weak(float16sr))
    assert _promote(weak(float16sr), dace.float64, rules) == dace.float64
    assert _promote(dace.float64, weak(float16sr), rules) == dace.float64
    assert _promote(weak(float16sr), weak(float32sr), rules) == weak(float32sr)
    assert _promote(weak(float16sr), weak(float16sr), rules) == weak(float16sr)


def test_weak_of_mpfr() -> None:
    """A weak wrapper around mpfr: strong decides, wider mpfr wins."""
    rules = DEFAULT_PROMOTION_RULES
    low = mpfr(64)
    high = mpfr(128)
    assert _is_fp(weak(low))
    assert _promote(weak(low), dace.float64, rules) == dace.float64
    assert _promote(dace.float64, weak(low), rules) == dace.float64
    joined = _promote(weak(low), weak(high), rules)
    assert isinstance(joined, Weak)
    assert joined.base.precision == 128


def test_three_way_join_weak_in_middle() -> None:
    """Folding strong-weak-strong must equal folding without the weak type."""
    rules = DEFAULT_PROMOTION_RULES

    def fold(types: list[typeclass]) -> typeclass | None:
        acc: typeclass | None = None
        for dtype in types:
            acc = _promote(acc, dtype, rules)
        return acc

    assert fold([dace.float32, weak(dace.float16), dace.float64]) == dace.float64
    assert fold([weak(dace.float16), dace.float16, dace.float64]) == dace.float64
    assert fold([dace.float64, weak(dace.float32), dace.float16]) == dace.float64
    assert fold([weak(dace.float16), weak(dace.float32)]) == weak(dace.float32)
    assert fold([weak(dace.float16)]) == weak(dace.float16)


def test_weak_plus_non_float_ignored_at_use() -> None:
    """An integer input contributes no compute type next to a weak pin."""
    sdfg = dace.SDFG("weak_int_use")
    sdfg.add_array("A", [1], dace.float64)
    sdfg.add_array("I", [1], dace.int32)
    sdfg.add_array("B", [1], dace.float64)
    state = sdfg.add_state("s")
    tasklet = state.add_tasklet("t", {"a", "i"}, {"b"}, "b = a + i")
    state.add_edge(state.add_read("A"), None, tasklet, "a", dace.Memlet("A[0]"))
    state.add_edge(state.add_read("I"), None, tasklet, "i", dace.Memlet("I[0]"))
    state.add_edge(tasklet, "b", state.add_write("B"), None, dace.Memlet("B[0]"))
    change_and_propagate_fp_types(
        sdfg, {"A": weak(dace.float16)}, storage_only=True
    )
    sdfg.validate()
    assert sdfg.arrays["B"].dtype == dace.float64
    A = np.full(1, 1.5)
    I = np.ones(1, dtype=np.int32)
    B = np.zeros(1)
    sdfg(A=A, I=I, B=B)
    np.testing.assert_array_equal(B, np.full(1, 2.5))


# ---------------------------------------------------------------------------
# Descriptor semantics: the descriptor takes weak.base, never a Weak.
# ---------------------------------------------------------------------------


def test_no_descriptor_keeps_a_weak_type() -> None:
    """After lowering, the SDFG never stores a Weak descriptor."""
    sdfg = _product_sdfg(8, "weak_no_descriptor")
    change_and_propagate_fp_types(
        sdfg,
        {"A": weak(dace.float16), "B": weak(dace.float16)},
        storage_only=True,
    )
    sdfg.validate()
    for name, desc in sdfg.arrays.items():
        assert not isinstance(desc.dtype, Weak), name
    assert sdfg.arrays["fp_casted_A_float16"].dtype == dace.float16
    assert sdfg.arrays["fp_casted_B_float16"].dtype == dace.float16
    assert sdfg.arrays["T"].dtype == dace.float64


def test_use_without_strong_input_computes_at_original_type() -> None:
    """A lone weak input must not drag the use down to the storage type."""
    sdfg = dace.SDFG("weak_lone_input")
    sdfg.add_array("A", [1], dace.float64)
    sdfg.add_array("B", [1], dace.float64)
    state = sdfg.add_state("s")
    tasklet = state.add_tasklet("t", {"a"}, {"b"}, "b = a + 1e-8")
    state.add_edge(state.add_read("A"), None, tasklet, "a", dace.Memlet("A[0]"))
    state.add_edge(tasklet, "b", state.add_write("B"), None, dace.Memlet("B[0]"))
    change_and_propagate_fp_types(
        sdfg, {"A": weak(dace.float16)}, storage_only=True
    )
    sdfg.validate()
    assert sdfg.arrays["B"].dtype == dace.float64
    A = np.ones(1)
    B = np.zeros(1)
    sdfg(A=A, B=B)
    # fp16 compute would round 1 + 1e-8 back to 1.
    assert B[0] == 1.0 + 1e-8
    assert B[0] != 1.0


def test_three_way_sdfg_weak_in_middle_computes_wide() -> None:
    """weak f16 + strong f32 + strong f64 computes at f64, not f32."""
    n = 4
    sdfg = dace.SDFG("weak_middle_three_way")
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
        sdfg, {"A": weak(dace.float16)}, storage_only=True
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


def test_weak_input_pin_stores_narrow_computes_wide() -> None:
    """The end-to-end promise: store fp16, compute fp64."""
    n = 64
    sdfg = _product_sdfg(n, "weak_input_pin")
    change_and_propagate_fp_types(
        sdfg,
        {"A": weak(dace.float16), "B": weak(dace.float16)},
        storage_only=True,
    )
    sdfg.validate()
    assert sdfg.arrays["T"].dtype == dace.float64
    rng = np.random.default_rng(0)
    A = rng.uniform(1.0, 2.0, n)
    B = rng.uniform(1.0, 2.0, n)
    C = np.zeros(n)
    sdfg(A=A, B=B, C=C)
    A16 = A.astype(np.float16)
    B16 = B.astype(np.float16)
    np.testing.assert_array_equal(C, A16.astype(np.float64) * B16.astype(np.float64))
    # A silently-narrow computation would match the fp16 product instead.
    assert not np.array_equal(C, (A16 * B16).astype(np.float64))


def test_weak_output_pin_rounds_on_store() -> None:
    """A weak output rounds on store; the transient feeding it stays wide."""
    n = 64
    sdfg = _product_sdfg(n, "weak_output_pin")
    change_and_propagate_fp_types(
        sdfg, {"C": weak(dace.float16)}, storage_only=True
    )
    sdfg.validate()
    for name, desc in sdfg.arrays.items():
        assert not isinstance(desc.dtype, Weak), name
    assert sdfg.arrays["T"].dtype == dace.float64
    rng = np.random.default_rng(1)
    A = rng.uniform(1.0, 2.0, n)
    B = rng.uniform(1.0, 2.0, n)
    C = np.zeros(n)
    sdfg(A=A, B=B, C=C)
    np.testing.assert_array_equal(C, (A * B).astype(np.float16).astype(np.float64))


def test_weak_transient_pin() -> None:
    """A weak pin on a transient rounds the stored value, not the compute."""
    n = 64
    sdfg = _product_sdfg(n, "weak_transient_pin")
    change_and_propagate_fp_types(
        sdfg, {"T": weak(dace.float16)}, storage_only=True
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


def test_weak_scalar_pin() -> None:
    """A weak pin on a scalar stores the base type and computes wide."""
    sdfg = dace.SDFG("weak_scalar")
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
        sdfg, {"S": weak(dace.float32)}, storage_only=True
    )
    sdfg.validate()
    assert sdfg.arrays["S"].dtype == dace.float32
    A = np.array([1.1])
    B = np.zeros(1)
    sdfg(A=A, B=B)
    stored = np.float32(A[0] * 3).astype(np.float64)
    assert B[0] == stored + 0.5


def test_weak_pin_without_interface_preservation_takes_base() -> None:
    """preserve_interface=False: the argument itself takes the base type."""
    sdfg = _product_sdfg(8, "weak_no_interface")
    change_and_propagate_fp_types(
        sdfg,
        {"A": weak(dace.float16)},
        storage_only=True,
        preserve_interface=False,
    )
    sdfg.validate()
    assert sdfg.arrays["A"].dtype == dace.float16
    assert not isinstance(sdfg.arrays["A"].dtype, Weak)
    assert "fp_casted_A_float16" not in sdfg.arrays


def test_weak_pin_without_storage_only_raises() -> None:
    """A Weak pin requires storage_only=True."""
    sdfg = _product_sdfg(8, "weak_pin_no_storage_only")
    with pytest.raises(ValueError, match="storage_only"):
        change_and_propagate_fp_types(sdfg, {"A": weak(dace.float16)})


def test_preexisting_weak_descriptor_without_storage_only_raises() -> None:
    """An SDFG already holding a Weak descriptor requires storage_only=True."""
    sdfg = _product_sdfg(8, "weak_preexisting")
    sdfg.arrays["A"].dtype = weak(dace.float16)
    with pytest.raises(ValueError, match="storage_only"):
        change_and_propagate_fp_types(sdfg, {})


def test_lone_weak_descriptor_use_must_not_compute_weak() -> None:
    """A use reading only a weak descriptor has no strong input to join: the
    pass must reject it loudly instead of stamping a Weak compute type on the
    tasklet (an unrepresentable C++ type that only fails at codegen)."""
    sdfg = dace.SDFG("lone_weak_descriptor")
    sdfg.add_array("A", [4], dace.float64)
    sdfg.add_array("B", [4], dace.float64)
    state = sdfg.add_state("s")
    tasklet = state.add_tasklet("t", {"a"}, {"b"}, "b = a")
    state.add_edge(state.add_read("A"), None, tasklet, "a", dace.Memlet("A[0]"))
    state.add_edge(tasklet, "b", state.add_write("B"), None, dace.Memlet("B[0]"))
    sdfg.arrays["A"].dtype = weak(dace.float16)
    with pytest.raises((ValueError, NotImplementedError)):
        change_and_propagate_fp_types(sdfg, {}, storage_only=True)


# ---------------------------------------------------------------------------
# A library node must never silently compute narrow.
# ---------------------------------------------------------------------------

def test_library_node_reading_weak_data_raises() -> None:
    """A Reduce over weak storage would sum in place at the narrow type."""
    sdfg = dace.SDFG("weak_reduce")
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
            sdfg, {"A": weak(dace.float16)}, storage_only=True
        )


# ---------------------------------------------------------------------------
# JSON roundtrip, equality, forwarding, _is_fp.
# ---------------------------------------------------------------------------


def test_json_roundtrip() -> None:
    """The descriptor serializes as {"type": "weak", "base": ...}."""
    assert weak(dace.float16).to_json() == {
        "type": "weak",
        "base": dace.float16.to_json(),
    }
    assert Weak.from_json(weak(dace.float16).to_json()) == weak(dace.float16)
    assert json_to_typeclass(weak(dace.float32).to_json()) == weak(dace.float32)
    # An mpfr base serializes into the weak envelope, but mpfr itself has no
    # DaCe serializer entry (pre-existing gap), so only the envelope is checked.
    assert weak(mpfr(128)).to_json() == {
        "type": "weak",
        "base": {"type": "mpfr", "precision": 128},
    }
    with pytest.raises(TypeError):
        Weak.from_json({"type": "float16"})


def test_eq_hash_and_cached_factory() -> None:
    """Equality and hashing are by base; the factory is cached per base."""
    assert weak(dace.float16) is weak(dace.float16)
    assert Weak(dace.float16) == weak(dace.float16)
    assert weak(dace.float16) != weak(dace.float32)
    assert weak(dace.float16) != dace.float16
    assert (weak(dace.float16) == "weak_float16") is False
    assert hash(weak(dace.float16)) == hash(weak(dace.float16))
    assert len({weak(dace.float16), weak(dace.float16), weak(dace.float32)}) == 2
    table = {weak(dace.float16): 1}
    assert table[weak(dace.float16)] == 1


def test_field_forwarding_matches_base() -> None:
    """type/bytes/dtype/ctype/as_ctypes/as_numpy_dtype mirror the base."""
    base = dace.float16
    wrapper = weak(base)
    assert wrapper.type == base.type
    assert wrapper.bytes == base.bytes
    assert wrapper.dtype == base.dtype
    assert wrapper.ctype == base.ctype
    assert wrapper.ctype_unaligned == base.ctype_unaligned
    assert wrapper.as_ctypes() == base.as_ctypes()
    assert wrapper.as_numpy_dtype() == base.as_numpy_dtype()
    assert wrapper.to_string() == f"weak_{base.to_string()}"


def test_is_fp_accepts_weak_recursively() -> None:
    """Weak of a float is fp; weak of a non-float is not."""
    assert _is_fp(weak(dace.float16))
    assert _is_fp(weak(dace.float32))
    assert _is_fp(weak(dace.float64))
    assert _is_fp(weak(float16sr))
    assert _is_fp(weak(mpfr(64)))
    assert not _is_fp(weak(dace.int32))
    assert not _is_fp(None)
    assert not _is_fp(dace.int32)
