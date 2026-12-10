# Copyright 2026 ETH Zurich and the FP-Arena authors. All rights reserved.
# DaCe annotations name symbols (dace.float64[N]): valid DaCe, not type expressions.
# pyright: reportInvalidTypeForm=false
"""Storage floats in DaCe: the C++ template against the numpy reference, and storage-only retyping."""

import pickle

import dace
import numpy as np
import pytest
from dace.sdfg.nodes import full_class_path

import fp_arena
from fp_arena import StorageFormat, change_and_propagate_fp_types, storage_float
from fp_arena.search import registry
from fp_arena.storage import decode, encode, quantize

FORMATS = [
    StorageFormat(5, 2),
    StorageFormat(4, 3),
    StorageFormat(3, 4, signed=False),
    StorageFormat(5, 10),
    StorageFormat(8, 7),
    StorageFormat(8, 23),
    StorageFormat(10, 40),
    StorageFormat(7, 52),
    StorageFormat(1, 0),
]


def _codec_sdfg(fmt: StorageFormat, src: dace.dtypes.typeclass, n: int, suffix: str = "") -> dace.SDFG:
    """``S[i] = sfloat(X[i])`` (raw bits out) and ``D[i] = double(B[i])`` (raw bits in)."""
    tc = storage_float(fmt.e, fmt.m, fmt.signed)
    # Every SDFG gets its own name: same-named SDFGs share a build folder.
    sdfg = dace.SDFG(f"codec_{fmt.key}_{src.to_string()}{suffix}")
    sdfg.add_array("X", [n], src)
    sdfg.add_array("S", [n], tc)
    sdfg.add_array("B", [n], tc)
    sdfg.add_array("D", [n], dace.float64)
    state = sdfg.add_state()
    state.add_mapped_tasklet(
        "enc",
        dict(i=f"0:{n}"),
        dict(x=dace.Memlet("X[i]")),
        f"s = dace.{tc.to_string()}(x)",
        dict(s=dace.Memlet("S[i]")),
        external_edges=True,
    )
    state.add_mapped_tasklet(
        "dec",
        dict(i=f"0:{n}"),
        dict(b=dace.Memlet("B[i]")),
        "d = dace.float64(b)",
        dict(d=dace.Memlet("D[i]")),
        external_edges=True,
    )
    return sdfg


def _inputs(fmt: StorageFormat) -> np.ndarray:
    rng = np.random.default_rng(0)
    if fmt.total_bits <= 16:
        mags = np.unique(np.abs(decode(np.arange(1 << fmt.total_bits).astype(fmt.storage_dtype), fmt, np.float64)))
    else:
        mags = np.exp2(rng.uniform(fmt.min_exponent, min(fmt.max_exponent, 1000), 4000)) * rng.uniform(1, 2, 4000)
        mags = np.unique(quantize(mags, fmt))
    mids = (mags[:-1] + mags[1:]) / 2
    xs = np.concatenate(
        [
            mags,
            mids,
            np.nextafter(mids, np.inf),
            np.nextafter(mids, -np.inf),
            [fmt.max * 1.5, fmt.min_normal / 2, np.nextafter(fmt.min_normal / 2, 1), 0.0, np.inf, 5e-324],
            np.exp2(rng.uniform(fmt.min_exponent - 2, min(fmt.max_exponent + 1, 1023), 2000)),
        ]
    )
    return np.concatenate([xs, -xs, [np.nan, -0.0]])


@pytest.mark.parametrize("fmt", FORMATS, ids=lambda f: f.key)
def test_cpp_matches_reference(fmt: StorageFormat) -> None:
    xs = _inputs(fmt)
    bits = (
        np.arange(1 << fmt.total_bits).astype(fmt.storage_dtype)
        if fmt.total_bits <= 16
        else encode(xs, fmt)
    )
    n = max(len(xs), len(bits))
    xs = np.resize(xs, n).copy()
    bits = np.resize(bits, n).copy()
    S = np.zeros(n, fmt.storage_dtype)
    D = np.zeros(n)
    _codec_sdfg(fmt, dace.float64, n)(X=xs, S=S, B=bits, D=D)
    np.testing.assert_array_equal(S, encode(xs, fmt))
    np.testing.assert_array_equal(D.view(np.uint64), decode(bits, fmt, np.float64).view(np.uint64))


@pytest.mark.parametrize("fmt", [StorageFormat(5, 2), StorageFormat(8, 7)], ids=lambda f: f.key)
def test_cpp_float_input(fmt: StorageFormat) -> None:
    """The float32 constructor (a float path, or via double) rounds once, like the reference."""
    xs = _inputs(fmt).astype(np.float32)
    n = len(xs)
    S = np.zeros(n, fmt.storage_dtype)
    B = np.zeros(n, fmt.storage_dtype)
    D = np.zeros(n)
    _codec_sdfg(fmt, dace.float32, n)(X=xs, S=S, B=B, D=D)
    np.testing.assert_array_equal(S, encode(xs, fmt))


def _product_sdfg(n: int, name: str) -> dace.SDFG:
    @dace.program
    def product(A: dace.float64[n], B: dace.float64[n], C: dace.float64[n]) -> None:
        T = np.ndarray([n], dace.float64)
        T[:] = A * B
        C[:] = T

    sdfg = product.to_sdfg(simplify=True)
    sdfg.name = name  # unique per test: same-named SDFGs share a build folder
    return sdfg


def test_storage_only_computes_at_the_original_type() -> None:
    n = 64
    sdfg = _product_sdfg(n, "product_storage_only")
    e5m2 = fp_arena.sfloat_e5m2
    change_and_propagate_fp_types(sdfg, {"A": e5m2, "B": e5m2}, storage_only=True)
    sdfg.validate()
    assert sdfg.arrays["fp_casted_A_sfloat_e5m2"].dtype == e5m2

    rng = np.random.default_rng(0)
    A = rng.uniform(1.0, 2.0, n)
    B = rng.uniform(1.0, 2.0, n)
    C = np.zeros(n)
    sdfg(A=A, B=B, C=C)
    fmt = e5m2.format
    np.testing.assert_array_equal(C, quantize(A, fmt) * quantize(B, fmt))


def test_storage_only_rounds_stores_without_preserving_the_interface() -> None:
    n = 64
    sdfg = _product_sdfg(n, "product_raw_bits")
    tc = storage_float(4, 3)
    change_and_propagate_fp_types(sdfg, {"C": tc}, storage_only=True, preserve_interface=False)
    rng = np.random.default_rng(1)
    A = rng.uniform(1.0, 2.0, n)
    B = rng.uniform(1.0, 2.0, n)
    C = np.zeros(n, np.uint8)  # the caller passes and reads raw bits
    sdfg(A=A, B=B, C=C)
    np.testing.assert_array_equal(C, encode(A * B, tc.format))


def test_storage_only_with_float32_original_computes_in_float32() -> None:
    n = 32

    @dace.program
    def scale(A: dace.float32[n], C: dace.float32[n]) -> None:
        C[:] = A * np.float32(3.0)

    sdfg = scale.to_sdfg(simplify=True)
    tc = fp_arena.sfloat_e8m7  # decodes through double, computes in float32
    change_and_propagate_fp_types(sdfg, {"A": tc}, storage_only=True)
    A = np.random.default_rng(2).uniform(-4, 4, n).astype(np.float32)
    C = np.zeros(n, np.float32)
    sdfg(A=A, C=C)
    np.testing.assert_array_equal(C, quantize(A, tc.format).astype(np.float32) * np.float32(3.0))


def test_storage_only_mixed_with_fp64_scalars_and_literals() -> None:
    n = 16

    @dace.program
    def axpy(A: dace.float64[n], C: dace.float64[n], alpha: dace.float64) -> None:
        C[:] = alpha * A + 0.1

    sdfg = axpy.to_sdfg(simplify=True)
    tc = fp_arena.sfloat_e5m2
    change_and_propagate_fp_types(sdfg, {"A": tc}, storage_only=True)
    A = np.random.default_rng(3).uniform(-4, 4, n)
    C = np.zeros(n)
    sdfg(A=A, C=C, alpha=1.7)
    np.testing.assert_array_equal(C, 1.7 * quantize(A, tc.format) + 0.1)


def test_storage_only_float16_original_casts_through_double() -> None:
    n = 16

    @dace.program
    def double_it(A: dace.float16[n], C: dace.float16[n]) -> None:
        C[:] = A + A

    sdfg = double_it.to_sdfg(simplify=True)
    tc = fp_arena.sfloat_e5m2
    change_and_propagate_fp_types(sdfg, {"A": tc}, storage_only=True)
    A = np.random.default_rng(4).uniform(-4, 4, n).astype(np.float16)
    C = np.zeros(n, np.float16)
    sdfg(A=A, C=C)
    q = quantize(A, tc.format).astype(np.float16)
    np.testing.assert_array_equal(C, q + q)


def test_storage_only_interstate_read_is_decoded() -> None:
    n = 8
    sdfg = dace.SDFG("interstate_read")
    sdfg.add_array("A", [n], dace.float64)
    sdfg.add_array("C", [1], dace.float64)
    sdfg.add_symbol("s", dace.float64)
    first = sdfg.add_state("first")
    second = sdfg.add_state("second")
    sdfg.add_edge(first, second, dace.InterstateEdge(assignments={"s": "A[2]"}))
    t = second.add_tasklet("w", {}, {"c"}, "c = s * 2.0")
    second.add_edge(t, "c", second.add_write("C"), None, dace.Memlet("C[0]"))

    tc = fp_arena.sfloat_e5m2
    change_and_propagate_fp_types(sdfg, {"A": tc}, storage_only=True)
    assignments = [e.data.assignments for e in sdfg.all_interstate_edges() if e.data.assignments]
    assert any("float64(fp_casted_A_sfloat_e5m2[2])" in str(a.get("s")) for a in assignments)
    A = np.linspace(0.3, 3.3, n).copy()
    C = np.zeros(1)
    sdfg(A=A, C=C)
    assert C[0] == 2 * quantize(A[2], tc.format)


def test_storage_float_requires_storage_only() -> None:
    sdfg = _product_sdfg(8, "product_requires_storage_only")
    with pytest.raises(ValueError, match="storage-only"):
        change_and_propagate_fp_types(sdfg, {"A": fp_arena.sfloat_e5m2})
    with pytest.raises(ValueError, match="storage-only"):
        change_and_propagate_fp_types(_product_sdfg(8, "product_constant_type"), {}, constant_type=fp_arena.sfloat_e5m2)


def test_storage_only_missing_promotion_rule_raises() -> None:
    n = 8

    @dace.program
    def mixed(A: dace.float64[n], B: dace.float32[n], C: dace.float64[n]) -> None:
        C[:] = A * B

    sdfg = mixed.to_sdfg(simplify=True)
    with pytest.raises(ValueError, match="compute type cannot be determined"):
        change_and_propagate_fp_types(
            sdfg, {"A": fp_arena.sfloat_e5m2}, promotion_rules={}, storage_only=True
        )


def test_storage_only_integer_store() -> None:
    n = 8

    @dace.program
    def iota(C: dace.float64[n]) -> None:
        for i in dace.map[0:n]:
            C[i] = i

    sdfg = iota.to_sdfg(simplify=True)
    tc = fp_arena.sfloat_e3m4
    change_and_propagate_fp_types(sdfg, {"C": tc}, storage_only=True)
    C = np.zeros(n)
    sdfg(C=C)
    np.testing.assert_array_equal(C, quantize(np.arange(n), tc.format))


def test_typeclass_identity_serialization_and_pickle() -> None:
    tc = storage_float(5, 2)
    assert tc is fp_arena.sfloat_e5m2 is dace.sfloat_e5m2
    assert storage_float(3, 4, signed=False).ctype == "fp_arena::storage_float<3, 4, false>"
    assert tc.compute_typeclass == dace.float32
    assert storage_float(8, 7).compute_typeclass == dace.float64
    assert pickle.loads(pickle.dumps(tc)) is tc
    assert int(tc(1.0)) == 0x3C
    assert dace.dtypes.result_type_of(tc, dace.int32) == dace.float32

    sdfg = _product_sdfg(8, "product_serialization")
    change_and_propagate_fp_types(sdfg, {"A": tc}, storage_only=True)
    clone = dace.SDFG.from_json(sdfg.to_json())
    assert clone.arrays["fp_casted_A_sfloat_e5m2"].dtype is tc


def test_registry_keys() -> None:
    assert registry.to_typeclass("e5m2") is fp_arena.sfloat_e5m2
    assert registry.to_typeclass("e3m4u") is storage_float(3, 4, False)
    assert registry.key_of(storage_float(10, 40)) == "e10m40"
    assert registry.is_storage("e5m2") and not registry.is_storage("fp16")


def test_storage_only_keeps_default_compiler_flags() -> None:
    sdfg = _product_sdfg(8, "product_flags")
    change_and_propagate_fp_types(sdfg, {"A": fp_arena.sfloat_e5m2}, storage_only=True)
    envs = fp_arena.required_environments(sdfg)
    assert full_class_path(fp_arena.FPArenaStorage) in envs
    assert full_class_path(fp_arena.FPArenaSR) not in envs
    assert not fp_arena.needs_precise_math(sdfg)


@pytest.mark.gpu
def test_cpp_matches_reference_on_gpu() -> None:
    fmt = StorageFormat(5, 2)
    xs = _inputs(fmt)
    bits = np.resize(np.arange(256).astype(np.uint8), len(xs)).copy()
    sdfg = _codec_sdfg(fmt, dace.float64, len(xs), suffix="_gpu")
    sdfg.apply_gpu_transformations()
    S = np.zeros(len(xs), np.uint8)
    D = np.zeros(len(xs))
    sdfg(X=xs, S=S, B=bits, D=D)
    np.testing.assert_array_equal(S, encode(xs, fmt))
    np.testing.assert_array_equal(D, decode(bits, fmt, np.float64))
