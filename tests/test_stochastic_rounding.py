# Copyright 2024-2026 ETH Zurich and the FP-Arena authors. All rights reserved.
"""
Statistical correctness tests for the FP-Arena stochastic-rounding types,
exercised end-to-end through DaCe (build -> compile -> run).
"""

import dace
import numpy as np

import fp_arena


def _cast_sdfg(
    name: str, in_dtype: dace.dtypes.typeclass, out_dtype: dace.dtypes.typeclass, n: int
) -> dace.SDFG:
    """Build an SDFG that casts every element of ``A`` (``in_dtype``) into ``C`` (``out_dtype``)."""
    sdfg = dace.SDFG(name)
    sdfg.add_array("A", [n], in_dtype)
    sdfg.add_array("C", [n], out_dtype)
    state = sdfg.add_state()
    a = state.add_read("A")
    c = state.add_write("C")
    me, mx = state.add_map("cast", dict(i=f"0:{n}"))
    tasklet = state.add_tasklet(
        "cast",
        {"inp"},
        {"out"},
        f"out = static_cast<{out_dtype.ctype}>(inp);",
        dace.Language.CPP,
    )
    state.add_memlet_path(a, me, tasklet, dst_conn="inp", memlet=dace.Memlet("A[i]"))
    state.add_memlet_path(tasklet, mx, c, src_conn="out", memlet=dace.Memlet("C[i]"))
    fp_arena.enable_fp_arena_extensions(sdfg)
    return sdfg


def _add_sdfg(name: str, dtype: dace.dtypes.typeclass, n: int) -> dace.SDFG:
    """Build an SDFG that computes ``C = A + B`` element-wise in ``dtype``."""
    sdfg = dace.SDFG(name)
    for nm in ("A", "B", "C"):
        sdfg.add_array(nm, [n], dtype)
    state = sdfg.add_state()
    a = state.add_read("A")
    b = state.add_read("B")
    c = state.add_write("C")
    me, mx = state.add_map("add", dict(i=f"0:{n}"))
    tasklet = state.add_tasklet(
        "add", {"x": None, "y": None}, {"z"}, "z = x + y;", dace.Language.CPP
    )
    state.add_memlet_path(a, me, tasklet, dst_conn="x", memlet=dace.Memlet("A[i]"))
    state.add_memlet_path(b, me, tasklet, dst_conn="y", memlet=dace.Memlet("B[i]"))
    state.add_memlet_path(tasklet, mx, c, src_conn="z", memlet=dace.Memlet("C[i]"))
    fp_arena.enable_fp_arena_extensions(sdfg)
    return sdfg


def test_fp32sr_probability_proportional_to_distance() -> None:
    n = 2_000_000
    base = 2.0**24  # exactly representable in float32; the float32 ulp here is 2.0
    upper = base + 2.0
    frac = 0.3
    value = base + frac * 2.0  # exact double lying 30% of the way to ``upper``

    sdfg = _cast_sdfg("f32sr_cast", dace.float64, fp_arena.float32sr, n)
    A = np.full(n, value, np.float64)
    C = np.zeros(n, np.float32)
    sdfg(A=A, C=C)

    # Only the two neighbouring floats may appear.
    assert np.isin(C, np.array([base, upper], np.float32)).all()
    p_up = float(np.mean(C == np.float32(upper)))
    assert abs(p_up - frac) < 0.01, p_up


def test_fp32sr_exact_value_is_deterministic() -> None:
    n = 4096
    value = 0.5  # exactly representable in float32 -> no rounding
    sdfg = _cast_sdfg("f32sr_exact", dace.float64, fp_arena.float32sr, n)
    A = np.full(n, value, np.float64)
    C = np.zeros(n, np.float32)
    sdfg(A=A, C=C)
    assert np.all(C == np.float32(0.5))


def test_fp64sr_half_ulp_rounds_half_the_time() -> None:
    n = 2_000_000
    a = 1.0
    b = 2.0**-53  # exactly half a ulp above 1.0
    upper = 1.0 + 2.0**-52  # the next double after 1.0

    sdfg = _add_sdfg("f64sr_add", fp_arena.float64sr, n)
    A = np.full(n, a, np.float64)
    B = np.full(n, b, np.float64)
    C = np.zeros(n, np.float64)
    sdfg(A=A, B=B, C=C)

    assert np.isin(C, np.array([1.0, upper])).all()
    p_up = float(np.mean(C == upper))
    assert abs(p_up - 0.5) < 0.01, p_up


def test_fp64sr_quarter_ulp_rounds_a_quarter_of_the_time() -> None:
    # Exercises the integer rounding threshold at a non-trivial probability.
    n = 2_000_000
    a = 1.0
    b = 2.0**-54  # a quarter of a ulp above 1.0
    upper = 1.0 + 2.0**-52  # the next double after 1.0

    sdfg = _add_sdfg("f64sr_quarter", fp_arena.float64sr, n)
    A = np.full(n, a, np.float64)
    B = np.full(n, b, np.float64)
    C = np.zeros(n, np.float64)
    sdfg(A=A, B=B, C=C)

    assert np.isin(C, np.array([1.0, upper])).all()
    p_up = float(np.mean(C == upper))
    assert abs(p_up - 0.25) < 0.01, p_up


def test_fp64sr_exact_sum_is_deterministic() -> None:
    n = 4096
    sdfg = _add_sdfg("f64sr_exact", fp_arena.float64sr, n)
    A = np.full(n, 1.0, np.float64)
    B = np.full(n, 0.25, np.float64)  # 1.25 is exactly representable -> no rounding
    C = np.zeros(n, np.float64)
    sdfg(A=A, B=B, C=C)
    assert np.all(C == 1.25)


def _p_up(sdfg: dace.SDFG, value: float, low: float, high: float, n: int) -> float:
    """Cast ``n`` copies of ``value`` to float16sr; only ``low``/``high`` may appear."""
    A = np.full(n, value, np.float64)
    C = np.zeros(n, np.float16)
    sdfg(A=A, C=C)
    assert np.isin(C, np.array([low, high], np.float16)).all()
    return float(np.mean(C == np.float16(high)))


def test_fp16sr_probability_proportional_to_distance() -> None:
    n = 2_000_000
    sdfg = _cast_sdfg("f16sr_cast", dace.float64, fp_arena.float16sr, n)
    # The half ulp at 1024 is 1.0.
    p_up = _p_up(sdfg, 1024.3, 1024.0, 1025.0, n)
    assert abs(p_up - 0.3) < 0.01, p_up


def test_fp16sr_subnormal_probability() -> None:
    n = 2_000_000
    tiny = 2.0**-24  # smallest half subnormal
    sdfg = _cast_sdfg("f16sr_subnormal", dace.float64, fp_arena.float16sr, n)
    p_up = _p_up(sdfg, 0.25 * tiny, 0.0, tiny, n)
    assert abs(p_up - 0.25) < 0.01, p_up


def test_fp16sr_exact_and_special_values_are_deterministic() -> None:
    finite = [0.5, -3.0, 65504.0, 2.0**-24, 0.0]
    values = np.array(finite + [np.inf, -np.inf, 1e6], np.float64)
    expected = np.array(finite + [np.inf, -np.inf, np.inf], np.float16)
    sdfg = _cast_sdfg("f16sr_exact", dace.float64, fp_arena.float16sr, values.size)
    C = np.zeros(values.size, np.float16)
    sdfg(A=values, C=C)
    np.testing.assert_array_equal(C, expected)


def test_fp32sr_nan_payloads_and_infinities_are_preserved() -> None:
    bits = np.array(
        [
            0x7FF0000000000001,  # NaN whose payload is below fp32's mantissa.
            0xFFF8000000000001,
            0x7FF0000000000000,
            0xFFF0000000000000,
        ],
        dtype=np.uint64,
    )
    values = bits.view(np.float64).copy()
    sdfg = _cast_sdfg(
        "f32sr_special_values", dace.float64, fp_arena.float32sr, values.size
    )
    out = np.zeros(values.size, dtype=np.float32)
    sdfg(A=values, C=out)
    assert np.isnan(out[:2]).all()
    assert np.isposinf(out[2]) and np.isneginf(out[3])


def test_fp16sr_add_half_ulp_rounds_half_the_time() -> None:
    n = 2_000_000
    sdfg = _add_sdfg("f16sr_add", fp_arena.float16sr, n)
    # The half ulp at 2048 is 2.0, so 2048 + 1 lies halfway to 2050.
    A = np.full(n, 2048.0, np.float16)
    B = np.full(n, 1.0, np.float16)
    C = np.zeros(n, np.float16)
    sdfg(A=A, B=B, C=C)
    assert np.isin(C, np.array([2048.0, 2050.0], np.float16)).all()
    p_up = float(np.mean(C == np.float16(2050.0)))
    assert abs(p_up - 0.5) < 0.01, p_up
