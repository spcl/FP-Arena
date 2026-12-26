# Copyright 2026 ETH Zurich and the FP-Arena authors. All rights reserved.
# DaCe annotations name sizes (dace.float64[8]): valid DaCe, not type expressions.
# pyright: reportGeneralTypeIssues=false
import dace
import numpy as np
from dace.sdfg.state import LoopRegion

from fp_arena.transformations.change_and_propagate_fp_types import (
    change_and_propagate_fp_types,
)


def test_sdfg_scalar_compute() -> None:
    """Compute 1/3 at 128-bit precision and return as double."""
    sdfg = dace.SDFG("mpfr_scalar")
    state = sdfg.add_state()

    sdfg.add_scalar("tmp", dace.mpfr(128), transient=True)
    sdfg.add_array("out", [1], dace.float64, transient=False)

    tmp_node = state.add_access("tmp")
    out_node = state.add_write("out")

    init = state.add_tasklet(
        "init_mpfr",
        {},
        {"t"},
        "t = 1.0 / 3.0;",
        language=dace.Language.CPP,
    )
    conv = state.add_tasklet(
        "to_double",
        {"t"},
        {"o"},
        "o = (double)t;",
        language=dace.Language.CPP,
    )

    state.add_edge(init, "t", tmp_node, None, dace.Memlet("tmp"))
    state.add_edge(tmp_node, None, conv, "t", dace.Memlet("tmp"))
    state.add_edge(conv, "o", out_node, None, dace.Memlet("out[0]"))

    csdfg = sdfg.compile()

    out = np.zeros(1, dtype=np.float64)
    csdfg(out=out)
    assert abs(out[0] - 1.0 / 3.0) < 1e-15, f"Expected ~0.333…, got {out[0]}"


def test_sdfg_array_sum() -> None:
    """Fill an mpfr array with values 1..N, sum into a double output."""
    N = 4
    sdfg = dace.SDFG("mpfr_array_sum")
    state = sdfg.add_state()

    sdfg.add_array("arr", [N], dace.mpfr(128), transient=True)
    sdfg.add_array("out", [1], dace.float64, transient=False)

    arr_node = state.add_access("arr")
    out_node = state.add_write("out")

    fill = state.add_tasklet(
        "fill",
        {},
        {"a"},
        "\n".join(f"a[{i}] = {i + 1};" for i in range(N)),
        language=dace.Language.CPP,
    )
    sumup = state.add_tasklet(
        "sum",
        {"a"},
        {"o"},
        f"""dace::mpfr<128> acc(0); for (int i = 0; i < {N}; ++i) acc += a[i]; o = (double)acc;""",
        language=dace.Language.CPP,
    )

    state.add_edge(fill, "a", arr_node, None, dace.Memlet(f"arr[0:{N}]"))
    state.add_edge(arr_node, None, sumup, "a", dace.Memlet(f"arr[0:{N}]"))
    state.add_edge(sumup, "o", out_node, None, dace.Memlet("out[0]"))

    csdfg = sdfg.compile()

    out = np.zeros(1, dtype=np.float64)
    csdfg(out=out)
    expected = N * (N + 1) / 2  # 1+2+3+4 = 10
    assert abs(out[0] - expected) < 1e-15, f"Expected {expected}, got {out[0]}"


def test_sdfg_binary_ops() -> None:
    """Test each binary operator (+, -, *, /) independently."""
    cases = [
        ("add", "lhs + rhs", 7.0, 3.0, 10.0),
        ("sub", "lhs - rhs", 7.0, 3.0, 4.0),
        ("mul", "lhs * rhs", 7.0, 3.0, 21.0),
        ("div", "lhs / rhs", 9.0, 3.0, 3.0),
    ]
    for op_name, expr, lv, rv, expected in cases:
        sdfg = dace.SDFG(f"mpfr_{op_name}")
        state = sdfg.add_state()

        sdfg.add_array("out", [1], dace.float64, transient=False)
        out_node = state.add_write("out")

        tasklet = state.add_tasklet(
            op_name,
            {},
            {"o"},
            f"dace::mpfr<128> lhs({lv}), rhs({rv}), res = {expr}; o = (double)res;",
            language=dace.Language.CPP,
        )
        state.add_edge(tasklet, "o", out_node, None, dace.Memlet("out[0]"))

        csdfg = sdfg.compile()

        out = np.zeros(1, dtype=np.float64)
        csdfg(out=out)
        assert abs(out[0] - expected) < 1e-14, (
            f"operator{op_name}: expected {expected}, got {out[0]}"
        )


def test_sdfg_copy() -> None:
    """Copy one mpfr scalar into another and verify the value is preserved."""
    sdfg = dace.SDFG("mpfr_copy")
    state = sdfg.add_state()

    sdfg.add_scalar("src", dace.mpfr(128), transient=True)
    sdfg.add_scalar("dst", dace.mpfr(128), transient=True)
    sdfg.add_array("out", [1], dace.float64, transient=False)

    src_node = state.add_access("src")
    dst_node = state.add_access("dst")
    out_node = state.add_write("out")

    init = state.add_tasklet(
        "init", {}, {"s"}, "s = 1.0 / 3.0;", language=dace.Language.CPP
    )
    copy = state.add_tasklet("copy", {"s"}, {"d"}, "d = s;", language=dace.Language.CPP)
    conv = state.add_tasklet(
        "conv", {"d"}, {"o"}, "o = (double)d;", language=dace.Language.CPP
    )

    state.add_edge(init, "s", src_node, None, dace.Memlet("src"))
    state.add_edge(src_node, None, copy, "s", dace.Memlet("src"))
    state.add_edge(copy, "d", dst_node, None, dace.Memlet("dst"))
    state.add_edge(dst_node, None, conv, "d", dace.Memlet("dst"))
    state.add_edge(conv, "o", out_node, None, dace.Memlet("out[0]"))

    csdfg = sdfg.compile()

    out = np.zeros(1, dtype=np.float64)
    csdfg(out=out)
    assert abs(out[0] - 1.0 / 3.0) < 1e-15, f"Copy changed value: got {out[0]}"


def test_sdfg_array_copy_in_loop_is_deep() -> None:
    """An mpfr array copy inside a loop is element-wise."""
    N = 4
    sdfg = dace.SDFG("mpfr_loop_copy")
    sdfg.add_symbol("K", dace.int64)
    sdfg.add_array("src", [N], dace.mpfr(128), transient=True)
    sdfg.add_array("dst", [N], dace.mpfr(128), transient=True)
    sdfg.add_array("out", [N], dace.float64, transient=False)

    init = sdfg.add_state("init", is_start_block=True)
    fill = init.add_tasklet(
        "fill",
        {},
        {"s"},
        "\n".join(f"s[{i}] = 1.0 / {i + 3};" for i in range(N)),
        language=dace.Language.CPP,
    )
    init.add_edge(fill, "s", init.add_write("src"), None, dace.Memlet(f"src[0:{N}]"))

    loop = LoopRegion("loop", "k < K", "k", "k = 0", "k = k + 1")
    sdfg.add_node(loop)
    sdfg.add_edge(init, loop, dace.InterstateEdge())
    body = loop.add_state("body", is_start_block=True)
    body.add_nedge(
        body.add_read("src"), body.add_write("dst"), dace.Memlet(f"src[0:{N}]")
    )

    done = sdfg.add_state("done")
    sdfg.add_edge(loop, done, dace.InterstateEdge())
    conv = done.add_tasklet(
        "conv",
        {"d"},
        {"o"},
        "\n".join(f"o[{i}] = (double)d[{i}];" for i in range(N)),
        language=dace.Language.CPP,
    )
    done.add_edge(done.add_read("dst"), None, conv, "d", dace.Memlet(f"dst[0:{N}]"))
    done.add_edge(conv, "o", done.add_write("out"), None, dace.Memlet(f"out[0:{N}]"))

    code = "\n".join(obj.clean_code for obj in sdfg.generate_code())
    assert "memcpy" not in code

    out = np.zeros(N, dtype=np.float64)
    sdfg.compile()(out=out, K=2)
    np.testing.assert_allclose(out, [1.0 / (i + 3) for i in range(N)], rtol=1e-15)


_MPFR128 = dace.mpfr(128)
_MPFR_RULES = {frozenset({dace.float64, _MPFR128}): _MPFR128}


@dace.program
def _prog_double(x: dace.float64[1], y: dace.float64[1]) -> None:
    y[0] = x[0] * 2.0


@dace.program
def _prog_add_one(A: dace.float64[4], B: dace.float64[4]) -> None:
    for i in dace.map[0:4]:
        B[i] = A[i] + 1.0


@dace.program
def _prog_chain(A: dace.float64[1], tmp: dace.float64[1], B: dace.float64[1]) -> None:
    tmp[0] = A[0] + 0.5
    B[0] = tmp[0] * 2.0


def test_cap_elementwise() -> None:
    """change_and_propagate: float64 scalar doubled via mpfr(128) internally."""
    sdfg = _prog_double.to_sdfg()
    change_and_propagate_fp_types(sdfg, {"x": _MPFR128}, _MPFR_RULES)

    # External interface stays float64; internal casted arrays are mpfr(128).
    assert sdfg.arrays["x"].dtype == dace.float64
    assert "fp_casted_x_mpfr128" in sdfg.arrays
    assert sdfg.arrays["fp_casted_x_mpfr128"].dtype == _MPFR128

    csdfg = sdfg.compile()
    x = np.array([1.5], dtype=np.float64)
    y = np.zeros(1, dtype=np.float64)
    csdfg(x=x, y=y)
    assert abs(y[0] - 3.0) < 1e-15, f"Expected 3.0, got {y[0]}"


def test_cap_array_map() -> None:
    """change_and_propagate: float64 array map promoted to mpfr(128)."""
    sdfg = _prog_add_one.to_sdfg()
    change_and_propagate_fp_types(sdfg, {"A": _MPFR128}, _MPFR_RULES)

    assert sdfg.arrays["A"].dtype == dace.float64
    assert sdfg.arrays["fp_casted_A_mpfr128"].dtype == _MPFR128

    csdfg = sdfg.compile()
    A = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float64)
    B = np.zeros(4, dtype=np.float64)
    csdfg(A=A, B=B)
    np.testing.assert_allclose(B, A + 1.0, atol=1e-15)


def test_cap_chain_transient() -> None:
    """change_and_propagate: all arrays promoted to mpfr(128); float64 interface preserved."""
    sdfg = _prog_chain.to_sdfg()
    change_and_propagate_fp_types(sdfg, {"A": _MPFR128}, _MPFR_RULES)

    # All three non-transients are changed, so each gets a cast wrapper; external type stays float64.
    for name in ("A", "tmp", "B"):
        assert sdfg.arrays[name].dtype == dace.float64
        assert sdfg.arrays[f"fp_casted_{name}_mpfr128"].dtype == _MPFR128

    csdfg = sdfg.compile()
    A = np.array([2.0], dtype=np.float64)
    tmp = np.zeros(1, dtype=np.float64)
    B = np.zeros(1, dtype=np.float64)
    csdfg(A=A, tmp=tmp, B=B)
    # (2.0 + 0.5) * 2.0 = 5.0
    assert abs(B[0] - 5.0) < 1e-15, f"Expected 5.0, got {B[0]}"


# ── exponent-bits tests ──────────────────────────────────────────────────────
#
# Five exponent bits, as float16: values from 2^16 up overflow. With 128 bits of precision the smallest subnormal is
# 2^(-14 - 127).


def _make_exp_bits_sdfg(name: str, body: str) -> dace.SDFG:
    """Build a single-tasklet SDFG that writes one double output."""
    sdfg = dace.SDFG(name)
    state = sdfg.add_state()
    sdfg.add_array("out", [1], dace.float64)
    out_node = state.add_write("out")
    tasklet = state.add_tasklet("op", {}, {"o"}, body, language=dace.Language.CPP)
    state.add_edge(tasklet, "o", out_node, None, dace.Memlet("out[0]"))
    return sdfg


def test_exponent_bits_value_in_range() -> None:
    """1.0 + 1.0 = 2.0 is within range and unchanged."""
    sdfg = _make_exp_bits_sdfg(
        "mpfr_exp_in_range",
        "dace::set_mpfr_exponent_bits(5);\n"
        "dace::mpfr<128> a(1.0), b(1.0);\n"
        "o = (double)(a + b);",
    )
    csdfg = sdfg.compile()
    out = np.zeros(1, dtype=np.float64)
    csdfg(out=out)
    assert abs(out[0] - 2.0) < 1e-15, f"Expected 2.0, got {out[0]}"


def test_exponent_bits_overflow_construction() -> None:
    """65536.0 is above the largest value."""
    sdfg = _make_exp_bits_sdfg(
        "mpfr_exp_overflow_ctor",
        "dace::set_mpfr_exponent_bits(5);\n"
        "dace::mpfr<128> a(65536.0);\n"
        "o = (double)a;",
    )
    csdfg = sdfg.compile()
    out = np.zeros(1, dtype=np.float64)
    csdfg(out=out)
    assert np.isposinf(out[0]), f"Expected +inf, got {out[0]}"


def test_exponent_bits_overflow_arithmetic() -> None:
    """32768.0 * 2.0 is above the largest value."""
    sdfg = _make_exp_bits_sdfg(
        "mpfr_exp_overflow_arith",
        "dace::set_mpfr_exponent_bits(5);\n"
        "dace::mpfr<128> a(32768.0), b(2.0);\n"
        "o = (double)(a * b);",
    )
    csdfg = sdfg.compile()
    out = np.zeros(1, dtype=np.float64)
    csdfg(out=out)
    assert np.isposinf(out[0]), f"Expected +inf, got {out[0]}"


def test_exponent_bits_math_exp_overflow() -> None:
    """Math functions apply the same exponent range as arithmetic operators."""
    sdfg = _make_exp_bits_sdfg(
        "mpfr_exp_math_overflow_checked",
        "dace::set_mpfr_exponent_bits(5);\n"
        "dace::mpfr<128> a(12.0);\n"
        "o = (double)dace::math::exp(a);",
    )
    out = np.zeros(1, dtype=np.float64)
    sdfg.compile()(out=out)
    assert np.isposinf(out[0]), f"Expected +inf, got {out[0]}"


def test_exponent_bits_math_pow_overflow() -> None:
    """Both MPFR and integer exponents apply the configured range."""
    for suffix, exponent in (("mpfr", "dace::mpfr<128>(2.0)"), ("int", "2")):
        sdfg = _make_exp_bits_sdfg(
            f"mpfr_exp_math_pow_{suffix}_checked",
            "dace::set_mpfr_exponent_bits(5);\n"
            "dace::mpfr<128> a(300.0);\n"
            f"o = (double)dace::math::pow(a, {exponent});",
        )
        out = np.zeros(1, dtype=np.float64)
        sdfg.compile()(out=out)
        assert np.isposinf(out[0]), f"Expected +inf for {suffix} exponent, got {out[0]}"


def test_exponent_bits_underflow_to_zero() -> None:
    """2^-200 is far below the smallest subnormal."""
    sdfg = _make_exp_bits_sdfg(
        "mpfr_exp_underflow",
        "dace::set_mpfr_exponent_bits(5);\n"
        "dace::mpfr<128> a(1.0), two(2.0);\n"
        "for (int i = 0; i < 200; ++i) a /= two;\n"
        "o = (double)a;",
    )
    csdfg = sdfg.compile()
    out = np.zeros(1, dtype=np.float64)
    csdfg(out=out)
    assert out[0] == 0.0, f"Expected 0.0, got {out[0]}"


def test_five_exponent_and_eleven_precision_bits_are_float16() -> None:
    """Reproducer (never remove): the largest exponent was one too small, subnormals were lost, and only the thread
    that set the width applied it. Conversion, square root and product equal NumPy's float16 on every thread."""
    values = np.arange(2**16, dtype=np.uint16).view(np.float16).astype(np.float64)
    values = np.unique(values[np.isfinite(values)])
    midpoints = (values[1:] + values[:-1]) / 2
    x = np.concatenate([values, midpoints, np.nextafter(midpoints, np.inf), [65519.999, 65520.0, 1e9, 2.0**-25]])
    sdfg = dace.SDFG("mpfr_is_float16")
    outputs = {"converted": "v", "root": "dace::math::sqrt(dace::math::abs(v))", "product": "v * dace::mpfr<11>(0.3)"}
    sdfg.add_array("x", x.shape, dace.float64)
    for name in outputs:
        sdfg.add_array(name, x.shape, dace.float64)
    before, state = sdfg.add_state("width", is_start_block=True), sdfg.add_state("compute")
    sdfg.add_edge(before, state, dace.InterstateEdge())
    before.add_tasklet("width", {}, {}, "dace::set_mpfr_exponent_bits(5);", language=dace.Language.CPP, side_effects=True)
    state.add_mapped_tasklet(
        "compute",
        {"i": f"0:{x.size}"},
        {"_x": dace.Memlet("x[i]")},
        "\n".join(["dace::mpfr<11> v(_x);", *(f"_{name} = (double)({code});" for name, code in outputs.items())]),
        {f"_{name}": dace.Memlet(f"{name}[i]") for name in outputs},
        language=dace.Language.CPP,
        external_edges=True,
    )
    sdfg.enable_fp_arena_extensions()
    got = {name: np.zeros_like(x) for name in outputs}
    sdfg(x=x, **got)
    with np.errstate(over="ignore"):
        half = x.astype(np.float16)
        factor = float(np.float16(0.3))
        expected = {
            "converted": half,
            "root": np.sqrt(np.abs(half.astype(np.float64))).astype(np.float16),
            "product": (half.astype(np.float64) * factor).astype(np.float16),
        }
    for name, want in expected.items():
        np.testing.assert_array_equal(got[name], want.astype(np.float64), err_msg=name)


if __name__ == "__main__":
    test_sdfg_scalar_compute()
    test_sdfg_array_sum()
    test_sdfg_binary_ops()
    test_sdfg_copy()
    test_sdfg_array_copy_in_loop_is_deep()
    test_cap_elementwise()
    test_cap_array_map()
    test_cap_chain_transient()
    test_exponent_bits_value_in_range()
    test_exponent_bits_overflow_construction()
    test_exponent_bits_overflow_arithmetic()
    test_exponent_bits_underflow_to_zero()
    test_five_exponent_and_eleven_precision_bits_are_float16()
    print("All SDFG tests passed.")
