# Copyright 2024-2026 ETH Zurich and the FP-Arena authors. All rights reserved.
"""
Statistical correctness tests for the FP-Arena stochastic-rounding types,
exercised end-to-end through DaCe (build -> compile -> run).
"""

import dace
import numpy as np
import pytest

import fp_arena
from fp_arena.flavour import EXTENDED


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


def test_fp32sr_subnormals_round_to_the_expected_value() -> None:
    """Reproducer (never remove): below 2^-126 the float grid stops shrinking, and float32sr rounded to nearest."""
    draws = 20_000
    grid = np.array([0.0, 1.0, 2.0, 1000.0, 2.0**22, 2.0**23 - 1])  # multiples of 2^-149, the last below 2^-126
    fractions = np.array([0.0, 0.1, 0.25, 0.5, 0.9])
    steps = np.add.outer(grid, fractions).ravel()
    x = np.concatenate([steps, -steps]) * 2.0**-149
    sdfg = dace.SDFG("f32sr_subnormal")
    sdfg.add_array("x", x.shape, dace.float64)
    sdfg.add_array("rounded", (x.size, draws), dace.float32)
    state = sdfg.add_state()
    tasklet = state.add_tasklet(
        "round",
        {"_x"},
        {"_r"},
        "fp_arena::detail::host_rng_state() = 1;\n"
        f"for (int i = 0; i < {x.size}; ++i) for (int k = 0; k < {draws}; ++k)\n"
        f"  _r[i * {draws} + k] = fp_arena::float32sr(_x[i]);",
        dace.Language.CPP,
    )
    state.add_edge(state.add_read("x"), None, tasklet, "_x", sdfg.make_array_memlet("x"))
    state.add_edge(tasklet, "_r", state.add_write("rounded"), None, sdfg.make_array_memlet("rounded"))
    rounded = np.zeros((x.size, draws), np.float32)
    sdfg(x=x, rounded=rounded)

    np.testing.assert_array_equal(np.signbit(rounded), np.broadcast_to(np.signbit(x)[:, None], rounded.shape))
    got = np.abs(rounded.astype(np.float64)) * 2.0**149
    low = np.floor(np.abs(x) * 2.0**149)
    p = np.abs(x) * 2.0**149 - low
    assert ((got == low[:, None]) | (got == low[:, None] + 1)).all()
    # The number of round-ups is binomial. Five standard deviations, zero where the value is exact.
    ups = (got > low[:, None]).sum(axis=1)
    assert (np.abs(ups - draws * p) <= 5 * np.sqrt(draws * p * (1 - p))).all(), ups


SR_TYPES = [fp_arena.float16sr, fp_arena.float32sr, fp_arena.float64sr]
OPERATORS = ("+", "-", "*", "/", "==", "!=", "<", "<=", ">", ">=")


@pytest.mark.parametrize("sr", SR_TYPES, ids=str)
def test_sr_operators_take_every_number_on_both_sides(sr: dace.dtypes.typeclass) -> None:
    """Reproducer (never remove): int64 operands and comparisons with an int were ambiguous. Every operator equals
    NumPy's, up to the neighbour stochastic rounding may take, for every operand type and special values."""
    real = np.dtype(sr.type)
    tiny = np.finfo(real).smallest_subnormal
    x = np.array([np.nan, np.inf, -np.inf, 0.0, -0.0, tiny, -3 * tiny, 1.0, -1.5, 7.0, 0.1], real)
    others = {
        "bool": "std::uint8_t(v == 1)", "int": "int(k)", "std::int64_t": "std::int64_t(k)", "long long": "(long long)k",
        "std::uint8_t": "std::uint8_t(k + 9)", "float": "float(v)", "double": "double(v)",
        "dace::float16": "dace::float16(float(v))", sr.ctype: f"{sr.ctype}(v)",
    }  # fmt: skip
    y = np.arange(x.size) - 5
    body = [f"int at = 0; for (int i = 0; i < {x.size}; ++i) for (int k = -5; k < {x.size - 5}; ++k) {{",
            f"const {sr.ctype} a = _x[i], v = _x[k + 5];"]  # fmt: skip
    for other, value in others.items():
        body.append(f"{{ const {other} b = {value};")
        for op in OPERATORS:
            result = sr.ctype if op in "+-*/" else "bool"
            for expression in (f"a {op} b", f"b {op} a"):
                body.append(f"static_assert(std::is_same_v<decltype({expression}), {result}>);")
                body.append(f"_out[at++] = double({expression});")
            if op in "+-*/":
                body.append(f"{{ auto c = a; c {op}= b; _out[at++] = double(c); }}")
        body.append("_out[at++] = double(b); }")
    body.append("}")
    per_other = 2 * len(OPERATORS) + 4 + 1
    sdfg = dace.SDFG(f"operators_{sr.typename}")
    sdfg.add_array("x", x.shape, sr)
    sdfg.add_array("out", (x.size, y.size, len(others), per_other), dace.float64)
    state = sdfg.add_state()
    tasklet = state.add_tasklet("all", {"_x"}, {"_out"}, "\n".join(body), dace.Language.CPP)
    state.add_edge(state.add_read("x"), None, tasklet, "_x", sdfg.make_array_memlet("x"))
    state.add_edge(tasklet, "_out", state.add_write("out"), None, sdfg.make_array_memlet("out"))
    out = np.zeros(sdfg.arrays["out"].shape)
    sdfg(x=x, out=out)

    a = np.broadcast_to(x.astype(np.float64)[:, None, None], out.shape[:3])
    b = out[..., -1]
    np.testing.assert_array_equal(b[0, :, -1], x.astype(np.float64))
    column = 0
    with np.errstate(all="ignore"):
        for op in OPERATORS:
            for left, right in ((a, b), (b, a), (a, b))[: 3 if op in "+-*/" else 2]:
                want = eval(f"left {op} right").astype(np.float64)
                got = out[..., column]
                column += 1
                nearest = want.astype(real)
                neighbours = [nearest, np.nextafter(nearest, real.type(np.inf)), np.nextafter(nearest, real.type(-np.inf))]
                exact = np.isnan(want) | np.isinf(want) | (nearest == want) if real != np.float64 else op not in "+-*/"
                same = [(got == n) | (np.isnan(got) & np.isnan(n)) for n in neighbours]
                assert np.where(exact, same[0], same[0] | same[1] | same[2]).all(), op
    assert column == per_other - 1


def test_round_to_half_agrees_with_numpy() -> None:
    """Every half, every midpoint of two halves and their neighbours in double. AArch64 rounds with an instruction,
    other machines with integer code."""
    halves = np.arange(2**16, dtype=np.uint16).view(np.float16).astype(np.float64)
    finite = np.unique(halves[np.isfinite(halves)])
    points = np.concatenate([finite, (finite[1:] + finite[:-1]) / 2, [65520.0, -65520.0, 1e300, -1e300, 5e-324, -0.0]])
    values = np.concatenate(
        [points, np.nextafter(points, np.inf), np.nextafter(points, -np.inf), [np.inf, -np.inf, np.nan]]
    )
    sdfg = dace.SDFG("round_to_half_values")
    sdfg.add_array("A", [values.size], dace.float64)
    sdfg.add_array("B", [values.size], dace.float32)
    code = "_out = fp_arena::round_to_half(_in);"
    tasklet, *_ = sdfg.add_state().add_mapped_tasklet(
        "round", {"i": f"0:{values.size}"}, {"_in": dace.Memlet("A[i]")}, code, {"_out": dace.Memlet("B[i]")},
        language=dace.Language.CPP, external_edges=True,
    )  # fmt: skip
    tasklet.environments = {dace.nodes.full_class_path(fp_arena.FPArenaSR)}
    rounded = np.zeros(values.size, np.float32)
    sdfg(A=values, B=rounded)
    with np.errstate(over="ignore"):
        expected = values.astype(np.float16).astype(np.float32)
    np.testing.assert_array_equal(rounded, expected)
    np.testing.assert_array_equal(np.signbit(rounded[:-1]), np.signbit(expected[:-1]))


def test_operators_of_two_sr_types_round_to_the_wider() -> None:
    """Reproducer (never remove): float16sr + float32sr was ambiguous. A result in plain float would not round
    stochastically, so the types are asserted in C++."""
    code = """
    fp_arena::float16sr h(1.0); fp_arena::float32sr f(1.0); fp_arena::float64sr d(1.0);
    static_assert(std::is_same_v<decltype(h + f), fp_arena::float32sr>);
    static_assert(std::is_same_v<decltype(d * h), fp_arena::float64sr>);
    static_assert(std::is_same_v<decltype(max(h, d, f)), fp_arena::float64sr>);
    h += f;
    _out = double(h) + (h > f) + (f == d);
    """
    sdfg = dace.SDFG("two_sr_types")
    sdfg.add_array("out", [1], dace.float64)
    state = sdfg.add_state()
    state.add_edge(
        state.add_tasklet("mixed", {}, {"_out"}, code, dace.Language.CPP), "_out", state.add_write("out"), None,
        dace.Memlet("out[0]"),
    )  # fmt: skip
    out = np.zeros(1)
    sdfg(out=out)
    assert out[0] == 4.0


@pytest.mark.parametrize("sr", SR_TYPES, ids=str)
def test_sr_values_mix_with_literals_and_integers_in_python_tasklets(sr: dace.dtypes.typeclass) -> None:
    """Reproducer (never remove): max(a, 0.0), a > 0, a * k and sr(k) did not compile."""
    a = np.array([-2.0, 0.0, 3.0, 5.0], np.dtype(sr.type))
    k = np.array([3, -1, 2, 4], np.int64)
    codes = {
        "clipped": "max(a, 0.0)", "bounded": "min(1.0, a, 4)", "chosen": "a + a if a > 0 else a",
        "scaled": "a * k", "converted": f"dace.{sr.typename}(k)",
        "below": "math.floor(a)", "size": "math.fabs(a)",
    }  # fmt: skip
    sdfg = dace.SDFG(f"mixed_{sr.typename}")
    sdfg.add_array("A", [4], sr)
    sdfg.add_array("K", [4], dace.int64)
    for name in codes:
        sdfg.add_array(name, [4], sr)
    sdfg.add_state().add_mapped_tasklet(
        "mixed",
        {"i": "0:4"},
        {"a": dace.Memlet("A[i]"), "k": dace.Memlet("K[i]")},
        "\n".join(f"_{name} = {code}" for name, code in codes.items()),
        {f"_{name}": dace.Memlet(f"{name}[i]") for name in codes},
        external_edges=True,
    )
    got = {name: np.zeros_like(a) for name in codes}
    sdfg(A=a, K=k, **got)
    want = {
        "clipped": np.maximum(a, 0), "bounded": np.minimum(a, 1), "chosen": np.where(a > 0, 2 * a, a),
        "scaled": a * k, "converted": k,
        "below": np.floor(a), "size": np.abs(a),
    }  # fmt: skip
    for name, values in want.items():
        np.testing.assert_array_equal(got[name], values, err_msg=name)


REDUCTIONS = {"sum": "x + y", "product": "x * y", "min": "min(x, y)", "max": "max(x, y)"}


@pytest.mark.parametrize("dtype", [*SR_TYPES, dace.mpfr(64), dace.mpfr(113)], ids=str)
def test_parallel_reduction_into_a_scalar(dtype: dace.dtypes.typeclass) -> None:
    """Reproducer (never remove): OpenMP had no reduction for the value types, so dace-extended's clause did not
    compile. All intermediate results are exact in every type."""
    values = np.where(np.arange(1000) % 100 == 7, 2.0, 1.0)
    values[[400, 800]] = [0.5, -4.0]
    sdfg = dace.SDFG(f"reductions_{dtype.to_string()}")
    sdfg.add_array("A", values.shape, dace.float64)
    init, state, final = sdfg.add_state(), sdfg.add_state(), sdfg.add_state()
    sdfg.add_edge(init, state, dace.InterstateEdge())
    sdfg.add_edge(state, final, dace.InterstateEdge())
    read = state.add_read("A")
    for name, wcr in REDUCTIONS.items():
        sdfg.add_scalar(f"acc_{name}", dtype, transient=True)
        sdfg.add_array(name, [1], dace.float64)
        start = init.add_tasklet("start", {}, {"o"}, "o = 1.0")
        init.add_edge(start, "o", init.add_write(f"acc_{name}"), None, dace.Memlet(f"acc_{name}[0]"))
        state.add_mapped_tasklet(
            f"reduce_{name}",
            {"i": f"0:{values.size}"},
            {"a": dace.Memlet("A[i]")},
            f"o = {dtype.ctype}(a);",
            {"o": dace.Memlet(f"acc_{name}[0]", wcr=f"lambda x, y: {wcr}")},
            schedule=dace.ScheduleType.CPU_Multicore,
            language=dace.Language.CPP,
            external_edges=True,
            input_nodes={"A": read},
        )
        end = final.add_tasklet("end", {"i"}, {"o"}, "o = double(i);", dace.Language.CPP)
        final.add_edge(final.add_read(f"acc_{name}"), None, end, "i", dace.Memlet(f"acc_{name}[0]"))
        final.add_edge(end, "o", final.add_write(name), None, dace.Memlet(f"{name}[0]"))
    if EXTENDED:
        code = "\n".join(unit.clean_code for unit in sdfg.generate_code())
        assert all(f"reduction({op}:" in code.replace(" ", "") for op in ("+", "*", "min", "max"))
    got = {name: np.zeros(1) for name in REDUCTIONS}
    sdfg(A=values, **got)
    assert {name: value[0] for name, value in got.items()} == {
        "sum": 1 + values.sum(), "product": values.prod(), "min": -4.0, "max": 2.0
    }  # fmt: skip
