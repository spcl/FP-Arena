# Copyright 2026 ETH Zurich and the FP-Arena authors. All rights reserved.
"""The numpy reference encode/decode of storage floats (``fp_arena.storage``)."""

import math
from fractions import Fraction

import ml_dtypes
import numpy as np
import pytest

from fp_arena.storage import StorageFormat, decode, encode, quantize

SMALL = [
    StorageFormat(5, 2),
    StorageFormat(4, 3),
    StorageFormat(3, 4),
    StorageFormat(2, 1),
    StorageFormat(1, 0),
    StorageFormat(1, 3),
    StorageFormat(3, 4, signed=False),
    StorageFormat(5, 10),
    StorageFormat(8, 7),
    StorageFormat(6, 9),
]
WIDE = [StorageFormat(8, 23), StorageFormat(8, 10), StorageFormat(10, 40), StorageFormat(10, 52), StorageFormat(7, 52)]


def _all_bits(fmt: StorageFormat) -> np.ndarray:
    return np.arange(1 << fmt.total_bits, dtype=np.uint64).astype(fmt.storage_dtype)


def _value(fmt: StorageFormat, bits: int) -> Fraction:
    """First-principles value of a bit pattern."""
    sign = -1 if fmt.signed and bits & fmt.sign_mask else 1
    field = (bits >> fmt.m) & ((1 << fmt.e) - 1)
    if field == 0:
        return Fraction(0)
    mant = bits & ((1 << fmt.m) - 1)
    return sign * (1 + Fraction(mant, 1 << fmt.m)) * Fraction(2) ** (field - fmt.bias)


def _canonical(fmt: StorageFormat, bits: np.ndarray) -> np.ndarray:
    """Bit patterns that encode(decode(.)) keeps: exponent field 0 only with mantissa 0."""
    b = bits.astype(np.uint64)
    field = (b >> np.uint64(fmt.m)) & np.uint64((1 << fmt.e) - 1)
    return np.asarray((field != 0) | ((b & np.uint64((1 << fmt.m) - 1)) == 0), dtype=np.bool_)


def _nearest(fmt: StorageFormat, x: float) -> Fraction:
    """Brute-force round-to-nearest-even over the representable non-negative magnitudes."""
    mags = sorted({abs(_value(fmt, b)) for b in range(1 << (fmt.e + fmt.m))})
    if math.isnan(x) or abs(x) > mags[-1]:
        target = mags[-1]
    else:
        ax = Fraction(abs(x))
        best = min(mags, key=lambda v: abs(v - ax))
        ties = [v for v in mags if abs(v - ax) == abs(best - ax)]
        if len(ties) == 2:  # tie: even mantissa (zero counts as even)
            target = next(v for v in ties if _is_even(fmt, v))
        else:
            target = best
    negative = math.copysign(1.0, x) < 0
    if negative and not fmt.signed:
        return Fraction(0)
    return -target if negative else target


def _is_even(fmt: StorageFormat, v: Fraction) -> bool:
    if v == 0:
        return True
    bits = int(encode(float(v), fmt))
    return (bits & 1) == 0


@pytest.mark.parametrize("fmt", SMALL + WIDE, ids=lambda f: f.key)
def test_layout(fmt: StorageFormat) -> None:
    assert fmt.storage_dtype.itemsize * 8 >= fmt.total_bits
    assert fmt.storage_dtype.itemsize == 1 or fmt.storage_dtype.itemsize * 4 < fmt.total_bits
    assert fmt.max == float(_value(fmt, fmt.max_bits))
    assert fmt.min_normal == float(_value(fmt, fmt.min_normal_bits))
    assert StorageFormat.parse(fmt.key) == fmt
    assert StorageFormat.parse(fmt.name) == fmt
    fits = fmt.m <= 23 and fmt.min_exponent >= -126 and fmt.max_exponent <= 127
    assert fmt.compute_dtype == (np.float32 if fits else np.float64)


def test_compute_type_rule() -> None:
    assert StorageFormat(5, 2).compute_dtype == np.float32
    assert StorageFormat(7, 23).compute_dtype == np.float32
    # Without inf/NaN, e=8 reaches 2^128, beyond float32.
    assert StorageFormat(8, 7).compute_dtype == np.float64
    assert StorageFormat(5, 24).compute_dtype == np.float64


@pytest.mark.parametrize(
    "e, m, signed", [(0, 2, True), (11, 2, True), (5, -1, True), (5, 53, True)]
)
def test_invalid_formats(e: int, m: int, signed: bool) -> None:
    with pytest.raises(ValueError):
        StorageFormat(e, m, signed)


@pytest.mark.parametrize("bad", ["fp16", "e5", "m2", "e5m2x", "sfloat_"])
def test_parse_rejects(bad: str) -> None:
    assert not StorageFormat.is_key(bad)
    with pytest.raises(ValueError):
        StorageFormat.parse(bad)


@pytest.mark.parametrize("fmt", [f for f in SMALL if f.total_bits <= 16], ids=lambda f: f.key)
def test_decode_every_pattern(fmt: StorageFormat) -> None:
    bits = _all_bits(fmt)
    got = decode(bits, fmt, np.float64)
    want = np.array([float(_value(fmt, int(b))) for b in bits])
    np.testing.assert_array_equal(got, want)
    # Signs, zeros included.
    if fmt.signed:
        assert np.array_equal(np.signbit(got), (bits.astype(np.uint64) & np.uint64(fmt.sign_mask)) != 0)
    # Decoding to the compute type is exact.
    np.testing.assert_array_equal(decode(bits, fmt).astype(np.float64), got)


@pytest.mark.parametrize("fmt", [f for f in SMALL if f.total_bits <= 16], ids=lambda f: f.key)
def test_round_trip_and_monotonic(fmt: StorageFormat) -> None:
    bits = _all_bits(fmt)
    keep = _canonical(fmt, bits)
    np.testing.assert_array_equal(encode(decode(bits, fmt), fmt)[keep], bits[keep])
    # Non-canonical zeros encode back to the (signed) zero.
    assert not np.any(decode(bits[~keep], fmt))
    positive = bits[bits.astype(np.uint64) <= fmt.max_bits]
    assert np.all(np.diff(decode(positive, fmt, np.float64)) >= 0)


def _encode_set(fmt: StorageFormat, rng: np.random.Generator) -> np.ndarray:
    mags = np.unique(np.abs(decode(_all_bits(fmt) if fmt.total_bits <= 16 else np.arange(4096), fmt, np.float64)))
    mids = (mags[:-1] + mags[1:]) / 2
    xs = np.concatenate(
        [
            mags,
            mids,
            np.nextafter(mids, np.inf),
            np.nextafter(mids, -np.inf),
            [fmt.max * (1 + 2.0 ** -(fmt.m + 1)), fmt.max * 2, fmt.min_normal / 2, np.nextafter(fmt.min_normal / 2, 1)],
            [0.0, np.inf, 5e-324, 1e-310, 1e308],
            rng.uniform(0, fmt.max, 200),
            np.exp2(rng.uniform(fmt.min_exponent - 2, fmt.max_exponent + 1, 200)),
        ]
    )
    return np.concatenate([xs, -xs, [np.nan, -0.0]])


@pytest.mark.parametrize("fmt", [f for f in SMALL if f.total_bits <= 8], ids=lambda f: f.key)
def test_encode_matches_brute_force(fmt: StorageFormat) -> None:
    rng = np.random.default_rng(0)
    xs = _encode_set(fmt, rng)
    got = decode(encode(xs, fmt), fmt, np.float64)
    want = np.array([float(_nearest(fmt, float(x))) for x in xs])
    np.testing.assert_array_equal(got, want)
    # The sign survives rounding (also to zero); unsigned formats are never negative.
    np.testing.assert_array_equal(np.signbit(got), np.signbit(xs) & fmt.signed)


def test_encode_specials() -> None:
    fmt = StorageFormat(5, 2)
    bits = encode([np.inf, -np.inf, np.nan, 1e30, -1e30, 0.0, -0.0, 1e-300], fmt)
    assert list(bits) == [0x7F, 0xFF, 0x7F, 0x7F, 0xFF, 0x00, 0x80, 0x00]
    unsigned = StorageFormat(5, 2, signed=False)
    assert list(encode([-1.0, -0.0, -np.inf, 1.0], unsigned)) == [0, 0, 0, 0x3C]


def test_underflow_rounds_to_nearest() -> None:
    fmt = StorageFormat(5, 2)
    half = fmt.min_normal / 2
    assert decode(encode(half, fmt), fmt) == 0  # tie goes to zero
    assert decode(encode(np.nextafter(half, 1), fmt), fmt) == fmt.min_normal
    assert decode(encode(np.nextafter(fmt.min_normal, 0), fmt), fmt) == fmt.min_normal


def test_ties_to_even() -> None:
    fmt = StorageFormat(5, 2)  # values 1, 1.25, 1.5, 1.75, 2
    assert decode(encode([1.125, 1.375, 1.625, 1.875], fmt), fmt, np.float64).tolist() == [1.0, 1.5, 1.5, 2.0]


def test_float16_layout_matches_numpy() -> None:
    """e5m10 rounds like IEEE half in the normal range."""
    fmt = StorageFormat(5, 10)
    rng = np.random.default_rng(1)
    hmax = float(np.finfo(np.float16).max)
    xs = np.concatenate(
        [
            np.exp2(rng.uniform(-14, 15.9, 100_000)) * rng.choice([-1, 1], 100_000),
            decode(_all_bits(fmt), fmt, np.float64),
        ]
    )
    xs = xs[(np.abs(xs) >= 2.0**-14) & (np.abs(xs) <= hmax)]
    np.testing.assert_array_equal(quantize(xs, fmt), xs.astype(np.float16).astype(np.float64))




@pytest.mark.parametrize(
    "fmt, ml_type",
    [
        (StorageFormat(5, 2), ml_dtypes.float8_e5m2),
        (StorageFormat(4, 3), ml_dtypes.float8_e4m3),
        (StorageFormat(3, 4), ml_dtypes.float8_e3m4),
        (StorageFormat(8, 7), ml_dtypes.bfloat16),
    ],
    ids=lambda v: v.key if isinstance(v, StorageFormat) else v.__name__,
)
def test_matches_ml_dtypes_in_the_normal_range(
    fmt: StorageFormat, ml_type: type[np.generic]
) -> None:
    """Same rounding where the semantics agree: normal values below ml_dtypes' inf/NaN binade."""
    info = ml_dtypes.finfo(ml_type)  # type: ignore[no-untyped-call]  # ml_dtypes ships no types
    lo, hi = float(info.smallest_normal), float(info.max)
    rng = np.random.default_rng(2)
    n = 100_000
    xs = np.exp2(rng.uniform(math.log2(lo), math.log2(hi), n)) * rng.choice([-1, 1], n)
    xs = np.concatenate([xs, np.arange(-2000, 2000) / 64])
    # Input as float32: ml_dtypes may convert float64 via float32 (double rounding).
    xs = xs.astype(np.float32)
    xs = xs[(np.abs(xs) >= lo) & (np.abs(xs) <= hi)]
    want = xs.astype(ml_type).astype(np.float64)
    np.testing.assert_array_equal(quantize(xs, fmt), want)
    # Same bit layout in that range.
    np.testing.assert_array_equal(encode(xs, fmt).view(ml_type).astype(np.float64), want)


@pytest.mark.parametrize("fmt", WIDE, ids=lambda f: f.key)
def test_wide_formats(fmt: StorageFormat) -> None:
    rng = np.random.default_rng(3)
    xs = np.exp2(rng.uniform(fmt.min_exponent, min(fmt.max_exponent, 1000), 50_000)) * rng.uniform(1, 2, 50_000)
    q = quantize(xs, fmt)
    # Error within half an ulp of the format, round trip exact.
    assert np.all(np.abs(q - xs) <= np.abs(xs) * 2.0 ** -(fmt.m + 1))
    np.testing.assert_array_equal(quantize(q, fmt), q)
    if fmt.m == 52:
        np.testing.assert_array_equal(q, xs)
