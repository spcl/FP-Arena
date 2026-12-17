# Copyright 2026 ETH Zurich and the FP-Arena authors. All rights reserved.
"""
Storage floats on the host: the format description and a numpy encode/decode.

A storage float has ``e`` exponent bits, ``m`` mantissa bits and (by default) a
sign bit, and is held in the smallest unsigned integer that fits. It is only a
storage format: values are decoded to ``float``/``double`` before computing.
This module is the reference for the C++ ``fp_arena::storage_float<E, M, Signed>``
(``runtime/include/fp_arena/storage_float.h``) and has the same semantics:

* bias ``2^(e-1) - 1``; exponent field 0 is +-0, every other field (the all-ones
  one included) is a normal binade; no subnormals, infinities or NaNs;
* encoding rounds to nearest, ties to even; ``|x| > max`` (also inf and NaN)
  saturates to +-max; ``|x| < min_normal`` goes to the nearer of 0 and
  min_normal (a tie goes to 0); without a sign bit negative values encode as 0.

Arrays of a storage float are plain unsigned-integer arrays of its bits.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import cached_property

import numpy as np
import numpy.typing as npt

_KEY = re.compile(r"^e(\d+)m(\d+)(u?)$")

# Float64 layout.
_F64_M = 52
_F64_BIAS = 1023
_F64_SIGN = np.uint64(1 << 63)


@dataclass(frozen=True)
class StorageFormat:
    """An (``e``, ``m``) storage float format, with or without a sign bit."""

    e: int
    m: int
    signed: bool = True

    def __post_init__(self) -> None:
        if not isinstance(self.e, int) or not isinstance(self.m, int):
            raise TypeError("StorageFormat: e and m must be integers")
        if not 1 <= self.e <= 10:
            raise ValueError(
                f"StorageFormat: e={self.e} out of range 1..10 (e=11 without inf/NaN exceeds double)"
            )
        if not 0 <= self.m <= 52:
            raise ValueError(f"StorageFormat: m={self.m} out of range 0..52")

    # -- Layout -------------------------------------------------------------
    @property
    def total_bits(self) -> int:
        return self.e + self.m + (1 if self.signed else 0)

    @property
    def bias(self) -> int:
        return (1 << (self.e - 1)) - 1

    @property
    def min_exponent(self) -> int:
        """Exponent of ``min_normal``."""
        return 1 - self.bias

    @property
    def max_exponent(self) -> int:
        """Exponent of ``max``."""
        return ((1 << self.e) - 1) - self.bias

    @property
    def storage_dtype(self) -> np.dtype:
        """The smallest unsigned integer dtype that holds the bits."""
        for dt in (np.uint8, np.uint16, np.uint32, np.uint64):
            if self.total_bits <= 8 * np.dtype(dt).itemsize:
                return np.dtype(dt)
        raise AssertionError("unreachable: total_bits <= 63")

    @property
    def compute_dtype(self) -> np.dtype:
        """float32 if every value is a normal float32 (as in C++ ``compute_type``), else float64."""
        fits = self.m <= 23 and self.min_exponent >= -126 and self.max_exponent <= 127
        return np.dtype(np.float32 if fits else np.float64)

    # -- Special values -----------------------------------------------------
    @property
    def sign_mask(self) -> int:
        return (1 << (self.e + self.m)) if self.signed else 0

    @property
    def max_bits(self) -> int:
        return (1 << (self.e + self.m)) - 1

    @property
    def min_normal_bits(self) -> int:
        return 1 << self.m

    @property
    def max(self) -> float:
        return float(np.ldexp(2.0 - 2.0**-self.m, self.max_exponent))

    @property
    def min_normal(self) -> float:
        return float(np.ldexp(1.0, self.min_exponent))

    @property
    def eps(self) -> float:
        """Distance from 1.0 to the next larger value (``2^-m``)."""
        return 2.0**-self.m

    # -- Names --------------------------------------------------------------
    @property
    def key(self) -> str:
        """Precision key, e.g. ``"e5m2"`` (``"e5m2u"`` without a sign bit)."""
        return f"e{self.e}m{self.m}{'' if self.signed else 'u'}"

    @property
    def name(self) -> str:
        """Typeclass name, e.g. ``"sfloat_e5m2"``."""
        return f"sfloat_{self.key}"

    @property
    def ctype(self) -> str:
        """The C++ type, e.g. ``fp_arena::storage_float<5, 2>``."""
        suffix = "" if self.signed else ", false"
        return f"fp_arena::storage_float<{self.e}, {self.m}{suffix}>"

    @staticmethod
    def parse(key: str) -> StorageFormat:
        """The format of a key such as ``"e5m2"``, ``"e4m3u"`` or ``"sfloat_e5m2"``."""
        k = key[len("sfloat_") :] if key.startswith("sfloat_") else key
        match = _KEY.match(k)
        if match is None:
            raise ValueError(f"Not a storage float key: {key!r} (expected 'e<E>m<M>' or 'e<E>m<M>u')")
        return StorageFormat(int(match.group(1)), int(match.group(2)), match.group(3) != "u")

    @staticmethod
    def is_key(key: str) -> bool:
        """Whether ``key`` has the shape of a storage float key."""
        k = key[len("sfloat_") :] if key.startswith("sfloat_") else key
        return _KEY.match(k) is not None

    # -- Encode constants (float64 bit patterns) ----------------------------
    @cached_property
    def _encode_constants(self) -> tuple[int, int, int, int, int]:
        shift = _F64_M - self.m
        max_src = ((self.max_exponent + _F64_BIAS) << _F64_M) | (((1 << self.m) - 1) << shift)
        min_normal_src = (self.min_exponent + _F64_BIAS) << _F64_M
        half_field = self.min_exponent - 1 + _F64_BIAS  # >= 1 for e <= 10
        half_min_src = half_field << _F64_M
        rebias = (_F64_BIAS - self.bias) << _F64_M
        return shift, max_src, min_normal_src, half_min_src, rebias


def encode(x: npt.ArrayLike, fmt: StorageFormat) -> np.ndarray:
    """Round ``x`` to ``fmt``; returns the bits as an array of ``fmt.storage_dtype``.

    ``x`` is converted to float64 first (exact for float16/float32 inputs), then
    rounded once.
    """
    x = np.asarray(x, dtype=np.float64)
    shift, max_src, min_normal_src, half_min_src, rebias = fmt._encode_constants
    u = np.uint64
    b = x.view(np.uint64)
    negative = (b & _F64_SIGN) != 0
    a = b & ~_F64_SIGN

    r = a - u(rebias)  # only used where a >= min_normal_src (no wrap there)
    if shift > 0:
        q = r >> u(shift)
        rem = r & u((1 << shift) - 1)
        half = u(1 << (shift - 1))
        up = (rem > half) | ((rem == half) & ((q & u(1)) == u(1)))
        q = q + up.astype(np.uint64)
    else:
        q = r
    small = np.where(a > u(half_min_src), u(fmt.min_normal_bits), u(0))
    magnitude = np.where(a > u(max_src), u(fmt.max_bits), np.where(a < u(min_normal_src), small, q))

    if fmt.signed:
        bits = magnitude | np.where(negative, u(fmt.sign_mask), u(0))
    else:
        bits = np.where(negative, u(0), magnitude)
    return bits.astype(fmt.storage_dtype)


def decode(
    bits: npt.ArrayLike, fmt: StorageFormat, dtype: npt.DTypeLike | None = None
) -> np.ndarray:
    """The exact values of storage ``bits`` of ``fmt``, as ``dtype`` (default: ``fmt.compute_dtype``)."""
    s = np.asarray(bits).astype(np.uint64)
    if np.any(s >> np.uint64(fmt.total_bits)):
        raise ValueError(f"decode: bit patterns wider than {fmt.total_bits} bits for {fmt.name}")
    u = np.uint64
    field = (s >> u(fmt.m)) & u((1 << fmt.e) - 1)
    mantissa = s & u((1 << fmt.m) - 1)
    out = ((field + u(_F64_BIAS - fmt.bias)) << u(_F64_M)) | (mantissa << u(_F64_M - fmt.m))
    out = np.where(field == 0, u(0), out)
    if fmt.signed:
        out = out | np.where((s & u(fmt.sign_mask)) != 0, _F64_SIGN, u(0))
    values = out.view(np.float64)
    decoded: np.ndarray = values.astype(fmt.compute_dtype if dtype is None else dtype)
    return decoded


def quantize(x: npt.ArrayLike, fmt: StorageFormat) -> np.ndarray:
    """``x`` rounded to ``fmt`` and back, as float64."""
    return decode(encode(x, fmt), fmt, np.float64)
