# Copyright 2024-2026 ETH Zurich and the FP-Arena authors. All rights reserved.
"""
FP-Arena float types as DaCe typeclasses.

Each type stores like its numpy counterpart and emits its own C++ value type
(``runtime/include/fp_arena``). :func:`register` adds them to DaCe's registries
at import time; DaCe itself is not changed.
"""

import ctypes

import dace
import numpy
from dace import dtypes as _ddtypes
from dace import typeclass


class SRFloat(_ddtypes.typeclass):
    """A stochastically-rounded float: numpy storage, ``fp_arena::<name>`` arithmetic."""

    def __init__(self, numpy_type: type, name: str) -> None:
        super().__init__(numpy_type, typename=name)
        self.ctype = f"fp_arena::{name}"
        self.ctype_unaligned = self.ctype

    def to_json(self) -> str:
        return self.typename

    def __repr__(self) -> str:
        return f"fp_arena.{self.typename}"


class Float16sr(SRFloat):
    def __init__(self) -> None:
        super().__init__(numpy.float16, "float16sr")

    @staticmethod
    def from_json(json_obj, context=None) -> "Float16sr":
        return float16sr


class Float32sr(SRFloat):
    def __init__(self) -> None:
        super().__init__(numpy.float32, "float32sr")

    @staticmethod
    def from_json(json_obj, context=None) -> "Float32sr":
        return float32sr


class Float64sr(SRFloat):
    def __init__(self) -> None:
        super().__init__(numpy.float64, "float64sr")

    @staticmethod
    def from_json(json_obj, context=None) -> "Float64sr":
        return float64sr


float16sr = Float16sr()
float32sr = Float32sr()
float64sr = Float64sr()

FP_ARENA_TYPECLASSES = {
    "float16sr": float16sr,
    "float32sr": float32sr,
    "float64sr": float64sr,
}


class _mpfr_t(ctypes.Structure):
    _fields_ = [
        ("_mpfr_prec", ctypes.c_long),
        ("_mpfr_sign", ctypes.c_int),
        ("_mpfr_exp", ctypes.c_long),
        ("_mpfr_d", ctypes.c_void_p),
    ]


class mpfr(typeclass):
    """MPFR float of a given precision in bits, e.g. ``dace.mpfr(128)``."""

    def __init__(self, precision: int):
        self.precision = precision
        self.type = numpy.object_
        self.bytes = ctypes.sizeof(_mpfr_t)
        self.dtype = self
        self.typename = f"mpfr{precision}"
        setattr(_ddtypes, self.typename, self)
        setattr(dace, self.typename, self)

    def to_string(self):
        return self.typename

    def to_json(self):
        return {"type": "mpfr", "precision": self.precision}

    @staticmethod
    def from_json(json_obj, context=None):
        if json_obj["type"] != "mpfr":
            raise TypeError("Invalid type for mpfr")
        return mpfr(json_obj["precision"])

    @property
    def ctype(self):
        return f"dace::mpfr<{self.precision}>"

    @property
    def ctype_unaligned(self):
        return self.ctype

    def as_ctypes(self):
        return ctypes.c_void_p

    def as_numpy_dtype(self):
        return numpy.dtype(numpy.object_)

    @property
    def base_type(self):
        return self


def register():
    """Register the FP-Arena types as ``dace.<name>``; idempotent. Returns the registered types."""
    import dace.serialize as _serialize

    for name, tc in FP_ARENA_TYPECLASSES.items():
        _serialize._DACE_SERIALIZE_TYPES.setdefault(name, tc)
        setattr(_ddtypes, name, tc)
        setattr(dace, name, tc)
        if name not in _ddtypes.TYPECLASS_STRINGS:
            _ddtypes.TYPECLASS_STRINGS.append(name)
        _ddtypes.TYPECLASS_TO_STRING.setdefault(tc, tc.ctype)

    _ddtypes.mpfr = mpfr
    dace.mpfr = mpfr

    _teach_dace_mpfr()

    return FP_ARENA_TYPECLASSES


# Whether DaCe's numpy-scalar helpers already handle mpfr.
mpfr_taught = False


def _teach_dace_mpfr() -> None:
    """
    mpfr has no numpy scalar type, so wrap DaCe's type inference and Fill
    literals to handle an mpfr operand first; idempotent.
    """
    global mpfr_taught
    if mpfr_taught:
        return
    mpfr_taught = True

    original_result_type_of = _ddtypes.result_type_of

    def result_type_of(lhs, *rhs):
        if len(rhs) > 1:
            return result_type_of(result_type_of(lhs, rhs[0]), *rhs[1:])
        other = rhs[0] if rhs else None
        if isinstance(lhs, mpfr) or isinstance(other, mpfr):
            # Same rule as the precision pass: mpfr outranks any other float,
            # the higher precision wins.
            if isinstance(lhs, mpfr) and isinstance(other, mpfr):
                return lhs if lhs.precision >= other.precision else other
            return lhs if isinstance(lhs, mpfr) else other
        return original_result_type_of(lhs, *rhs)

    _ddtypes.result_type_of = result_type_of

    from dace.libraries.standard.nodes.fill import common as fill_common

    original_numpy_scalar = fill_common.numpy_scalar

    def numpy_scalar(value, dtype):
        if isinstance(dtype, mpfr):
            # The fill value as a double: every Fill literal renders from this,
            # and dace::mpfr assigns from double. Its 8 bytes never match
            # sizeof(mpfr_t), so a fill of an mpfr array is never a memset
            # (which would clobber the limb pointer inside mpfr_t).
            return numpy.float64(value)
        return original_numpy_scalar(value, dtype)

    fill_common.numpy_scalar = numpy_scalar
