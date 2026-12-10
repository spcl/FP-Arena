# Copyright 2024-2026 ETH Zurich and the FP-Arena authors. All rights reserved.
"""
FP-Arena float types as DaCe typeclasses.

Each type stores like its numpy counterpart and emits its own C++ value type
(``runtime/include/fp_arena``). :func:`register` adds them to DaCe's registries
at import time; DaCe itself is not changed.
"""

import ctypes
import functools

import dace
import numpy
from dace import dtypes as _ddtypes
from dace import typeclass

from fp_arena.storage import StorageFormat, encode, quantize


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


_CTYPES_UINT = {1: ctypes.c_uint8, 2: ctypes.c_uint16, 4: ctypes.c_uint32, 8: ctypes.c_uint64}


class StorageFloat(typeclass):
    """
    A storage-only float with ``e`` exponent and ``m`` mantissa bits (``fp_arena::storage_float<E, M, Signed>``).

    It is held in the smallest unsigned integer that fits, so its arrays are
    unsigned-integer arrays of the bits (see :mod:`fp_arena.storage`). It cannot
    compute: a value is decoded to a native float before every use. Create one
    with :func:`storage_float`; equal formats give the same object.
    """

    def __init__(self, fmt: StorageFormat):
        self.format = fmt
        self.type = fmt.storage_dtype.type
        self.bytes = fmt.storage_dtype.itemsize
        self.dtype = self
        self.typename = fmt.name
        self.ctype = fmt.ctype
        self.ctype_unaligned = fmt.ctype
        setattr(_ddtypes, self.typename, self)
        setattr(dace, self.typename, self)

    @property
    def compute_typeclass(self) -> typeclass:
        """The native type a value decodes to exactly (float32 if it fits, else float64)."""
        return dace.float32 if self.format.compute_dtype == numpy.float32 else dace.float64

    def to_string(self):
        return self.typename

    def to_json(self):
        fmt = self.format
        return {"type": "StorageFloat", "e": fmt.e, "m": fmt.m, "signed": fmt.signed}

    @staticmethod
    def from_json(json_obj, context=None):
        if json_obj["type"] != "StorageFloat":
            raise TypeError("Invalid type for StorageFloat")
        return storage_float(json_obj["e"], json_obj["m"], json_obj.get("signed", True))

    def __reduce__(self):
        fmt = self.format
        return (storage_float, (fmt.e, fmt.m, fmt.signed))

    def __call__(self, value=0):
        """``value`` encoded: the storage bits as a numpy unsigned scalar."""
        return encode(value, self.format)[()]

    def as_ctypes(self):
        return _CTYPES_UINT[self.bytes]

    def as_numpy_dtype(self):
        return self.format.storage_dtype

    def __repr__(self) -> str:
        return f"fp_arena.{self.typename}"

    @property
    def base_type(self):
        return self


@functools.cache
def _storage_float(e: int, m: int, signed: bool) -> StorageFloat:
    return StorageFloat(StorageFormat(e, m, signed))


def storage_float(e: int, m: int, signed: bool = True) -> StorageFloat:
    """The storage float typeclass with ``e`` exponent and ``m`` mantissa bits, e.g. ``storage_float(5, 2)``."""
    return _storage_float(int(e), int(m), bool(signed))


# Presets; any other format comes from storage_float(e, m).
sfloat_e5m2 = storage_float(5, 2)
sfloat_e4m3 = storage_float(4, 3)
sfloat_e3m4 = storage_float(3, 4)
sfloat_e5m10 = storage_float(5, 10)
sfloat_e8m7 = storage_float(8, 7)
sfloat_e8m10 = storage_float(8, 10)
sfloat_e8m23 = storage_float(8, 23)

STORAGE_FLOAT_PRESETS = {
    tc.typename: tc
    for tc in (sfloat_e5m2, sfloat_e4m3, sfloat_e3m4, sfloat_e5m10, sfloat_e8m7, sfloat_e8m10, sfloat_e8m23)
}


class Weak(typeclass):
    """Storage-only wrapper around *base*: ``weak(dace.float16)`` stores fp16.

    A weak type is the identity element of the promotion join: ``weak(X) join T == T``
    for every strong T, and ``weak(X) join weak(Y) == weak(X join Y)``. Its descriptor
    allocates and copies like ``base``; only the lowering turns it into ``base`` + casts.
    """

    def __init__(self, base: typeclass):
        self.base = base
        self.typename = f"weak_{base.to_string()}"

    @property
    def type(self):
        return self.base.type

    @property
    def bytes(self):
        return self.base.bytes

    @property
    def dtype(self):
        return self.base.dtype

    @property
    def ctype(self):
        return self.base.ctype

    @property
    def ctype_unaligned(self):
        return self.base.ctype_unaligned

    def as_ctypes(self):
        return self.base.as_ctypes()

    def as_numpy_dtype(self):
        return self.base.as_numpy_dtype()

    def to_string(self):
        return self.typename

    def to_json(self):
        return {"type": "weak", "base": self.base.to_json()}

    @staticmethod
    def from_json(json_obj, context=None):
        if json_obj["type"] != "weak":
            raise TypeError("Invalid type for Weak")
        return weak(_ddtypes.json_to_typeclass(json_obj["base"], context))

    def __eq__(self, other):
        return isinstance(other, Weak) and self.base == other.base

    def __ne__(self, other):
        return not self == other

    def __hash__(self):
        return hash(self.base)

    def __repr__(self) -> str:
        return f"fp_arena.{self.typename}"

    def __reduce__(self):
        return (weak, (self.base,))


@functools.cache
def weak(base: typeclass) -> Weak:
    """The storage-only wrapper of *base*, e.g. ``weak(dace.float16)``; cached per base."""
    return Weak(base)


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

    _serialize._DACE_SERIALIZE_TYPES.setdefault("StorageFloat", StorageFloat)
    _serialize._DACE_SERIALIZE_TYPES.setdefault("weak", Weak)
    for name, tc in STORAGE_FLOAT_PRESETS.items():
        setattr(_ddtypes, name, tc)
        setattr(dace, name, tc)

    _teach_dace_mpfr()
    _teach_dace_storage()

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


# Whether DaCe's type inference and Fill literals already handle storage floats.
storage_taught = False


def _teach_dace_storage() -> None:
    """
    A storage float is backed by an unsigned integer, so DaCe would infer integer
    arithmetic for it. Make type inference see its compute type, and Fill render
    its value as a double that the C++ constructor encodes; idempotent.
    """
    global storage_taught
    if storage_taught:
        return
    storage_taught = True

    original_result_type_of = _ddtypes.result_type_of

    def as_compute(t):
        return t.compute_typeclass if isinstance(t, StorageFloat) else t

    def result_type_of(lhs, *rhs):
        return original_result_type_of(as_compute(lhs), *(as_compute(r) for r in rhs))

    _ddtypes.result_type_of = result_type_of

    from dace.libraries.standard.nodes.fill import common as fill_common

    original_numpy_scalar = fill_common.numpy_scalar

    def numpy_scalar(value, dtype):
        if isinstance(dtype, StorageFloat):
            # The quantized value as a double: the literals render from it and
            # the constructor encodes it; zero stays a memset(0).
            return numpy.float64(quantize(value, dtype.format))
        return original_numpy_scalar(value, dtype)

    fill_common.numpy_scalar = numpy_scalar
