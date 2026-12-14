# Copyright 2024-2026 ETH Zurich and the FP-Arena authors. All rights reserved.
"""
FP-Arena float types as DaCe typeclasses.

Each type stores like its numpy counterpart and emits its own C++ value type
(``runtime/include/fp_arena``). :func:`register` adds them to DaCe's registries
at import time; DaCe itself is not changed.
"""

import ctypes
import functools
from collections.abc import Callable, Sequence
from typing import Any, cast

import dace
import numpy
from dace import dtypes as dace_dtypes
from dace import serialize as dace_serialize
from dace import typeclass
from dace.libraries.standard.nodes.fill import common as fill_common
from pydantic import BaseModel, ConfigDict

from fp_arena.blocked import BlockedFormat, validate_compute_dtype
from fp_arena.storage import StorageFormat, encode, quantize


def inject(name: str, tc: object) -> None:
    """Expose ``tc`` as ``dace.<name>`` and ``dace.dtypes.<name>`` (DaCe resolves type names there)."""
    dace_dtypes.__dict__[name] = tc
    dace.__dict__[name] = tc


class SRFloat(dace_dtypes.typeclass):
    """A stochastically-rounded float: numpy storage, ``fp_arena::<name>`` arithmetic."""

    def __init__(self, numpy_type: type, name: str) -> None:
        super().__init__(numpy_type, typename=name)
        self.ctype = f"fp_arena::{name}"
        self.ctype_unaligned = self.ctype

    def to_json(self) -> str:
        return str(self.typename)

    def __repr__(self) -> str:
        return f"fp_arena.{self.typename}"


class Float16sr(SRFloat):
    def __init__(self) -> None:
        super().__init__(numpy.float16, "float16sr")

    @staticmethod
    def from_json(json_obj: str, context: Any = None) -> "Float16sr":
        return float16sr


class Float32sr(SRFloat):
    def __init__(self) -> None:
        super().__init__(numpy.float32, "float32sr")

    @staticmethod
    def from_json(json_obj: str, context: Any = None) -> "Float32sr":
        return float32sr


class Float64sr(SRFloat):
    def __init__(self) -> None:
        super().__init__(numpy.float64, "float64sr")

    @staticmethod
    def from_json(json_obj: str, context: Any = None) -> "Float64sr":
        return float64sr


float16sr = Float16sr()
float32sr = Float32sr()
float64sr = Float64sr()

FP_ARENA_TYPECLASSES: dict[str, SRFloat] = {
    "float16sr": float16sr,
    "float32sr": float32sr,
    "float64sr": float64sr,
}


class MpfrStruct(ctypes.Structure):
    _fields_ = [
        ("_mpfr_prec", ctypes.c_long),
        ("_mpfr_sign", ctypes.c_int),
        ("_mpfr_exp", ctypes.c_long),
        ("_mpfr_d", ctypes.c_void_p),
    ]


class mpfr(typeclass):
    """MPFR float of a given precision in bits, e.g. ``dace.mpfr(128)``."""

    def __init__(self, precision: int) -> None:
        self.precision = precision
        self.type = numpy.object_
        self.bytes = ctypes.sizeof(MpfrStruct)
        self.dtype = self
        self.typename = f"mpfr{precision}"
        inject(self.typename, self)

    def to_string(self) -> str:
        return self.typename

    def to_json(self) -> dict[str, Any]:
        return {"type": "mpfr", "precision": self.precision}

    @staticmethod
    def from_json(json_obj: dict[str, Any], context: Any = None) -> "mpfr":
        if json_obj["type"] != "mpfr":
            raise TypeError("Invalid type for mpfr")
        return mpfr(json_obj["precision"])

    @property
    def ctype(self) -> str:
        return f"dace::mpfr<{self.precision}>"

    @property
    def ctype_unaligned(self) -> str:
        return self.ctype

    def as_ctypes(self) -> type[ctypes.c_void_p]:
        return ctypes.c_void_p

    def as_numpy_dtype(self) -> numpy.dtype:
        return numpy.dtype(numpy.object_)

    @property
    def base_type(self) -> "mpfr":
        return self


UintCtype = (
    type[ctypes.c_uint8] | type[ctypes.c_uint16] | type[ctypes.c_uint32] | type[ctypes.c_uint64]
)
CTYPES_UINT: dict[int, UintCtype] = {1: ctypes.c_uint8, 2: ctypes.c_uint16, 4: ctypes.c_uint32, 8: ctypes.c_uint64}


class StorageFloat(typeclass):
    """
    A storage-only float with ``e`` exponent and ``m`` mantissa bits (``fp_arena::storage_float<E, M, Signed>``).

    It is held in the smallest unsigned integer that fits, so its arrays are
    unsigned-integer arrays of the bits (see :mod:`fp_arena.storage`). It cannot
    compute: a value is decoded to a native float before every use. Create one
    with :func:`storage_float`; equal formats give the same object.
    """

    def __init__(self, fmt: StorageFormat) -> None:
        self.format = fmt
        self.type = fmt.storage_dtype.type
        self.bytes = fmt.storage_dtype.itemsize
        self.dtype = self
        self.typename = fmt.name
        self.ctype = fmt.ctype
        self.ctype_unaligned = fmt.ctype
        inject(self.typename, self)

    @property
    def compute_typeclass(self) -> typeclass:
        """The native type a value decodes to exactly (float32 if it fits, else float64)."""
        return dace.float32 if self.format.compute_dtype == numpy.float32 else dace.float64

    def to_string(self) -> str:
        return self.typename

    def to_json(self) -> dict[str, Any]:
        fmt = self.format
        return {"type": "StorageFloat", "e": fmt.e, "m": fmt.m, "signed": fmt.signed}

    @staticmethod
    def from_json(json_obj: dict[str, Any], context: Any = None) -> "StorageFloat":
        if json_obj["type"] != "StorageFloat":
            raise TypeError("Invalid type for StorageFloat")
        return storage_float(json_obj["e"], json_obj["m"], json_obj.get("signed", True))

    def __reduce__(self) -> tuple[Callable[[int, int, bool], "StorageFloat"], tuple[int, int, bool]]:
        fmt = self.format
        return (storage_float, (fmt.e, fmt.m, fmt.signed))

    def __call__(self, value: float = 0) -> numpy.generic:
        """``value`` encoded: the storage bits as a numpy unsigned scalar."""
        return cast(numpy.generic, encode(value, self.format)[()])

    def as_ctypes(self) -> UintCtype:
        return CTYPES_UINT[self.bytes]

    def as_numpy_dtype(self) -> numpy.dtype:
        return self.format.storage_dtype

    def __repr__(self) -> str:
        return f"fp_arena.{self.typename}"

    @property
    def base_type(self) -> "StorageFloat":
        return self


@functools.cache
def cached_storage_float(e: int, m: int, signed: bool) -> StorageFloat:
    return StorageFloat(StorageFormat(e, m, signed))


def storage_float(e: int, m: int, signed: bool = True) -> StorageFloat:
    """The storage float typeclass with ``e`` exponent and ``m`` mantissa bits, e.g. ``storage_float(5, 2)``."""
    return cached_storage_float(int(e), int(m), bool(signed))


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


BLOCKED_CTYPES = {"float32": "float", "float64": "double"}


class BlockedFloatJson(BaseModel):
    """The JSON form of a :class:`BlockedFloat`."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    type: str
    data_dtype: str
    scale_dtype: str
    tile: tuple[int, int, int]
    policy: str
    compute_dtype: str


class BlockedFloat(typeclass):
    """
    Blocked floating-point storage: an integer payload per element and one scale per tile.

    The typeclass is the payload integer (``std::int8_t``), so an array of it holds the packed
    payload and a separate array holds the scales (the SoA layout). It describes the format:
    payload and scale dtypes, ``(X, Y, Z)`` tile, scale policy and the native compute dtype a
    value decodes to. The payload supports only decode, encode and rescale, never arithmetic.
    Create one with :func:`blocked_float`; equal formats give the same object.
    """

    def __init__(self, fmt: BlockedFormat, compute_dtype: numpy.dtype) -> None:
        self.format = fmt
        self.compute_dtype = compute_dtype
        self.type = fmt.data_dtype.type
        self.bytes = fmt.data_dtype.itemsize
        self.dtype = self
        x, y, z = fmt.tile
        self.typename = (
            f"blocked_{fmt.data_dtype.name}_{fmt.scale_dtype.name}_{x}x{y}x{z}_{fmt.policy}_{compute_dtype.name}"
        )
        self.ctype = f"std::{fmt.data_dtype.name}_t"
        self.ctype_unaligned = self.ctype
        inject(self.typename, self)

    @property
    def scale_typeclass(self) -> typeclass:
        """The native type of one tile scale."""
        return dace_dtypes.typeclass(self.format.scale_dtype.type)

    @property
    def compute_typeclass(self) -> typeclass:
        """The native type a payload value decodes to."""
        return dace_dtypes.typeclass(self.compute_dtype.type)

    @property
    def compute_ctype(self) -> str:
        """The C++ compute type of the codec calls (``float`` or ``double``)."""
        return BLOCKED_CTYPES[self.compute_dtype.name]

    @property
    def scale_ctype(self) -> str:
        """The C++ scale type of the codec calls (``float`` or ``double``)."""
        return BLOCKED_CTYPES[self.format.scale_dtype.name]

    @property
    def payload_ctype(self) -> str:
        """The C++ payload integer type."""
        return self.ctype

    def to_string(self) -> str:
        return self.typename

    def to_json(self) -> dict[str, Any]:
        fmt = self.format
        return BlockedFloatJson(
            type="BlockedFloat",
            data_dtype=fmt.data_dtype.name,
            scale_dtype=fmt.scale_dtype.name,
            tile=fmt.tile,
            policy=fmt.policy,
            compute_dtype=self.compute_dtype.name,
        ).model_dump()

    @staticmethod
    def from_json(json_obj: dict[str, Any], context: Any = None) -> "BlockedFloat":
        record = BlockedFloatJson.model_validate(json_obj)
        if record.type != "BlockedFloat":
            raise TypeError(f"Invalid type for BlockedFloat: {record.type!r}")
        return blocked_float(record.data_dtype, record.scale_dtype, record.tile, record.policy, record.compute_dtype)

    def __reduce__(
        self,
    ) -> tuple[Callable[[str, str, tuple[int, int, int], str, str], "BlockedFloat"], tuple[Any, ...]]:
        fmt = self.format
        return (
            blocked_float,
            (fmt.data_dtype.name, fmt.scale_dtype.name, fmt.tile, fmt.policy, self.compute_dtype.name),
        )

    def __eq__(self, other: object) -> bool:
        return (
            isinstance(other, BlockedFloat) and self.format == other.format and self.compute_dtype == other.compute_dtype
        )

    def __ne__(self, other: object) -> bool:
        return not self == other

    def __hash__(self) -> int:
        return hash((self.format, self.compute_dtype))

    def as_ctypes(self) -> type[ctypes.c_int8]:
        return ctypes.c_int8

    def as_numpy_dtype(self) -> numpy.dtype:
        return cast(numpy.dtype, self.format.data_dtype)

    def __repr__(self) -> str:
        return f"fp_arena.{self.typename}"

    @property
    def base_type(self) -> "BlockedFloat":
        return self


@functools.cache
def cached_blocked_float(
    data_dtype: str, scale_dtype: str, tile: tuple[int, ...], policy: str, compute_dtype: str
) -> BlockedFloat:
    # BlockedFormat refuses a tile that is not three positive integers
    fmt = BlockedFormat(data_dtype=data_dtype, scale_dtype=scale_dtype, tile=cast(tuple[int, int, int], tile), policy=policy)
    return BlockedFloat(fmt, numpy.dtype(validate_compute_dtype(compute_dtype)))


def blocked_float(
    data_dtype: Any = "int8",
    scale_dtype: Any = "float64",
    tile: Sequence[int] = (64, 1, 1),
    policy: str = "linear",
    compute_dtype: Any = "float64",
) -> BlockedFloat:
    """
    The blocked storage typeclass of one format, e.g. ``blocked_float(tile=(4, 4, 4))``.

    :param data_dtype: Payload integer dtype (only ``int8`` is supported).
    :param scale_dtype: Scale dtype, ``float32`` or ``float64``.
    :param tile: ``(X, Y, Z)`` tile extents, X contiguous, ``X >= Y >= Z > 0``.
    :param policy: Scale policy, ``linear`` or ``power_of_two``.
    :param compute_dtype: Native dtype a value decodes to, ``float32`` or ``float64``.
    :raises ValueError: for an unsupported format.
    """
    return cached_blocked_float(
        numpy.dtype(data_dtype).name,
        numpy.dtype(scale_dtype).name,
        tuple(tile),
        str(policy),
        numpy.dtype(compute_dtype).name,
    )


class StorageOnly(typeclass):
    """Storage-only wrapper around *base*: ``storage_only(dace.float16)`` stores fp16.

    A storage-only type is the identity element of the promotion join: ``storage_only(X) join T == T``
    for every strong T, and ``storage_only(X) join storage_only(Y) == storage_only(X join Y)``. Its descriptor
    allocates and copies like ``base``; only the lowering turns it into ``base`` + casts.
    """

    def __init__(self, base: typeclass) -> None:
        self.base = base
        self.typename = f"storage_only_{base.to_string()}"

    @property
    def type(self) -> Any:
        return self.base.type

    @property
    def bytes(self) -> int:
        return cast(int, self.base.bytes)

    @property
    def dtype(self) -> Any:
        return self.base.dtype

    @property
    def ctype(self) -> str:
        return cast(str, self.base.ctype)

    @property
    def ctype_unaligned(self) -> str:
        return cast(str, self.base.ctype_unaligned)

    def as_ctypes(self) -> Any:
        return self.base.as_ctypes()

    def as_numpy_dtype(self) -> numpy.dtype:
        return cast(numpy.dtype, self.base.as_numpy_dtype())

    def to_string(self) -> str:
        return self.typename

    def to_json(self) -> dict[str, Any]:
        return {"type": "storage_only", "base": self.base.to_json()}

    @staticmethod
    def from_json(json_obj: dict[str, Any], context: Any = None) -> "StorageOnly":
        if json_obj["type"] != "storage_only":
            raise TypeError("Invalid type for StorageOnly")
        return storage_only(dace_dtypes.json_to_typeclass(json_obj["base"], context))

    def __eq__(self, other: object) -> bool:
        return isinstance(other, StorageOnly) and self.base == other.base

    def __ne__(self, other: object) -> bool:
        return not self == other

    def __hash__(self) -> int:
        return hash(self.base)

    def __repr__(self) -> str:
        return f"fp_arena.{self.typename}"

    def __reduce__(self) -> tuple[Callable[[typeclass], "StorageOnly"], tuple[typeclass]]:
        return (storage_only, (self.base,))


@functools.cache
def storage_only(base: typeclass) -> StorageOnly:
    """The storage-only wrapper of *base*, e.g. ``storage_only(dace.float16)``; cached per base."""
    return StorageOnly(base)


class Weak(typeclass):
    """Weakly typed float literals: pass ``weak(dace.float64)`` as ``constant_type``.

    A weak literal adopts the type of the operation it appears in, as a Python scalar
    does in JAX: in ``0.5 * a`` the literal is fp16 when ``a`` is fp16 and fp64 when
    ``a`` is fp64. It is the identity of the promotion join, so it never widens an
    operation. A literal with no floating-point operand (``b = 0.5``) takes ``base``.
    Only literals are weak; an array or symbol cannot take this type.
    """

    def __init__(self, base: typeclass) -> None:
        self.base = base
        self.typename = f"weak_{base.to_string()}"

    def to_string(self) -> str:
        return self.typename

    def __eq__(self, other: object) -> bool:
        return isinstance(other, Weak) and self.base == other.base

    def __ne__(self, other: object) -> bool:
        return not self == other

    def __hash__(self) -> int:
        return hash(("weak", self.base))

    def __repr__(self) -> str:
        return f"fp_arena.{self.typename}"


@functools.cache
def weak(base: typeclass) -> Weak:
    """Weak literals falling back to *base*, e.g. ``weak(dace.float64)``; cached per base."""
    return Weak(base)


def register() -> dict[str, SRFloat]:
    """Register the FP-Arena types as ``dace.<name>``; idempotent. Returns the registered types."""
    for name, tc in FP_ARENA_TYPECLASSES.items():
        dace_serialize._DACE_SERIALIZE_TYPES.setdefault(name, tc)
        inject(name, tc)
        if name not in dace_dtypes.TYPECLASS_STRINGS:
            dace_dtypes.TYPECLASS_STRINGS.append(name)
        dace_dtypes.TYPECLASS_TO_STRING.setdefault(tc, tc.ctype)

    inject("mpfr", mpfr)

    dace_serialize._DACE_SERIALIZE_TYPES.setdefault("StorageFloat", StorageFloat)
    dace_serialize._DACE_SERIALIZE_TYPES.setdefault("storage_only", StorageOnly)
    dace_serialize._DACE_SERIALIZE_TYPES.setdefault("BlockedFloat", BlockedFloat)
    for name, tc in STORAGE_FLOAT_PRESETS.items():
        inject(name, tc)

    teach_dace_mpfr()
    teach_dace_storage()
    teach_dace_blocked()

    return FP_ARENA_TYPECLASSES


# Whether DaCe's numpy-scalar helpers already handle mpfr.
mpfr_taught = False


def teach_dace_mpfr() -> None:
    """
    mpfr has no numpy scalar type, so wrap DaCe's type inference and Fill
    literals to handle an mpfr operand first; idempotent.
    """
    global mpfr_taught
    if mpfr_taught:
        return
    mpfr_taught = True

    original_result_type_of = dace_dtypes.result_type_of

    def result_type_of(lhs: typeclass, *rhs: typeclass) -> typeclass:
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

    dace_dtypes.result_type_of = result_type_of

    original_numpy_scalar = fill_common.numpy_scalar

    def numpy_scalar(value: Any, dtype: typeclass) -> Any:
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


def teach_dace_storage() -> None:
    """
    A storage float is backed by an unsigned integer, so DaCe would infer integer
    arithmetic for it. Make type inference see its compute type, and Fill render
    its value as a double that the C++ constructor encodes; idempotent.
    """
    global storage_taught
    if storage_taught:
        return
    storage_taught = True

    original_result_type_of = dace_dtypes.result_type_of

    def as_compute(t: typeclass) -> typeclass:
        return t.compute_typeclass if isinstance(t, StorageFloat) else t

    def result_type_of(lhs: typeclass, *rhs: typeclass) -> typeclass:
        return original_result_type_of(as_compute(lhs), *(as_compute(r) for r in rhs))

    dace_dtypes.result_type_of = result_type_of

    original_numpy_scalar = fill_common.numpy_scalar

    def numpy_scalar(value: Any, dtype: typeclass) -> Any:
        if isinstance(dtype, StorageFloat):
            # The quantized value as a double: the literals render from it and
            # the constructor encodes it; zero stays a memset(0).
            return numpy.float64(quantize(value, dtype.format))
        return original_numpy_scalar(value, dtype)

    fill_common.numpy_scalar = numpy_scalar


# Whether DaCe's type inference already refuses arithmetic on blocked payloads.
blocked_taught = False


def teach_dace_blocked() -> None:
    """
    A blocked payload is an integer only to the compiler: refuse to infer an arithmetic
    result type for it, so a tasklet computing on the payload fails instead of doing
    integer arithmetic. Decode it first; idempotent.
    """
    global blocked_taught
    if blocked_taught:
        return
    blocked_taught = True

    original_result_type_of = dace_dtypes.result_type_of

    def result_type_of(lhs: typeclass, *rhs: typeclass) -> typeclass:
        for operand in (lhs, *rhs):
            if isinstance(operand, BlockedFloat):
                raise TypeError(
                    f"{operand.typename} is blocked storage: it supports only decode, encode and rescale, "
                    "not arithmetic. Decode it to its compute type first"
                )
        return original_result_type_of(lhs, *rhs)

    dace_dtypes.result_type_of = result_type_of
