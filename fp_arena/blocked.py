# Copyright 2026 ETH Zurich and the FP-Arena authors. All rights reserved.
"""Exact NumPy reference for FP-Arena's blocked floating-point storage codec.

Tiles use ``(X, Y, Z)`` extents and logical arrays use NumPy/DaCe dimension
order, so X is always the last (contiguous) dimension. Every physical tile has
one independent scale. Encoding checks every value before publishing any part
of a result and never wraps or saturates an overflowing integer.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt

POLICIES = frozenset(("linear", "power_of_two"))
COMPUTE_DTYPES = frozenset((np.dtype(np.float32), np.dtype(np.float64)))


class BlockedCodecError(ValueError):
    """A checked blocked-codec failure, with the C++ ``status`` name in ``code``."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


@dataclass(frozen=True)
class BlockedFormat:
    """Description of one blocked storage representation."""

    data_dtype: Any = np.int8
    scale_dtype: Any = np.float64
    tile: tuple[int, int, int] = (64, 1, 1)
    policy: str = "linear"

    def __post_init__(self) -> None:
        data_dtype = np.dtype(self.data_dtype)
        scale_dtype = np.dtype(self.scale_dtype)
        if data_dtype != np.dtype(np.int8):
            raise ValueError("BlockedFormat: only int8 data storage is validated and supported")
        if scale_dtype not in COMPUTE_DTYPES:
            raise ValueError("BlockedFormat: scale_dtype must be float32 or float64")
        if not isinstance(self.tile, tuple) or len(self.tile) != 3:
            raise ValueError("BlockedFormat: tile must be an (X, Y, Z) tuple")
        if any(isinstance(extent, bool) or not isinstance(extent, int) for extent in self.tile):
            raise TypeError("BlockedFormat: tile extents must be integers")
        x, y, z = self.tile
        if not x >= y >= z > 0:
            raise ValueError("BlockedFormat: tile extents must satisfy X >= Y >= Z > 0")
        if self.policy not in POLICIES:
            raise ValueError(f"BlockedFormat: unknown scale policy {self.policy!r}")
        object.__setattr__(self, "data_dtype", data_dtype)
        object.__setattr__(self, "scale_dtype", scale_dtype)

    @property
    def quantum(self) -> int:
        """Largest symmetric signed integer produced by encoding."""
        return int(np.iinfo(self.data_dtype).max)

    @property
    def volume(self) -> int:
        """Number of integer data values in one physical tile."""
        return self.tile[0] * self.tile[1] * self.tile[2]

    def logical_tile(self, rank: int) -> tuple[int, ...]:
        """Tile extents in logical array dimension order."""
        validate_rank(rank)
        if rank == 1 and self.tile[1:] != (1, 1):
            raise ValueError("BlockedFormat: a rank-1 array requires tile Y=Z=1")
        if rank == 2 and self.tile[2] != 1:
            raise ValueError("BlockedFormat: a rank-2 array requires tile Z=1")
        return tuple(reversed(self.tile))[3 - rank :]


@dataclass(frozen=True)
class BlockedArrays:
    """Owned physical integer values, per-block scales and logical shape."""

    values: np.ndarray
    scales: np.ndarray
    logical_shape: tuple[int, ...]
    format: BlockedFormat

    def __post_init__(self) -> None:
        logical_shape = validate_logical_shape(self.logical_shape)
        object.__setattr__(self, "logical_shape", logical_shape)
        expected_values, expected_scales = physical_shapes(logical_shape, self.format)
        if not isinstance(self.values, np.ndarray) or self.values.dtype != self.format.data_dtype:
            raise ValueError("BlockedArrays: values must be a NumPy array of the format's data dtype")
        if not isinstance(self.scales, np.ndarray) or self.scales.dtype != self.format.scale_dtype:
            raise ValueError("BlockedArrays: scales must be a NumPy array of the format's scale dtype")
        if self.values.shape != expected_values or self.scales.shape != expected_scales:
            raise ValueError(
                "BlockedArrays: physical shape mismatch: "
                f"expected values{expected_values}/scales{expected_scales}, "
                f"got values{self.values.shape}/scales{self.scales.shape}"
            )


def validate_rank(rank: int) -> None:
    if isinstance(rank, bool) or not isinstance(rank, int) or not 1 <= rank <= 3:
        raise ValueError("blocked codec: logical rank must be 1, 2 or 3")


def validate_logical_shape(shape: object) -> tuple[int, ...]:
    if not isinstance(shape, (tuple, list)):
        raise ValueError("blocked codec: logical shape must be a tuple or list")
    validate_rank(len(shape))
    result = tuple(shape)
    if any(isinstance(extent, bool) or not isinstance(extent, (int, np.integer)) for extent in result):
        raise TypeError("blocked codec: logical extents must be integers")
    result = tuple(int(extent) for extent in result)
    if any(extent <= 0 for extent in result):
        raise ValueError("blocked codec: logical extents must be positive")
    return result


def validate_compute_dtype(dtype: npt.DTypeLike) -> np.dtype[Any]:
    result: np.dtype[Any] = np.dtype(dtype)
    if result not in COMPUTE_DTYPES:
        raise ValueError("blocked codec: compute_dtype must be float32 or float64")
    return result


def physical_shapes(logical_shape: object, fmt: BlockedFormat) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Return the packed values shape and coarse scales shape."""
    logical_shape = validate_logical_shape(logical_shape)
    logical_tile = fmt.logical_tile(len(logical_shape))
    grid = tuple((extent + tile - 1) // tile for extent, tile in zip(logical_shape, logical_tile))
    return grid + logical_tile, grid


def block_coordinates(logical_shape: object, fmt: BlockedFormat) -> Iterator[tuple[tuple[int, ...], int]]:
    """Yield each block coordinate followed by its linear scale index."""
    _, grid = physical_shapes(logical_shape, fmt)
    for scale_index, coordinate in enumerate(np.ndindex(grid)):
        yield coordinate, scale_index


def local_coordinate(offset: int, tile: tuple[int, int, int]) -> tuple[int, int, int]:
    """Convert an X-contiguous tile offset to ``(z, y, x)``."""
    x_extent, y_extent, _ = tile
    return offset // (x_extent * y_extent), (offset // x_extent) % y_extent, offset % x_extent


def native_input(array: npt.ArrayLike, compute_dtype: npt.DTypeLike) -> np.ndarray:
    source = np.asarray(array)
    if source.dtype not in COMPUTE_DTYPES:
        raise ValueError("blocked codec: source arrays must have native float32 or float64 dtype")
    validate_logical_shape(source.shape)
    return source.astype(compute_dtype, copy=False)


def valid_scale(scale: Any, fmt: BlockedFormat) -> Any:
    converted = np.asarray(scale).astype(fmt.scale_dtype)[()]
    if not np.isfinite(converted) or converted <= fmt.scale_dtype.type(0):
        raise BlockedCodecError("invalid_scale", f"blocked codec: invalid scale {converted!r}")
    return converted


def fit_scale(maximum: Any, fmt: BlockedFormat) -> Any:
    """Fit one scale, analyzing in the maximum's compute dtype before narrowing."""
    supplied = np.asarray(maximum)
    compute_dtype = supplied.dtype if supplied.dtype in COMPUTE_DTYPES else np.dtype(np.float64)
    compute_type = compute_dtype.type
    with np.errstate(over="ignore", under="ignore", invalid="ignore", divide="ignore"):
        magnitude = supplied.astype(compute_dtype)[()]
    if not np.isfinite(magnitude):
        raise BlockedCodecError("invalid_scale", "blocked codec: scale maximum is not finite in the compute type")
    if magnitude < compute_type(0):
        raise BlockedCodecError("invalid_scale", "blocked codec: scale maximum is negative")
    if magnitude == 0:
        return fmt.scale_dtype.type(1)
    with np.errstate(over="ignore", under="ignore", invalid="ignore", divide="ignore"):
        if fmt.policy == "linear":
            fitted = compute_type(magnitude / compute_type(fmt.quantum))
        else:
            mantissa, exponent = np.frexp(magnitude)
            q_mantissa, q_exponent = np.frexp(compute_type(fmt.quantum))
            scale_exponent = int(exponent) - int(q_exponent) + int(mantissa > q_mantissa)
            info = np.finfo(fmt.scale_dtype)
            denormal_exponent = int(info.minexp) - int(info.nmant)
            scale_exponent = max(scale_exponent, denormal_exponent)
            fitted = compute_type(np.ldexp(compute_type(1), scale_exponent))
        scale = fmt.scale_dtype.type(fitted)
    if not np.isfinite(scale) or scale <= 0:
        raise BlockedCodecError(
            "invalid_scale", f"blocked codec: no positive finite {fmt.scale_dtype} scale fits {magnitude!r}"
        )
    return scale


def encode_scalar(
    value: Any,
    scale: Any,
    fmt: BlockedFormat,
    compute_dtype: npt.DTypeLike = np.float64,
) -> Any:
    """Checked nearest-even quantization of one native value with a fixed scale."""
    compute_dtype = validate_compute_dtype(compute_dtype)
    compute_type = compute_dtype.type
    checked_scale = valid_scale(scale, fmt)
    with np.errstate(over="ignore", under="ignore", invalid="ignore", divide="ignore"):
        native = compute_type(value)
        if not np.isfinite(native):
            raise BlockedCodecError("non_finite", "blocked codec: cannot encode NaN or infinity")
        compute_scale = compute_type(checked_scale)
        if not compute_scale > 0:
            # A scale valid in its own dtype can still underflow to zero in a narrower compute dtype
            raise BlockedCodecError("invalid_scale", "blocked codec: scale underflows the compute dtype")
        normalized = compute_type(native / compute_scale)
        if not np.isfinite(normalized):
            raise BlockedCodecError("out_of_range", "blocked codec: normalized value exceeds the compute range")
        rounded = compute_type(np.rint(normalized))
    quantum = fmt.quantum
    if rounded < compute_type(-quantum) or rounded > compute_type(quantum):
        raise BlockedCodecError(
            "out_of_range", f"blocked codec: normalized value {normalized!r} does not fit symmetric int8 storage"
        )
    return fmt.data_dtype.type(int(rounded))


def decode_scalar(
    value: Any, scale: Any, compute_dtype: npt.DTypeLike = np.float64
) -> Any:
    """Decode one raw signed integer and scale in the selected compute type."""
    compute_dtype = validate_compute_dtype(compute_dtype)
    compute_type = compute_dtype.type
    with np.errstate(over="ignore", invalid="ignore"):
        return compute_type(compute_type(value) * compute_type(scale))


def block_maximum(
    source: np.ndarray,
    logical_shape: tuple[int, ...],
    fmt: BlockedFormat,
    coordinate: tuple[int, ...],
) -> Any:
    """Maximum finite magnitude of valid logical cells in one block."""
    logical_tile = fmt.logical_tile(len(logical_shape))
    maximum = source.dtype.type(0)
    for offset in range(fmt.volume):
        local = local_coordinate(offset, fmt.tile)[3 - len(logical_shape) :]
        logical = tuple(block * tile + within for block, tile, within in zip(coordinate, logical_tile, local))
        if any(index >= extent for index, extent in zip(logical, logical_shape)):
            continue
        value = source[logical]
        if not np.isfinite(value):
            raise BlockedCodecError("non_finite", f"blocked codec: non-finite source at {logical}")
        maximum = max(maximum, abs(value))
    return maximum


def quantize_with_scale(
    array: npt.ArrayLike,
    scales: npt.ArrayLike,
    fmt: BlockedFormat,
    compute_dtype: npt.DTypeLike = np.float64,
) -> np.ndarray:
    """Encode a logical array with caller-supplied fixed per-block scales."""
    compute_dtype = validate_compute_dtype(compute_dtype)
    source = native_input(array, compute_dtype)
    supplied = np.asarray(scales)
    _, grid = physical_shapes(source.shape, fmt)
    if supplied.dtype != fmt.scale_dtype or supplied.shape != grid:
        raise ValueError(f"blocked codec: scales must have dtype {fmt.scale_dtype} and shape {grid}")
    values_shape, _ = physical_shapes(source.shape, fmt)
    result = np.zeros(values_shape, dtype=fmt.data_dtype)
    logical_tile = fmt.logical_tile(source.ndim)
    for coordinate, scale_index in block_coordinates(source.shape, fmt):
        scale = valid_scale(supplied[coordinate], fmt)
        for offset in range(fmt.volume):
            local = local_coordinate(offset, fmt.tile)[3 - source.ndim :]
            logical = tuple(block * tile + within for block, tile, within in zip(coordinate, logical_tile, local))
            if any(index >= extent for index, extent in zip(logical, source.shape)):
                continue
            result.flat[scale_index * fmt.volume + offset] = encode_scalar(
                source[logical], scale, fmt, compute_dtype
            )
    return result


def encode(
    array: npt.ArrayLike,
    fmt: BlockedFormat,
    compute_dtype: npt.DTypeLike = np.float64,
    scales: npt.ArrayLike | None = None,
) -> BlockedArrays:
    """Fit independent scales (or use supplied scales) and encode a logical array."""
    compute_dtype = validate_compute_dtype(compute_dtype)
    source = native_input(array, compute_dtype)
    values_shape, grid = physical_shapes(source.shape, fmt)
    if scales is None:
        fitted = np.empty(grid, dtype=fmt.scale_dtype)
        for coordinate, _ in block_coordinates(source.shape, fmt):
            fitted[coordinate] = fit_scale(block_maximum(source, source.shape, fmt, coordinate), fmt)
    else:
        fitted = np.array(scales, dtype=fmt.scale_dtype, copy=True, order="C")
        if fitted.shape != grid:
            raise ValueError(f"blocked codec: scales must have shape {grid}")
        for coordinate, _ in block_coordinates(source.shape, fmt):
            valid_scale(fitted[coordinate], fmt)
    values = quantize_with_scale(source, fitted, fmt, compute_dtype)
    return BlockedArrays(values, fitted, source.shape, fmt)


def decode(
    blocked: BlockedArrays, compute_dtype: npt.DTypeLike = np.float64
) -> np.ndarray:
    """Decode valid logical cells, excluding all ragged zero-padding lanes."""
    if not isinstance(blocked, BlockedArrays):
        raise TypeError("blocked codec: decode expects BlockedArrays")
    compute_dtype = validate_compute_dtype(compute_dtype)
    result = np.empty(blocked.logical_shape, dtype=compute_dtype)
    logical_tile = blocked.format.logical_tile(len(blocked.logical_shape))
    for coordinate, scale_index in block_coordinates(blocked.logical_shape, blocked.format):
        scale = valid_scale(blocked.scales[coordinate], blocked.format)
        for offset in range(blocked.format.volume):
            local = local_coordinate(offset, blocked.format.tile)[3 - len(blocked.logical_shape) :]
            logical = tuple(block * tile + within for block, tile, within in zip(coordinate, logical_tile, local))
            if any(index >= extent for index, extent in zip(logical, blocked.logical_shape)):
                continue
            value = decode_scalar(
                blocked.values.flat[scale_index * blocked.format.volume + offset], scale, compute_dtype
            )
            if not np.isfinite(value):
                raise BlockedCodecError("non_finite", f"blocked codec: non-finite decoded value at {logical}")
            result[logical] = value
    return result


def rescale(
    blocked: BlockedArrays,
    compute_dtype: npt.DTypeLike = np.float64,
    scales: npt.ArrayLike | None = None,
) -> BlockedArrays:
    """Rescale from currently decoded values, returning new owned arrays atomically."""
    if not isinstance(blocked, BlockedArrays):
        raise TypeError("blocked codec: rescale expects BlockedArrays")
    compute_dtype = validate_compute_dtype(compute_dtype)
    native = decode(blocked, compute_dtype)
    fmt = blocked.format
    if scales is None:
        _, grid = physical_shapes(blocked.logical_shape, fmt)
        proposed = np.empty(grid, dtype=fmt.scale_dtype)
        for coordinate, _ in block_coordinates(blocked.logical_shape, fmt):
            maximum = block_maximum(native, blocked.logical_shape, fmt, coordinate)
            proposed[coordinate] = fit_scale(maximum, fmt)
    else:
        proposed = np.array(scales, dtype=fmt.scale_dtype, copy=True, order="C")
    values = quantize_with_scale(native, proposed, fmt, compute_dtype)
    return BlockedArrays(values, proposed, blocked.logical_shape, fmt)
