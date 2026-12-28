# Copyright 2026 ETH Zurich and the FP-Arena authors. All rights reserved.
"""Analytic and edge-case tests for the independent blocked NumPy codec."""

import copy
from typing import Any

import numpy as np
import pytest

import fp_arena

from fp_arena.blocked import (
    BlockedArrays,
    BlockedCodecError,
    BlockedFormat,
    ScalePolicy,
    decode,
    decode_scalar,
    encode,
    encode_scalar,
    fit_scale,
    physical_shapes,
    quantize_with_scale,
    rescale,
)

POLICIES = ("linear", "power_of_two")
COMPUTE_DTYPES = (np.float32, np.float64)


def test_numpy_codec_is_public_from_package_root() -> None:
    expected = {
        "BlockedArrays": BlockedArrays,
        "BlockedCodecError": BlockedCodecError,
        "BlockedFormat": BlockedFormat,
        "decode": decode,
        "encode": encode,
        "quantize_with_scale": quantize_with_scale,
        "rescale": rescale,
    }
    for name, implementation in expected.items():
        assert getattr(fp_arena, name) is implementation
        assert name in fp_arena.__all__


@pytest.mark.parametrize("compute_dtype", COMPUTE_DTYPES)
def test_analytic_linear_values_and_ragged_shape(compute_dtype: Any) -> None:
    fmt = BlockedFormat(scale_dtype=compute_dtype, tile=(2, 1, 1), policy=ScalePolicy.LINEAR)
    source = np.array([0.0, 1.0, -2.0, 0.5, 0.0], dtype=compute_dtype)
    blocked = encode(source, fmt, compute_dtype)
    np.testing.assert_array_equal(blocked.values.reshape(-1), [0, 127, -127, 32, 0, 0])
    np.testing.assert_array_equal(blocked.scales, compute_dtype([1 / 127, 2 / 127, 1.0]))
    assert blocked.values.shape == (3, 2)
    assert blocked.scales.shape == (3,)
    decoded = decode(blocked, compute_dtype)
    np.testing.assert_array_equal(
        decoded,
        compute_dtype([0, 1, -2, compute_dtype(32) * compute_dtype(2 / 127), 0]),
    )


@pytest.mark.parametrize("policy", POLICIES)
@pytest.mark.parametrize("compute_dtype", COMPUTE_DTYPES)
def test_blocks_have_independent_scales(policy: str, compute_dtype: Any) -> None:
    fmt = BlockedFormat(scale_dtype=compute_dtype, tile=(2, 1, 1), policy=ScalePolicy(policy))
    blocked = encode(compute_dtype([1.0, 0.25, -16.0, 2.0]), fmt, compute_dtype)
    assert blocked.scales[0] != blocked.scales[1]
    assert blocked.values.shape == (2, 2)
    assert decode(blocked, compute_dtype).shape == (4,)
    if policy == "power_of_two":
        expected = np.ldexp(compute_dtype(1), -6)
        assert blocked.scales[0] == expected
        assert blocked.values[0].tolist() == [64, 16]


def test_hand_computed_nearest_even_and_boundaries() -> None:
    fmt = BlockedFormat(tile=(1, 1, 1))
    cases = {0.5: 0, 1.5: 2, 2.5: 2, -1.5: -2, -2.5: -2, 126.5: 126, -126.5: -126}
    for value, expected in cases.items():
        assert encode_scalar(value, 1.0, fmt) == expected
    for value in (127.5, -127.5, 128.0, -128.0):
        with pytest.raises(BlockedCodecError, match="symmetric") as error:
            encode_scalar(value, 1.0, fmt)
        assert error.value.code == "out_of_range"


@pytest.mark.parametrize("scale_dtype", COMPUTE_DTYPES)
@pytest.mark.parametrize("policy", POLICIES)
def test_extreme_scale_fitting(scale_dtype: Any, policy: str) -> None:
    fmt = BlockedFormat(scale_dtype=scale_dtype, tile=(1, 1, 1), policy=ScalePolicy(policy))
    finfo = np.finfo(scale_dtype)
    assert fit_scale(0, fmt) == 1
    if policy == "power_of_two":
        assert fit_scale(1, fmt) == np.ldexp(scale_dtype(1), -6)
        assert fit_scale(finfo.smallest_subnormal, fmt) == finfo.smallest_subnormal
        assert encode_scalar(finfo.smallest_subnormal, finfo.smallest_subnormal, fmt, scale_dtype) == 1
    else:
        with pytest.raises(BlockedCodecError) as error:
            fit_scale(finfo.smallest_subnormal, fmt)
        assert error.value.code == "invalid_scale"
    for maximum in (finfo.smallest_normal, finfo.max):
        scale = fit_scale(maximum, fmt)
        assert np.isfinite(scale) and scale > 0
    with pytest.raises(BlockedCodecError):
        fit_scale(np.inf, fmt)


@pytest.mark.parametrize("policy", POLICIES)
def test_cross_precision_scale_fit_precedes_narrowing(policy: str) -> None:
    fmt = BlockedFormat(scale_dtype=np.float32, tile=(1, 1, 1), policy=ScalePolicy(policy))
    maximum = np.float64(1.0e40)
    expected_scale = (
        np.float32(maximum / np.float64(127))
        if policy == "linear"
        else np.float32(np.ldexp(np.float64(1), 126))
    )
    assert fit_scale(maximum, fmt) == expected_scale
    blocked = encode(np.array([maximum], dtype=np.float64), fmt, compute_dtype=np.float64)
    np.testing.assert_array_equal(blocked.scales, [expected_scale])
    np.testing.assert_array_equal(blocked.values.reshape(-1), [127 if policy == "linear" else 118])


@pytest.mark.parametrize("source_dtype", COMPUTE_DTYPES)
@pytest.mark.parametrize("compute_dtype", COMPUTE_DTYPES)
@pytest.mark.parametrize("scale_dtype", COMPUTE_DTYPES)
@pytest.mark.parametrize("policy", POLICIES)
def test_numpy_cross_dtype_combinations(
    source_dtype: Any, compute_dtype: Any, scale_dtype: Any, policy: str
) -> None:
    fmt = BlockedFormat(scale_dtype=scale_dtype, tile=(4, 1, 1), policy=ScalePolicy(policy))
    source = source_dtype([0.0, 1.0, -2.0, 0.5])
    blocked = encode(source, fmt, compute_dtype=compute_dtype)
    expected_scale = compute_dtype(2) / compute_dtype(127) if policy == "linear" else np.ldexp(compute_dtype(1), -5)
    assert blocked.scales[0] == scale_dtype(expected_scale)
    expected_values = [0, 64, -127, 32] if policy == "linear" else [0, 32, -64, 16]
    np.testing.assert_array_equal(blocked.values.reshape(-1), expected_values)
    expected_decoded = compute_dtype(expected_values) * compute_dtype(blocked.scales[0])
    np.testing.assert_array_equal(decode(blocked, compute_dtype), expected_decoded)


@pytest.mark.parametrize("scale_dtype", COMPUTE_DTYPES)
def test_fixed_scale_rejects_nonfinite_and_bad_scales(scale_dtype: Any) -> None:
    fmt = BlockedFormat(scale_dtype=scale_dtype, tile=(1, 1, 1))
    for value in (np.nan, np.inf, -np.inf):
        with pytest.raises(BlockedCodecError) as error:
            encode_scalar(value, 1, fmt, scale_dtype)
        assert error.value.code == "non_finite"
    for scale in (0, -1, np.nan, np.inf):
        with pytest.raises(BlockedCodecError) as error:
            encode_scalar(1, scale, fmt, scale_dtype)
        assert error.value.code == "invalid_scale"
    with pytest.raises(BlockedCodecError) as error:
        encode_scalar(np.finfo(scale_dtype).max, np.finfo(scale_dtype).smallest_subnormal, fmt, scale_dtype)
    assert error.value.code == "out_of_range"


def test_scale_underflowing_the_compute_dtype_is_invalid() -> None:
    # Reproducer: a float64 scale below float32's subnormal floor narrowed to zero and divided by it
    fmt = BlockedFormat(scale_dtype=np.float64, tile=(1, 1, 1))
    for value in (0.0, 1.0):
        with pytest.raises(BlockedCodecError) as error:
            encode_scalar(value, 1e-50, fmt, np.float32)
        assert error.value.code == "invalid_scale"


@pytest.mark.parametrize("compute_dtype", COMPUTE_DTYPES)
def test_exhaustive_int8_decode(compute_dtype: Any) -> None:
    raw = np.arange(-128, 128, dtype=np.int16)
    for value in raw:
        expected = compute_dtype(compute_dtype(value) * compute_dtype(0.25))
        assert decode_scalar(np.int8(value), 0.25, compute_dtype) == expected


def test_rescale_uses_current_decoded_values_and_is_atomic() -> None:
    fmt = BlockedFormat(tile=(2, 1, 1))
    initial = encode(np.array([1.0, 0.25, -2.0, 0.5]), fmt)
    before_values = initial.values.copy()
    before_scales = initial.scales.copy()
    with pytest.raises(BlockedCodecError):
        rescale(initial, scales=np.array([0.001, 1.0]))
    np.testing.assert_array_equal(initial.values, before_values)
    np.testing.assert_array_equal(initial.scales, before_scales)

    proposed = initial.scales * 2
    changed = rescale(initial, scales=proposed)
    old_decoded = decode(initial)
    second_quantization = np.rint(before_values.astype(np.float64) / 2).astype(np.int8)
    np.testing.assert_array_equal(changed.values, second_quantization)
    np.testing.assert_array_equal(decode(changed).reshape(2, 2),
                                  second_quantization.astype(np.float64) * proposed[:, None])
    assert changed.values is not initial.values
    assert changed.scales is not initial.scales
    assert not np.shares_memory(changed.values, initial.values)

    again = rescale(changed)
    assert np.abs(decode(again) - old_decoded).max() <= max(proposed + again.scales) / 2


def test_rescale_ignores_and_restores_padding() -> None:
    fmt = BlockedFormat(tile=(4, 1, 1))
    blocked = encode(np.array([1.0, 2.0, 3.0]), fmt)
    blocked.values[0, 3] = 91
    changed = rescale(blocked)
    assert changed.values[0, 3] == 0
    assert changed.logical_shape == (3,)


@pytest.mark.parametrize(
    "shape,tile,expected_values,expected_scales",
    [
        ((5,), (2, 1, 1), (3, 2), (3,)),
        ((3, 5), (2, 2, 1), (2, 3, 2, 2), (2, 3)),
        ((2, 3, 5), (2, 2, 2), (1, 2, 3, 2, 2, 2), (1, 2, 3)),
    ],
)
def test_rank_and_x_contiguous_layout(
    shape: tuple[int, ...],
    tile: tuple[int, int, int],
    expected_values: tuple[int, ...],
    expected_scales: tuple[int, ...],
) -> None:
    assert physical_shapes(shape, BlockedFormat(tile=tile)) == (expected_values, expected_scales)
    size = int(np.prod(shape))
    blocked = encode(np.arange(size, dtype=np.float64).reshape(shape), BlockedFormat(tile=tile))
    decoded = decode(blocked)
    assert decoded.shape == shape
    assert blocked.values.flags.c_contiguous


def test_asymmetric_rank3_values_follow_x_contiguous_tile_order() -> None:
    shape = (3, 3, 5)
    fmt = BlockedFormat(tile=(3, 2, 2))
    source = np.arange(np.prod(shape), dtype=np.float64).reshape(shape)
    blocked = encode(source, fmt)
    decoded = decode(blocked)
    tile = fmt.logical_tile(3)
    for z, y, x in np.ndindex(shape):
        coordinate = (z, y, x)
        logical = (z, y, x)
        block = tuple(logical[dimension] // tile[dimension] for dimension in range(3))
        lane = tuple(logical[dimension] % tile[dimension] for dimension in range(3))
        expected_scale = np.max(np.abs(source[
            block[0] * tile[0]:min((block[0] + 1) * tile[0], shape[0]),
            block[1] * tile[1]:min((block[1] + 1) * tile[1], shape[1]),
            block[2] * tile[2]:min((block[2] + 1) * tile[2], shape[2]),
        ])) / fmt.quantum
        assert blocked.scales[block] == expected_scale
        expected_payload = np.rint(source[coordinate] / expected_scale).astype(np.int8)
        assert blocked.values[block + lane] == expected_payload
        assert decoded[coordinate] == expected_payload * expected_scale
    assert np.count_nonzero(blocked.values.reshape(2, 2, 2, 2, 2, 3)[:, :, 1, 1, 1, 2]) == 0


def test_zero_block_and_negative_zero() -> None:
    fmt = BlockedFormat(tile=(2, 1, 1))
    blocked = encode(np.array([-0.0, 0.0]), fmt)
    assert blocked.scales.tolist() == [1.0]
    assert blocked.values.tolist() == [[0, 0]]
    assert not np.signbit(decode(blocked)).any()


def test_invalid_inputs_and_metadata_wrappers() -> None:
    for tile in ((0, 1, 1), (1, 2, 1), (2, 1, 2)):
        with pytest.raises(ValueError):
            BlockedFormat(tile=tile)
    with pytest.raises(ValueError):
        BlockedFormat(data_dtype=np.uint8)
    with pytest.raises(ValueError):
        encode(np.zeros((0,), dtype=np.float64), BlockedFormat())
    with pytest.raises(ValueError):
        encode(np.zeros(4, dtype=np.int32), BlockedFormat())
    with pytest.raises(ValueError):
        encode(np.zeros(4), BlockedFormat(), compute_dtype=np.float16)
    with pytest.raises(ValueError):
        BlockedArrays(np.zeros(4, np.int8), np.ones(1), (4,), BlockedFormat(tile=(4, 1, 1)))


def test_format_records_deepcopy_cleanly() -> None:
    blocked = encode(np.linspace(-1, 1, 7), BlockedFormat(tile=(4, 1, 1)))
    duplicate = copy.deepcopy(blocked)
    np.testing.assert_array_equal(duplicate.values, blocked.values)
    np.testing.assert_array_equal(duplicate.scales, blocked.scales)
    assert duplicate.format == blocked.format
