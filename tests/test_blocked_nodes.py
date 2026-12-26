# Copyright 2026 ETH Zurich and the FP-Arena authors. All rights reserved.
"""The blocked_float type, the whole-array blocked library nodes, and the codec calls in tasklets."""

import json
import pickle
import re
import warnings
from collections.abc import Callable
from typing import Any

import dace
import numpy as np
import pytest
from dace import symbolic
from dace.codegen import cppunparse

import fp_arena
from fp_arena.blocked import BlockedArrays
from fp_arena.blocked import decode as reference_decode
from fp_arena.blocked import encode as reference_encode
from fp_arena.blocked import rescale as reference_rescale
from fp_arena.blocked_nodes import expand_inline, symbolic_expressions_match
from fp_arena.extensions import required_environments

FORMAT_3D = fp_arena.blocked_float(tile=(2, 2, 2))


def test_blocked_float_is_cached_and_round_trips_json_and_pickle() -> None:
    dtype = fp_arena.blocked_float("int8", np.float32, [4, 2, 1], "power_of_two", "float32")
    assert dtype is fp_arena.blocked_float(np.int8, "float32", (4, 2, 1), "power_of_two", np.float32)
    assert dace.dtypes.json_to_typeclass(json.loads(json.dumps(dtype.to_json()))) is dtype
    assert pickle.loads(pickle.dumps(dtype)) is dtype
    assert dtype.scale_typeclass == dace.float32 and dtype.compute_typeclass == dace.float32
    assert dtype.as_numpy_dtype() == np.int8 and dtype.bytes == 1
    assert dtype != fp_arena.blocked_float() and dtype != dace.int8


def test_blocked_float_refuses_bad_formats_and_arithmetic() -> None:
    with pytest.raises(ValueError, match="int8"):
        fp_arena.blocked_float(data_dtype="int16")
    with pytest.raises(ValueError, match="X >= Y >= Z"):
        fp_arena.blocked_float(tile=(1, 2, 1))
    with pytest.raises(ValueError, match="compute_dtype"):
        fp_arena.blocked_float(compute_dtype="float16")
    with pytest.raises(TypeError, match="only decode, encode and rescale"):
        dace.dtypes.result_type_of(FORMAT_3D, dace.float64)


def blocked_sdfg(dtype: Any, name: str, shape: tuple[int, ...]) -> tuple[dace.SDFG, dace.SDFGState]:
    """An SDFG with native ``A``, payload ``V``, scales ``S`` and status ``St`` of ``shape`` under ``dtype``."""
    rank = len(shape)
    tile = tuple(reversed(dtype.format.tile))[3 - rank :]
    grid = [(extent + size - 1) // size for extent, size in zip(shape, tile)]
    sdfg = dace.SDFG(name)
    sdfg.add_array("A", shape, dtype.compute_typeclass)
    sdfg.add_array("V", [*grid, *tile], dace.int8)
    sdfg.add_array("S", grid, dtype.scale_typeclass)
    sdfg.add_array("St", [*grid, *tile], dace.int32)
    return sdfg, sdfg.add_state()


def test_encode_then_decode_nodes_match_the_numpy_reference() -> None:
    sdfg, state = blocked_sdfg(FORMAT_3D, "blocked_nodes_roundtrip", (5, 3, 4))
    sdfg.add_array("B", (5, 3, 4), dace.float64)
    fp_arena.add_blocked_encode(state, FORMAT_3D, "A", "V", "S", "St")
    fp_arena.add_blocked_decode(sdfg.add_state_after(state), FORMAT_3D, "V", "S", "B")
    native = np.random.default_rng(0).normal(size=(5, 3, 4)) * np.logspace(-3, 3, 4)
    values = np.zeros((3, 2, 2, 2, 2, 2), np.int8)
    scales = np.zeros((3, 2, 2))
    status = np.ones(values.shape, np.int32)
    decoded = np.zeros_like(native)
    sdfg(A=native.copy(), V=values, S=scales, St=status, B=decoded)
    fp_arena.check_blocked_status({"St": status})
    expected = reference_encode(native, FORMAT_3D.format)
    np.testing.assert_array_equal(values, expected.values)
    np.testing.assert_array_equal(scales, expected.scales)
    np.testing.assert_array_equal(decoded, reference_decode(expected))


def test_failed_encode_tile_publishes_nothing_and_status_raises() -> None:
    dtype = fp_arena.blocked_float(tile=(2, 1, 1))
    sdfg, state = blocked_sdfg(dtype, "blocked_nodes_failure", (6,))
    fp_arena.add_blocked_encode(state, dtype, "A", "V", "S", "St")
    native = np.array([1.0, 2.0, np.nan, 3.0, 4.0, 5.0])
    values = np.full((3, 2), 7, np.int8)
    scales = np.full(3, 9.0)
    status = np.zeros((3, 2), np.int32)
    sdfg(A=native, V=values, S=scales, St=status)
    with pytest.raises(fp_arena.BlockedStoreError) as error:
        fp_arena.check_blocked_status({"St": status})
    assert error.value.flat_index == 2 and error.value.code == 2
    np.testing.assert_array_equal(values[1], [7, 7])
    assert scales[1] == 9.0
    expected = reference_encode(native[[0, 1, 4, 5]], dtype.format)
    np.testing.assert_array_equal(values[[0, 2]], expected.values)
    np.testing.assert_array_equal(scales[[0, 2]], expected.scales)


def test_encode_into_a_transient_nothing_wrote_keeps_a_refused_tile_at_zero() -> None:
    dtype = fp_arena.blocked_float(tile=(2, 1, 1))
    sdfg, state = blocked_sdfg(dtype, "blocked_nodes_unwritten", (6,))
    sdfg.arrays["V"].transient = sdfg.arrays["S"].transient = True
    sdfg.add_array("B", (6,), dace.float64)
    fp_arena.add_blocked_encode(state, dtype, "A", "V", "S", "St")
    fp_arena.add_blocked_decode(sdfg.add_state_after(state), dtype, "V", "S", "B")
    native = np.array([1.0, 2.0, np.nan, 3.0, 4.0, 5.0])
    status, decoded = np.zeros((3, 2), np.int32), np.full(6, np.nan)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        sdfg(A=native, St=status, B=decoded)
    assert not [str(warning.message) for warning in caught if "uninitialized" in str(warning.message)]
    np.testing.assert_array_equal(status, [[0, 0], [2, 0], [0, 0]])
    expected = reference_decode(reference_encode(native[[0, 1, 4, 5]], dtype.format))
    np.testing.assert_array_equal(decoded, [*expected[:2], 0.0, 0.0, *expected[2:]])


# Reproducer (never remove): a one-lane tile inlines its connectors as elements, which take no lane index.
@pytest.mark.parametrize("node", ["encode", "rescale"])
def test_one_lane_tiles_match_the_numpy_reference(node: str) -> None:
    dtype = fp_arena.blocked_float(tile=(1, 1, 1))
    sdfg, state = blocked_sdfg(dtype, f"blocked_nodes_one_lane_{node}", (3,))
    native = np.array([-3.0, 0.0, 7.0])
    stored = reference_encode(native, dtype.format)
    if node == "encode":
        library_node = fp_arena.add_blocked_encode(state, dtype, "A", "V", "S", "St")
        values, scales = np.zeros((3, 1), np.int8), np.zeros(3)
        expected = stored
    else:
        library_node = fp_arena.add_blocked_rescale(state, dtype, ("V", "S", "St"), (3,))
        values, scales = stored.values.copy(), stored.scales.copy()
        expected = reference_rescale(stored)
    expand_inline(sdfg, state, library_node)
    status = np.ones((3, 1), np.int32)
    sdfg(A=native.copy(), V=values, S=scales, St=status)
    fp_arena.check_blocked_status({"St": status})
    np.testing.assert_array_equal(values, expected.values)
    np.testing.assert_array_equal(scales, expected.scales)


@pytest.mark.parametrize("expanded", [False, True])
def test_gpu_encode_copies_the_old_payload_and_scales_to_the_device(expanded: bool) -> None:
    dtype = fp_arena.blocked_float(tile=(2, 1, 1))
    sdfg, state = blocked_sdfg(dtype, f"blocked_nodes_copy_in_{expanded}", (6,))
    fp_arena.add_blocked_encode(state, dtype, "A", "V", "S", "St")
    if expanded:
        sdfg.expand_library_nodes()
    sdfg.apply_gpu_transformations()
    code = "\n".join(file.clean_code for file in sdfg.generate_code())
    # dace-extended names the host array in the copy call, spcl's dace in a pointer of the copy's block
    pointed = re.findall(r"&(\w+)\[0\];[^}]*?cudaMemcpyAsync\([^;]*?cudaMemcpyHostToDevice", code)
    named = re.findall(r"cudaMemcpyAsync\([^,;]+, (?!_cpy_in)(\w+), [^;]*?cudaMemcpyHostToDevice", code)
    assert {*pointed, *named} == {"A", "V", "S"}


@pytest.mark.parametrize("proposed", [False, True])
def test_rescale_node_matches_the_numpy_reference(proposed: bool) -> None:
    dtype = fp_arena.blocked_float(tile=(4, 1, 1), policy="power_of_two")
    sdfg, state = blocked_sdfg(dtype, f"blocked_nodes_rescale_{proposed}", (10,))
    if proposed:
        sdfg.add_array("P", [3], dace.float64)
    fp_arena.add_blocked_rescale(state, dtype, ("V", "S", "St"), (10,), "P" if proposed else None)
    native = np.linspace(-3.0, 3.0, 10)
    stored = reference_encode(native, dtype.format)
    # Shrink the stored values: a refit gives each tile a smaller scale and more precision
    shrunk = BlockedArrays((stored.values // 8).astype(np.int8), stored.scales, (10,), dtype.format)
    new_scales = stored.scales / 4
    values, scales = shrunk.values.copy(), shrunk.scales.copy()
    status = np.ones((3, 4), np.int32)
    arguments = {"P": new_scales} if proposed else {}
    sdfg(A=np.zeros(10), V=values, S=scales, St=status, **arguments)
    fp_arena.check_blocked_status({"St": status})
    expected = reference_rescale(shrunk, scales=new_scales if proposed else None)
    np.testing.assert_array_equal(values, expected.values)
    np.testing.assert_array_equal(scales, expected.scales)


def test_refused_rescale_tiles_keep_their_payload_and_scale() -> None:
    dtype = fp_arena.blocked_float(tile=(4, 1, 1))
    sdfg, state = blocked_sdfg(dtype, "blocked_nodes_rescale_refused", (10,))
    sdfg.add_array("P", [3], dace.float64)
    fp_arena.add_blocked_rescale(state, dtype, ("V", "S", "St"), (10,), "P")
    stored = reference_encode(np.linspace(-3.0, 3.0, 10), dtype.format)
    # Tile 1 gets a proposed scale its maximum does not fit, tile 2 has an invalid old scale
    old_scales = stored.scales.copy()
    old_scales[2] = np.nan
    proposed = stored.scales * np.array([2.0, 0.5, 2.0])
    values, scales, status = stored.values.copy(), old_scales.copy(), np.zeros((3, 4), np.int32)
    sdfg(A=np.zeros(10), V=values, S=scales, St=status, P=proposed)
    np.testing.assert_array_equal(values[1:], stored.values[1:])
    np.testing.assert_array_equal(scales[1:], old_scales[1:])
    np.testing.assert_array_equal(status, [[0, 0, 0, 0], [1, 1, 1, 1], [3, 3, 0, 0]])
    expected = reference_rescale(BlockedArrays(stored.values[:1], stored.scales[:1], (4,), dtype.format),
                                 scales=proposed[:1])
    np.testing.assert_array_equal(values[0], expected.values[0])
    assert scales[0] == proposed[0]


def test_nodes_serialize_and_refuse_mismatched_arrays() -> None:
    sdfg, state = blocked_sdfg(FORMAT_3D, "blocked_nodes_json", (4, 4, 4))
    fp_arena.add_blocked_rescale(state, FORMAT_3D, ("V", "S", "St"), (4, 4, 4))
    loaded = dace.SDFG.from_json(json.loads(json.dumps(sdfg.to_json())))
    node = next(node for node in loaded.start_state.nodes() if isinstance(node, fp_arena.BlockedRescale))
    assert node.dtype is FORMAT_3D and tuple(node.logical_shape) == (4, 4, 4)
    assert "fp_arena.environments.FPArenaBlocked" in required_environments(sdfg)

    sdfg, state = blocked_sdfg(FORMAT_3D, "blocked_nodes_bad", (4, 4, 4))
    sdfg.arrays["S"].dtype = dace.float32
    fp_arena.add_blocked_decode(state, FORMAT_3D, "V", "S", "A")
    with pytest.raises(dace.sdfg.InvalidSDFGError, match="scales dtype"):
        sdfg.validate()


def test_codec_calls_parse_and_print_as_cpp_calls() -> None:
    expression = symbolic.pystr_to_symbolic("blocked_decode(v, s) + blocked_fit_scale_power_of_two(m)")
    assert any(isinstance(term, fp_arena.blocked_decode) for term in expression.args)
    printed = symbolic.symstr(expression, cpp_mode=True)
    assert "fp_arena::blocked::decode(v, s)" in printed
    assert "fp_arena::blocked::fit_scale_power_of_two(m)" in printed
    assert str(expression) == "blocked_decode(v, s) + blocked_fit_scale_power_of_two(m)"
    assert cppunparse.pyexpr2cpp("_p = blocked_encode(_x, _s)") == "auto _p = fp_arena::blocked::encode_value(_x, _s);"


def test_python_tasklet_with_codec_calls_generates_and_runs() -> None:
    sdfg = dace.SDFG("blocked_python_tasklet")
    sdfg.add_array("X", [4], dace.float64)
    sdfg.add_array("M", [1], dace.float64)
    for name, dtype in (("P", dace.int8), ("St", dace.int32), ("D", dace.float64)):
        sdfg.add_array(name, [4], dtype)
    state = sdfg.add_state()
    state.add_mapped_tasklet(
        "codec",
        {"i": "0:4"},
        {"_x": dace.Memlet("X[i]"), "_m": dace.Memlet("M[0]")},
        "_s = blocked_fit_scale(_m)\n"
        "_p = blocked_encode(_x, _s)\n"
        "_st = blocked_encode_status(_x, _s)\n"
        "_d = blocked_decode(_p, _s)",
        {"_p": dace.Memlet("P[i]"), "_st": dace.Memlet("St[i]"), "_d": dace.Memlet("D[i]")},
        external_edges=True,
    )
    code = "\n".join(unit.clean_code for unit in sdfg.generate_code())
    assert '#include "fp_arena/blocked_float.h"' in code
    for call in ("fit_scale_linear(", "encode_value(", "encode_status(", "decode("):
        assert f"fp_arena::blocked::{call}" in code

    native = np.array([0.5, -1.25, 3.0, np.inf])
    payload, status, decoded = np.zeros(4, np.int8), np.zeros(4, np.int32), np.zeros(4)
    sdfg(X=native, M=np.array([3.0]), P=payload, St=status, D=decoded)
    expected = reference_encode(native[:3], fp_arena.BlockedFormat(tile=(4, 1, 1)), scales=np.array([3.0 / 127]))
    np.testing.assert_array_equal(payload[:3], expected.values[0, :3])
    np.testing.assert_array_equal(decoded[:3], reference_decode(expected))
    np.testing.assert_array_equal(status, [0, 0, 0, 2])
    # A failed fit is NaN, so every encode with it reports invalid_scale instead of using a fallback scale
    sdfg(X=native, M=np.array([-1.0]), P=payload, St=status, D=decoded)
    np.testing.assert_array_equal(status, [3, 3, 3, 3])


def test_decode_node_accepts_values_typed_as_the_blocked_float() -> None:
    dtype = fp_arena.blocked_float(tile=(2, 1, 1))
    sdfg = dace.SDFG("blocked_nodes_typed_values")
    sdfg.add_array("A", [4], dace.float64)
    sdfg.add_array("V", [2, 2], dtype)
    sdfg.add_array("S", [2], dace.float64)
    fp_arena.add_blocked_decode(sdfg.add_state(), dtype, "V", "S", "A")
    decoded = np.zeros(4)
    sdfg(A=decoded, V=np.array([[1, 2], [3, -4]], np.int8), S=np.array([0.5, 2.0]))
    np.testing.assert_array_equal(decoded, [0.5, 1.0, 6.0, -8.0])


def gpu_copy(
    build: Callable[[str], tuple[dace.SDFG, dict[str, np.ndarray]]],
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Run ``build``'s program on the CPU and, transformed to GPU, on the GPU: the arrays of both runs."""
    results = []
    for suffix in ("cpu", "gpu"):
        sdfg, arguments = build(suffix)
        if suffix == "gpu":
            sdfg.apply_gpu_transformations()
        sdfg(**arguments)
        results.append(arguments)
    return results[0], results[1]


def assert_same_arrays(cpu: dict[str, np.ndarray], gpu: dict[str, np.ndarray]) -> None:
    for name in cpu:
        np.testing.assert_array_equal(gpu[name], cpu[name], err_msg=name)


def test_gpu_program_calls_the_codec_in_a_kernel() -> None:
    dtype = fp_arena.blocked_float(tile=(2, 1, 1))
    adders: dict[str, Callable[[dace.SDFGState], Any]] = {
        "encode": lambda state: fp_arena.add_blocked_encode(state, dtype, "A", "V", "S", "St"),
        "rescale": lambda state: fp_arena.add_blocked_rescale(state, dtype, ("V", "S", "St"), (6,)),
        "decode": lambda state: fp_arena.add_blocked_decode(state, dtype, "V", "S", "A"),
    }
    for name, add in adders.items():
        sdfg, state = blocked_sdfg(dtype, f"blocked_nodes_codegen_{name}", (6,))
        add(state)
        sdfg.apply_gpu_transformations()
        code = "\n".join(file.clean_code for file in sdfg.generate_code())
        assert "__global__" in code and "fp_arena::blocked::" in code and "fp_arena/blocked_float.h" in code


@pytest.mark.gpu
def test_decode_node_on_gpu_matches_cpu_and_reference() -> None:
    native = np.random.default_rng(1).normal(size=(5, 3, 4)) * np.logspace(-3, 3, 4)
    stored = reference_encode(native, FORMAT_3D.format)

    def build(suffix: str) -> tuple[dace.SDFG, dict[str, np.ndarray]]:
        sdfg, state = blocked_sdfg(FORMAT_3D, f"blocked_nodes_decode_{suffix}", (5, 3, 4))
        fp_arena.add_blocked_decode(state, FORMAT_3D, "V", "S", "A")
        sdfg.remove_data("St")  # a decode has no status
        return sdfg, {"V": stored.values.copy(), "S": stored.scales.copy(), "A": np.zeros((5, 3, 4))}

    cpu, gpu = gpu_copy(build)
    assert_same_arrays(cpu, gpu)
    np.testing.assert_array_equal(gpu["A"], reference_decode(stored))


@pytest.mark.gpu
def test_encode_node_on_gpu_matches_cpu_and_reference() -> None:
    native = np.random.default_rng(0).normal(size=(5, 3, 4)) * np.logspace(-3, 3, 4)

    def build(suffix: str) -> tuple[dace.SDFG, dict[str, np.ndarray]]:
        sdfg, state = blocked_sdfg(FORMAT_3D, f"blocked_nodes_encode_{suffix}", (5, 3, 4))
        fp_arena.add_blocked_encode(state, FORMAT_3D, "A", "V", "S", "St")
        return sdfg, {
            "A": native.copy(),
            "V": np.zeros((3, 2, 2, 2, 2, 2), np.int8),
            "S": np.zeros((3, 2, 2)),
            "St": np.ones((3, 2, 2, 2, 2, 2), np.int32),
        }

    cpu, gpu = gpu_copy(build)
    assert_same_arrays(cpu, gpu)
    fp_arena.check_blocked_status({"St": gpu["St"]})
    expected = reference_encode(native, FORMAT_3D.format)
    np.testing.assert_array_equal(gpu["V"], expected.values)
    np.testing.assert_array_equal(gpu["S"], expected.scales)


@pytest.mark.gpu
def test_failed_encode_tile_on_gpu_publishes_nothing_and_status_raises() -> None:
    dtype = fp_arena.blocked_float(tile=(2, 1, 1))
    native = np.array([1.0, 2.0, np.nan, 3.0, 4.0, 5.0])

    def build(suffix: str) -> tuple[dace.SDFG, dict[str, np.ndarray]]:
        sdfg, state = blocked_sdfg(dtype, f"blocked_nodes_failure_{suffix}", (6,))
        fp_arena.add_blocked_encode(state, dtype, "A", "V", "S", "St")
        return sdfg, {
            "A": native.copy(),
            "V": np.full((3, 2), 7, np.int8),
            "S": np.full(3, 9.0),
            "St": np.zeros((3, 2), np.int32),
        }

    cpu, gpu = gpu_copy(build)
    assert_same_arrays(cpu, gpu)
    with pytest.raises(fp_arena.BlockedStoreError) as error:
        fp_arena.check_blocked_status({"St": gpu["St"]})
    assert error.value.flat_index == 2 and error.value.code == 2
    np.testing.assert_array_equal(gpu["V"][1], [7, 7])
    assert gpu["S"][1] == 9.0
    expected = reference_encode(native[[0, 1, 4, 5]], dtype.format)
    np.testing.assert_array_equal(gpu["V"][[0, 2]], expected.values)
    np.testing.assert_array_equal(gpu["S"][[0, 2]], expected.scales)


@pytest.mark.gpu
@pytest.mark.parametrize("proposed", [False, True])
def test_rescale_node_on_gpu_matches_cpu_and_reference(proposed: bool) -> None:
    dtype = fp_arena.blocked_float(tile=(4, 1, 1), policy="power_of_two")
    stored = reference_encode(np.linspace(-3.0, 3.0, 10), dtype.format)
    shrunk = BlockedArrays((stored.values // 8).astype(np.int8), stored.scales, (10,), dtype.format)
    new_scales = stored.scales / 4

    def build(suffix: str) -> tuple[dace.SDFG, dict[str, np.ndarray]]:
        sdfg, state = blocked_sdfg(dtype, f"blocked_nodes_rescale_{proposed}_{suffix}", (10,))
        arguments = {
            "A": np.zeros(10),
            "V": shrunk.values.copy(),
            "S": shrunk.scales.copy(),
            "St": np.ones((3, 4), np.int32),
        }
        if proposed:
            sdfg.add_array("P", [3], dace.float64)
            arguments["P"] = new_scales.copy()
        fp_arena.add_blocked_rescale(state, dtype, ("V", "S", "St"), (10,), "P" if proposed else None)
        return sdfg, arguments

    cpu, gpu = gpu_copy(build)
    assert_same_arrays(cpu, gpu)
    fp_arena.check_blocked_status({"St": gpu["St"]})
    expected = reference_rescale(shrunk, scales=new_scales if proposed else None)
    np.testing.assert_array_equal(gpu["V"], expected.values)
    np.testing.assert_array_equal(gpu["S"], expected.scales)


# Reproducer (never remove): dace-extended 1.2.0 prints `//` as py_floor, and the packed grid no longer matched its ceil.
@pytest.mark.parametrize("floor", ["int_floor", "py_floor"])
def test_a_biased_floor_matches_the_ceiling_in_either_floor_spelling(
    floor: str,
) -> None:
    assert symbolic_expressions_match(f"{floor}(N + 3, 4)", "int_ceil(N, 4)")
    assert not symbolic_expressions_match(f"{floor}(N + 2, 4)", "int_ceil(N, 4)")


def test_encode_follows_the_strides_of_its_source() -> None:
    """Reproducer (never remove): the encoder read a Fortran-ordered source in C order."""
    dtype = fp_arena.blocked_float(tile=(2, 2, 1))
    sdfg, state = blocked_sdfg(dtype, "blocked_nodes_fortran", (2, 4))
    sdfg.arrays["A"].strides = (1, 2)
    fp_arena.add_blocked_encode(state, dtype, "A", "V", "S", "St")
    native = np.asfortranarray(np.arange(8.0).reshape(2, 4))
    values, scales, status = np.zeros((1, 2, 2, 2), np.int8), np.zeros((1, 2)), np.zeros((1, 2, 2, 2), np.int32)
    sdfg(A=native, V=values, S=scales, St=status)
    expected = reference_encode(np.ascontiguousarray(native), dtype.format)
    np.testing.assert_array_equal(values, expected.values)
    np.testing.assert_array_equal(scales, expected.scales)


@pytest.mark.parametrize("name, connector", [("V", "_values"), ("St", "_status")])
def test_encode_refuses_tiles_that_are_not_contiguous(name: str, connector: str) -> None:
    """Reproducer (never remove): a store indexes a tile as one buffer, whatever its strides."""
    dtype = fp_arena.blocked_float(tile=(2, 2, 1))
    sdfg, state = blocked_sdfg(dtype, "blocked_nodes_strided_tile", (2, 4))
    sdfg.arrays[name].strides = (8, 4, 1, 2)
    fp_arena.add_blocked_encode(state, dtype, "A", "V", "S", "St")
    with pytest.raises(dace.sdfg.InvalidSDFGError, match=f"tile dimensions of {connector} must be C-contiguous"):
        sdfg.validate()


def test_encode_of_a_product_extent_compiles() -> None:
    """Reproducer (never remove): the shape ``N*N`` was pasted into C++ as ``N**2``."""
    dtype = fp_arena.blocked_float(tile=(4, 1, 1))
    sdfg = dace.SDFG("blocked_nodes_square")
    sdfg.add_symbol("N", dace.int32)
    sdfg.add_array("A", ["N*N"], dace.float64)
    sdfg.add_array("V", ["int_ceil(N*N, 4)", 4], dace.int8)
    sdfg.add_array("S", ["int_ceil(N*N, 4)"], dace.float64)
    sdfg.add_array("St", ["int_ceil(N*N, 4)", 4], dace.int32)
    fp_arena.add_blocked_encode(sdfg.add_state(), dtype, "A", "V", "S", "St")
    native = np.arange(9.0)
    values, scales, status = np.zeros((3, 4), np.int8), np.zeros(3), np.zeros((3, 4), np.int32)
    sdfg(A=native, V=values, S=scales, St=status, N=3)
    expected = reference_encode(native, dtype.format)
    np.testing.assert_array_equal(values, expected.values)
    np.testing.assert_array_equal(scales, expected.scales)
