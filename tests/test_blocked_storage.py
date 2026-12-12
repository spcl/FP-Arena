# Copyright 2026 ETH Zurich and the FP-Arena authors. All rights reserved.
"""Public-contract tests for blocked metadata, SoA codecs, and rescaling."""

import copy
import json
from dataclasses import replace
from typing import Any, cast

import dace
import numpy as np
import pytest

import fp_arena
from fp_arena.blocked import BlockedArrays, BlockedFormat
from fp_arena.blocked import decode as reference_decode
from fp_arena.blocked import encode as reference_encode
from fp_arena.blocked import quantize_with_scale, rescale as reference_rescale

NATIVE = {"float32": dace.float32, "float64": dace.float64}
NUMPY: dict[str, Any] = {"float32": np.float32, "float64": np.float64}
SUCCESS_A = np.array([2.0, 1.0, 1.8, 0.5, 1.5], np.float64)
SUCCESS_B = np.full(5, 2.0, np.float64)


def grid(shape: str | int, tile: int) -> str:
    return f"int_ceil({shape}, {tile})"


def binding(
    values: str = "V",
    scales: str = "S",
    source: str = "A",
    shape: str = "N",
    tile_extent: int = 2,
    compute: str = "float64",
    scale: str = "float64",
    policy: str = "linear",
    relayout: bool = False,
) -> fp_arena.BlockedBinding:
    descriptor = dace.data.Array(NATIVE[compute], [dace.symbol(shape)])
    block_grid = grid(shape, tile_extent)
    if relayout:
        block_grid = f"__int_floor({shape} + {tile_extent - 1}, {tile_extent})"
    return fp_arena.BlockedBinding(
        values=values,
        scales=scales,
        source=source,
        original_descriptor=descriptor,
        logical_shape=(shape,),
        block_grid=(block_grid,),
        tile=(tile_extent, 1, 1),
        scale_dtype=scale,
        compute_dtype=compute,
        scale_policy=policy,
    )


def stencil_sdfg(
    tile_extent: int = 2,
    compute: str = "float64",
    scale: str = "float64",
    policy: str = "linear",
    relayout: bool = False,
) -> tuple[Any, dict[str, fp_arena.BlockedBinding]]:
    records = {
        "V": binding(tile_extent=tile_extent, compute=compute, scale=scale, policy=policy, relayout=relayout),
        "W": binding("W", "T", "B", tile_extent=tile_extent, compute=compute, scale=scale, policy=policy,
                     relayout=relayout),
    }
    sdfg = dace.SDFG("blocked_stencil")
    sdfg.add_symbol("N", dace.int64)
    for record in records.values():
        sdfg.add_array(record.values, [record.block_grid[0], tile_extent], NATIVE[compute], transient=True)
        sdfg.add_array(record.scales, [record.block_grid[0]], NATIVE[scale], transient=True)
    state = sdfg.add_state()
    entry, exit_node = state.add_map("stencil", {"i": "1:N-1"})
    tasklet = state.add_tasklet(
        "arithmetic", {"_left": NATIVE[compute], "_center": NATIVE[compute], "_right": NATIVE[compute]},
        {"_out": NATIVE[compute]}, "_out = (_left + _right) / 2",
    )

    def cell(coordinate: str) -> str:
        if relayout:
            return f"__int_floor({coordinate}, {tile_extent}), CMod({coordinate}, {tile_extent})"
        return f"int_floor({coordinate}, {tile_extent}), ({coordinate}) % {tile_extent}"

    reads = (("i - 1", "_left"), ("i", "_center"), ("i + 1", "_right"))
    for coordinate, connector in reads:
        access = state.add_read("V")
        state.add_memlet_path(
            access, entry, tasklet, dst_conn=connector, memlet=dace.Memlet(f"V[{cell(coordinate)}]")
        )
    output = state.add_write("W")
    state.add_memlet_path(
        tasklet, exit_node, output, src_conn="_out", memlet=dace.Memlet(f"W[{cell('i')}]")
    )
    return sdfg, records


def rmw_sdfg(overlap: bool = False) -> tuple[Any, dict[str, fp_arena.BlockedBinding]]:
    record = binding()
    sdfg = dace.SDFG("blocked_rmw")
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_array("V", [record.block_grid[0], 2], dace.float64, transient=True)
    sdfg.add_array("S", [record.block_grid[0]], dace.float64, transient=True)
    state = sdfg.add_state()
    entry, exit_node = state.add_map("rmw", {"i": "0:N"})
    tasklet = state.add_tasklet("rmw_native", {"_in": dace.float64}, {"_out": dace.float64}, "_out = _in / 2")
    source = state.add_read("V")
    state.add_memlet_path(
        source, entry, tasklet, dst_conn="_in", memlet=dace.Memlet("V[int_floor(i, 2), i % 2]")
    )
    destination = state.add_write("V")
    coordinate = "i + 1" if overlap else "i"
    state.add_memlet_path(
        tasklet, exit_node, destination, src_conn="_out",
        memlet=dace.Memlet(f"V[int_floor({coordinate}, 2), ({coordinate}) % 2]"),
    )
    return sdfg, {"V": record}


def whole_tile_sdfg(
    native_nonfinite: bool = False, relayout: bool = False
) -> tuple[Any, dict[str, fp_arena.BlockedBinding], Any]:
    records = {
        "W": binding("W", "T", "A", relayout=relayout),
        "U": binding("U", "R", "B", relayout=relayout),
    }
    sdfg = dace.SDFG("blocked_whole_tiles")
    sdfg.add_symbol("N", dace.int64)
    for record in records.values():
        sdfg.add_array(record.values, [record.block_grid[0], 2], dace.float64, transient=True)
        sdfg.add_array(record.scales, [record.block_grid[0]], dace.float64, transient=True)
    state = sdfg.add_state()
    entry, exit_node = state.add_map("whole_tiles", {"b": f"0:{grid('N', 2)}"})
    for values, sign in (("W", ""), ("U", "-")):
        first_lane = f"{sign}(2 * b)"
        if native_nonfinite and values == "W":
            first_lane = f"(b == 0 ? std::numeric_limits<double>::quiet_NaN() : {first_lane})"
        inputs = {"_old_lane0": dace.float64, "_old_lane1": dace.float64} if native_nonfinite and values == "W" else {}
        tasklet = state.add_tasklet(
            f"compute_{values}", inputs, {"_lane0": dace.float64, "_lane1": dace.float64},
            f"_lane0 = {first_lane};\n_lane1 = {sign}(2 * b + 1);",
            language=dace.Language.CPP,
        )
        state.add_edge(entry, None, tasklet, None, dace.Memlet())
        for connector, lane in (("_lane0", 0), ("_lane1", 1)):
            if native_nonfinite and values == "W":
                state.add_memlet_path(
                    state.add_read(values), entry, tasklet, dst_conn=f"_old{connector}",
                    memlet=dace.Memlet(f"{values}[b, {lane}]"),
                )
            access = state.add_write(values)
            inner, outer = f"IN_{values}_{lane}", f"OUT_{values}_{lane}"
            exit_node.add_in_connector(inner)
            exit_node.add_out_connector(outer)
            state.add_edge(tasklet, connector, exit_node, inner, dace.Memlet(f"{values}[b, {lane}]"))
            state.add_edge(exit_node, outer, access, None, dace.Memlet.from_array(values, sdfg.arrays[values]))
    return sdfg, records, entry


def heat3d_packed_sdfg(
    policy: str = "linear",
) -> tuple[Any, dict[str, fp_arena.BlockedBinding], Any]:
    shape = ("N", "N", "N")
    tile = (2, 2, 2)
    block_grid = tuple(grid("N", 2) for _ in shape)
    records = {}
    for values, scales, source in (("VA", "SA", "A"), ("VB", "SB", "B")):
        records[values] = fp_arena.BlockedBinding(
            values=values,
            scales=scales,
            source=source,
            original_descriptor=dace.data.Array(dace.float64, [dace.symbol("N")] * 3),
            logical_shape=shape,
            block_grid=block_grid,
            tile=tile,
            scale_dtype="float64",
            compute_dtype="float64",
            scale_policy=policy,
        )
    sdfg = dace.SDFG("blocked_heat3d")
    sdfg.add_symbol("N", dace.int64)
    physical_shape = [*block_grid, 2, 2, 2]
    for record in records.values():
        sdfg.add_array(record.values, physical_shape, dace.float64, transient=True)
        sdfg.add_array(record.scales, block_grid, dace.float64, transient=True)

    def cell(values: str, z: str, y: str, x: str) -> str:
        blocks = [f"int_floor({coordinate}, 2)" for coordinate in (z, y, x)]
        lanes = [f"({coordinate}) % 2" for coordinate in (z, y, x)]
        return f"{values}[{', '.join(blocks + lanes)}]"

    first_entry = None
    previous = None
    for source, destination, label in (("VA", "VB", "B"), ("VB", "VA", "A")):
        state = sdfg.add_state(f"heat3d_{label}")
        if previous is not None:
            sdfg.add_edge(previous, state, dace.InterstateEdge())
        previous = state
        entry, exit_node = state.add_map(
            f"heat_{label}", {"z": "1:N-1", "y": "1:N-1", "x": "1:N-1"}
        )
        if first_entry is None:
            first_entry = entry
        names = ("_c", "_zm", "_zp", "_ym", "_yp", "_xm", "_xp")
        tasklet = state.add_tasklet(
            f"arithmetic_{label}",
            {name: dace.float64 for name in names},
            {"_out": dace.float64},
            "_out = 0.125 * (_zp - 2.0 * _c + _zm) "
            "+ 0.125 * (_yp - 2.0 * _c + _ym) "
            "+ 0.125 * (_xp - 2.0 * _c + _xm) + _c;",
            language=dace.Language.CPP,
        )
        coordinates = (
            ("z", "y", "x"), ("z-1", "y", "x"), ("z+1", "y", "x"),
            ("z", "y-1", "x"), ("z", "y+1", "x"), ("z", "y", "x-1"), ("z", "y", "x+1"),
        )
        for name, coordinate in zip(names, coordinates):
            access = state.add_read(source)
            state.add_memlet_path(
                access, entry, tasklet, dst_conn=name,
                memlet=dace.Memlet(cell(source, *coordinate)),
            )
        access = state.add_write(destination)
        state.add_memlet_path(
            tasklet, exit_node, access, src_conn="_out",
            memlet=dace.Memlet(cell(destination, "z", "y", "x")),
        )
    return sdfg, records, first_entry


def heat3d_reference(
    a: np.ndarray, b: np.ndarray, policy: str = "linear"
) -> tuple[np.ndarray, np.ndarray]:
    fmt = BlockedFormat(tile=(2, 2, 2), policy=policy)
    stored_a = reference_encode(a, fmt, compute_dtype=np.float64)
    stored_b = reference_encode(b, fmt, compute_dtype=np.float64)
    decoded_a = reference_decode(stored_a, np.float64)
    decoded_b = reference_decode(stored_b, np.float64)

    def heat(source: np.ndarray) -> np.ndarray:
        center = source[1:-1, 1:-1, 1:-1]
        return cast(
            np.ndarray,
            0.125 * (source[2:, 1:-1, 1:-1] - 2.0 * center + source[:-2, 1:-1, 1:-1])
            + 0.125 * (source[1:-1, 2:, 1:-1] - 2.0 * center + source[1:-1, :-2, 1:-1])
            + 0.125 * (source[1:-1, 1:-1, 2:] - 2.0 * center + source[1:-1, 1:-1, :-2])
            + center,
        )

    updated_b = decoded_b.copy()
    updated_b[1:-1, 1:-1, 1:-1] = heat(decoded_a)
    stored_b = BlockedArrays(
        quantize_with_scale(updated_b, stored_b.scales, fmt, np.float64), stored_b.scales, b.shape, fmt
    )
    decoded_b = reference_decode(stored_b, np.float64)
    updated_a = decoded_a.copy()
    updated_a[1:-1, 1:-1, 1:-1] = heat(decoded_b)
    stored_a = BlockedArrays(
        quantize_with_scale(updated_a, stored_a.scales, fmt, np.float64), stored_a.scales, a.shape, fmt
    )
    return reference_decode(stored_a, np.float64), decoded_b


def fixed_stencil_reference(
    a: np.ndarray,
    b: np.ndarray,
    tile_extent: int,
    policy: str,
    compute: str,
    scale: str,
    storage: bool = False,
) -> Any:
    np_compute = NUMPY[compute]
    np_scale = NUMPY[scale]
    fmt = BlockedFormat(scale_dtype=np_scale, tile=(tile_extent, 1, 1), policy=policy)
    initial_a = reference_encode(a, fmt, compute_dtype=np_compute)
    initial_b = reference_encode(b, fmt, compute_dtype=np_compute)
    decoded_a = reference_decode(initial_a, np_compute)
    decoded_b = reference_decode(initial_b, np_compute)
    updated = decoded_b.copy()
    updated[1:-1] = (decoded_a[:-2] + decoded_a[2:]) / np_compute(2)
    values = quantize_with_scale(updated, initial_b.scales, fmt, np_compute)
    stored = BlockedArrays(values, initial_b.scales, b.shape, fmt)
    return stored if storage else reference_decode(stored, np_compute)


def run_lowered(
    result: fp_arena.BlockedLoweringResult,
    a: np.ndarray,
    b: np.ndarray,
    tile_extent: int = 2,
) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    statuses = {
        source: np.zeros(((len(a) + tile_extent - 1) // tile_extent, tile_extent), np.int32)
        for source in result.arrays
    }
    actual_a = np.array(a, copy=True)
    actual_b = np.array(b, copy=True)
    result.sdfg(A=actual_a, B=actual_b, **{
        result.arrays[source].status: status for source, status in statuses.items()
    })
    return actual_a, actual_b, statuses


def test_asymmetric_rank2_sdfg_matches_numpy_layout() -> None:
    shape = ("M", "N")
    block_grid = (grid("M", 2), grid("N", 3))
    records = {}
    for values, scales, source in (("V", "S", "A"), ("W", "T", "B")):
        records[values] = fp_arena.BlockedBinding(
            values=values,
            scales=scales,
            source=source,
            original_descriptor=dace.data.Array(dace.float64, [dace.symbol(extent) for extent in shape]),
            logical_shape=shape,
            block_grid=block_grid,
            tile=(3, 2, 1),
            scale_dtype="float64",
            compute_dtype="float64",
            scale_policy="linear",
        )
    sdfg = dace.SDFG("blocked_rank2_asymmetric")
    sdfg.add_symbol("M", dace.int64)
    sdfg.add_symbol("N", dace.int64)
    for record in records.values():
        sdfg.add_array(record.values, [*block_grid, 2, 3], dace.float64, transient=True)
        sdfg.add_array(record.scales, block_grid, dace.float64, transient=True)
    state = sdfg.add_state()
    entry, exit_node = state.add_map("rank2", {"j": "0:M", "i": "0:N"})
    tasklet = state.add_tasklet(
        "rank2_native", {"_in": dace.float64, "_old": dace.float64}, {"_out": dace.float64},
        "_out = (_in + _old) / 2",
    )
    coordinates = "int_floor(j, 2), int_floor(i, 3), j % 2, i % 3"
    state.add_memlet_path(
        state.add_read("V"), entry, tasklet, dst_conn="_in", memlet=dace.Memlet(f"V[{coordinates}]")
    )
    state.add_memlet_path(
        state.add_read("W"), entry, tasklet, dst_conn="_old", memlet=dace.Memlet(f"W[{coordinates}]")
    )
    state.add_memlet_path(
        tasklet, exit_node, state.add_write("W"), src_conn="_out", memlet=dace.Memlet(f"W[{coordinates}]")
    )
    result = fp_arena.lower_blocked_storage(sdfg, records)

    a = np.arange(20, dtype=np.float64).reshape(4, 5).copy()
    b = a.copy()
    statuses = {source: np.zeros((2, 2, 2, 3), np.int32) for source in result.arrays}
    result.sdfg(A=a, B=b, **{result.arrays[source].status: status for source, status in statuses.items()})
    fp_arena.check_blocked_status(statuses)
    fmt = BlockedFormat(tile=(3, 2, 1))
    initial_a = reference_encode(a, fmt)
    initial_b = reference_encode(b, fmt)
    updated = (reference_decode(initial_a) + reference_decode(initial_b)) / 2
    expected = BlockedArrays(quantize_with_scale(updated, initial_b.scales, fmt), initial_b.scales, b.shape, fmt)
    np.testing.assert_array_equal(b, reference_decode(expected))


def assert_unchanged_on_refusal(
    sdfg: Any, records: dict[str, fp_arena.BlockedBinding]
) -> None:
    snapshot = json.dumps(sdfg.to_json(), sort_keys=True)
    with pytest.raises(fp_arena.BlockedLoweringError):
        fp_arena.lower_blocked_storage(sdfg, records)
    assert json.dumps(sdfg.to_json(), sort_keys=True) == snapshot


def metadata_pairs() -> tuple[Any, dict[str, dict[str, Any]]]:
    sdfg = dace.SDFG("metadata_pairs")
    for values, scales, source in (("V", "S", "A"), ("W", "T", "B")):
        sdfg.add_array(values, [3, 2], dace.int8)
        sdfg.add_array(scales, [3], dace.float64)
        sdfg.add_array(source, [5], dace.float64)
    records = {
        values: {
            "scales": scales, "logical_shape": ["5"], "block_grid": ["int_ceil(5, 2)"], "tile": [2, 1, 1],
            "rank": 1, "data_dtype": "int8", "scale_dtype": "float64", "compute_dtype": "float64",
            "scale_policy": "linear", "source": source,
        }
        for values, scales, source in (("V", "S", "A"), ("W", "T", "B"))
    }
    return sdfg, records


@pytest.mark.parametrize("collision", ["shared_scales", "scales_is_values", "values_is_scales"])
def test_lowering_rejects_values_scales_ownership_collisions_immutably(
    collision: str,
) -> None:
    sdfg, records = stencil_sdfg()
    if collision == "shared_scales":
        records["W"] = replace(records["W"], scales="S")
    elif collision == "scales_is_values":
        records["V"] = replace(records["V"], scales="W")
    else:
        records["S"] = replace(records.pop("W"), values="S")
    snapshot = json.dumps(sdfg.to_json(), sort_keys=True)
    with pytest.raises(fp_arena.BlockedLoweringError, match="unique, disjoint ownership"):
        fp_arena.lower_blocked_storage(sdfg, records)
    assert json.dumps(sdfg.to_json(), sort_keys=True) == snapshot


def test_lowering_rejects_duplicate_preserved_sources_immutably() -> None:
    sdfg, records = stencil_sdfg()
    records["W"] = replace(records["W"], source="A")
    snapshot = json.dumps(sdfg.to_json(), sort_keys=True)
    with pytest.raises(fp_arena.BlockedLoweringError, match="distinct preserved source names"):
        fp_arena.lower_blocked_storage(sdfg, records)
    assert json.dumps(sdfg.to_json(), sort_keys=True) == snapshot


def test_preserved_source_name_participates_in_status_collision_avoidance() -> None:
    sdfg, records = stencil_sdfg()
    records["V"] = replace(records["V"], source="V_blocked_status")
    result = fp_arena.lower_blocked_storage(sdfg, records)
    assert result.arrays["V_blocked_status"].source == "V_blocked_status"
    assert result.arrays["V_blocked_status"].status != "V_blocked_status"

    actual_a = SUCCESS_A.copy()
    actual_b = SUCCESS_B.copy()
    statuses = {source: np.zeros((3, 2), np.int32) for source in result.arrays}
    result.sdfg(V_blocked_status=actual_a, B=actual_b, **{
        result.arrays[source].status: status for source, status in statuses.items()
    })
    fp_arena.check_blocked_status(statuses)
    np.testing.assert_array_equal(actual_a, SUCCESS_A)
    np.testing.assert_array_equal(actual_b, fixed_stencil_reference(SUCCESS_A, SUCCESS_B, 2, "linear",
                                                                    "float64", "float64"))


@pytest.mark.parametrize("policy", ["linear", "power_of_two"])
def test_lowered_fp64_stencil_structure_and_numerics(policy: str) -> None:
    sdfg, records = stencil_sdfg(policy=policy)
    snapshot = json.dumps(sdfg.to_json(), sort_keys=True)
    result = fp_arena.lower_blocked_storage(sdfg, records)
    assert json.dumps(sdfg.to_json(), sort_keys=True) == snapshot
    lowered = result.sdfg
    actual_a, actual_b, statuses = run_lowered(result, SUCCESS_A, SUCCESS_B)
    np.testing.assert_array_equal(actual_a, SUCCESS_A)
    np.testing.assert_array_equal(actual_b, fixed_stencil_reference(SUCCESS_A, SUCCESS_B, 2, policy, "float64", "float64"))
    fp_arena.check_blocked_status(statuses)

    arithmetic = next(
        node for state in lowered.states() for node in state.nodes()
        if isinstance(node, dace.nodes.Tasklet) and node.label == "arithmetic"
    )
    state = next(state for state in lowered.states() if arithmetic in state.nodes())
    decodes = [
        node for node in state.nodes()
        if isinstance(node, dace.nodes.Tasklet) and node.label.startswith("blocked_decode_V")
    ]
    encodes = [
        node for node in state.nodes()
        if isinstance(node, dace.nodes.Tasklet) and node.label.startswith("blocked_encode_W")
    ]
    assert len(decodes) == 3 and len(encodes) == 1
    assert all(node.in_connectors["_data"] == dace.int8 for node in decodes)
    assert all(node.in_connectors["_scale"] == dace.float64 for node in decodes)
    assert all(node.out_connectors["_out"] == dace.float64 for node in decodes)
    assert all(dtype == dace.float64 for dtype in arithmetic.in_connectors.values())
    assert arithmetic.out_connectors["_out"] == dace.float64
    assert encodes[0].in_connectors["_value"] == dace.float64
    assert encodes[0].in_connectors["_scale"] == dace.float64
    arithmetic_entry = next(node for node in state.nodes() if isinstance(node, dace.nodes.MapEntry) and "stencil" in node.label)
    for codec in decodes:
        scale_edge = next(iter(state.in_edges_by_connector(codec, "_scale")))
        assert scale_edge.data.data == "S"
        assert len(scale_edge.data.subset) == 1
        assert state.scope_dict()[codec] is arithmetic_entry
    encode_scale = next(iter(state.in_edges_by_connector(encodes[0], "_scale")))
    assert encode_scale.data.data == "T"
    assert len(encode_scale.data.subset) == 1
    generated = "\n".join(unit.code for unit in lowered.generate_code())
    assert '#include "fp_arena/blocked_float.h"' in generated
    assert generated.count("fp_arena::blocked::decode<double>") >= 3
    assert "fp_arena::blocked::encode<double>" in generated
    assert fp_arena.needs_precise_math(lowered)
    assert dace.nodes.full_class_path(fp_arena.FPArenaBlocked) in fp_arena.required_environments(lowered)


@pytest.mark.parametrize("policy", ["linear", "power_of_two"])
def test_canonical_relayout_symbols_lower_and_execute(policy: str) -> None:
    sdfg, records = stencil_sdfg(tile_extent=4, policy=policy, relayout=True)
    result = fp_arena.lower_blocked_storage(sdfg, records)
    actual_a, actual_b, statuses = run_lowered(result, SUCCESS_A, SUCCESS_B, tile_extent=4)
    np.testing.assert_array_equal(actual_a, SUCCESS_A)
    np.testing.assert_array_equal(actual_b, fixed_stencil_reference(SUCCESS_A, SUCCESS_B, 4, policy,
                                                                   "float64", "float64"))
    fp_arena.check_blocked_status(statuses)
    assert result.arrays["A"].metadata["block_grid"] == ["__int_floor(N + 3, 4)"]
    assert result.arrays["B"].metadata["block_grid"] == ["__int_floor(N + 3, 4)"]


def test_biased_floor_grid_with_wrong_bias_is_refused_immutably() -> None:
    sdfg, records = stencil_sdfg(tile_extent=4, relayout=True)
    wrong_records = {
        name: replace(record, block_grid=("__int_floor(N + 2, 4)",))
        for name, record in records.items()
    }
    assert_unchanged_on_refusal(sdfg, wrong_records)


def test_checked_overflow_is_visible_and_does_not_wrap_output() -> None:
    sdfg, records = stencil_sdfg()
    result = fp_arena.lower_blocked_storage(sdfg, records)
    a = np.array([0.0, 0.0, 400.0, 0.0])
    b = np.zeros(4)
    _, actual_b, statuses = run_lowered(result, a, b)
    with pytest.raises(fp_arena.BlockedStoreError) as error:
        fp_arena.check_blocked_status(statuses)
    assert error.value.code == 1
    assert statuses["B"][0, 1] == 1
    fp_arena.check_blocked_status({"A": statuses["A"]})
    assert actual_b[1] == 0.0


def test_cross_map_writers_of_one_array_are_refused_immutably() -> None:
    sdfg, records = stencil_sdfg()
    state = next(iter(sdfg.states()))
    entry, exit_node = state.add_map("second_writer", {"b": f"0:{grid('N', 2)}"})
    tasklet = state.add_tasklet(
        "second_writer_native", {}, {"_out": dace.float64}, "_out = 0;", language=dace.Language.CPP
    )
    state.add_edge(entry, None, tasklet, None, dace.Memlet())
    state.add_memlet_path(
        tasklet, exit_node, state.add_write("W"), src_conn="_out", memlet=dace.Memlet("W[b, 0]")
    )
    snapshot = json.dumps(sdfg.to_json(), sort_keys=True)
    with pytest.raises(fp_arena.BlockedLoweringError, match="multiple maps writing"):
        fp_arena.lower_blocked_storage(sdfg, records)
    assert json.dumps(sdfg.to_json(), sort_keys=True) == snapshot


@pytest.mark.parametrize(
    "compute,scale",
    [("float32", "float32"), ("float32", "float64"), ("float64", "float32")],
)
def test_cross_compute_and_scale_combinations(compute: str, scale: str) -> None:
    sdfg, records = stencil_sdfg(compute=compute, scale=scale)
    result = fp_arena.lower_blocked_storage(sdfg, records)
    a = NUMPY[compute](SUCCESS_A)
    b = NUMPY[compute](SUCCESS_B)
    _, actual_b, statuses = run_lowered(result, a, b)
    np.testing.assert_array_equal(actual_b, fixed_stencil_reference(a, b, 2, "linear", compute, scale))
    fp_arena.check_blocked_status(statuses)


def test_legal_read_modify_write_decodes_before_native_arithmetic() -> None:
    sdfg, records = rmw_sdfg()
    result = fp_arena.lower_blocked_storage(sdfg, records)
    actual_a = SUCCESS_A.copy()
    status = np.zeros((3, 2), np.int32)
    result.sdfg(A=actual_a, **{result.arrays["A"].status: status})
    fp_arena.check_blocked_status({"A": status})
    fmt = BlockedFormat(tile=(2, 1, 1))
    initial = reference_encode(SUCCESS_A, fmt)
    decoded = reference_decode(initial)
    expected_stored = BlockedArrays(
        quantize_with_scale(decoded / 2, initial.scales, fmt), initial.scales, SUCCESS_A.shape, fmt
    )
    np.testing.assert_array_equal(actual_a, reference_decode(expected_stored))


def test_block_map_constant_nonzero_lane_executes_and_bad_lane_is_refused() -> None:
    record = binding()
    sdfg = dace.SDFG("blocked_constant_lane")
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_array("V", [record.block_grid[0], 2], dace.float64, transient=True)
    sdfg.add_array("S", [record.block_grid[0]], dace.float64, transient=True)
    state = sdfg.add_state()
    entry, exit_node = state.add_map("constant_lane", {"b": f"0:{record.block_grid[0]}"})
    tasklet = state.add_tasklet(
        "constant_lane_native", {"_in": dace.float64}, {"_out": dace.float64}, "_out = _in / 2;"
    )
    state.add_memlet_path(
        state.add_read("V"), entry, tasklet, dst_conn="_in", memlet=dace.Memlet("V[b, 1]")
    )
    state.add_memlet_path(
        tasklet, exit_node, state.add_write("V"), src_conn="_out", memlet=dace.Memlet("V[b, 1]")
    )

    invalid = copy.deepcopy(sdfg)
    invalid_state = next(iter(invalid.states()))
    block = dace.symbol("b")
    for edge in invalid_state.edges():
        if edge.data.data == "V" and edge.data.subset.num_elements() == 1:
            edge.data.subset = dace.subsets.Range([(block, block, 1), (2, 2, 1)])
    assert_unchanged_on_refusal(invalid, {"V": record})

    result = fp_arena.lower_blocked_storage(sdfg, {"V": record})
    actual = SUCCESS_A.copy()
    status = np.zeros((3, 2), np.int32)
    result.sdfg(A=actual, **{result.arrays["A"].status: status})
    fp_arena.check_blocked_status({"A": status})
    fmt = BlockedFormat(tile=(2, 1, 1))
    initial = reference_encode(SUCCESS_A, fmt)
    updated = reference_decode(initial)
    updated[1::2] /= 2
    expected = BlockedArrays(
        quantize_with_scale(updated, initial.scales, fmt), initial.scales, SUCCESS_A.shape, fmt
    )
    np.testing.assert_array_equal(actual, reference_decode(expected))


@pytest.mark.parametrize(
    "access_kind",
    ["pointer", "range", "dynamic", "scales", "overlap", "nested", "control_flow", "view", "library"],
)
def test_unsupported_access_refusals_are_immutable(access_kind: str) -> None:
    if access_kind == "overlap":
        sdfg, records = rmw_sdfg(overlap=True)
        assert_unchanged_on_refusal(sdfg, records)
        return
    sdfg, records = stencil_sdfg()
    state = next(iter(sdfg.states()))
    arithmetic = next(node for node in state.nodes() if isinstance(node, dace.nodes.Tasklet)
                      and node.label == "arithmetic")
    edge = next(iter(state.in_edges_by_connector(arithmetic, "_left")))
    if access_kind == "pointer":
        arithmetic.in_connectors["_left"] = dace.pointer(dace.float64)
    elif access_kind == "range":
        edge.data.subset = dace.subsets.Range.from_string("0:2")
    elif access_kind == "dynamic":
        edge.data.dynamic = True
    elif access_kind == "scales":
        arithmetic.add_in_connector("_reserved_scale")
        arithmetic.in_connectors["_reserved_scale"] = dace.float64
        state.add_edge(state.add_read("S"), None, arithmetic, "_reserved_scale", dace.Memlet("S[int_floor(i, 2)]"))
    elif access_kind == "nested":
        inner = dace.SDFG("nested_blocked")
        inner.add_array("nested_value", [1], dace.float64)
        nested = state.add_nested_sdfg(inner, {"nested_value"}, set())
        state.add_edge(state.add_read("V"), None, nested, "nested_value", dace.Memlet("V[0, 0]"))
    elif access_kind == "control_flow":
        sink = sdfg.add_state("raw_control_flow")
        sdfg.add_edge(state, sink, dace.InterstateEdge(condition="V[0, 0] > 0"))
    elif access_kind == "view":
        sdfg.add_view("blocked_view", [grid("N", 2), 2], dace.float64)
        view = state.add_access("blocked_view")
        state.add_edge(
            state.add_read("V"), None, view, None, dace.Memlet.from_array("V", sdfg.arrays["V"])
        )
    elif access_kind == "library":
        library = dace.nodes.LibraryNode("blocked_library")
        library.add_in_connector("_in")
        state.add_node(library)
        state.add_edge(state.add_read("V"), None, library, "_in", dace.Memlet("V[0, 0]"))
    assert_unchanged_on_refusal(sdfg, records)


def test_map_output_rescale_handles_two_whole_tile_outputs() -> None:
    sdfg, records, entry = whole_tile_sdfg()
    snapshot = json.dumps(sdfg.to_json(), sort_keys=True)
    result = fp_arena.rescale_blocked_map_outputs(sdfg, records, entry)
    assert json.dumps(sdfg.to_json(), sort_keys=True) == snapshot
    actual_a, actual_b, statuses = run_lowered(result, SUCCESS_A, SUCCESS_B)
    fp_arena.check_blocked_status(statuses)
    fmt = BlockedFormat(tile=(2, 1, 1))
    expected_a = reference_decode(reference_encode(np.arange(5, dtype=np.float64), fmt))
    expected_b = reference_decode(reference_encode(-np.arange(5, dtype=np.float64), fmt))
    np.testing.assert_array_equal(actual_a, expected_a)
    np.testing.assert_array_equal(actual_b, expected_b)
    state = next(state for state in result.sdfg.states() if any(
        isinstance(node, dace.nodes.Tasklet) and node.label == "blocked_rescale_output_W" for node in state.nodes()
    ))
    for values in ("W", "U"):
        codec = next(node for node in state.nodes() if isinstance(node, dace.nodes.Tasklet)
                     and node.label == f"blocked_rescale_output_{values}")
        assert all(dtype == dace.float64 for name, dtype in codec.in_connectors.items() if name.startswith("_value_"))
        assert codec.in_connectors["_old_status_0"] == dace.int32
        assert codec.out_connectors["_scale"] == dace.float64


def test_map_output_rescale_accepts_mixed_canonical_grid_expressions() -> None:
    sdfg, records, entry = whole_tile_sdfg(relayout=True)
    result = fp_arena.rescale_blocked_map_outputs(sdfg, records, entry)
    actual_a, actual_b, statuses = run_lowered(result, SUCCESS_A, SUCCESS_B)
    fp_arena.check_blocked_status(statuses)
    fmt = BlockedFormat(tile=(2, 1, 1))
    np.testing.assert_array_equal(actual_a, reference_decode(reference_encode(np.arange(5, dtype=np.float64), fmt)))
    np.testing.assert_array_equal(actual_b, reference_decode(reference_encode(-np.arange(5, dtype=np.float64), fmt)))
    assert result.arrays["A"].metadata["block_grid"] == ["__int_floor(N + 1, 2)"]


def test_map_output_rescale_refuses_inequivalent_symbolic_grid_immutably() -> None:
    sdfg, records, entry = whole_tile_sdfg(relayout=True)
    entry.map.range = dace.subsets.Range.from_string("0:__int_floor(N, 2)")
    snapshot = json.dumps(sdfg.to_json(), sort_keys=True)
    with pytest.raises(fp_arena.BlockedLoweringError, match="exactly one iteration"):
        fp_arena.rescale_blocked_map_outputs(sdfg, records, entry)
    assert json.dumps(sdfg.to_json(), sort_keys=True) == snapshot


@pytest.mark.parametrize("garbage", [np.nan, 1e300])
def test_map_output_rescale_ignores_write_only_input_buffers(garbage: float) -> None:
    sdfg, records, entry = whole_tile_sdfg()
    result = fp_arena.rescale_blocked_map_outputs(sdfg, records, entry)
    actual_a, actual_b, statuses = run_lowered(result, np.full(5, garbage), np.full(5, garbage))
    fp_arena.check_blocked_status(statuses)
    fmt = BlockedFormat(tile=(2, 1, 1))
    np.testing.assert_array_equal(actual_a, reference_decode(reference_encode(np.arange(5, dtype=np.float64), fmt)))
    np.testing.assert_array_equal(actual_b, reference_decode(reference_encode(-np.arange(5, dtype=np.float64), fmt)))
    entry_state = result.sdfg.start_block
    assert entry_state.label == "blocked_encode_inputs"
    assert all(node.data not in {"A", "B"} for node in entry_state.data_nodes())


def test_map_output_rescale_nonfinite_tile_is_not_committed() -> None:
    sdfg, records, entry = whole_tile_sdfg(native_nonfinite=True)
    result = fp_arena.rescale_blocked_map_outputs(sdfg, records, entry)
    actual_a, actual_b, statuses = run_lowered(result, SUCCESS_A, SUCCESS_B)
    with pytest.raises(fp_arena.BlockedStoreError) as error:
        fp_arena.check_blocked_status(statuses)
    assert error.value.code == 2
    assert statuses["A"][0, 0] == 2
    fp_arena.check_blocked_status({"B": statuses["B"]})

    fmt = BlockedFormat(tile=(2, 1, 1))
    initial = reference_decode(reference_encode(SUCCESS_A, fmt))
    recomputed = reference_decode(reference_encode(np.arange(5, dtype=np.float64), fmt))
    expected_a = initial.copy()
    expected_a[2:] = recomputed[2:]
    np.testing.assert_array_equal(actual_a, expected_a)
    np.testing.assert_array_equal(actual_b, reference_decode(reference_encode(-np.arange(5, dtype=np.float64), fmt)))


def test_map_output_rescale_refuses_pointwise_and_partial_maps_immutably() -> None:
    sdfg, records = stencil_sdfg()
    state = next(iter(sdfg.states()))
    entry = next(node for node in state.nodes() if isinstance(node, dace.nodes.MapEntry))
    snapshot = json.dumps(sdfg.to_json(), sort_keys=True)
    with pytest.raises(fp_arena.BlockedLoweringError):
        fp_arena.rescale_blocked_map_outputs(sdfg, records, entry)
    assert json.dumps(sdfg.to_json(), sort_keys=True) == snapshot

    partial, partial_records, partial_entry = whole_tile_sdfg()
    partial_state = next(iter(partial.states()))
    tasklet = next(node for node in partial_state.nodes() if isinstance(node, dace.nodes.Tasklet)
                   and node.label == "compute_U")
    second_lane = next(iter(partial_state.out_edges_by_connector(tasklet, "_lane1")))
    outer = next(iter(partial_state.out_edges_by_connector(second_lane.dst, second_lane.dst_conn.replace("IN_", "OUT_"))))
    partial_state.remove_edge(second_lane)
    partial_state.remove_edge(outer)
    partial_state.remove_node(outer.dst)
    snapshot = json.dumps(partial.to_json(), sort_keys=True)
    with pytest.raises(fp_arena.BlockedLoweringError):
        fp_arena.rescale_blocked_map_outputs(partial, partial_records, partial_entry)
    assert json.dumps(partial.to_json(), sort_keys=True) == snapshot

    racing, racing_records, racing_entry = whole_tile_sdfg()
    racing_state = next(iter(racing.states()))
    other_entry, other_exit = racing_state.add_map("other_writer", {"b": f"0:{grid('N', 2)}"})
    other_tasklet = racing_state.add_tasklet(
        "other_writer_native", {}, {"_out": dace.float64}, "_out = 0;", language=dace.Language.CPP
    )
    racing_state.add_edge(other_entry, None, other_tasklet, None, dace.Memlet())
    racing_state.add_memlet_path(
        other_tasklet, other_exit, racing_state.add_write("W"), src_conn="_out", memlet=dace.Memlet("W[b, 0]")
    )
    snapshot = json.dumps(racing.to_json(), sort_keys=True)
    with pytest.raises(fp_arena.BlockedLoweringError, match="multiple maps writing"):
        fp_arena.rescale_blocked_map_outputs(racing, racing_records, racing_entry)
    assert json.dumps(racing.to_json(), sort_keys=True) == snapshot


@pytest.mark.parametrize("policy", ["linear", "power_of_two"])
def test_fp64_heat3d_structure_numerics_and_pointwise_rescale_refusal(
    policy: str,
) -> None:
    sdfg, records, pointwise_entry = heat3d_packed_sdfg(policy=policy)
    snapshot = json.dumps(sdfg.to_json(), sort_keys=True)
    with pytest.raises(fp_arena.BlockedLoweringError):
        fp_arena.rescale_blocked_map_outputs(sdfg, records, pointwise_entry)
    assert json.dumps(sdfg.to_json(), sort_keys=True) == snapshot
    result = fp_arena.lower_blocked_storage(sdfg, records)
    assert json.dumps(sdfg.to_json(), sort_keys=True) == snapshot

    coordinates = np.indices((5, 5, 5))
    initial_a = 1.0 + 0.01 * (coordinates[2] + 2 * coordinates[1] + 3 * coordinates[0])
    initial_b = initial_a.copy()
    actual_a, actual_b = initial_a.copy(), initial_b.copy()
    statuses = {
        source: np.zeros((3, 3, 3, 2, 2, 2), np.int32)
        for source in result.arrays
    }
    result.sdfg(N=5, A=actual_a, B=actual_b, **{
        result.arrays[source].status: status for source, status in statuses.items()
    })
    fp_arena.check_blocked_status(statuses)
    expected_a, expected_b = heat3d_reference(initial_a, initial_b, policy=policy)
    np.testing.assert_allclose(actual_a, expected_a, rtol=2e-14, atol=2e-14)
    np.testing.assert_allclose(actual_b, expected_b, rtol=2e-14, atol=2e-14)

    for label, values in (("B", "VA"), ("A", "VB")):
        state = next(state for state in result.sdfg.states() if any(
            isinstance(node, dace.nodes.Tasklet) and node.label == f"arithmetic_{label}" for node in state.nodes()
        ))
        arithmetic = next(node for node in state.nodes() if isinstance(node, dace.nodes.Tasklet)
                          and node.label == f"arithmetic_{label}")
        assert all(dtype == dace.float64 for dtype in arithmetic.in_connectors.values())
        assert arithmetic.out_connectors["_out"] == dace.float64
        decodes = [node for node in state.nodes() if isinstance(node, dace.nodes.Tasklet)
                   and node.label.startswith(f"blocked_decode_{values}")]
        destination = "VB" if label == "B" else "VA"
        encodes = [node for node in state.nodes() if isinstance(node, dace.nodes.Tasklet)
                   and node.label.startswith(f"blocked_encode_{destination}")]
        assert len(decodes) == 7 and len(encodes) == 1
        assert all(node.in_connectors["_data"] == dace.int8 and node.in_connectors["_scale"] == dace.float64
                   and node.out_connectors["_out"] == dace.float64 for node in decodes)
        entry = next(node for node in state.nodes() if isinstance(node, dace.nodes.MapEntry))
        assert all(state.scope_dict()[node] is entry for node in [*decodes, *encodes])
        for codec in decodes:
            scale_edge = next(iter(state.in_edges_by_connector(codec, "_scale")))
            assert scale_edge.data.data == ("SA" if values == "VA" else "SB")
            assert len(scale_edge.data.subset) == 3


def test_whole_array_refit_and_fixed_scale_failure() -> None:
    sdfg, records = stencil_sdfg()
    lowered = fp_arena.lower_blocked_storage(sdfg, records)
    snapshot = json.dumps(lowered.sdfg.to_json(), sort_keys=True)
    result = fp_arena.rescale_blocked_array(lowered.sdfg, "W")
    assert json.dumps(lowered.sdfg.to_json(), sort_keys=True) == snapshot
    actual_a = SUCCESS_A.copy()
    actual_b = SUCCESS_B.copy()
    statuses = {source: np.zeros((3, 2), np.int32) for source in lowered.arrays}
    refit_status = np.zeros((3, 2), np.int32)
    result.sdfg(
        A=actual_a,
        B=actual_b,
        **{lowered.arrays[source].status: status for source, status in statuses.items()},
        **{result.status: refit_status},
    )
    fp_arena.check_blocked_status({**statuses, "rescale": refit_status})
    stored = fixed_stencil_reference(SUCCESS_A, SUCCESS_B, 2, "linear", "float64", "float64", storage=True)
    expected = reference_decode(reference_rescale(stored))
    np.testing.assert_array_equal(actual_b, expected)
    assert fp_arena.blocked_array_metadata(result.sdfg, "W")["scale_policy"] == "linear"

    proposed_sdfg = copy.deepcopy(lowered.sdfg)
    proposed_sdfg.add_array("proposed", [grid("N", 2)], dace.float64)
    fixed = fp_arena.rescale_blocked_array(proposed_sdfg, "W", new_scales="proposed", scale_policy="power_of_two")
    fixed_a = SUCCESS_A.copy()
    fixed_b = SUCCESS_B.copy()
    fixed_statuses = {source: np.zeros((3, 2), np.int32) for source in lowered.arrays}
    fixed_rescale_status = np.zeros((3, 2), np.int32)
    fixed.sdfg(
        A=fixed_a,
        B=fixed_b,
        proposed=np.full(3, np.finfo(np.float64).tiny),
        **{lowered.arrays[source].status: status for source, status in fixed_statuses.items()},
        **{fixed.status: fixed_rescale_status},
    )
    with pytest.raises(fp_arena.BlockedStoreError) as error:
        fp_arena.check_blocked_status({"rescale": fixed_rescale_status})
    assert error.value.code == 1
    np.testing.assert_array_equal(
        fixed_b, fixed_stencil_reference(SUCCESS_A, SUCCESS_B, 2, "linear", "float64", "float64")
    )
    assert fp_arena.blocked_array_metadata(fixed.sdfg, "W")["scale_policy"] == "power_of_two"


def test_fixed_scale_refit_constructs_proposed_memlet_without_textual_name_replacement() -> None:
    sdfg, records = stencil_sdfg()
    records["W"] = replace(records["W"], scales="fp")
    sdfg.arrays["fp"] = sdfg.arrays.pop("T")
    lowered = fp_arena.lower_blocked_storage(sdfg, records)
    lowered.sdfg.add_array("proposed", [grid("N", 2)], dace.float64)
    result = fp_arena.rescale_blocked_array(lowered.sdfg, "W", new_scales="proposed")

    rescale_state = next(state for state in result.sdfg.states() if any(
        isinstance(node, dace.nodes.Tasklet) and node.label == "blocked_rescale_W" for node in state.nodes()
    ))
    codec = next(node for node in rescale_state.nodes()
                 if isinstance(node, dace.nodes.Tasklet) and node.label == "blocked_rescale_W")
    proposed_edge = next(iter(rescale_state.in_edges_by_connector(codec, "_proposed_scale")))
    assert proposed_edge.data.data == "proposed"
    assert proposed_edge.data.subset[0][0] == dace.symbol("fp_rescale_block_0")

    stored = fixed_stencil_reference(SUCCESS_A, SUCCESS_B, 2, "linear", "float64", "float64", storage=True)
    proposed = stored.scales * 2
    actual_a = SUCCESS_A.copy()
    actual_b = SUCCESS_B.copy()
    statuses = {source: np.zeros((3, 2), np.int32) for source in lowered.arrays}
    refit_status = np.zeros((3, 2), np.int32)
    result.sdfg(
        A=actual_a,
        B=actual_b,
        proposed=proposed,
        **{lowered.arrays[source].status: status for source, status in statuses.items()},
        **{result.status: refit_status},
    )
    fp_arena.check_blocked_status({**statuses, "rescale": refit_status})
    expected = reference_decode(reference_rescale(stored, scales=proposed))
    np.testing.assert_array_equal(actual_b, expected)


def test_metadata_json_roundtrip_deepcopy_remove_and_rename() -> None:
    sdfg = dace.SDFG("metadata")
    sdfg.add_array("V", [3, 2], dace.int8)
    sdfg.add_array("S", [3], dace.float64)
    sdfg.add_array("A", [5], dace.float64)
    record = {
        "scales": "S", "logical_shape": ["5"], "block_grid": ["int_ceil(5, 2)"], "tile": [2, 1, 1],
        "rank": 1, "data_dtype": "int8", "scale_dtype": "float64", "compute_dtype": "float64",
        "scale_policy": "linear", "source": "A",
    }
    fp_arena.register_blocked_array(sdfg, "V", record)
    restored = dace.SDFG.from_json(json.loads(json.dumps(sdfg.to_json())))
    assert fp_arena.blocked_array_metadata(restored, "V") == record
    duplicate = copy.deepcopy(restored)
    assert fp_arena.blocked_array_metadata(duplicate, "V") == record
    duplicate.replace_dict({"V": "W"})
    fp_arena.rename_blocked_array(duplicate, "V", "W")
    assert fp_arena.blocked_array_metadata(duplicate, "W") == record
    fp_arena.remove_blocked_array(duplicate, "W")
    with pytest.raises(fp_arena.BlockedLoweringError):
        fp_arena.blocked_array_metadata(duplicate, "W")


@pytest.mark.parametrize("collision", ["shared_scales", "scales_is_values", "values_is_scales"])
def test_registration_rejects_values_scales_ownership_collisions_immutably(
    collision: str,
) -> None:
    sdfg, records = metadata_pairs()
    fp_arena.register_blocked_array(sdfg, "V", records["V"])
    fp_arena.register_blocked_array(sdfg, "W", records["W"])
    sdfg.add_array("C", [5], dace.float64)
    candidate = copy.deepcopy(records["W"])
    candidate["source"] = "C"
    values_name = "X"
    if collision == "values_is_scales":
        values_name = "T"
        candidate["scales"] = "U"
        sdfg.add_array("U", [3], dace.float64)
    else:
        sdfg.add_array("X", [3, 2], dace.int8)
        if collision == "scales_is_values":
            candidate["scales"] = "W"
    snapshot = json.dumps(sdfg.to_json(), sort_keys=True)
    with pytest.raises(fp_arena.BlockedLoweringError, match="unique, disjoint ownership"):
        fp_arena.register_blocked_array(sdfg, values_name, candidate)
    assert json.dumps(sdfg.to_json(), sort_keys=True) == snapshot


def test_registration_refuses_logical_source_compute_dtype_mismatch_immutably() -> None:
    sdfg, records = metadata_pairs()
    sdfg.arrays["A"].dtype = dace.float32
    snapshot = json.dumps(sdfg.to_json(), sort_keys=True)
    with pytest.raises(fp_arena.BlockedLoweringError, match="logical source dtype"):
        fp_arena.register_blocked_array(sdfg, "V", records["V"])
    assert json.dumps(sdfg.to_json(), sort_keys=True) == snapshot


def test_wcr_and_direct_copy_refusals_are_immutable() -> None:
    sdfg, records = stencil_sdfg()
    state = next(iter(sdfg.states()))
    arithmetic = next(node for node in state.nodes() if isinstance(node, dace.nodes.Tasklet) and node.label == "arithmetic")
    write_edge = next(iter(state.out_edges_by_connector(arithmetic, "_out")))
    write_edge.data.wcr = "lambda a,b: a+b"
    assert_unchanged_on_refusal(sdfg, records)

    direct = dace.SDFG("direct")
    direct.add_symbol("N", dace.int64)
    direct.add_array("V", [grid("N", 2), 2], dace.float64, transient=True)
    direct.add_array("S", [grid("N", 2)], dace.float64, transient=True)
    direct.add_array("other", [grid("N", 2), 2], dace.float64, transient=True)
    direct_state = direct.add_state()
    source = direct_state.add_read("V")
    destination = direct_state.add_write("other")
    direct_state.add_edge(source, None, destination, None, dace.Memlet.from_array("V", direct.arrays["V"]))
    assert_unchanged_on_refusal(direct, {"V": binding()})
