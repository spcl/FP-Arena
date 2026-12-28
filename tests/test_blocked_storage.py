# Copyright 2026 ETH Zurich and the FP-Arena authors. All rights reserved.
"""lower_blocked_storage on tiled programs, and rescale_blocked_array."""

import copy
import json
import re
from dataclasses import replace
from typing import Any, cast

import dace
import numpy as np
import pytest
from dace.properties import CodeBlock
from dace.sdfg.state import ConditionalBlock, ControlFlowRegion, ReturnBlock

import fp_arena
from fp_arena.blocked import BlockedArrays, BlockedFormat, ScalePolicy
from fp_arena.blocked import decode as reference_decode
from fp_arena.blocked import encode as reference_encode
from fp_arena.flavour import EXTENDED, ExtendedOnlyError
from fp_arena.blocked import rescale as reference_rescale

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
        dtype=fp_arena.blocked_float(
            tile=(tile_extent, 1, 1), scale_dtype=scale, policy=policy, compute_dtype=compute
        ),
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


def add_cell_map(
    state: dace.SDFGState,
    label: str,
    source: Any,
    destination: Any,
    code: str,
    cells: str = "0:N",
) -> None:
    """A map over logical cells storing ``code`` of ``source[i]`` into ``destination[i]``, both rank-one pairs."""
    entry, exit_node = state.add_map(label, {"i": cells})
    tasklet = state.add_tasklet(f"{label}_native", {"_in": dace.float64}, {"_out": dace.float64}, code)
    cell = "int_floor(i, 2), i % 2"
    state.add_memlet_path(source, entry, tasklet, dst_conn="_in", memlet=dace.Memlet(f"{source.data}[{cell}]"))
    state.add_memlet_path(
        tasklet, exit_node, destination, src_conn="_out", memlet=dace.Memlet(f"{destination.data}[{cell}]")
    )


def two_output_sdfg(relayout: bool = False) -> tuple[Any, dict[str, fp_arena.BlockedBinding]]:
    """One map reading V and storing both W and U."""
    records = {
        "V": binding(relayout=relayout),
        "W": binding("W", "T", "B", relayout=relayout),
        "U": binding("U", "R", "C", relayout=relayout),
    }
    sdfg = dace.SDFG("blocked_two_outputs")
    sdfg.add_symbol("N", dace.int64)
    for record in records.values():
        sdfg.add_array(record.values, [record.block_grid[0], 2], dace.float64, transient=True)
        sdfg.add_array(record.scales, [record.block_grid[0]], dace.float64, transient=True)
    state = sdfg.add_state()
    entry, exit_node = state.add_map("two_outputs", {"i": "0:N"})
    tasklet = state.add_tasklet(
        "split", {"_in": dace.float64}, {"_plus": dace.float64, "_minus": dace.float64}, "_plus = _in\n_minus = -_in"
    )
    cell = "int_floor(i, 2), i % 2"
    state.add_memlet_path(state.add_read("V"), entry, tasklet, dst_conn="_in", memlet=dace.Memlet(f"V[{cell}]"))
    for connector, values in (("_plus", "W"), ("_minus", "U")):
        state.add_memlet_path(
            tasklet, exit_node, state.add_write(values), src_conn=connector, memlet=dace.Memlet(f"{values}[{cell}]")
        )
    return sdfg, records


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
            dtype=fp_arena.blocked_float(tile=tile, policy=policy),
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


def tile_store(
    stored: BlockedArrays, updated: np.ndarray, written: tuple[slice, ...], compute: Any = np.float64
) -> BlockedArrays:
    """NumPy model of a fused store: decode the old tiles, overwrite the cells the map writes, refit and encode
    every tile the map touches, and keep every other tile."""
    fmt = stored.format
    shape = stored.logical_shape
    rank = len(shape)
    buffer = reference_decode(stored, compute)
    buffer[written] = updated[written]
    fresh = reference_encode(buffer, fmt, compute_dtype=compute)
    tile = fmt.logical_tile(rank)
    block_grid = stored.scales.shape
    mask = np.zeros([blocks * extent for blocks, extent in zip(block_grid, tile)], bool)
    mask[written] = True
    interleaved = [size for blocks, extent in zip(block_grid, tile) for size in (blocks, extent)]
    touched = mask.reshape(interleaved).any(axis=tuple(range(1, 2 * rank, 2)))
    lanes = touched.reshape(block_grid + (1,) * rank)
    return BlockedArrays(
        np.where(lanes, fresh.values, stored.values), np.where(touched, fresh.scales, stored.scales), shape, fmt
    )


def heat(source: np.ndarray) -> np.ndarray:
    center = source[1:-1, 1:-1, 1:-1]
    return cast(
        np.ndarray,
        0.125 * (source[2:, 1:-1, 1:-1] - 2.0 * center + source[:-2, 1:-1, 1:-1])
        + 0.125 * (source[1:-1, 2:, 1:-1] - 2.0 * center + source[1:-1, :-2, 1:-1])
        + 0.125 * (source[1:-1, 1:-1, 2:] - 2.0 * center + source[1:-1, 1:-1, :-2])
        + center,
    )


def heat3d_reference(
    a: np.ndarray, b: np.ndarray, policy: str = "linear", tile: tuple[int, int, int] = (2, 2, 2)
) -> tuple[BlockedArrays, BlockedArrays]:
    """Encode A and B, then the half steps A -> B and B -> A, each storing the interior with :func:`tile_store`."""
    fmt = BlockedFormat(tile=tile, policy=ScalePolicy(policy))
    stored_a = reference_encode(a, fmt)
    stored_b = reference_encode(b, fmt)
    interior = (slice(1, -1),) * 3
    updated = np.zeros(b.shape)
    updated[interior] = heat(reference_decode(stored_a))
    stored_b = tile_store(stored_b, updated, interior)
    updated[interior] = heat(reference_decode(stored_b))
    stored_a = tile_store(stored_a, updated, interior)
    return stored_a, stored_b


def stencil_reference(
    a: np.ndarray,
    b: np.ndarray,
    tile_extent: int,
    policy: str,
    compute: str,
    scale: str,
    storage: bool = False,
) -> Any:
    np_compute = NUMPY[compute]
    fmt = BlockedFormat(scale_dtype=NUMPY[scale], tile=(tile_extent, 1, 1), policy=ScalePolicy(policy))
    decoded_a = reference_decode(reference_encode(a, fmt, compute_dtype=np_compute), np_compute)
    updated = np.zeros_like(decoded_a)
    updated[1:-1] = (decoded_a[:-2] + decoded_a[2:]) / np_compute(2)
    stored = tile_store(reference_encode(b, fmt, compute_dtype=np_compute), updated, (slice(1, -1),), np_compute)
    return stored if storage else reference_decode(stored, np_compute)


def run_lowered(
    result: fp_arena.BlockedLoweringResult,
    a: np.ndarray,
    b: np.ndarray,
    tile_extent: int = 2,
    stale_status: int = 0,
) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    statuses = {
        source: np.full(((len(a) + tile_extent - 1) // tile_extent, tile_extent), stale_status, np.int32)
        for source in result.arrays
    }
    actual_a = np.array(a, copy=True)
    actual_b = np.array(b, copy=True)
    result.sdfg(N=len(a), A=actual_a, B=actual_b, **{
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
            dtype=fp_arena.blocked_float(tile=(3, 2, 1)),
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
    result.sdfg(M=a.shape[0], N=a.shape[1], A=a, B=b, **{
        result.arrays[source].status: status for source, status in statuses.items()
    })
    fp_arena.check_blocked_status(statuses)
    fmt = BlockedFormat(tile=(3, 2, 1))
    initial_b = reference_encode(b, fmt)
    updated = (reference_decode(reference_encode(a, fmt)) + reference_decode(initial_b)) / 2
    expected = tile_store(initial_b, updated, (slice(None), slice(None)))
    np.testing.assert_array_equal(b, reference_decode(expected))


def assert_unchanged_on_refusal(
    sdfg: Any, records: dict[str, fp_arena.BlockedBinding], match: str | None = None
) -> None:
    snapshot = json.dumps(sdfg.to_json(), sort_keys=True)
    with pytest.raises(fp_arena.BlockedLoweringError, match=match):
        fp_arena.lower_blocked_storage(sdfg, records)
    assert json.dumps(sdfg.to_json(), sort_keys=True) == snapshot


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
    result.sdfg(N=len(actual_a), V_blocked_status=actual_a, B=actual_b, **{
        result.arrays[source].status: status for source, status in statuses.items()
    })
    fp_arena.check_blocked_status(statuses)
    np.testing.assert_array_equal(actual_a, SUCCESS_A)
    np.testing.assert_array_equal(actual_b, stencil_reference(SUCCESS_A, SUCCESS_B, 2, "linear",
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
    np.testing.assert_array_equal(actual_b, stencil_reference(SUCCESS_A, SUCCESS_B, 2, policy, "float64", "float64"))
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
        if isinstance(node, dace.nodes.Tasklet) and node.label == "W_tile_encode"
    ]
    assert len(decodes) == 3 and len(encodes) == 1
    assert all(node.in_connectors["_data"] == dace.int8 for node in decodes)
    assert all(node.in_connectors["_scale"] == dace.float64 for node in decodes)
    assert all(node.out_connectors["_decoded"] == dace.float64 for node in decodes)
    assert all(dtype == dace.float64 for dtype in arithmetic.in_connectors.values())
    assert arithmetic.out_connectors["_out"] == dace.float64
    assert encodes[0].in_connectors["codec_value"] == dace.float64
    assert encodes[0].in_connectors["codec_scale"] == dace.float64
    scopes = state.scope_dict()
    entries = {node.map.label: node for node in state.nodes() if isinstance(node, dace.nodes.MapEntry)}
    # The stencil map runs once per lane of a lane map, in the map over the tiles of W
    assert scopes[entries["stencil"]] is entries["stencil_lanes"]
    assert scopes[entries["stencil_lanes"]] is entries["stencil_tiles"]
    assert scopes[entries["stencil_tiles"]] is None
    assert scopes[encodes[0]] is entries["W_tile_encode"]
    assert scopes[entries["W_tile_encode"]] is entries["stencil_tiles"]
    for codec in decodes:
        scale_edge = next(iter(state.in_edges_by_connector(codec, "_scale")))
        assert scale_edge.data.data == "S"
        assert len(scale_edge.data.subset) == 1
        assert scopes[codec] is entries["stencil"]
    # The scale is written once per tile, by the fit
    fit = next(node for node in state.nodes() if isinstance(node, dace.nodes.Tasklet) and node.label == "W_tile_fit")
    fitted_scale = next(iter(state.out_edges_by_connector(fit, "codec_new_scale")))
    assert fitted_scale.data.data == "T"
    assert len(fitted_scale.data.subset) == 1
    generated = "\n".join(unit.code for unit in lowered.generate_code())
    assert '#include "fp_arena/blocked_float.h"' in generated
    assert generated.count("fp_arena::blocked::decode<double>") >= 4
    assert "fp_arena::blocked::fit_scale<double" in generated
    assert "fp_arena::blocked::encode_value<double>" in generated
    assert fp_arena.needs_precise_math(lowered)
    assert dace.nodes.full_class_path(fp_arena.FPArenaBlocked) in fp_arena.required_environments(lowered)


@pytest.mark.parametrize("policy", ["linear", "power_of_two"])
def test_canonical_relayout_symbols_lower_and_execute(policy: str) -> None:
    sdfg, records = stencil_sdfg(tile_extent=4, policy=policy, relayout=True)
    result = fp_arena.lower_blocked_storage(sdfg, records)
    actual_a, actual_b, statuses = run_lowered(result, SUCCESS_A, SUCCESS_B, tile_extent=4)
    np.testing.assert_array_equal(actual_a, SUCCESS_A)
    np.testing.assert_array_equal(actual_b, stencil_reference(SUCCESS_A, SUCCESS_B, 4, policy,
                                                                   "float64", "float64"))
    fp_arena.check_blocked_status(statuses)
    assert result.arrays["A"].block_grid == ("__int_floor(N + 3, 4)",)
    assert result.arrays["B"].block_grid == ("__int_floor(N + 3, 4)",)


def test_biased_floor_grid_with_wrong_bias_is_refused_immutably() -> None:
    sdfg, records = stencil_sdfg(tile_extent=4, relayout=True)
    wrong_records = {
        name: replace(record, block_grid=("__int_floor(N + 2, 4)",))
        for name, record in records.items()
    }
    assert_unchanged_on_refusal(sdfg, wrong_records)


# Reproducer (never remove): fixed-scale fused store refused values above the first-fit maximum
def test_store_refits_values_above_the_first_fit_maximum() -> None:
    sdfg, records = stencil_sdfg()
    result = fp_arena.lower_blocked_storage(sdfg, records)
    a = np.array([0.0, 0.0, 400.0, 0.0])
    b = np.zeros(4)
    _, actual_b, statuses = run_lowered(result, a, b)
    fp_arena.check_blocked_status(statuses)
    assert actual_b[1] == 200.0
    np.testing.assert_array_equal(actual_b, stencil_reference(a, b, 2, "linear", "float64", "float64"))


def test_non_finite_lane_refuses_its_tile_and_flags_only_that_lane() -> None:
    sdfg, records = stencil_sdfg()
    result = fp_arena.lower_blocked_storage(sdfg, records)
    a = np.array([1e308, 0.0, 1e308, 0.0, 0.0, 0.0])
    b = np.arange(1.0, 7.0)
    _, actual_b, statuses = run_lowered(result, a, b)
    with pytest.raises(fp_arena.BlockedStoreError) as error:
        fp_arena.check_blocked_status(statuses)
    assert (error.value.flat_index, error.value.code) == (1, 2)
    assert np.count_nonzero(statuses["B"]) == 1
    fmt = BlockedFormat(tile=(2, 1, 1))
    updated = np.zeros(6)
    updated[1:-1] = (reference_decode(reference_encode(a, fmt))[:-2] + reference_decode(reference_encode(a, fmt))[2:]) / 2
    # Tile 0 (cells 0 and 1) keeps its old payload and scale, the other tiles store
    expected = tile_store(reference_encode(b, fmt), updated, (slice(2, 5),))
    np.testing.assert_array_equal(actual_b, reference_decode(expected))


def test_offset_self_read_is_refused_naming_map_and_array() -> None:
    sdfg, records = rmw_sdfg()
    state = next(iter(sdfg.states()))
    read = next(edge for edge in state.edges() if isinstance(edge.dst, dace.nodes.Tasklet) and edge.data.data == "V")
    read.data = dace.Memlet("V[int_floor(i + 1, 2), (i + 1) % 2]")
    snapshot = json.dumps(sdfg.to_json(), sort_keys=True)
    with pytest.raises(fp_arena.BlockedLoweringError, match="map 'rmw' reads blocked array 'V' at another cell"):
        fp_arena.lower_blocked_storage(sdfg, records)
    assert json.dumps(sdfg.to_json(), sort_keys=True) == snapshot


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
    np.testing.assert_array_equal(actual_b, stencil_reference(a, b, 2, "linear", compute, scale))
    fp_arena.check_blocked_status(statuses)


def test_legal_read_modify_write_decodes_before_native_arithmetic() -> None:
    sdfg, records = rmw_sdfg()
    result = fp_arena.lower_blocked_storage(sdfg, records)
    actual_a = SUCCESS_A.copy()
    status = np.zeros((3, 2), np.int32)
    result.sdfg(N=len(actual_a), A=actual_a, **{result.arrays["A"].status: status})
    fp_arena.check_blocked_status({"A": status})
    fmt = BlockedFormat(tile=(2, 1, 1))
    initial = reference_encode(SUCCESS_A, fmt)
    expected = tile_store(initial, reference_decode(initial) / 2, (slice(None),))
    np.testing.assert_array_equal(actual_a, reference_decode(expected))


def test_store_at_a_constant_lane_is_refused_immutably() -> None:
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
    snapshot = json.dumps(sdfg.to_json(), sort_keys=True)
    with pytest.raises(fp_arena.BlockedLoweringError, match="must store 'V' at its own parameters"):
        fp_arena.lower_blocked_storage(sdfg, {"V": record})
    assert json.dumps(sdfg.to_json(), sort_keys=True) == snapshot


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
        state.add_memlet_path(
            state.add_read("S"), state.entry_node(arithmetic), arithmetic, dst_conn="_reserved_scale",
            memlet=dace.Memlet("S[int_floor(i, 2)]"),
        )  # fmt: skip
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
    assert_unchanged_on_refusal(sdfg, records, match="reserved scales" if access_kind == "scales" else None)


@pytest.mark.parametrize("relayout", [False, True])
def test_one_map_stores_two_arrays_without_reading_their_values(relayout: bool) -> None:
    sdfg, records = two_output_sdfg(relayout)
    result = fp_arena.lower_blocked_storage(sdfg, records)
    # Cells the map covers never count their old value: finite garbage in an output-only argument is harmless
    a = np.arange(5, dtype=np.float64)
    b, c = np.full(5, 1e300), np.full(5, -1e300)
    statuses = {source: np.full((3, 2), 0, np.int32) for source in result.arrays}
    result.sdfg(N=5, A=a.copy(), B=b, C=c, **{result.arrays[source].status: s for source, s in statuses.items()})
    fp_arena.check_blocked_status(statuses)
    fmt = BlockedFormat(tile=(2, 1, 1))
    loaded = reference_decode(reference_encode(a, fmt))
    np.testing.assert_array_equal(b, reference_decode(reference_encode(loaded, fmt)))
    np.testing.assert_array_equal(c, reference_decode(reference_encode(-loaded, fmt)))

    expanded = copy.deepcopy(result.sdfg)
    expanded.expand_library_nodes()
    barriers = [
        node for node, _ in expanded.all_nodes_recursive()
        if isinstance(node, dace.nodes.Tasklet) and node.label == "fusion_barrier"
    ]
    assert len(barriers) == 2 and all(node.language is dace.Language.Python for node in barriers)


# Reproducer (never remove): the tile store wrote a new access node, so a later map of the state read the stored
# array before it was stored
def test_a_later_map_of_the_state_reads_the_stored_values() -> None:
    records = {"V": binding(), "W": binding("W", "T", "B")}
    sdfg = dace.SDFG("blocked_chain")
    sdfg.add_symbol("N", dace.int64)
    for record in records.values():
        sdfg.add_array(record.values, [record.block_grid[0], 2], dace.float64, transient=True)
        sdfg.add_array(record.scales, [record.block_grid[0]], dace.float64, transient=True)
    state = sdfg.add_state()
    middle = state.add_access("W")
    add_cell_map(state, "double", state.add_read("V"), middle, "_out = _in * 2")
    add_cell_map(state, "triple", middle, state.add_write("V"), "_out = _in * 3")
    result = fp_arena.lower_blocked_storage(sdfg, records)
    a, b = np.arange(1.0, 7.0), np.zeros(6)
    statuses = {source: np.zeros((3, 2), np.int32) for source in result.arrays}
    result.sdfg(N=6, A=a, B=b, **{result.arrays[source].status: s for source, s in statuses.items()})
    fp_arena.check_blocked_status(statuses)
    fmt = BlockedFormat(tile=(2, 1, 1))
    stored_a = reference_encode(np.arange(1.0, 7.0), fmt)
    stored_b = reference_encode(reference_decode(stored_a) * 2, fmt)
    np.testing.assert_array_equal(b, reference_decode(stored_b))
    np.testing.assert_array_equal(a, reference_decode(reference_encode(reference_decode(stored_b) * 3, fmt)))


# Reproducer (never remove): a map with an empty range ran one tile, at a cell outside the range
@pytest.mark.parametrize("extent", [1, 2])
def test_a_store_map_with_an_empty_range_stores_nothing(extent: int) -> None:
    sdfg, records = stencil_sdfg()
    result = fp_arena.lower_blocked_storage(sdfg, records)
    a, b = np.array([1.0, 2.0])[:extent], np.array([3.0, 4.0])[:extent]
    _, actual_b, statuses = run_lowered(result, a, b)
    fp_arena.check_blocked_status(statuses)
    np.testing.assert_array_equal(actual_b, reference_decode(reference_encode(b, BlockedFormat(tile=(2, 1, 1)))))


# Reproducer (never remove): lanes outside the range repeat cells of it, so a native update ran more than once
def test_a_store_map_that_updates_a_native_array_is_refused_immutably() -> None:
    sdfg, records = stencil_sdfg()
    sdfg.add_array("C", ["N"], dace.float64)
    state = sdfg.start_state
    entry = next(node for node in state.nodes() if isinstance(node, dace.nodes.MapEntry))
    tasklet = state.add_tasklet("accumulate", {"_in": dace.float64}, {"_out": dace.float64}, "_out = _in + 1")
    state.add_memlet_path(state.add_read("C"), entry, tasklet, dst_conn="_in", memlet=dace.Memlet("C[i]"))
    state.add_memlet_path(
        tasklet, state.exit_node(entry), state.add_write("C"), src_conn="_out", memlet=dace.Memlet("C[i]")
    )
    snapshot = json.dumps(sdfg.to_json(), sort_keys=True)
    with pytest.raises(fp_arena.BlockedLoweringError, match="map 'stencil' .* reads and writes \\['C'\\]"):
        fp_arena.lower_blocked_storage(sdfg, records)
    assert json.dumps(sdfg.to_json(), sort_keys=True) == snapshot


# Reproducer (never remove): the tile store refused a store at an offset, as the Python frontend writes a stencil
@pytest.mark.parametrize("tile_extent", [2, 4])
def test_a_store_at_a_constant_offset_of_the_parameters(tile_extent: int) -> None:
    # Rank 2 with a tile of extent 1 in the first dimension
    records = {}
    for values, scales, source in (("V", "S", "A"), ("W", "T", "B")):
        records[values] = fp_arena.BlockedBinding(
            values=values,
            scales=scales,
            source=source,
            original_descriptor=dace.data.Array(dace.float64, [dace.symbol("M"), dace.symbol("N")]),
            logical_shape=("M", "N"),
            block_grid=("M", grid("N", tile_extent)),
            dtype=fp_arena.blocked_float(tile=(tile_extent, 1, 1)),
        )
    sdfg = dace.SDFG("blocked_offset_store")
    sdfg.add_symbol("M", dace.int64)
    sdfg.add_symbol("N", dace.int64)
    for record in records.values():
        shape = [*record.block_grid, 1, tile_extent]
        sdfg.add_array(record.values, shape, dace.float64, transient=True)
        sdfg.add_array(record.scales, record.block_grid, dace.float64, transient=True)
    state = sdfg.add_state()
    entry, exit_node = state.add_map("shifted", {"j": "0:M-1", "i": "0:N-4"})
    tasklet = state.add_tasklet("negate", {"_in": dace.float64}, {"_out": dace.float64}, "_out = -_in")
    cell = f"j + 1, int_floor(i + 3, {tile_extent}), 0, (i + 3) % {tile_extent}"
    state.add_memlet_path(state.add_read("V"), entry, tasklet, dst_conn="_in", memlet=dace.Memlet(f"V[{cell}]"))
    state.add_memlet_path(tasklet, exit_node, state.add_write("W"), src_conn="_out", memlet=dace.Memlet(f"W[{cell}]"))
    result = fp_arena.lower_blocked_storage(sdfg, records)

    a = np.arange(1.0, 34.0).reshape(3, 11)
    b = np.linspace(20.0, 30.0, 33).reshape(3, 11)
    status_shape = (3, (11 + tile_extent - 1) // tile_extent, 1, tile_extent)
    statuses = {source: np.zeros(status_shape, np.int32) for source in result.arrays}
    actual_b = b.copy()
    result.sdfg(M=3, N=11, A=a.copy(), B=actual_b, **{
        result.arrays[source].status: s for source, s in statuses.items()
    })
    fp_arena.check_blocked_status(statuses)
    fmt = BlockedFormat(tile=(tile_extent, 1, 1))
    written = (slice(1, None), slice(3, -1))
    updated = np.zeros(b.shape)
    updated[written] = -reference_decode(reference_encode(a, fmt))[written]
    expected = tile_store(reference_encode(b, fmt), updated, written)
    np.testing.assert_array_equal(actual_b, reference_decode(expected))


def test_a_store_outside_a_map_is_refused_immutably() -> None:
    sdfg = dace.SDFG("blocked_unscoped_store")
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_array("V", [grid("N", 2), 2], dace.float64, transient=True)
    sdfg.add_array("S", [grid("N", 2)], dace.float64, transient=True)
    state = sdfg.add_state()
    tasklet = state.add_tasklet("first_cell", {}, {"_out": dace.float64}, "_out = 1.0")
    state.add_edge(tasklet, "_out", state.add_write("V"), None, dace.Memlet("V[0, 0]"))
    snapshot = json.dumps(sdfg.to_json(), sort_keys=True)
    with pytest.raises(fp_arena.BlockedLoweringError, match="blocked store to 'V' outside a map"):
        fp_arena.lower_blocked_storage(sdfg, {"V": binding()})
    assert json.dumps(sdfg.to_json(), sort_keys=True) == snapshot


def test_a_tile_larger_than_a_thread_block_is_refused_on_gpu() -> None:
    sdfg, records = stencil_sdfg(tile_extent=2048)
    fp_arena.lower_blocked_storage(sdfg, records)
    if not EXTENDED:
        with pytest.raises(ExtendedOnlyError, match="GPU tile store"):
            fp_arena.lower_blocked_storage(sdfg, records, gpu=True)
        return
    with pytest.raises(fp_arena.BlockedLoweringError, match="does not fit a GPU thread block of 1024 threads"):
        fp_arena.lower_blocked_storage(sdfg, records, gpu=True)


@pytest.mark.parametrize("policy", ["linear", "power_of_two"])
def test_fp64_heat3d_partial_tiles_match_the_tile_store_model(policy: str) -> None:
    sdfg, records, _ = heat3d_packed_sdfg(policy=policy)
    snapshot = json.dumps(sdfg.to_json(), sort_keys=True)
    result = fp_arena.lower_blocked_storage(sdfg, records)
    assert json.dumps(sdfg.to_json(), sort_keys=True) == snapshot

    # N = 5 with 2x2x2 tiles: the interior 1..3 covers no tile whole, and the last tiles are ragged
    rng = np.random.default_rng(3)
    initial_a = rng.normal(0.0, 10.0, (5, 5, 5))
    initial_b = rng.normal(0.0, 10.0, (5, 5, 5))
    actual_a, actual_b = initial_a.copy(), initial_b.copy()
    statuses = {source: np.zeros((3, 3, 3, 2, 2, 2), np.int32) for source in result.arrays}
    result.sdfg(N=5, A=actual_a, B=actual_b, **{
        result.arrays[source].status: status for source, status in statuses.items()
    })
    fp_arena.check_blocked_status(statuses)
    expected_a, expected_b = heat3d_reference(initial_a, initial_b, policy=policy)
    np.testing.assert_array_equal(actual_a, reference_decode(expected_a))
    np.testing.assert_array_equal(actual_b, reference_decode(expected_b))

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
        assert len(decodes) == 7
        assert all(node.in_connectors["_data"] == dace.int8 and node.in_connectors["_scale"] == dace.float64
                   and node.out_connectors["_decoded"] == dace.float64 for node in decodes)
        entry = next(node for node in state.nodes() if isinstance(node, dace.nodes.MapEntry)
                     and node.map.label == f"heat_{label}")
        assert all(state.scope_dict()[node] is entry for node in decodes)
        for codec in decodes:
            scale_edge = next(iter(state.in_edges_by_connector(codec, "_scale")))
            assert scale_edge.data.data == ("SA" if values == "VA" else "SB")
            assert len(scale_edge.data.subset) == 3


def test_simplify_after_lowering_keeps_the_cells_a_store_leaves_alone() -> None:
    """Reproducer (never remove): the map claimed to overwrite the whole tile, so simplify dropped the decoded old
    values and every boundary cell became zero. A GPU transformation simplifies too."""
    rng = np.random.default_rng(4)
    a, b = rng.normal(0.0, 10.0, (5, 5, 5)), rng.normal(0.0, 10.0, (5, 5, 5))
    expected_a, expected_b = heat3d_reference(a, b)
    sdfg, records, _ = heat3d_packed_sdfg()
    result = fp_arena.lower_blocked_storage(sdfg, records)
    result.sdfg.name = "blocked_heat3d_simplified"
    result.sdfg.simplify()
    status = {record.status: np.zeros((3, 3, 3, 2, 2, 2), np.int32) for record in result.arrays.values()}
    result.sdfg(A=a, B=b, N=5, **status)
    fp_arena.check_blocked_status(status)
    np.testing.assert_array_equal(a, reference_decode(expected_a))
    np.testing.assert_array_equal(b, reference_decode(expected_b))


def heat3d_gpu_kernel(code: str, label: str) -> str:
    """The source of the ``__global__`` kernel of the tile map ``label``."""
    match = re.search(rf"__global__ void[^\n]*_{label}_tiles_", code)
    assert match is not None, f"no kernel for {label}"
    return code[match.start() : code.index("\n}\n", match.start())]


def test_gpu_tile_store_is_a_thread_block_per_tile() -> None:
    sdfg, records, _ = heat3d_packed_sdfg()
    if not EXTENDED:
        with pytest.raises(ExtendedOnlyError, match="GPU tile store"):
            fp_arena.lower_blocked_storage(sdfg, records, gpu=True)
        return
    result = fp_arena.lower_blocked_storage(sdfg, records, gpu=True)
    result.sdfg.apply_gpu_transformations()
    for state in result.sdfg.states():
        scopes = state.scope_dict()
        for node in state.nodes():
            if isinstance(node, dace.nodes.MapEntry) and node.map.label.endswith("_tiles"):
                assert node.map.schedule == dace.ScheduleType.GPU_Device
                lanes = [child for child in state.nodes() if isinstance(child, dace.nodes.MapEntry)
                         and scopes[child] is node]
                # Load, compute and encode sweeps over all lanes; zeroing and fit by the first thread only
                assert sorted(int(lane.map.range.num_elements()) for lane in lanes) == [1, 1, 8, 8, 8]
                assert all(lane.map.schedule == dace.ScheduleType.GPU_ThreadBlock for lane in lanes)
    code = "\n".join(file.clean_code for file in result.sdfg.generate_code())
    for label in ("heat_B", "heat_A"):
        kernel = heat3d_gpu_kernel(code, label)
        # One block of 2x2x2 threads per tile, the tile and its maximum in shared memory
        assert "__launch_bounds__(8)" in kernel
        assert "__shared__" in kernel and "_tile[8]" in kernel
        assert "threadIdx.z" in kernel and "blockIdx.z" in kernel
        assert "__syncthreads()" in kernel
        assert "fp_arena::blocked::fit_scale<" in kernel and "fp_arena::blocked::encode_value<" in kernel


@pytest.mark.gpu
@pytest.mark.extended
def test_gpu_heat3d_tile_store_matches_cpu_bit_for_bit() -> None:
    rng = np.random.default_rng(4)
    initial_a = rng.normal(0.0, 10.0, (5, 5, 5))
    initial_b = rng.normal(0.0, 10.0, (5, 5, 5))
    runs = []
    for gpu in (False, True):
        sdfg, records, _ = heat3d_packed_sdfg()
        sdfg.name = f"blocked_heat3d_{'gpu' if gpu else 'cpu'}"
        result = fp_arena.lower_blocked_storage(sdfg, records, gpu=gpu)
        arrays: dict[str, np.ndarray] = {
            result.arrays[source].status: np.zeros((3, 3, 3, 2, 2, 2), np.int32) for source in result.arrays
        }
        # Expose the payloads and scales to compare them too
        for name, shape, dtype in (("VA", (3, 3, 3, 2, 2, 2), np.int8), ("VB", (3, 3, 3, 2, 2, 2), np.int8),
                                   ("SA", (3, 3, 3), np.float64), ("SB", (3, 3, 3), np.float64)):
            result.sdfg.arrays[name].transient = False
            arrays[name] = np.zeros(shape, dtype)
        if gpu:  # after the arrays became arguments, so that they are copied to the device and back
            result.sdfg.apply_gpu_transformations()
        arrays.update(A=initial_a.copy(), B=initial_b.copy())
        result.sdfg(N=5, **arrays)
        runs.append(arrays)
    for name, cpu in runs[0].items():
        np.testing.assert_array_equal(runs[1][name], cpu, err_msg=name)
    fp_arena.check_blocked_status({name: runs[1][name] for name in runs[1] if name.endswith("status")})
    expected_a, _ = heat3d_reference(initial_a, initial_b)
    np.testing.assert_array_equal(runs[1]["A"], reference_decode(expected_a))


# Tile 1 of A holds a value whose product with 1e307 is infinite: the store refuses that tile of W alone
REFUSED_A = np.array([1.0, -0.5, 100.0, 1.0, 0.25, 0.75])
REFUSED_B = np.arange(1.0, 7.0)


def run_refused_store(gpu: bool) -> dict[str, np.ndarray]:
    """``W = 1e307 * V`` with one tile the fit refuses: every array of the run, the payload and scales of W too."""
    records = {"V": binding(), "W": binding("W", "T", "B")}
    sdfg = dace.SDFG(f"blocked_refused_store_{'gpu' if gpu else 'cpu'}")
    sdfg.add_symbol("N", dace.int64)
    for record in records.values():
        sdfg.add_array(record.values, [record.block_grid[0], 2], dace.float64, transient=True)
        sdfg.add_array(record.scales, [record.block_grid[0]], dace.float64, transient=True)
    state = sdfg.add_state()
    add_cell_map(state, "scaled", state.add_read("V"), state.add_write("W"), "_out = _in * 1e307")
    result = fp_arena.lower_blocked_storage(sdfg, records, gpu=gpu)
    arrays: dict[str, np.ndarray] = {
        result.arrays[source].status: np.zeros((3, 2), np.int32) for source in result.arrays
    }
    result.sdfg.arrays["W"].transient = result.sdfg.arrays["T"].transient = False
    if gpu:  # after the arrays became arguments, so that they are copied to the device and back
        result.sdfg.apply_gpu_transformations()
    arrays.update(A=REFUSED_A.copy(), B=REFUSED_B.copy(), W=np.zeros((3, 2), np.int8), T=np.zeros(3))
    result.sdfg(N=6, **arrays)
    return arrays


def test_refused_tile_of_the_fused_store_keeps_its_payload_and_scale() -> None:
    arrays = run_refused_store(gpu=False)
    old = reference_encode(REFUSED_B, fp_arena.blocked_float(tile=(2, 1, 1)).format)
    values, scales = old.values.copy(), old.scales.copy()
    stored = reference_encode(REFUSED_A[[0, 1, 4, 5]] * 1e307, old.format)
    values[[0, 2]], scales[[0, 2]] = stored.values, stored.scales
    np.testing.assert_array_equal(arrays["W"], values)
    np.testing.assert_array_equal(arrays["T"], scales)
    np.testing.assert_array_equal(arrays["W_blocked_status"], [[0, 0], [2, 0], [0, 0]])
    np.testing.assert_array_equal(arrays["B"], reference_decode(BlockedArrays(values, scales, (6,), old.format)))


@pytest.mark.gpu
@pytest.mark.extended
def test_gpu_refused_tile_of_the_fused_store_matches_cpu() -> None:
    cpu, gpu = run_refused_store(gpu=False), run_refused_store(gpu=True)
    for name, expected in cpu.items():
        np.testing.assert_array_equal(gpu[name], expected, err_msg=name)


# Reproducer (never remove): the input encoder of a one-lane tile did not compile, its connectors inline as elements.
def test_fused_store_with_one_lane_tiles() -> None:
    sdfg, records = stencil_sdfg(tile_extent=1)
    result = fp_arena.lower_blocked_storage(sdfg, records)
    a = np.array([1.0, 3.0, 5.0, 7.0])
    _, actual_b, statuses = run_lowered(result, a, -a, tile_extent=1)
    fp_arena.check_blocked_status({result.arrays[source].status: status for source, status in statuses.items()})
    # One cell per tile is exact: its scale is its own magnitude over 127
    np.testing.assert_array_equal(actual_b, [-1.0, 3.0, 5.0, -7.0])


def test_whole_array_refit_and_fixed_scale_failure() -> None:
    sdfg, records = stencil_sdfg()
    lowered = fp_arena.lower_blocked_storage(sdfg, records)
    snapshot = json.dumps(lowered.sdfg.to_json(), sort_keys=True)
    result = fp_arena.rescale_blocked_array(lowered.sdfg, lowered.arrays["B"])
    assert json.dumps(lowered.sdfg.to_json(), sort_keys=True) == snapshot
    actual_a = SUCCESS_A.copy()
    actual_b = SUCCESS_B.copy()
    statuses = {source: np.zeros((3, 2), np.int32) for source in lowered.arrays}
    refit_status = np.zeros((3, 2), np.int32)
    result.sdfg(
        N=len(actual_a),
        A=actual_a,
        B=actual_b,
        **{lowered.arrays[source].status: status for source, status in statuses.items()},
        **{result.status: refit_status},
    )
    fp_arena.check_blocked_status({**statuses, "rescale": refit_status})
    stored = stencil_reference(SUCCESS_A, SUCCESS_B, 2, "linear", "float64", "float64", storage=True)
    expected = reference_decode(reference_rescale(stored))
    np.testing.assert_array_equal(actual_b, expected)
    assert result.dtype.format.policy is fp_arena.ScalePolicy.LINEAR

    proposed_sdfg = copy.deepcopy(lowered.sdfg)
    proposed_sdfg.add_array("proposed", [grid("N", 2)], dace.float64)
    fixed = fp_arena.rescale_blocked_array(
        proposed_sdfg, lowered.arrays["B"], new_scales="proposed", scale_policy=fp_arena.ScalePolicy.POWER_OF_TWO
    )
    fixed_a = SUCCESS_A.copy()
    fixed_b = SUCCESS_B.copy()
    fixed_statuses = {source: np.zeros((3, 2), np.int32) for source in lowered.arrays}
    fixed_rescale_status = np.zeros((3, 2), np.int32)
    fixed.sdfg(
        N=len(fixed_a),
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
        fixed_b, stencil_reference(SUCCESS_A, SUCCESS_B, 2, "linear", "float64", "float64")
    )
    assert fixed.dtype.format.policy is fp_arena.ScalePolicy.POWER_OF_TWO


def test_fixed_scale_refit_constructs_proposed_memlet_without_textual_name_replacement() -> None:
    sdfg, records = stencil_sdfg()
    records["W"] = replace(records["W"], scales="fp")
    sdfg.arrays["fp"] = sdfg.arrays.pop("T")
    lowered = fp_arena.lower_blocked_storage(sdfg, records)
    lowered.sdfg.add_array("proposed", [grid("N", 2)], dace.float64)
    result = fp_arena.rescale_blocked_array(lowered.sdfg, lowered.arrays["B"], new_scales="proposed")

    rescale_state = next(state for state in result.sdfg.states() if any(
        isinstance(node, dace.nodes.Tasklet) and node.label == "blocked_rescale_W" for node in state.nodes()
    ))
    codec = next(node for node in rescale_state.nodes()
                 if isinstance(node, dace.nodes.Tasklet) and node.label == "blocked_rescale_W")
    proposed_edge = next(iter(rescale_state.in_edges_by_connector(codec, "_proposed_scale")))
    assert proposed_edge.data.data == "proposed"
    assert proposed_edge.data.subset[0][0] == dace.symbol("fp_rescale_block_0")

    stored = stencil_reference(SUCCESS_A, SUCCESS_B, 2, "linear", "float64", "float64", storage=True)
    proposed = stored.scales * 2
    actual_a = SUCCESS_A.copy()
    actual_b = SUCCESS_B.copy()
    statuses = {source: np.zeros((3, 2), np.int32) for source in lowered.arrays}
    refit_status = np.zeros((3, 2), np.int32)
    result.sdfg(
        N=len(actual_a),
        A=actual_a,
        B=actual_b,
        proposed=proposed,
        **{lowered.arrays[source].status: status for source, status in statuses.items()},
        **{result.status: refit_status},
    )
    fp_arena.check_blocked_status({**statuses, "rescale": refit_status})
    expected = reference_decode(reference_rescale(stored, scales=proposed))
    np.testing.assert_array_equal(actual_b, expected)


def test_rescale_refuses_logical_source_compute_dtype_mismatch_immutably() -> None:
    sdfg, records = stencil_sdfg()
    lowered = fp_arena.lower_blocked_storage(sdfg, records)
    lowered.sdfg.arrays["B"].dtype = dace.float32
    snapshot = json.dumps(lowered.sdfg.to_json(), sort_keys=True)
    with pytest.raises(fp_arena.BlockedLoweringError, match="logical source dtype"):
        fp_arena.rescale_blocked_array(lowered.sdfg, lowered.arrays["B"])
    assert json.dumps(lowered.sdfg.to_json(), sort_keys=True) == snapshot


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


def fixed_sdfg(name: str) -> tuple[Any, dict[str, fp_arena.BlockedBinding]]:
    """An empty program over ``A`` (8 cells) stored as ``V`` and ``S`` with tiles of 4."""
    sdfg = dace.SDFG(name)
    sdfg.add_array("V", [2, 4], dace.float64, transient=True)
    sdfg.add_array("S", [2], dace.float64, transient=True)
    record = fp_arena.BlockedBinding(
        "V", "S", "A", dace.data.Array(dace.float64, [8]), ("8",), ("2",), fp_arena.blocked_float(tile=(4, 1, 1))
    )
    return sdfg, {"V": record}


@pytest.mark.parametrize("through_map", [False, True])
def test_copies_named_after_their_other_end_are_refused_immutably(through_map: bool) -> None:
    """Reproducer (never remove): a copy whose memlet names the other array read the raw payload."""
    sdfg, records = fixed_sdfg("blocked_named_copy")
    sdfg.add_array("B", [2, 4], dace.float64)
    state = sdfg.add_state()
    source = state.add_read("V")
    if through_map:
        sdfg.add_scalar("t", dace.float64, transient=True)
        entry, exit_node = state.add_map("cells", {"i": "0:2", "j": "0:4"})
        cell = state.add_access("t")
        state.add_memlet_path(source, entry, cell, memlet=dace.Memlet("V[i, j]"))
        next(iter(state.in_edges(cell))).data = dace.Memlet(data="t", subset="0", other_subset="i, j")
        state.add_memlet_path(cell, exit_node, state.add_write("B"), memlet=dace.Memlet("B[i, j]"))
    else:
        state.add_edge(source, None, state.add_write("B"), None, dace.Memlet("B[0:2, 0:4]"))
    snapshot = json.dumps(sdfg.to_json(), sort_keys=True)
    with pytest.raises(fp_arena.BlockedLoweringError, match="direct copies of blocked array 'V'"):
        fp_arena.lower_blocked_storage(sdfg, records)
    assert json.dumps(sdfg.to_json(), sort_keys=True) == snapshot


@pytest.mark.parametrize("exit_edge", [False, True])
def test_a_loop_from_the_start_state_encodes_and_decodes_once(exit_edge: bool) -> None:
    """Reproducer (never remove): the input encoder ran on every iteration of a loop back to the start state,
    and a program that ends because no condition holds was not decoded."""
    sdfg, records = fixed_sdfg("blocked_start_loop")
    sdfg.add_symbol("i", dace.int32)
    body = sdfg.add_state("body", is_start_block=True)
    cell = "V[int_floor(p, 4), p % 4]"
    body.add_mapped_tasklet(
        "double", {"p": "0:8"}, {"x": dace.Memlet(cell)}, "y = x * 2", {"y": dace.Memlet(cell)}, external_edges=True
    )
    latch = sdfg.add_state("latch")
    sdfg.add_edge(body, latch, dace.InterstateEdge(assignments={"i": "i + 1"}))
    sdfg.add_edge(latch, body, dace.InterstateEdge("i < 3"))
    if exit_edge:
        sdfg.add_edge(latch, sdfg.add_state("end"), dace.InterstateEdge("i >= 3"))
    result = fp_arena.lower_blocked_storage(sdfg, records)
    a = np.arange(8.0)
    status = np.zeros((2, 4), np.int32)
    result.sdfg(A=a, i=0, **{result.arrays["A"].status: status})
    fp_arena.check_blocked_status({"A": status})
    # Doubling a whole tile keeps its payload and doubles its scale
    fmt = BlockedFormat(tile=(4, 1, 1))
    np.testing.assert_array_equal(a, 8 * reference_decode(reference_encode(np.arange(8.0), fmt)))


@pytest.mark.parametrize("rescale", [False, True])
def test_outputs_are_decoded_before_a_return(rescale: bool) -> None:
    """Reproducer (never remove): a program left through a ReturnBlock did not decode its outputs."""
    sdfg, records = fixed_sdfg("blocked_return")
    sdfg.add_symbol("k", dace.int32)
    body = sdfg.add_state("body", is_start_block=True)
    body.add_mapped_tasklet(
        "seven", {"p": "0:8"}, {}, "y = 7.0", {"y": dace.Memlet("V[int_floor(p, 4), p % 4]")}, external_edges=True
    )
    choice = ConditionalBlock("choice")
    sdfg.add_node(choice)
    branch = ControlFlowRegion("branch", sdfg=sdfg)
    branch.add_node(ReturnBlock("leave"), is_start_block=True)
    choice.add_branch(CodeBlock("k > 0"), branch)
    sdfg.add_edge(body, choice, dace.InterstateEdge())
    sdfg.add_edge(choice, sdfg.add_state("last"), dace.InterstateEdge())
    result = fp_arena.lower_blocked_storage(sdfg, records)
    program, statuses = result.sdfg, [result.arrays["A"].status]
    if rescale:
        refit = fp_arena.rescale_blocked_array(program, result.arrays["A"])
        program, statuses = refit.sdfg, [*statuses, refit.status]
    for k in (0, 1):
        a = np.arange(8.0)
        program(A=a, k=k, **{name: np.zeros((2, 4), np.int32) for name in statuses})
        np.testing.assert_array_equal(a, np.full(8, 7.0))


def test_a_fortran_ordered_source_is_encoded_and_strided_tiles_are_refused() -> None:
    """Reproducer (never remove): the input encoder and the tile store ignored the strides of their arrays."""
    sdfg = dace.SDFG("blocked_fortran")
    sdfg.add_array("V", [1, 2, 2, 2], dace.float64, transient=True)
    sdfg.add_array("S", [1, 2], dace.float64, transient=True)
    sdfg.add_array("B", [2, 4], dace.float64)
    sdfg.add_state().add_mapped_tasklet(
        "read",
        {"i": "0:2", "j": "0:4"},
        {"x": dace.Memlet("V[int_floor(i, 2), int_floor(j, 2), i % 2, j % 2]")},
        "y = x",
        {"y": dace.Memlet("B[i, j]")},
        external_edges=True,
    )
    source = dace.data.Array(dace.float64, [2, 4], strides=[1, 2])
    records = {"V": fp_arena.BlockedBinding("V", "S", "A", source, ("2", "4"), ("1", "2"), fp_arena.blocked_float(tile=(2, 2, 1)))}
    result = fp_arena.lower_blocked_storage(sdfg, records)
    a, b = np.asfortranarray(np.arange(8.0).reshape(2, 4)), np.zeros((2, 4))
    result.sdfg(A=a, B=b, **{result.arrays["A"].status: np.zeros((1, 2, 2, 2), np.int32)})
    expected = reference_decode(reference_encode(np.arange(8.0).reshape(2, 4), BlockedFormat(tile=(2, 2, 1))))
    np.testing.assert_array_equal(b, expected)

    sdfg.arrays["V"].strides = (8, 4, 1, 2)
    with pytest.raises(fp_arena.BlockedLoweringError, match="tile dimensions of 'V' must be C-contiguous"):
        fp_arena.lower_blocked_storage(sdfg, records)
