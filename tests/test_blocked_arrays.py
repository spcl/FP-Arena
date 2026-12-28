# Copyright 2026 ETH Zurich and the FP-Arena authors. All rights reserved.
"""apply_blocked_storage: named arrays of ordinary programs in blocked storage, in both rescale modes."""

from __future__ import annotations

import json
from collections import Counter
from typing import Any

import dace
import numpy as np
import pytest
from dace import nodes

import fp_arena
from fp_arena import RescaleMode
from fp_arena.blocked import BlockedArrays, BlockedCodecError, BlockedFormat, ScalePolicy, encode_scalar
from fp_arena.blocked import decode as reference_decode
from fp_arena.blocked import encode as reference_encode
from fp_arena.corpus.heat3d import heat3d_kernel
from fp_arena.flavour import EXTENDED

GRID = 7
TSTEPS = 3
TILE = (4, 2, 2)
POLICIES = ("linear", "power_of_two")
OUT_OF_RANGE = 1

N = dace.symbol("N")


def heat(source: np.ndarray) -> np.ndarray:
    """One heat3d update of the interior, with the operation order of the kernel."""
    center = source[1:-1, 1:-1, 1:-1]
    result: np.ndarray = (
        0.125 * (source[2:, 1:-1, 1:-1] - 2.0 * center + source[:-2, 1:-1, 1:-1])
        + 0.125 * (source[1:-1, 2:, 1:-1] - 2.0 * center + source[1:-1, :-2, 1:-1])
        + 0.125 * (source[1:-1, 1:-1, 2:] - 2.0 * center + source[1:-1, 1:-1, :-2])
        + center
    )
    return result


def refit_store(stored: BlockedArrays, written: tuple[slice, ...], update: np.ndarray) -> BlockedArrays:
    """The ON_WRITE model: every tile with a written cell gets the new values, a fresh scale and fresh payloads."""
    buffer = reference_decode(stored)
    buffer[written] = update
    fresh = reference_encode(buffer, stored.format)
    values, scales = stored.values.copy(), stored.scales.copy()
    tile = stored.format.logical_tile(buffer.ndim)
    cells = np.zeros(buffer.shape, bool)
    cells[written] = True
    for block in {tuple(int(at) // extent for at, extent in zip(cell, tile)) for cell in np.argwhere(cells)}:
        values[block], scales[block] = fresh.values[block], fresh.scales[block]
    return BlockedArrays(values, scales, stored.logical_shape, stored.format)


def keep_store(stored: BlockedArrays, written: tuple[slice, ...], update: np.ndarray) -> BlockedArrays:
    """The EXPLICIT model: a written cell is encoded with the scale of its tile, and a refused one keeps its value."""
    target = reference_decode(stored)
    target[written] = update
    cells = np.zeros(target.shape, bool)
    cells[written] = True
    values = stored.values.copy()
    tile = stored.format.logical_tile(target.ndim)
    for cell in map(tuple, np.argwhere(cells)):
        block = tuple(int(at) // extent for at, extent in zip(cell, tile))
        lane = tuple(int(at) % extent for at, extent in zip(cell, tile))
        try:
            values[block + lane] = encode_scalar(target[cell], stored.scales[block], stored.format)
        except BlockedCodecError:
            continue
    return BlockedArrays(values, stored.scales, stored.logical_shape, stored.format)


STORES = {RescaleMode.ON_WRITE: refit_store, RescaleMode.EXPLICIT: keep_store}


def heat3d_model(a: np.ndarray, b: np.ndarray, policy: str, mode: RescaleMode) -> tuple[np.ndarray, np.ndarray]:
    """heat3d on NumPy blocked arrays."""
    fmt = BlockedFormat(tile=TILE, policy=ScalePolicy(policy))
    stored_a, stored_b = reference_encode(a, fmt), reference_encode(b, fmt)
    interior = (slice(1, -1),) * 3
    for _ in range(1, TSTEPS):
        stored_b = STORES[mode](stored_b, interior, heat(reference_decode(stored_a)))
        stored_a = STORES[mode](stored_a, interior, heat(reference_decode(stored_b)))
    return reference_decode(stored_a), reference_decode(stored_b)


def heat3d_native(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    a, b = a.copy(), b.copy()
    for _ in range(1, TSTEPS):
        b[1:-1, 1:-1, 1:-1] = heat(a)
        a[1:-1, 1:-1, 1:-1] = heat(b)
    return a, b


def fields() -> tuple[np.ndarray, np.ndarray]:
    """A normal field, and the same field as the start of the second array: its scales then fit the first update."""
    a = np.random.default_rng(0).normal(size=(GRID,) * 3)
    return a, a.copy()


def call(result: fp_arena.BlockedLoweringResult, **arguments: Any) -> dict[str, np.ndarray]:
    """Run the program and return its status arrays by logical array name. Stale statuses must not survive."""
    symbols = {name: value for name, value in arguments.items() if name in result.sdfg.symbols}
    statuses = {}
    for name, array in result.arrays.items():
        shape = [int(dace.symbolic.evaluate(extent, symbols)) for extent in result.sdfg.arrays[array.status].shape]
        statuses[name] = np.full(shape, -1, np.int32)
    result.sdfg(**arguments, **{result.arrays[name].status: status for name, status in statuses.items()})
    return statuses


def map_ranges(sdfg: dace.SDFG) -> list[tuple[str, str]]:
    found = [(node.map.label, str(node.map.range)) for node, _ in sdfg.all_nodes_recursive()
             if isinstance(node, nodes.MapEntry)]
    return sorted(found)


def update_program(rank: int) -> dace.SDFG:
    """``B = 2 * A`` on every cell but the first and the last of each dimension."""
    sdfg = dace.SDFG(f"blocked_update_{rank}")
    sdfg.add_symbol("N", dace.int64)
    for name in "AB":
        sdfg.add_array(name, [N] * rank, dace.float64)
    cell = ", ".join(f"i{dimension}" for dimension in range(rank))
    sdfg.add_state("update").add_mapped_tasklet(
        "update", {f"i{dimension}": "1:N-1" for dimension in range(rank)}, {"_in": dace.Memlet(f"A[{cell}]")},
        "_out = 2 * _in", {"_out": dace.Memlet(f"B[{cell}]")}, external_edges=True,
    )
    return sdfg


@pytest.mark.parametrize("policy", POLICIES)
@pytest.mark.parametrize("mode", list(RescaleMode))
def test_heat3d_matches_the_numpy_model_and_stays_near_float64(mode: RescaleMode, policy: str) -> None:
    sdfg = heat3d_kernel.to_sdfg(simplify=True)
    sdfg.name = f"blocked_arrays_heat3d_{mode.value}_{policy}"
    dtype = fp_arena.blocked_float(tile=TILE, policy=policy)
    result = fp_arena.apply_blocked_storage(sdfg, {"A": dtype, "B": dtype}, rescale=mode)
    initial_a, initial_b = fields()
    a, b = initial_a.copy(), initial_b.copy()

    statuses = call(result, A=a, B=b, N=GRID, TSTEPS=TSTEPS)

    fp_arena.check_blocked_status(statuses)
    expected_a, expected_b = heat3d_model(initial_a, initial_b, policy, mode)
    np.testing.assert_array_equal(a, expected_a)
    np.testing.assert_array_equal(b, expected_b)
    native_a, native_b = heat3d_native(initial_a, initial_b)
    # The update averages with weights that sum to 1, so no store grows an earlier error. Each of the 2 * (TSTEPS - 1)
    # stores and the input encode add at most half a scale, and no scale exceeds 2 * max|A| / 127.
    bound = (2 * (TSTEPS - 1) + 1) * np.max(np.abs(initial_a)) / 127
    assert 0 < np.max(np.abs(a - native_a)) <= bound
    assert np.max(np.abs(b - native_b)) <= bound


@pytest.mark.parametrize("rank", [1, 2, 3])
@pytest.mark.parametrize("mode", list(RescaleMode))
def test_every_rank_stores_partial_tiles(mode: RescaleMode, rank: int) -> None:
    tile = (*(4, 2, 2)[:rank], *(1,) * (3 - rank))
    dtype = fp_arena.blocked_float(tile=tile)
    sdfg = update_program(rank)
    sdfg.name += f"_{mode.value}"
    result = fp_arena.apply_blocked_storage(sdfg, {"A": dtype, "B": dtype}, rescale=mode)
    a = np.random.default_rng(rank).uniform(-1, 1, (GRID,) * rank)
    b = np.full_like(a, 2.0)

    statuses = call(result, A=a.copy(), B=b, N=GRID)

    fp_arena.check_blocked_status(statuses)
    interior = (slice(1, -1),) * rank
    stored = reference_encode(np.full_like(a, 2.0), dtype.format)
    decoded = reference_decode(reference_encode(a, dtype.format))
    np.testing.assert_array_equal(b, reference_decode(STORES[mode](stored, interior, 2 * decoded[interior])))


def test_explicit_reports_a_value_too_large_for_its_scale() -> None:
    dtype = fp_arena.blocked_float(tile=(4, 1, 1))
    result = fp_arena.apply_blocked_storage(update_program(1), {"B": dtype}, rescale=RescaleMode.EXPLICIT)
    a = np.array([0.0, 0.25, 8.0, 0.5, 0.5, 0.0])
    b = np.ones(6)

    statuses = call(result, A=a, B=b, N=6)

    np.testing.assert_array_equal(statuses["B"], [[0, 0, OUT_OF_RANGE, 0], [0, 0, 0, 0]])
    with pytest.raises(fp_arena.BlockedStoreError, match="out_of_range"):
        fp_arena.check_blocked_status(statuses)
    assert b[2] == 1.0, "a refused element keeps its old value"
    np.testing.assert_allclose(b[[1, 3, 4]], [0.5, 1.0, 1.0], atol=0.5 / 127)


def test_on_write_stores_the_value_that_explicit_refuses() -> None:
    dtype = fp_arena.blocked_float(tile=(4, 1, 1))
    sdfg = update_program(1)
    sdfg.name += "_growing"
    result = fp_arena.apply_blocked_storage(sdfg, {"B": dtype})
    b = np.ones(6)

    fp_arena.check_blocked_status(call(result, A=np.array([0.0, 0.25, 8.0, 0.5, 0.5, 0.0]), B=b, N=6))

    assert b[2] == 16.0


def test_explicit_keeps_every_loop_of_the_program() -> None:
    sdfg = heat3d_kernel.to_sdfg(simplify=True)
    dtype = fp_arena.blocked_float(tile=TILE)
    result = fp_arena.apply_blocked_storage(sdfg, {"A": dtype, "B": dtype}, rescale=RescaleMode.EXPLICIT)

    codec_maps = [entry for entry in map_ranges(result.sdfg) if entry[0].startswith("blocked_")]
    assert len(codec_maps) == 4, "one entry encode and one exit decode per array"
    before, after = Counter(map_ranges(sdfg)), Counter(map_ranges(result.sdfg)) - Counter(codec_maps)
    assert not before - after
    # dace-extended stores the new slice into A with a copy, spcl's dace with the last map
    copies = [
        edge for state in sdfg.states() for edge in state.edges()
        if isinstance(edge.src, nodes.AccessNode) and isinstance(edge.dst, nodes.AccessNode)
    ]
    assert (after - before).total() == len(copies), "only a copy becomes a map"


def growing_program() -> dace.SDFG:
    """Three steps of ``A = 4 * A`` in a loop whose body is the state ``grow``."""
    sdfg = dace.SDFG("blocked_growing")
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_array("A", [N], dace.float64)
    sdfg.add_array("proposed", ["int_ceil(N, 4)"], dace.float64)
    loop = dace.sdfg.state.LoopRegion("steps", "t < 3", "t", "t = 0", "t = t + 1")
    sdfg.add_node(loop, is_start_block=True)
    loop.add_state("grow", is_start_block=True).add_mapped_tasklet(
        "grow", {"i": "0:N"}, {"_in": dace.Memlet("A[i]")}, "_out = 4 * _in", {"_out": dace.Memlet("A[i]")},
        external_edges=True,
    )
    return sdfg


def test_a_rescale_ahead_of_the_program_makes_room_for_growth() -> None:
    dtype = fp_arena.blocked_float(tile=(4, 1, 1))
    result = fp_arena.apply_blocked_storage(growing_program(), {"A": dtype}, rescale=RescaleMode.EXPLICIT)
    rescaled = fp_arena.rescale_blocked_array(
        result.sdfg, result.arrays["A"], before="steps", new_scales="proposed"
    )
    start = np.array([1.0, 0.5, -1.0, 0.25, 1.0, 0.5])

    outcomes = {}
    for name, sdfg in (("kept", result.sdfg), ("rescaled", rescaled.sdfg)):
        sdfg.name = f"blocked_growing_{name}"
        a, status = start.copy(), np.zeros((2, 4), np.int32)
        extra = {} if name == "kept" else {rescaled.status: np.zeros((2, 4), np.int32)}
        sdfg(A=a, N=6, proposed=np.full(2, 1.0), **{result.arrays["A"].status: status}, **extra)
        outcomes[name] = (a, status)

    assert np.any(outcomes["kept"][1] == OUT_OF_RANGE)
    assert not np.any(outcomes["rescaled"][1])
    # The entry encode fits the start, the rescale rounds that to integers, and every later value is an integer
    encoded = reference_decode(reference_encode(start, dtype.format))
    np.testing.assert_array_equal(outcomes["rescaled"][0], np.rint(encoded) * 64)


def test_a_rescale_inside_a_loop_runs_at_every_step() -> None:
    dtype = fp_arena.blocked_float(tile=(4, 1, 1))
    result = fp_arena.apply_blocked_storage(growing_program(), {"A": dtype}, rescale=RescaleMode.EXPLICIT)
    rescaled = fp_arena.rescale_blocked_array(result.sdfg, result.arrays["A"], before="grow")

    (loop,) = [block for block in rescaled.sdfg.nodes() if block.label == "steps"]
    assert [block.label for block in loop.bfs_nodes(loop.start_block)] == ["blocked_rescale_A_values", "grow"]


def test_a_rescale_needs_a_label_that_names_one_block() -> None:
    dtype = fp_arena.blocked_float(tile=(4, 1, 1))
    result = fp_arena.apply_blocked_storage(growing_program(), {"A": dtype}, rescale=RescaleMode.EXPLICIT)
    with pytest.raises(fp_arena.BlockedLoweringError, match="'shrink', the program has 0"):
        fp_arena.rescale_blocked_array(result.sdfg, result.arrays["A"], before="shrink")


def test_explicit_rounds_small_values_to_zero_in_a_tile_that_starts_with_zeros() -> None:
    """A tile of zeros has scale 1. Proposed scales are the way to store small values there."""
    dtype = fp_arena.blocked_float(tile=(4, 1, 1))
    sdfg = update_program(1)
    sdfg.name += "_zeros"
    sdfg.add_array("proposed", ["int_ceil(N, 4)"], dace.float64)
    result = fp_arena.apply_blocked_storage(sdfg, {"B": dtype}, rescale=RescaleMode.EXPLICIT)
    rescaled = fp_arena.rescale_blocked_array(
        result.sdfg, result.arrays["B"], before="update", new_scales="proposed"
    )
    a = np.full(6, 0.1)

    kept = np.zeros(6)
    fp_arena.check_blocked_status(call(result, A=a, B=kept, N=6, proposed=np.ones(2)))
    np.testing.assert_array_equal(kept, np.zeros(6))

    rescaled.sdfg.name += "_proposed"
    fitted, status, rescale_status = np.zeros(6), np.zeros((2, 4), np.int32), np.zeros((2, 4), np.int32)
    rescaled.sdfg(A=a, B=fitted, N=6, proposed=np.full(2, 2.0**-9),
                  **{result.arrays["B"].status: status, rescaled.status: rescale_status})
    fp_arena.check_blocked_status({"store": status, "rescale": rescale_status})
    np.testing.assert_allclose(fitted[1:-1], 0.2, atol=2.0**-10)


def test_explicit_stores_an_element_outside_a_map() -> None:
    sdfg = dace.SDFG("blocked_single_store")
    sdfg.add_array("A", [6], dace.float64)
    state = sdfg.add_state()
    tasklet = state.add_tasklet("one", {}, {"_out"}, "_out = 0.5")
    state.add_edge(tasklet, "_out", state.add_write("A"), None, dace.Memlet("A[5]"))
    dtype = fp_arena.blocked_float(tile=(4, 1, 1), policy="power_of_two")
    with pytest.raises(fp_arena.BlockedLoweringError, match="outside a map"):
        fp_arena.apply_blocked_storage(sdfg, {"A": dtype})
    result = fp_arena.apply_blocked_storage(sdfg, {"A": dtype}, rescale=RescaleMode.EXPLICIT)
    a = np.ones(6)

    fp_arena.check_blocked_status(call(result, A=a))

    np.testing.assert_array_equal(a, [1, 1, 1, 1, 1, 0.5])


@pytest.mark.parametrize("mode", list(RescaleMode))
@pytest.mark.parametrize("blocked", ["A", "B", "AB"])
def test_a_copy_of_a_slice_decodes_and_encodes(blocked: str, mode: RescaleMode) -> None:
    sdfg = dace.SDFG(f"blocked_copy_{blocked}_{mode.value}")
    sdfg.add_symbol("N", dace.int64)
    for name in "AB":
        sdfg.add_array(name, [N], dace.float64)
    state = sdfg.add_state()
    state.add_nedge(state.add_read("A"), state.add_write("B"), dace.Memlet("A[2:N]", other_subset="1:N-1"))
    dtype = fp_arena.blocked_float(tile=(4, 1, 1))
    result = fp_arena.apply_blocked_storage(sdfg, {name: dtype for name in blocked}, rescale=mode)
    a = np.random.default_rng(1).uniform(-1, 1, GRID)
    b = np.ones(GRID)

    fp_arena.check_blocked_status(call(result, A=a.copy(), B=b, N=GRID))

    source = reference_decode(reference_encode(a, dtype.format)) if "A" in blocked else a
    expected = np.ones(GRID)
    expected[1:-1] = source[2:]
    if "B" in blocked:
        stored = reference_encode(np.ones(GRID), dtype.format)
        expected = reference_decode(STORES[mode](stored, (slice(1, -1),), source[2:]))
    np.testing.assert_array_equal(b, expected)


def program_with(problem: str) -> dace.SDFG:
    sdfg = update_program(1)
    if problem == "transient":
        sdfg.arrays["B"].transient = True
    elif problem == "control flow":
        sdfg.add_state_after(sdfg.start_block, "last")
        sdfg.edges()[0].data.assignments["first"] = "B[0]"
    elif problem == "reduction copy":
        state = sdfg.add_state_after(sdfg.start_block, "copy")
        state.add_nedge(state.add_read("B"), state.add_write("A"), dace.Memlet("A[0:N]", wcr="lambda a, b: a + b"))
    elif problem == "map range":
        state = sdfg.add_state_after(sdfg.start_block, "dynamic")
        entry, exit_node = state.add_map("dynamic", {"i": "0:last"})
        tasklet = state.add_tasklet("one", {}, {"_out"}, "_out = 1")
        entry.add_in_connector("last")
        state.add_edge(state.add_read("B"), None, entry, "last", dace.Memlet("B[0]"))
        state.add_edge(entry, None, tasklet, None, dace.Memlet())
        state.add_memlet_path(
            tasklet, exit_node, state.add_write("A"), src_conn="_out", memlet=dace.Memlet("A[i]")
        )
    return sdfg


@pytest.mark.parametrize("mode", list(RescaleMode))
@pytest.mark.parametrize(
    ("problem", "message"),
    [
        ("transient", "takes an array argument"),
        ("control flow", "control-flow read"),
        ("reduction copy", "direct copies"),
        ("map range", "range of a map"),
    ],
)
def test_an_unsupported_program_is_refused_and_unchanged(problem: str, message: str, mode: RescaleMode) -> None:
    sdfg = program_with(problem)
    before = json.dumps(sdfg.to_json(), sort_keys=True)
    with pytest.raises(fp_arena.BlockedLoweringError, match=message):
        fp_arena.apply_blocked_storage(sdfg, {"B": fp_arena.blocked_float()}, rescale=mode)
    assert json.dumps(sdfg.to_json(), sort_keys=True) == before


def test_a_wrong_name_or_tile_rank_is_refused() -> None:
    with pytest.raises(fp_arena.BlockedLoweringError, match="no arrays"):
        fp_arena.apply_blocked_storage(update_program(1), {"C": fp_arena.blocked_float()})
    with pytest.raises(fp_arena.BlockedLoweringError, match="'B'.*rank-1"):
        fp_arena.apply_blocked_storage(update_program(1), {"B": fp_arena.blocked_float(tile=(4, 4, 1))})


@pytest.mark.gpu
@pytest.mark.extended
@pytest.mark.skipif(not EXTENDED, reason="the GPU tile store needs dace-extended")
@pytest.mark.parametrize("mode", list(RescaleMode))
def test_gpu_heat3d_matches_the_cpu_bit_for_bit(mode: RescaleMode) -> None:
    dtype = fp_arena.blocked_float(tile=TILE)
    outputs = []
    for gpu in (False, True):
        sdfg = heat3d_kernel.to_sdfg(simplify=True)
        sdfg.name = f"blocked_arrays_{mode.value}_{'gpu' if gpu else 'cpu'}"
        result = fp_arena.apply_blocked_storage(sdfg, {"A": dtype, "B": dtype}, rescale=mode, gpu=gpu)
        if gpu:
            result.sdfg.apply_gpu_transformations()
        a, b = fields()
        fp_arena.check_blocked_status(call(result, A=a, B=b, N=GRID, TSTEPS=TSTEPS))
        outputs.append((a, b))
    np.testing.assert_array_equal(outputs[1][0], outputs[0][0])
    np.testing.assert_array_equal(outputs[1][1], outputs[0][1])
