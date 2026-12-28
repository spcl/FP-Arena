# Copyright 2026 ETH Zurich and the FP-Arena authors. All rights reserved.
"""Binding records, checked SoA lowering with tile-scoped stores, and whole-block rescaling."""

from __future__ import annotations

import copy
import json
import math
import re
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass
from enum import Enum
from typing import Any

import dace
import numpy as np
from dace import nodes, symbolic
from dace.sdfg import utils as sdfg_utils
from dace.sdfg.state import ConditionalBlock, ControlFlowBlock, LoopRegion
from dace.symbolic import pystr_to_symbolic

from fp_arena import flavour
from fp_arena.blocked import POLICIES, BlockedFormat
from fp_arena.blocked_nodes import (
    add_blocked_decode,
    add_blocked_encode,
    add_blocked_rescale,
    add_map_read,
    add_map_write,
    array_memlet,
    decode_code,
    expand_inline,
    lane_payload_code,
    lane_status_code,
    lane_geometry,
    logical_tile,
    magnitude_code,
    symbolic_dimensions_match,
    symbolic_expressions_match,
    tile_fit_lines,
    tiles_are_contiguous,
    unify_floor,
)
from fp_arena.dtypes import BlockedFloat, blocked_float
from fp_arena.transformations.boundary_states import add_entry_state, add_exit_states, add_state_ahead
from fp_arena.transformations.change_and_propagate_fp_types import (
    _add_fusion_barrier,
    _apply_connector_types,
)

#: The most threads a CUDA or HIP thread block holds.
GPU_BLOCK_THREADS = 1024
NATIVE_DTYPES = {"float32": dace.float32, "float64": dace.float64}
STATUS_NAMES = {
    1: "out_of_range",
    2: "non_finite",
    3: "invalid_scale",
}
METADATA_FIELDS = {
    "scales",
    "logical_shape",
    "block_grid",
    "tile",
    "rank",
    "data_dtype",
    "scale_dtype",
    "compute_dtype",
    "scale_policy",
    "source",
}


class RescaleMode(Enum):
    """When the scale of a tile changes."""

    #: Every map that writes a blocked array refits the scale of each tile it touches.
    ON_WRITE = "on_write"
    #: Writes keep the scale of their tile. Only the rescale steps that the user places change it.
    EXPLICIT = "explicit"


class BlockedLoweringError(ValueError):
    """An invalid binding, metadata record, or unsupported SDFG access."""


class BlockedStoreError(RuntimeError):
    """A checked generated-code encode or rescale failure."""

    def __init__(self, array: str, flat_index: int, code: int):
        self.array = array
        self.flat_index = flat_index
        self.code = code
        name = STATUS_NAMES.get(code, f"unknown_status_{code}")
        super().__init__(f"blocked store failed for {array!r} at flat index {flat_index}: {name} ({code})")


@dataclass(frozen=True)
class BlockedBinding:
    """The in-memory contract for one already tiled and split native SoA pair."""

    values: str
    scales: str
    source: str
    original_descriptor: dace.data.Data
    logical_shape: tuple[str, ...]
    block_grid: tuple[str, ...]
    tile: tuple[int, int, int] = (64, 1, 1)
    data_dtype: str = "int8"
    scale_dtype: str = "float64"
    compute_dtype: str = "float64"
    scale_policy: str = "linear"

    @property
    def dtype(self) -> BlockedFloat:
        """The blocked_float format of this pair."""
        return blocked_float(self.data_dtype, self.scale_dtype, self.tile, self.scale_policy, self.compute_dtype)


def record_dtype(record: Mapping[str, Any], policy: str) -> BlockedFloat:
    """The blocked_float format of a validated metadata record, with ``policy``."""
    return blocked_float(
        record["data_dtype"], record["scale_dtype"], tuple(record["tile"]), policy, record["compute_dtype"]
    )


@dataclass(frozen=True)
class LoweredBlockedArray:
    """Actual post-lowering names and the JSON-safe serialized binding."""

    source: str
    values: str
    scales: str
    status: str
    metadata: dict[str, Any]


@dataclass(frozen=True)
class BlockedLoweringResult:
    """A transformed deep copy and its bindings, keyed by logical source name."""

    sdfg: dace.SDFG
    arrays: dict[str, LoweredBlockedArray]


@dataclass(frozen=True)
class BlockedRescaleResult:
    """A transformed deep copy and the checked status of one rescale operation."""

    sdfg: dace.SDFG
    values: str
    scales: str
    status: str
    metadata: dict[str, Any]


@dataclass
class AccessPlan:
    kind: str
    binding: BlockedBinding
    state: dace.SDFGState
    edge: Any
    tasklet: nodes.Tasklet
    entry: nodes.MapEntry | None
    exit_node: nodes.MapExit | None
    coordinates: tuple[str, ...]


def validate_metadata_record(
    record: Mapping[str, Any], values_name: str | None = None
) -> dict[str, Any]:
    """Validate and deep-copy one JSON-safe values/scales metadata record."""
    if not isinstance(record, Mapping) or set(record) != METADATA_FIELDS:
        raise BlockedLoweringError(f"blocked metadata fields must be exactly {sorted(METADATA_FIELDS)}")
    result = copy.deepcopy(dict(record))
    rank = result["rank"]
    if isinstance(rank, bool) or not isinstance(rank, int) or not 1 <= rank <= 3:
        raise BlockedLoweringError("blocked metadata rank must be 1..3")
    if values_name is not None and (not isinstance(values_name, str) or not values_name):
        raise BlockedLoweringError("blocked values metadata keys must be nonempty strings")
    for field in ("scales", "data_dtype", "scale_dtype", "compute_dtype", "scale_policy", "source"):
        if not isinstance(result[field], str) or not result[field]:
            raise BlockedLoweringError(f"blocked metadata {field} must be a nonempty string")
    for field in ("logical_shape", "block_grid"):
        if not isinstance(result[field], list) or len(result[field]) != rank:
            raise BlockedLoweringError(f"blocked metadata {field} must contain rank strings")
        if any(not isinstance(dimension, str) or not dimension for dimension in result[field]):
            raise BlockedLoweringError(f"blocked metadata {field} entries must be nonempty strings")
    if not isinstance(result["tile"], list):
        raise BlockedLoweringError("blocked metadata tile must be [X, Y, Z]")
    # BlockedFormat also takes NumPy's aliases of a dtype, which a record must not hold
    if result["data_dtype"] != "int8":
        raise BlockedLoweringError("blocked metadata currently supports only int8 data")
    if result["scale_dtype"] not in NATIVE_DTYPES or result["compute_dtype"] not in NATIVE_DTYPES:
        raise BlockedLoweringError("blocked metadata scale/compute dtypes must be float32 or float64")
    try:
        tile = BlockedFormat(
            result["data_dtype"], result["scale_dtype"], tuple(result["tile"]), result["scale_policy"]
        ).logical_tile(rank)
    except (TypeError, ValueError) as error:
        raise BlockedLoweringError(f"blocked metadata: {error}") from error
    for extent, tile_extent, grid in zip(result["logical_shape"], tile, result["block_grid"]):
        expected = pystr_to_symbolic(f"int_ceil({extent}, {tile_extent})")
        if not symbolic_expressions_match(grid, expected):
            raise BlockedLoweringError(f"blocked metadata block_grid {grid!r} is not ceil({extent}/{tile_extent})")
    try:
        json.dumps(result, allow_nan=False)
    except (TypeError, ValueError) as error:
        raise BlockedLoweringError("blocked metadata record must be JSON-safe") from error
    return result


def validate_values_scales_ownership(scales_by_values: Mapping[str, str]) -> None:
    values_names = set(scales_by_values)
    scales_names = set(scales_by_values.values())
    if len(scales_names) != len(scales_by_values) or values_names & scales_names:
        raise BlockedLoweringError("blocked values/scales names must have unique, disjoint ownership")


def validate_registered_descriptors(sdfg: dace.SDFG, values_name: str, record: Mapping[str, Any]) -> None:
    if values_name not in sdfg.arrays or record["scales"] not in sdfg.arrays:
        raise BlockedLoweringError("blocked metadata names must identify top-level descriptors")
    rank = record["rank"]
    values = sdfg.arrays[values_name]
    scales = sdfg.arrays[record["scales"]]
    if values.dtype != dace.int8 or scales.dtype != NATIVE_DTYPES[record["scale_dtype"]]:
        raise BlockedLoweringError("blocked metadata disagrees with values/scales descriptor dtypes")
    if not isinstance(values, dace.data.Array) or isinstance(values, dace.data.View):
        raise BlockedLoweringError("blocked values must be an ordinary array, not a view")
    expected_values = record["block_grid"] + list(logical_tile(record["tile"], rank))
    if not symbolic_dimensions_match(values.shape, expected_values):
        raise BlockedLoweringError("blocked metadata disagrees with packed values shape")
    if not symbolic_dimensions_match(scales.shape, record["block_grid"]):
        raise BlockedLoweringError("blocked metadata disagrees with scales shape")
    if record["source"] in sdfg.arrays:
        source = sdfg.arrays[record["source"]]
        if source.dtype != NATIVE_DTYPES[record["compute_dtype"]]:
            raise BlockedLoweringError("blocked metadata disagrees with logical source dtype")
        if not symbolic_dimensions_match(source.shape, record["logical_shape"]):
            raise BlockedLoweringError("blocked metadata disagrees with logical source shape")


def binding_record(binding: BlockedBinding) -> dict[str, Any]:
    return validate_metadata_record(
        {
            "scales": binding.scales,
            "logical_shape": list(binding.logical_shape),
            "block_grid": list(binding.block_grid),
            "tile": list(binding.tile),
            "rank": len(binding.logical_shape),
            "data_dtype": binding.data_dtype,
            "scale_dtype": binding.scale_dtype,
            "compute_dtype": binding.compute_dtype,
            "scale_policy": binding.scale_policy,
            "source": binding.source,
        },
        binding.values,
    )


def validate_binding(sdfg: dace.SDFG, binding: BlockedBinding) -> None:
    record = binding_record(binding)
    if len(binding.block_grid) != len(binding.logical_shape):
        raise BlockedLoweringError("blocked binding logical shape and block grid ranks differ")
    if len({binding.values, binding.scales, binding.source}) != 3:
        raise BlockedLoweringError("blocked values, scales, and preserved source names must be distinct")
    if binding.values not in sdfg.arrays or binding.scales not in sdfg.arrays:
        raise BlockedLoweringError("blocked binding values/scales descriptors are missing")
    if binding.source in sdfg.arrays:
        raise BlockedLoweringError("preserved native source name collides with an existing descriptor")
    values = sdfg.arrays[binding.values]
    scales = sdfg.arrays[binding.scales]
    compute = NATIVE_DTYPES[binding.compute_dtype]
    expected_values = record["block_grid"] + list(logical_tile(record["tile"], record["rank"]))
    if not symbolic_dimensions_match(values.shape, expected_values):
        raise BlockedLoweringError(f"packed values shape for {binding.values!r} disagrees with binding")
    if not symbolic_dimensions_match(scales.shape, record["block_grid"]):
        raise BlockedLoweringError(f"scales shape for {binding.scales!r} disagrees with binding")
    if values.dtype != compute or scales.dtype != NATIVE_DTYPES[binding.scale_dtype]:
        raise BlockedLoweringError("native working descriptors disagree with requested compute/scale dtypes")
    if not values.transient or not scales.transient:
        raise BlockedLoweringError("working values/scales must be transient arrays")
    if not isinstance(values, dace.data.Array) or isinstance(values, dace.data.View):
        raise BlockedLoweringError("working values must be an ordinary array, not a view")
    if not tiles_are_contiguous(values, record["rank"]):
        raise BlockedLoweringError(f"the tile dimensions of {binding.values!r} must be C-contiguous")
    original = binding.original_descriptor
    if not isinstance(original, dace.data.Array) or isinstance(original, dace.data.View):
        raise BlockedLoweringError("original descriptor must be an ordinary native array")
    if original.transient or original.dtype != compute:
        raise BlockedLoweringError("original descriptor must be a non-transient native-compute array")
    if not symbolic_dimensions_match(original.shape, record["logical_shape"]):
        raise BlockedLoweringError("original descriptor shape disagrees with binding")


def control_flow_strings(sdfg: dace.SDFG) -> Iterator[str]:
    for edge in sdfg.all_interstate_edges():
        yield str(edge.data.condition.as_string)
        for expression in edge.data.assignments.values():
            yield str(expression)
    for region in sdfg.all_control_flow_regions():
        if isinstance(region, LoopRegion):
            for statement in (region.loop_condition, region.init_statement, region.update_statement):
                if statement is not None:
                    yield statement.as_string
        elif isinstance(region, ConditionalBlock):
            for condition, _ in region.branches:
                if condition is not None:
                    yield condition.as_string


def validate_scalar_memlet(edge: Any, binding: BlockedBinding) -> tuple[str, ...]:
    data = edge.data
    if data is None or data.is_empty() or data.dynamic or data.wcr is not None or data.subset is None:
        raise BlockedLoweringError("blocked accesses must be static, non-WCR scalar memlets")
    rank = len(binding.logical_shape)
    if data.subset.num_elements() != 1 or len(data.subset) != 2 * rank:
        raise BlockedLoweringError("blocked accesses must address every block and intra-tile axis exactly once")
    coordinates = []
    for begin, end, step in data.subset:
        if begin != end or step != 1:
            raise BlockedLoweringError("blocked range/slice accesses are not supported")
        coordinates.append(str(begin))
    return tuple(coordinates)


def check_view_aliases(sdfg: dace.SDFG, bindings: Mapping[str, BlockedBinding]) -> None:
    selected = set(bindings) | {binding.scales for binding in bindings.values()}
    for state in sdfg.states():
        for access in state.data_nodes():
            if access.data not in sdfg.arrays or not isinstance(sdfg.arrays[access.data], dace.data.View):
                continue
            target = sdfg_utils.get_view_node(state, access)
            if target is not None and target.data in selected:
                raise BlockedLoweringError(f"view {access.data!r} aliases blocked array {target.data!r}")



def check_control_flow(sdfg: dace.SDFG, names: Iterable[str]) -> None:
    for name in names:
        for expression in control_flow_strings(sdfg):
            if re.search(rf"\b{re.escape(name)}\b", expression):
                raise BlockedLoweringError(f"control-flow read of blocked array {name!r} requires an explicit decode")


def collect_access_plans(
    sdfg: dace.SDFG,
    bindings: Mapping[str, BlockedBinding],
    rescale: RescaleMode,
) -> list[AccessPlan]:
    check_view_aliases(sdfg, bindings)
    scales_names = {binding.scales for binding in bindings.values()}
    selected = scales_names | set(bindings)
    check_control_flow(sdfg, bindings)
    plans = []
    for state in sdfg.states():
        scopes = state.scope_dict()
        for edge in state.edges():
            data = edge.data
            if data is None or data.is_empty() or data.data is None:
                continue
            # A copy may name its other end, on one edge or across a map
            path = state.memlet_path(edge)
            for end in (path[0].src, path[-1].dst):
                if isinstance(end, nodes.AccessNode) and end.data in selected and end.data != data.data:
                    raise BlockedLoweringError(f"direct copies of blocked array {end.data!r} are not supported")
            binding = bindings.get(data.data)
            if binding is None:
                if data.data in scales_names:
                    raise BlockedLoweringError(f"pre-existing access to reserved scales array {data.data!r}")
                continue
            if data.wcr is not None or isinstance(edge.src, nodes.NestedSDFG) or isinstance(edge.dst, nodes.NestedSDFG):
                raise BlockedLoweringError("WCR and nested-SDFG blocked accesses are not supported")
            if isinstance(edge.src, nodes.LibraryNode) or isinstance(edge.dst, nodes.LibraryNode):
                raise BlockedLoweringError("library-node blocked accesses are not supported")
            if isinstance(edge.src, nodes.AccessNode) and isinstance(edge.dst, nodes.AccessNode):
                raise BlockedLoweringError("direct copies/views of blocked values are not supported")
            if isinstance(edge.src, nodes.AccessNode) and isinstance(edge.dst, nodes.MapEntry):
                if not edge.dst_conn.startswith("IN_"):
                    raise BlockedLoweringError(f"blocked array {data.data!r} cannot give the range of a map")
                continue
            if isinstance(edge.src, nodes.MapExit) and isinstance(edge.dst, nodes.AccessNode):
                continue
            if isinstance(edge.dst, nodes.Tasklet) and isinstance(edge.src, (nodes.MapEntry, nodes.AccessNode)):
                coordinates = validate_scalar_memlet(edge, binding)
                if isinstance(edge.dst.in_connectors.get(edge.dst_conn), dace.dtypes.pointer):
                    raise BlockedLoweringError("pointer/bulk blocked tasklet inputs are not supported")
                entry = scopes[edge.dst]
                if entry is not None and (scopes[entry] is not None or edge.src is not entry):
                    raise BlockedLoweringError("blocked read must cross one top-level arithmetic map entry")
                if entry is None and not isinstance(edge.src, nodes.AccessNode):
                    raise BlockedLoweringError("unscoped blocked read has an invalid source")
                plans.append(AccessPlan("read", binding, state, edge, edge.dst, entry, None, coordinates))
                continue
            if isinstance(edge.src, nodes.Tasklet) and isinstance(edge.dst, (nodes.MapExit, nodes.AccessNode)):
                coordinates = validate_scalar_memlet(edge, binding)
                if isinstance(edge.src.out_connectors.get(edge.src_conn), dace.dtypes.pointer):
                    raise BlockedLoweringError("pointer/bulk blocked tasklet outputs are not supported")
                entry = scopes[edge.src]
                if entry is None and rescale is RescaleMode.ON_WRITE:
                    raise BlockedLoweringError(
                        f"blocked store to {data.data!r} outside a map: a store owns whole tiles, write it in a map"
                    )
                mapped_exit = None if entry is None else state.exit_node(entry)
                if entry is not None and (scopes[entry] is not None or edge.dst is not mapped_exit):
                    raise BlockedLoweringError("blocked write must cross one top-level arithmetic map exit")
                plans.append(AccessPlan("write", binding, state, edge, edge.src, entry, mapped_exit, coordinates))
                continue
            raise BlockedLoweringError(f"unsupported blocked access {edge.src} -> {edge.dst}")
    check_writers(plans)
    if rescale is RescaleMode.ON_WRITE:
        check_store_groups(plans)
    return plans


def check_writers(plans: list[AccessPlan]) -> None:
    """Refuse two maps of one state that write the same blocked array."""
    writers: dict[tuple[dace.SDFGState, str], nodes.MapEntry | None] = {}
    for plan in plans:
        if plan.kind == "write" and writers.setdefault((plan.state, plan.binding.values), plan.entry) is not plan.entry:
            raise BlockedLoweringError(
                f"multiple maps writing blocked array {plan.binding.values!r} in state {plan.state.label!r} "
                "are not supported"
            )


def check_store_groups(plans: list[AccessPlan]) -> None:
    """Refuse stores the tile-scoped lowering cannot own: a map that writes one array twice, or reads the stored
    array at another cell (another tile may already be re-encoded while it is read)."""
    for write in plans:
        if write.kind != "write":
            continue
        assert write.entry is not None  # Guaranteed by collect_access_plans.
        label, values = write.entry.map.label, write.binding.values
        for other in plans:
            if other is write or other.entry is not write.entry or other.binding.values != values:
                continue
            if other.kind == "write":
                raise BlockedLoweringError(f"map {label!r} writes blocked array {values!r} more than once")
            if other.coordinates != write.coordinates:
                raise BlockedLoweringError(
                    f"map {label!r} reads blocked array {values!r} at another cell than it stores: another tile "
                    "may already be re-encoded while it is read; read from a different array"
                )
        store_parameters(write)


def store_parameters(plan: AccessPlan) -> tuple[tuple[str, Any], ...]:
    """The map parameter ``p`` and constant offset ``c`` of each dimension of a store:
    ``V[int_floor(p + c, T), (p + c) % T]``."""
    assert plan.entry is not None  # Guaranteed by collect_access_plans.
    rank = len(plan.binding.logical_shape)
    params = plan.entry.map.params
    found: list[tuple[str, Any]] = []
    for dimension, extent in enumerate(logical_tile(plan.binding.tile, rank)):
        block, lane = plan.coordinates[dimension], plan.coordinates[rank + dimension]
        floor = unify_floor(block)
        cell = floor.args[0] if floor.func == symbolic.int_floor and floor.args[1] == extent else floor
        used = [name for name in params if pystr_to_symbolic(name) in cell.free_symbols]
        if len(used) != 1:
            break
        offset = cell - pystr_to_symbolic(used[0])
        if any(pystr_to_symbolic(name) in offset.free_symbols for name in params):
            break
        lanes = [f"({cell}) % {extent}", *(["0"] if extent == 1 else [])]
        if not symbolic_expressions_match(block, f"int_floor({cell}, {extent})") or not any(
            symbolic_expressions_match(lane, expected) for expected in lanes
        ):
            break
        found.append((used[0], offset))
    if len(found) != rank or sorted(name for name, _ in found) != sorted(params):
        raise BlockedLoweringError(
            f"map {plan.entry.map.label!r} must store {plan.binding.values!r} at its own parameters plus constant "
            "offsets, one per dimension: V[int_floor(p + c, T), ..., (p + c) % T, ...]"
        )
    for name in params:
        if plan.entry.map.range[params.index(name)][2] != 1:
            raise BlockedLoweringError(f"map {plan.entry.map.label!r} must have unit steps to store blocked arrays")
    return tuple(found)


def rewrite_read(sdfg: dace.SDFG, plan: AccessPlan, index: int) -> None:
    state, edge, binding = plan.state, plan.edge, plan.binding
    dtype = binding.dtype
    compute_type = dtype.compute_typeclass
    scale_type = dtype.scale_typeclass
    codec = state.add_tasklet(
        f"blocked_decode_{binding.values}_{index}",
        {"_data": dace.int8, "_scale": scale_type},
        {"_decoded": compute_type},
        decode_code(dtype),
        language=dace.Language.CPP,
    )
    source, source_connector = edge.src, edge.src_conn
    destination_connector = edge.dst_conn
    original_memlet = dace.Memlet.from_memlet(edge.data)
    state.remove_edge(edge)
    state.add_edge(source, source_connector, codec, "_data", original_memlet)
    rank = len(binding.logical_shape)
    scale_expression = f"{binding.scales}[{', '.join(plan.coordinates[:rank])}]"
    add_map_read(sdfg, state, plan.entry, binding.scales, scale_expression, codec, "_scale")
    temporary_name, _ = sdfg.add_scalar(
        f"blocked_decoded_{binding.values}_{index}", compute_type, transient=True, find_new_name=True
    )
    temporary = state.add_access(temporary_name)
    state.add_edge(codec, "_decoded", temporary, None, dace.Memlet(data=temporary_name))
    state.add_edge(temporary, None, plan.tasklet, destination_connector, dace.Memlet(data=temporary_name))
    plan.tasklet.in_connectors[destination_connector] = compute_type


def rewrite_write(sdfg: dace.SDFG, plan: AccessPlan, status: str, index: int) -> None:
    """Encode the stored element with the scale its tile already has. A refused element keeps its old payload, and
    the first status of an element stays."""
    state, edge, binding = plan.state, plan.edge, plan.binding
    dtype = binding.dtype
    compute = dtype.compute_ctype
    codec = state.add_tasklet(
        f"blocked_encode_{binding.values}_{index}",
        {"codec_value": dtype.compute_typeclass, "codec_scale": dtype.scale_typeclass, "codec_old_data": dace.int8,
         "codec_old_status": dace.int32},
        {"codec_data": dace.int8, "codec_status": dace.int32},
        f"const std::int32_t fp_code = "
        f"static_cast<std::int32_t>(fp_arena::blocked::encode_status<{compute}>(codec_value, codec_scale));\n"
        "codec_status = codec_old_status != 0 ? codec_old_status : fp_code;\n"
        f"codec_data = fp_code == 0 ? fp_arena::blocked::encode_value<{compute}>(codec_value, codec_scale)"
        " : codec_old_data;",
        language=dace.Language.CPP,
    )
    value, _ = sdfg.add_scalar(
        f"blocked_stored_{binding.values}_{index}", dtype.compute_typeclass, transient=True, find_new_name=True
    )
    access = state.add_access(value)
    state.remove_edge(edge)
    state.add_edge(plan.tasklet, edge.src_conn, access, None, dace.Memlet(data=value))
    state.add_edge(access, None, codec, "codec_value", dace.Memlet(data=value))
    plan.tasklet.out_connectors[edge.src_conn] = dtype.compute_typeclass
    state.add_edge(codec, "codec_data", edge.dst, edge.dst_conn, edge.data)
    cell = ", ".join(plan.coordinates)
    block = ", ".join(plan.coordinates[: len(binding.logical_shape)])
    add_map_read(sdfg, state, plan.entry, binding.scales, f"{binding.scales}[{block}]", codec, "codec_scale")
    add_map_read(sdfg, state, plan.entry, binding.values, f"{binding.values}[{cell}]", codec, "codec_old_data")
    add_map_read(sdfg, state, plan.entry, status, f"{status}[{cell}]", codec, "codec_old_status")
    add_map_write(sdfg, state, plan.exit_node, status, f"{status}[{cell}]", codec, "codec_status")


@dataclass(frozen=True)
class TileScope:
    """The outer map over the output tiles of one store, with its tile and lane parameters.

    ``covered`` is the C++ condition that the map writes the logical cell of the current lane. With ``gpu`` the
    tile map is a kernel, every lane map a thread block and the tile buffers shared memory.
    """

    state: dace.SDFGState
    entry: nodes.MapEntry
    exit_node: nodes.MapExit
    tiles: tuple[str, ...]
    lanes: tuple[str, ...]
    tile: tuple[int, ...]
    covered: str
    gpu: bool

    def lane_map(self, label: str) -> tuple[nodes.MapEntry, nodes.MapExit]:
        """A map over the lanes of one tile; it becomes the thread-block map on a GPU."""
        schedule = dace.ScheduleType.GPU_ThreadBlock if self.gpu else dace.ScheduleType.Default
        ranges = {lane: f"0:{extent}" for lane, extent in zip(self.lanes, self.tile)}
        entry, exit_node = self.state.add_map(label, ranges, schedule=schedule)
        return entry, exit_node

    def once_map(self, label: str) -> tuple[nodes.MapEntry, nodes.MapExit]:
        """A map over the first lane only: per tile work that one thread of the block does on a GPU."""
        schedule = dace.ScheduleType.GPU_ThreadBlock if self.gpu else dace.ScheduleType.Default
        ranges = {f"fp_once_{dimension}": "0:1" for dimension in range(len(self.lanes))}
        entry, exit_node = self.state.add_map(label, ranges, schedule=schedule)
        return entry, exit_node

    def cell(self, name: str) -> str:
        return f"{name}[{', '.join([*self.tiles, *self.lanes])}]"

    def scale(self, name: str) -> str:
        return f"{name}[{', '.join(self.tiles)}]"

    def lane(self, name: str) -> str:
        return f"{name}[{', '.join(self.lanes)}]"


def wrap_in_tile_maps(
    sdfg: dace.SDFG,
    state: dace.SDFGState,
    entry: nodes.MapEntry,
    parameters: tuple[tuple[str, Any], ...],
    tile: tuple[int, ...],
    gpu: bool,
) -> tuple[TileScope, nodes.MapEntry, nodes.MapExit]:
    """Nest the map ``entry`` in an outer map over its output tiles and a map over the lanes of one tile.

    ``entry`` keeps its body and runs once per lane, at the logical cell of the lane clamped into its old range:
    lanes outside the range recompute a cell of the same tile and drop the result, so no lane reads outside the
    arrays. An empty range stays empty: no tile runs. Returns the tile scope and the lane map;
    the caller connects the lane-map exit.
    """
    rank = len(parameters)
    tiles = tuple(f"fp_tile_{dimension}" for dimension in range(rank))
    lanes = tuple(f"fp_lane_{dimension}" for dimension in range(rank))
    label = entry.map.label
    outer_ranges = {}
    covered = []
    for dimension, (parameter, offset) in enumerate(parameters):
        index = entry.map.params.index(parameter)
        begin, end, _ = entry.map.range[index]
        extent = tile[dimension]
        cell = f"{tiles[dimension]} * {extent} + {lanes[dimension]}"
        # One past the first tile when the range is empty, since a tile would run the body at a clamped cell
        first, last = begin + offset, end + offset
        start = f"int_floor({first}, {extent}) + Max(0, Min(1, ({begin}) - ({end})))"
        outer_ranges[tiles[dimension]] = f"{start}:int_floor({last}, {extent}) + 1"
        covered.append(f"{cell} >= {symbolic.symstr(first, cpp_mode=True)}")
        covered.append(f"{cell} <= {symbolic.symstr(last, cpp_mode=True)}")
        clamped = pystr_to_symbolic(f"Min(Max({cell} - ({offset}), {begin}), {end})")
        entry.map.range[index] = (clamped, clamped, 1)
    schedule = dace.ScheduleType.GPU_Device if gpu else entry.map.schedule
    entry.map.schedule = dace.ScheduleType.Sequential
    outer_entry, outer_exit = state.add_map(f"{label}_tiles", outer_ranges, schedule=schedule)
    scope = TileScope(state, outer_entry, outer_exit, tiles, lanes, tile, " && ".join(covered), gpu)
    lane_entry, lane_exit = scope.lane_map(f"{label}_lanes")
    for edge in list(state.in_edges(entry)):
        state.remove_edge(edge)
        if edge.data.is_empty():
            state.add_edge(edge.src, edge.src_conn, outer_entry, None, dace.Memlet())
            continue
        memlet = array_memlet(sdfg, edge.data.data)
        state.add_memlet_path(
            edge.src, outer_entry, lane_entry, entry, memlet=memlet, src_conn=edge.src_conn, dst_conn=edge.dst_conn
        )
    exit_node = state.exit_node(entry)
    for edge in list(state.out_edges(exit_node)):
        if edge.data.is_empty():
            state.remove_edge(edge)
            state.add_edge(outer_exit, None, edge.dst, edge.dst_conn, dace.Memlet())
        elif edge.data.wcr is not None:
            raise BlockedLoweringError(f"map {label!r} stores blocked arrays and has a WCR output, not supported")
    for node in (lane_entry, entry):
        if state.in_degree(node) == 0:
            state.add_edge(outer_entry if node is lane_entry else lane_entry, None, node, None, dace.Memlet())
    return scope, lane_entry, lane_exit


def route_outputs(sdfg: dace.SDFG, scope: TileScope, exit_node: nodes.MapExit, lane_exit: nodes.MapExit) -> None:
    """Route the remaining (native) outputs of the wrapped map out through the lane and tile maps."""
    state = scope.state
    for edge in list(state.out_edges(exit_node)):
        if isinstance(edge.dst, nodes.MapExit):
            continue
        state.remove_edge(edge)
        state.add_memlet_path(
            exit_node, lane_exit, scope.exit_node, edge.dst, memlet=array_memlet(sdfg, edge.data.data),
            src_conn=edge.src_conn, dst_conn=edge.dst_conn,
        )
    if state.out_degree(lane_exit) == 0:
        state.add_edge(lane_exit, None, scope.exit_node, None, dace.Memlet())


@dataclass(frozen=True)
class TileBuffers:
    """The local containers of one stored array in one tile: its values, maximum, fitted scale and fit status."""

    values: str
    maximum: str
    scale: str
    fit: str

    @staticmethod
    def add(sdfg: dace.SDFG, binding: BlockedBinding, scope: TileScope) -> TileBuffers:
        dtype = binding.dtype
        tile = scope.tile
        storage = dace.StorageType.GPU_Shared if scope.gpu else dace.StorageType.Default
        names = []
        for suffix, shape, typeclass in (
            ("tile", list(tile), dtype.compute_typeclass),
            ("tile_max", [1], dtype.compute_typeclass),
            ("tile_scale", [1], dtype.scale_typeclass),
            ("tile_fit", [1], dace.int32),
        ):
            name, _ = sdfg.add_array(
                f"{binding.values}_{suffix}", shape, typeclass, storage=storage, transient=True, find_new_name=True
            )
            names.append(name)
        return TileBuffers(*names)


def maximum_memlet(buffers: TileBuffers) -> dace.Memlet:
    return dace.Memlet(f"{buffers.maximum}[0]", wcr="lambda a, b: max(a, b)")


def add_tile_load(scope: TileScope, binding: BlockedBinding, buffers: TileBuffers) -> tuple[Any, Any]:
    """Zero the tile maximum, then one sweep: decode every lane of the old tile into the buffer, and add the
    magnitude of every lane the map does not write to the maximum (lanes it writes add their new value).

    Returns the access nodes of the loaded buffer and of the partial maximum.
    """
    state, dtype = scope.state, binding.dtype
    compute = dtype.compute_ctype
    initial = state.add_tasklet(f"{binding.values}_tile_maximum_init", {}, {"codec_maximum"}, "codec_maximum = 0")
    once_entry, once_exit = scope.once_map(f"{binding.values}_tile_maximum_init")
    state.add_memlet_path(scope.entry, once_entry, initial, memlet=dace.Memlet())
    zeroed = state.add_access(buffers.maximum)
    state.add_memlet_path(
        initial, once_exit, zeroed, memlet=dace.Memlet(f"{buffers.maximum}[0]"), src_conn="codec_maximum"
    )
    load_entry, load_exit = scope.lane_map(f"{binding.values}_tile_load")
    # The maximum is zeroed before any lane runs: on a GPU the load map ends with a block barrier
    state.add_edge(zeroed, None, load_entry, None, dace.Memlet())
    codec = state.add_tasklet(
        f"{binding.values}_tile_decode",
        {"codec_data": dace.int8, "codec_scale": dtype.scale_typeclass},
        {"codec_out": dtype.compute_typeclass, "codec_magnitude": dtype.compute_typeclass},
        f"codec_out = fp_arena::blocked::decode<{compute}>(codec_data, codec_scale);\n"
        f"codec_magnitude = ({scope.covered}) ? {compute}(0) : {magnitude_code(compute, 'codec_out')};",
        language=dace.Language.CPP,
    )
    for name, expression, connector in (
        (binding.values, scope.cell(binding.values), "codec_data"),
        (binding.scales, scope.scale(binding.scales), "codec_scale"),
    ):
        state.add_memlet_path(
            state.add_read(name), scope.entry, load_entry, codec, memlet=dace.Memlet(expression), dst_conn=connector
        )
    loaded = state.add_access(buffers.values)
    state.add_memlet_path(
        codec, load_exit, loaded, memlet=dace.Memlet(scope.lane(buffers.values)), src_conn="codec_out"
    )
    partial = state.add_access(buffers.maximum)
    state.add_memlet_path(codec, load_exit, partial, memlet=maximum_memlet(buffers), src_conn="codec_magnitude")
    return loaded, partial


def add_lane_store(
    sdfg: dace.SDFG,
    write: AccessPlan,
    scope: TileScope,
    lane_maps: tuple[nodes.MapEntry, nodes.MapExit],
    buffers: TileBuffers,
    loaded: Any,
) -> tuple[Any, Any, Any]:
    """Redirect the map's store of ``write`` into the tile buffer, adding its magnitude to the tile maximum.
    Every lane writes its own cell: the new value, or the ``loaded`` one where the map does not store.

    Returns the access nodes of the computed buffer, of the tile maximum and of the array the map stored into,
    which keeps the edges to everything that reads the new values.
    """
    state, binding, exit_node = write.state, write.binding, write.exit_node
    assert write.entry is not None and exit_node is not None  # Guaranteed by collect_access_plans.
    lane_entry, lane_exit = lane_maps
    compute = binding.dtype.compute_typeclass
    outer = next(iter(state.out_edges_by_connector(exit_node, f"OUT_{write.edge.dst_conn[3:]}")))
    state.remove_edge(outer)
    state.remove_edge(write.edge)
    exit_node.remove_in_connector(write.edge.dst_conn)
    exit_node.remove_out_connector(f"OUT_{write.edge.dst_conn[3:]}")
    value, _ = sdfg.add_scalar(f"{binding.values}_lane_value", compute, transient=True, find_new_name=True)
    value_access = state.add_access(value)
    state.add_edge(write.tasklet, write.edge.src_conn, value_access, None, dace.Memlet(data=value))
    write.tasklet.out_connectors[write.edge.src_conn] = compute
    store = state.add_tasklet(
        f"{binding.values}_lane_store",
        {"codec_value": compute, "codec_loaded": compute},
        {"codec_out": compute, "codec_magnitude": compute},
        f"codec_out = ({scope.covered}) ? codec_value : codec_loaded;\n"
        f"codec_magnitude = {magnitude_code(binding.dtype.compute_ctype, 'codec_value')};",
        language=dace.Language.CPP,
    )
    state.add_edge(value_access, None, store, "codec_value", dace.Memlet(data=value))
    own_cell = scope.lane(buffers.values)
    state.add_memlet_path(
        loaded, lane_entry, write.entry, store, memlet=dace.Memlet(own_cell), dst_conn="codec_loaded"
    )
    computed = state.add_access(buffers.values)
    state.add_memlet_path(store, exit_node, lane_exit, computed, memlet=dace.Memlet(own_cell), src_conn="codec_out")
    reduced = state.add_access(buffers.maximum)
    state.add_memlet_path(
        store, exit_node, lane_exit, reduced, memlet=maximum_memlet(buffers), src_conn="codec_magnitude"
    )
    return computed, reduced, outer.dst


def add_tile_fit(scope: TileScope, binding: BlockedBinding, buffers: TileBuffers, reduced: Any) -> tuple[Any, Any]:
    """Fit the tile's scale to its maximum, once per tile (:func:`tile_fit_lines`), and store it in the scales
    array, or the old scale of a refused tile (a scalar output, which spcl's dace writes back on every path).

    Returns the access nodes of the scale and the tile status.
    """
    state, dtype = scope.state, binding.dtype
    code = [
        *tile_fit_lines(dtype, "codec_maximum"),
        "codec_scale = fp_scale;",
        "codec_fit = fp_fit;",
        "codec_new_scale = fp_fit == 0 ? fp_scale : codec_old_scale;",
    ]
    codec = state.add_tasklet(
        f"{binding.values}_tile_fit",
        {"codec_maximum": dtype.compute_typeclass, "codec_old_scale": dtype.scale_typeclass},
        {"codec_scale": dtype.scale_typeclass, "codec_fit": dace.int32, "codec_new_scale": dtype.scale_typeclass},
        "\n".join(code),
        language=dace.Language.CPP,
    )
    once_entry, once_exit = scope.once_map(f"{binding.values}_tile_fit")
    state.add_memlet_path(
        reduced, once_entry, codec, memlet=dace.Memlet(f"{buffers.maximum}[0]"), dst_conn="codec_maximum"
    )
    state.add_memlet_path(
        state.add_read(binding.scales), scope.entry, once_entry, codec,
        memlet=dace.Memlet(scope.scale(binding.scales)), dst_conn="codec_old_scale",
    )
    state.add_memlet_path(
        codec, once_exit, scope.exit_node, state.add_write(binding.scales),
        memlet=dace.Memlet(scope.scale(binding.scales)), src_conn="codec_new_scale",
    )
    scale = state.add_access(buffers.scale)
    fit = state.add_access(buffers.fit)
    state.add_memlet_path(codec, once_exit, scale, memlet=dace.Memlet(f"{buffers.scale}[0]"), src_conn="codec_scale")
    state.add_memlet_path(codec, once_exit, fit, memlet=dace.Memlet(f"{buffers.fit}[0]"), src_conn="codec_fit")
    return scale, fit


def tile_encode_code(binding: BlockedBinding, scope: TileScope) -> str:
    """One lane of a tile store: encode once with the fitted scale, or keep the old payload if the tile fails."""
    _, _, valid = lane_geometry(binding.tile, binding.logical_shape, list(scope.tiles))
    return "\n".join(
        [
            f"const bool fp_valid = {valid};",
            f"const std::int32_t fp_code = {lane_status_code('codec_value', 'fp_valid', 'codec_fit')};",
            "codec_status = codec_old_status != 0 ? codec_old_status : fp_code;",
            "codec_data = codec_fit != 0 ? codec_old_data : "
            f"{lane_payload_code(binding.dtype, 'codec_value', 'fp_valid', 'codec_scale')};",
        ]
    )


def add_tile_encode(
    scope: TileScope,
    binding: BlockedBinding,
    buffers: TileBuffers,
    inputs: tuple[Any, Any, Any],
    destination: Any,
    status: str,
) -> None:
    """One sweep over the lanes: encode each lane once, write its payload into ``destination`` and its status."""
    state, dtype = scope.state, binding.dtype
    computed, scale, fit = inputs
    encode_entry, encode_exit = scope.lane_map(f"{binding.values}_tile_encode")
    codec = state.add_tasklet(
        f"{binding.values}_tile_encode",
        {"codec_value": dtype.compute_typeclass, "codec_scale": dtype.scale_typeclass, "codec_fit": dace.int32,
         "codec_old_data": dace.int8, "codec_old_status": dace.int32},
        {"codec_data": dace.int8, "codec_status": dace.int32},
        tile_encode_code(binding, scope),
        language=dace.Language.CPP,
    )
    for access, memlet, connector in (
        (computed, dace.Memlet(scope.lane(buffers.values)), "codec_value"),
        (scale, dace.Memlet(f"{buffers.scale}[0]"), "codec_scale"),
        (fit, dace.Memlet(f"{buffers.fit}[0]"), "codec_fit"),
    ):
        state.add_memlet_path(access, encode_entry, codec, memlet=memlet, dst_conn=connector)
    for name, connector in ((binding.values, "codec_old_data"), (status, "codec_old_status")):
        state.add_memlet_path(
            state.add_read(name), scope.entry, encode_entry, codec, memlet=dace.Memlet(scope.cell(name)),
            dst_conn=connector,
        )
    for access, name, connector in (
        (destination, binding.values, "codec_data"),
        (state.add_write(status), status, "codec_status"),
    ):
        state.add_memlet_path(
            codec, encode_exit, scope.exit_node, access, memlet=dace.Memlet(scope.cell(name)), src_conn=connector
        )


def lower_tile_store(sdfg: dace.SDFG, writes: list[AccessPlan], statuses: Mapping[str, str], gpu: bool) -> None:
    """Rewrite the map of ``writes`` into a tile-scoped store of every blocked array it writes.

    Per output tile and stored array: one sweep decodes the old tile into a local buffer, one runs the map body
    for the lanes the map covers (into the buffer); both add to the tile maximum. One fit per tile, then one
    sweep encodes every lane and writes payload, status and scale. One map over tiles holds the maps over lanes;
    on a GPU each tile is a thread block and each lane a thread.
    """
    first = writes[0]
    state, entry = first.state, first.entry
    assert entry is not None and first.exit_node is not None  # Guaranteed by collect_access_plans.
    tile = logical_tile(first.binding.tile, len(first.binding.logical_shape))
    parameters = store_parameters(first)
    for write in writes[1:]:
        if logical_tile(write.binding.tile, len(tile)) != tile or store_parameters(write) != parameters:
            raise BlockedLoweringError(
                f"map {entry.map.label!r} stores blocked arrays with different tiles or offsets"
            )
    read = {edge.data.data for edge in state.in_edges(entry) if not edge.data.is_empty()}
    written = {edge.data.data for edge in state.out_edges(first.exit_node) if not edge.data.is_empty()}
    native = sorted((read & written) - {write.binding.values for write in writes})
    if native:
        raise BlockedLoweringError(
            f"map {entry.map.label!r} stores blocked arrays and reads and writes {native}: lanes outside its range "
            "repeat cells of the range, which would apply an update twice"
        )
    if gpu and math.prod(tile) > GPU_BLOCK_THREADS:
        raise BlockedLoweringError(
            f"map {entry.map.label!r}: a tile of {math.prod(tile)} lanes does not fit a GPU thread block of "
            f"{GPU_BLOCK_THREADS} threads"
        )
    scope, lane_entry, lane_exit = wrap_in_tile_maps(sdfg, state, entry, parameters, tile, gpu)
    for write in writes:
        buffers = TileBuffers.add(sdfg, write.binding, scope)
        loaded, partial = add_tile_load(scope, write.binding, buffers)
        state.add_edge(partial, None, lane_entry, None, dace.Memlet())
        computed, reduced, destination = add_lane_store(
            sdfg, write, scope, (lane_entry, lane_exit), buffers, loaded
        )
        scale, fit = add_tile_fit(scope, write.binding, buffers, reduced)
        status = statuses[write.binding.values]
        add_tile_encode(scope, write.binding, buffers, (computed, scale, fit), destination, status)
    route_outputs(sdfg, scope, first.exit_node, lane_exit)


def add_output_decoder(sdfg: dace.SDFG, state: dace.SDFGState, binding: BlockedBinding) -> None:
    node = add_blocked_decode(
        state, binding.dtype, binding.values, binding.scales, binding.source, f"blocked_output_decode_{binding.source}"
    )
    expand_inline(sdfg, state, node)


def add_input_encoder(sdfg: dace.SDFG, state: dace.SDFGState, binding: BlockedBinding, status_name: str) -> None:
    node = add_blocked_encode(
        state,
        binding.dtype,
        binding.source,
        binding.values,
        binding.scales,
        status_name,
        f"blocked_input_encode_{binding.source}",
    )
    expand_inline(sdfg, state, node)



def lower_blocked_storage(
    sdfg: dace.SDFG,
    bindings: Mapping[str, BlockedBinding],
    *,
    preserve_interface: bool = True,
    rescale: RescaleMode = RescaleMode.ON_WRITE,
    gpu: bool = False,
) -> BlockedLoweringResult:
    """Lower split native SoA pairs: every read decodes in place, every write encodes.

    :param sdfg: Program whose values/scales pairs are already tiled and split by the caller.
    :param bindings: Values-name to in-memory binding records.
    :param preserve_interface: Recreate native logical arguments and convert at both boundaries.
    :param rescale: Whether a write refits the scale of its tile or keeps it (:class:`RescaleMode`).
    :param gpu: Schedule every tile store for a GPU (a kernel over tiles, a thread block per tile, a thread per
        lane, the tile in shared memory); offload the rest with ``apply_gpu_transformations`` afterwards. Needs
        dace-extended: spcl's ``apply_gpu_transformations`` makes the lane maps sequential, and the threads of a
        block would then share one tile buffer.
    :returns: A transformed deep copy; any exception leaves the caller's SDFG untouched.

    With ``RescaleMode.EXPLICIT`` every written element is encoded with the scale its tile has, in the original
    map, and a value too large for the scale is an ``out_of_range`` status. With ``RescaleMode.ON_WRITE``
    a map that writes a blocked array becomes a map over its output tiles holding maps over the lanes of one
    tile (:func:`lower_tile_store`): the tile is decoded into a local buffer, the map body writes the lanes it
    covers, and the tile is refitted and encoded once. The lowering encodes every preserved source at the
    start, so lanes a map does not write keep their values. Callers must reduce the returned status arrays
    with :func:`check_blocked_status` before using outputs.
    """
    if not preserve_interface:
        raise BlockedLoweringError("caller-supplied SoA interfaces are not implemented; use preserve_interface=True")
    if gpu and rescale is RescaleMode.ON_WRITE:
        flavour.extended_only("A GPU tile store (lower_blocked_storage(gpu=True))")
    normalized = dict(bindings)
    if not normalized or set(normalized) != {binding.values for binding in normalized.values()}:
        raise BlockedLoweringError("bindings must be nonempty and keyed by their exact values names")
    validate_values_scales_ownership({name: binding.scales for name, binding in normalized.items()})
    if len({binding.source for binding in normalized.values()}) != len(normalized):
        raise BlockedLoweringError("blocked bindings must have distinct preserved source names")
    working = copy.deepcopy(sdfg)
    for binding in normalized.values():
        validate_binding(working, binding)
    plans = collect_access_plans(working, normalized, rescale)
    written_values = {plan.binding.values for plan in plans if plan.kind == "write"}

    for binding in normalized.values():
        original = copy.deepcopy(binding.original_descriptor)
        original.transient = False
        working.add_datadesc(binding.source, original)

    statuses = {}
    for binding in normalized.values():
        status_name, _ = working.add_array(
            f"{binding.values}_blocked_status",
            working.arrays[binding.values].shape,
            dace.int32,
            transient=False,
            find_new_name=True,
        )
        statuses[binding.values] = status_name
        working.arrays[binding.values].dtype = dace.int8

    stores: dict[nodes.MapEntry, list[AccessPlan]] = {}
    for index, plan in enumerate(plans):
        if plan.kind == "read":
            rewrite_read(working, plan, index)
        elif rescale is RescaleMode.EXPLICIT:
            rewrite_write(working, plan, statuses[plan.binding.values], index)
        elif plan.entry is not None:
            stores.setdefault(plan.entry, []).append(plan)
    for writes in stores.values():
        lower_tile_store(working, writes, statuses, gpu)

    entry_state = add_entry_state(working, "blocked_encode_inputs")
    _add_fusion_barrier(entry_state)
    for binding in normalized.values():
        add_input_encoder(working, entry_state, binding, statuses[binding.values])

    outputs = [binding for binding in normalized.values() if binding.values in written_values]
    for exit_state in add_exit_states(working, "blocked_decode_outputs") if outputs else ():
        _add_fusion_barrier(exit_state)
        for binding in outputs:
            add_output_decoder(working, exit_state, binding)

    lowered = {}
    for binding in normalized.values():
        record = binding_record(binding)
        validate_registered_descriptors(working, binding.values, record)
        lowered[binding.source] = LoweredBlockedArray(
            binding.source, binding.values, binding.scales, statuses[binding.values], copy.deepcopy(record)
        )
    _apply_connector_types(working, {name: descriptor.dtype for name, descriptor in working.arrays.items()})
    working.validate()
    return BlockedLoweringResult(working, lowered)



def add_rescale_map(
    sdfg: dace.SDFG,
    state: dace.SDFGState,
    values_name: str,
    record: Mapping[str, Any],
    status_name: str,
    proposed_name: str | None,
    policy: str,
) -> None:
    node = add_blocked_rescale(
        state,
        record_dtype(record, policy),
        (values_name, record["scales"], status_name),
        record["logical_shape"],
        proposed_name,
        f"blocked_rescale_{values_name}",
    )
    expand_inline(sdfg, state, node)


def output_decode_states(sdfg: dace.SDFG, source: str) -> list[dace.SDFGState]:
    expected = f"blocked_output_decode_{source}"
    result = []
    for state in sdfg.states():
        if any(isinstance(node, nodes.Tasklet) and node.label == expected for node in state.nodes()):
            result.append(state)
    return result


def labelled_block(sdfg: dace.SDFG, label: str) -> ControlFlowBlock:
    """The only control-flow block of ``sdfg`` with this label: a state, a loop or a conditional."""
    found = [block for block in sdfg.all_control_flow_blocks() if block.label == label]
    if len(found) != 1:
        raise BlockedLoweringError(f"a rescale needs one block labelled {label!r}, the program has {len(found)}")
    return found[0]


def rescale_blocked_array(
    sdfg: dace.SDFG,
    array: LoweredBlockedArray,
    *,
    before: str | None = None,
    new_scales: str | None = None,
    scale_policy: str | None = None,
) -> BlockedRescaleResult:
    """Refit every tile to its current decoded values, or give it a proposed scale.

    :param sdfg: A program returned by :func:`lower_blocked_storage`.
    :param array: The lowered pair to rescale, from that program's :class:`BlockedLoweringResult`.
    :param before: Label of the state, loop or conditional to rescale ahead of, each time it runs. By default the
        rescale runs once, before the native output is decoded.
    :param new_scales: Optional existing descriptor with one proposed scale per block.
    :param scale_policy: Optional replacement for this operation and the returned binding record.
    :returns: A transformed deep copy, a new non-transient per-element status array, and the updated record.
    """
    working = copy.deepcopy(sdfg)
    values_name = array.values
    record = validate_metadata_record(array.metadata, values_name)
    validate_registered_descriptors(working, values_name, record)
    policy = record["scale_policy"] if scale_policy is None else scale_policy
    if policy not in POLICIES:
        raise BlockedLoweringError("rescale scale_policy must be linear or power_of_two")
    if new_scales is not None:
        if new_scales not in working.arrays:
            raise BlockedLoweringError("proposed scale descriptor is missing")
        proposed = working.arrays[new_scales]
        if proposed.dtype != NATIVE_DTYPES[record["scale_dtype"]] or not symbolic_dimensions_match(
            proposed.shape, record["block_grid"]
        ):
            raise BlockedLoweringError("proposed scales disagree with the registered block grid or scale dtype")
    destinations: list[ControlFlowBlock]
    if before is None:
        destinations = [*output_decode_states(working, record["source"])]
    else:
        destinations = [labelled_block(working, before)]
    if not destinations:
        raise BlockedLoweringError("whole-array rescale requires the preserved native output conversion state")
    status_name, _ = working.add_array(
        f"{values_name}_rescale_status",
        working.arrays[values_name].shape,
        dace.int32,
        transient=False,
        find_new_name=True,
    )
    for destination in destinations:
        rescale_state = add_state_ahead(destination, f"blocked_rescale_{values_name}")
        _add_fusion_barrier(rescale_state)
        add_rescale_map(working, rescale_state, values_name, record, status_name, new_scales, policy)
    updated = copy.deepcopy(record)
    updated["scale_policy"] = policy
    _apply_connector_types(working, {name: descriptor.dtype for name, descriptor in working.arrays.items()})
    working.validate()
    return BlockedRescaleResult(working, values_name, record["scales"], status_name, updated)


def check_blocked_status(statuses: Mapping[str, np.ndarray]) -> None:
    """Raise :class:`BlockedStoreError` on the first nonzero per-element status."""
    for name, values in statuses.items():
        array = np.asarray(values)
        if array.dtype != np.int32:
            raise TypeError(f"blocked status {name!r} must have dtype int32")
        failures = np.flatnonzero(array)
        if failures.size:
            flat_index = int(failures[0])
            raise BlockedStoreError(name, flat_index, int(array.flat[flat_index]))
