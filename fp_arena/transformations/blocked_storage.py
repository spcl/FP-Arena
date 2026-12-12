# Copyright 2026 ETH Zurich and the FP-Arena authors. All rights reserved.
"""JSON metadata, checked SoA lowering, and whole-block rescaling."""

from __future__ import annotations

import copy
import json
import re
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass
from itertools import product
from typing import Any

import dace
import numpy as np
from dace import memlet, nodes, symbolic
from dace.sdfg import utils as sdfg_utils
from dace.sdfg.state import ConditionalBlock, LoopRegion
from dace.symbolic import pystr_to_symbolic

from fp_arena.transformations.change_and_propagate_fp_types import (
    _add_fusion_barrier,
    _apply_connector_types,
    _connector_type,
    _states_in_order,
)

METADATA_VERSION = 1
POLICIES = ("linear", "power_of_two")
NATIVE_DTYPES = {"float32": dace.float32, "float64": dace.float64}
STATUS_NAMES = {
    1: "out_of_range",
    2: "non_finite",
    3: "invalid_scale",
    4: "invalid_shape",
    5: "invalid_index",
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

    @property
    def status_arrays(self) -> dict[str, str]:
        return {source: binding.status for source, binding in self.arrays.items()}


@dataclass(frozen=True)
class BlockedRescaleResult:
    """A transformed deep copy and the checked status of one rescale operation."""

    sdfg: dace.SDFG
    values: str
    scales: str
    status: str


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


def empty_metadata_namespace() -> dict[str, Any]:
    return {"version": METADATA_VERSION, "arrays": {}}


def metadata_namespace(sdfg: dace.SDFG, create: bool = False) -> dict[str, Any]:
    """Return the validated FP-Arena blocked metadata namespace."""
    root = sdfg.frontend_metadata.setdefault("fp_arena", {}) if create else sdfg.frontend_metadata.get("fp_arena", {})
    if not isinstance(root, dict):
        raise BlockedLoweringError("frontend_metadata['fp_arena'] must be a dictionary")
    if create:
        namespace = root.setdefault("blocked_fp", empty_metadata_namespace())
    else:
        namespace = root.get("blocked_fp")
    if namespace is None:
        return empty_metadata_namespace()
    if not isinstance(namespace, dict) or namespace.get("version") != METADATA_VERSION:
        raise BlockedLoweringError("unsupported or missing blocked metadata version")
    if not isinstance(namespace.get("arrays"), dict):
        raise BlockedLoweringError("blocked metadata arrays must be a dictionary")
    try:
        json.dumps(namespace, allow_nan=False)
    except (TypeError, ValueError) as error:
        raise BlockedLoweringError("blocked metadata must be JSON-safe") from error
    return namespace


def normalize_symbolic_expression(expression: Any) -> Any:
    """Normalize canonical DaCe floor spellings used by packed storage contracts."""
    expression = pystr_to_symbolic(str(expression)).replace(symbolic.__int_floor, symbolic.int_floor)

    def biased_floor_to_ceil(numerator: Any, factor: Any) -> Any:
        if factor.is_Integer and factor.is_positive:
            bias = factor - 1
            if numerator.is_Add and bias in numerator.args:
                return symbolic.int_ceil(numerator - bias, factor)
        return symbolic.int_floor(numerator, factor)

    return expression.replace(symbolic.int_floor, biased_floor_to_ceil)


def symbolic_expressions_match(left: Any, right: Any) -> bool:
    return symbolic.equal(normalize_symbolic_expression(left), normalize_symbolic_expression(right)) is True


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
    if not isinstance(result["tile"], list) or len(result["tile"]) != 3:
        raise BlockedLoweringError("blocked metadata tile must be [X, Y, Z]")
    if any(isinstance(extent, bool) or not isinstance(extent, int) for extent in result["tile"]):
        raise BlockedLoweringError("blocked metadata tile extents must be integers")
    x, y, z = result["tile"]
    rank_relative = (rank == 1 and (y != 1 or z != 1)) or (rank == 2 and z != 1)
    if not x >= y >= z > 0 or rank_relative:
        raise BlockedLoweringError("blocked metadata has invalid rank-relative tile extents")
    if result["data_dtype"] != "int8":
        raise BlockedLoweringError("blocked metadata currently supports only int8 data")
    if result["scale_dtype"] not in NATIVE_DTYPES or result["compute_dtype"] not in NATIVE_DTYPES:
        raise BlockedLoweringError("blocked metadata scale/compute dtypes must be float32 or float64")
    if result["scale_policy"] not in POLICIES:
        raise BlockedLoweringError("blocked metadata scale_policy must be linear or power_of_two")
    for extent, tile_extent, grid in zip(
        result["logical_shape"], logical_tile(result["tile"], rank), result["block_grid"]
    ):
        expected = pystr_to_symbolic(f"int_ceil({extent}, {tile_extent})")
        if not symbolic_expressions_match(grid, expected):
            raise BlockedLoweringError(f"blocked metadata block_grid {grid!r} is not ceil({extent}/{tile_extent})")
    try:
        json.dumps(result, allow_nan=False)
    except (TypeError, ValueError) as error:
        raise BlockedLoweringError("blocked metadata record must be JSON-safe") from error
    return result


def logical_tile(tile: Iterable[int], rank: int) -> tuple[int, ...]:
    return tuple(reversed(tuple(tile)))[3 - rank :]


def symbolic_ceil_grid(shape: Iterable[str], tile: Iterable[int], rank: int) -> tuple[str, ...]:
    return tuple(f"int_ceil({extent}, {extent_tile})" for extent, extent_tile in zip(shape, logical_tile(tile, rank)))


def symbolic_dimensions_match(actual: Iterable[Any], expected: Iterable[Any]) -> bool:
    actual_dimensions = tuple(actual)
    expected_dimensions = tuple(expected)
    return len(actual_dimensions) == len(expected_dimensions) and all(
        symbolic_expressions_match(left, right) for left, right in zip(actual_dimensions, expected_dimensions)
    )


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


def register_blocked_array(sdfg: dace.SDFG, values_name: str, record: Mapping[str, Any]) -> None:
    """Register one values/scales pair atomically after validating descriptors."""
    checked = validate_metadata_record(record, values_name)
    namespace = copy.deepcopy(metadata_namespace(sdfg))
    if values_name in namespace["arrays"]:
        raise BlockedLoweringError(f"blocked array {values_name!r} is already registered")
    validate_values_scales_ownership(
        {name: item["scales"] for name, item in namespace["arrays"].items()} | {values_name: checked["scales"]}
    )
    validate_registered_descriptors(sdfg, values_name, checked)
    namespace["arrays"][values_name] = checked
    root = sdfg.frontend_metadata.setdefault("fp_arena", {})
    if not isinstance(root, dict):
        raise BlockedLoweringError("frontend_metadata['fp_arena'] must be a dictionary")
    root["blocked_fp"] = namespace


def blocked_array_metadata(sdfg: dace.SDFG, values_name: str) -> dict[str, Any]:
    """Look up and validate one registered pair; scale names are never inferred."""
    namespace = metadata_namespace(sdfg)
    if values_name not in namespace["arrays"]:
        raise BlockedLoweringError(f"no blocked binding registered for {values_name!r}")
    validate_values_scales_ownership({name: item["scales"] for name, item in namespace["arrays"].items()})
    record = validate_metadata_record(namespace["arrays"][values_name], values_name)
    validate_registered_descriptors(sdfg, values_name, record)
    return record


def remove_blocked_array(sdfg: dace.SDFG, values_name: str) -> None:
    """Remove one registered pair without touching either data descriptor."""
    namespace = copy.deepcopy(metadata_namespace(sdfg))
    if values_name not in namespace["arrays"]:
        raise BlockedLoweringError(f"no blocked binding registered for {values_name!r}")
    del namespace["arrays"][values_name]
    sdfg.frontend_metadata["fp_arena"]["blocked_fp"] = namespace


def rename_blocked_array(sdfg: dace.SDFG, old_name: str, new_name: str) -> None:
    """Rename a metadata key after its values descriptor has been renamed."""
    namespace = metadata_namespace(sdfg)
    if old_name not in namespace["arrays"]:
        raise BlockedLoweringError(f"no blocked binding registered for {old_name!r}")
    record = validate_metadata_record(namespace["arrays"][old_name], old_name)
    if new_name not in sdfg.arrays or new_name in namespace["arrays"]:
        raise BlockedLoweringError("new blocked values name is missing or already registered")
    validate_registered_descriptors(sdfg, new_name, record)
    updated = copy.deepcopy(namespace)
    del updated["arrays"][old_name]
    updated["arrays"][new_name] = record
    validate_values_scales_ownership({name: item["scales"] for name, item in updated["arrays"].items()})
    sdfg.frontend_metadata["fp_arena"]["blocked_fp"] = updated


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
    for state in _states_in_order(sdfg):
        for access in state.data_nodes():
            if access.data not in sdfg.arrays or not isinstance(sdfg.arrays[access.data], dace.data.View):
                continue
            target = sdfg_utils.get_view_node(state, access)
            if target is not None and target.data in selected:
                raise BlockedLoweringError(f"view {access.data!r} aliases blocked array {target.data!r}")


def validate_write_mapping(plan: AccessPlan) -> None:
    """Prove each map iteration writes a distinct cell in the supported index subset."""
    if plan.entry is None:
        return
    rank = len(plan.binding.logical_shape)
    blocks = plan.coordinates[:rank]
    within = plan.coordinates[rank:]
    tile = logical_tile(plan.binding.tile, rank)
    for parameter in plan.entry.map.params:
        recovered = False
        symbol = pystr_to_symbolic(parameter)
        for dimension, extent in enumerate(tile):
            block = normalize_symbolic_expression(blocks[dimension])
            lane = normalize_symbolic_expression(within[dimension])
            candidates = [block] if extent == 1 else []
            if extent > 1:
                for expression in (block, lane):
                    if expression.func in (symbolic.int_floor, symbolic.CMod):
                        arguments = list(expression.args)
                        if arguments and arguments[-1] == extent:
                            candidates.append(arguments[0])
            for candidate in candidates:
                if candidate.free_symbols != {symbol}:
                    continue
                difference = pystr_to_symbolic(f"({candidate}) - ({parameter})")
                expected_block = pystr_to_symbolic(f"int_floor({candidate}, {extent})")
                expected_lane = pystr_to_symbolic(f"({candidate}) % {extent}")
                if symbol not in difference.free_symbols and symbolic_expressions_match(block, expected_block):
                    if symbolic_expressions_match(lane, expected_lane):
                        recovered = True
                if extent == 1 and symbolic_expressions_match(block, candidate) and symbolic_expressions_match(lane, 0):
                    recovered = True
            if symbolic_expressions_match(block, symbol) and lane.is_Integer and 0 <= int(lane) < extent:
                recovered = True
        if not recovered:
            raise BlockedLoweringError(
                f"blocked write mapping does not prove exclusive output for map parameter {parameter!r}"
            )


def collect_access_plans(
    sdfg: dace.SDFG,
    bindings: Mapping[str, BlockedBinding],
    tile_rescale_entry: nodes.MapEntry | None = None,
) -> list[AccessPlan]:
    check_view_aliases(sdfg, bindings)
    scales_names = {binding.scales for binding in bindings.values()}
    for name in bindings:
        for expression in control_flow_strings(sdfg):
            if re.search(rf"\b{re.escape(name)}\b", expression):
                raise BlockedLoweringError(f"control-flow read of blocked array {name!r} requires an explicit decode")
    plans = []
    for state in _states_in_order(sdfg):
        scopes = state.scope_dict()
        for edge in state.edges():
            data = edge.data
            if data is None or data.is_empty() or data.data is None:
                continue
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
                mapped_exit = state.exit_node(entry) if entry is not None else None
                if entry is not None and (scopes[entry] is not None or edge.dst is not mapped_exit):
                    raise BlockedLoweringError("blocked write must cross one top-level arithmetic map exit")
                if entry is None and not isinstance(edge.dst, nodes.AccessNode):
                    raise BlockedLoweringError("unscoped blocked write has an invalid destination")
                plan = AccessPlan("write", binding, state, edge, edge.src, entry, mapped_exit, coordinates)
                if tile_rescale_entry is None or entry is not tile_rescale_entry:
                    validate_write_mapping(plan)
                plans.append(plan)
                continue
            raise BlockedLoweringError(f"unsupported blocked access {edge.src} -> {edge.dst}")
    # Direct read-modify-write tasklets are legal: every input is decoded into a native
    # transient before the arithmetic tasklet, and its exclusive output is encoded afterwards.
    # WCR, aliasing output iterations, and multiple writers remain rejected below.
    writes: dict[tuple[Any, Any, str], list[AccessPlan]] = {}
    reads: dict[tuple[Any, Any, str], list[AccessPlan]] = {}
    write_scopes: dict[tuple[Any, str], set[int]] = {}
    for plan in plans:
        key = (plan.state, plan.entry, plan.binding.values)
        if plan.kind == "read":
            reads.setdefault(key, []).append(plan)
            continue
        writes.setdefault(key, []).append(plan)
        scope_key = (plan.state, plan.binding.values)
        write_scopes.setdefault(scope_key, set()).add(id(plan.entry))
    for (state, values), entries in write_scopes.items():
        if len(entries) > 1:
            raise BlockedLoweringError(
                f"multiple maps writing blocked array {values!r} in state {state.label!r} are not supported"
            )
    for key, output_writers in writes.items():
        state, entry, _ = key
        selected_for_rescale = tile_rescale_entry is not None and entry is tile_rescale_entry
        if len(output_writers) > 1 and not selected_for_rescale:
            raise BlockedLoweringError("multiple writers of one blocked array in a map/state are not supported")
        for write in output_writers:
            for read in reads.get(key, []):
                if selected_for_rescale:
                    rank = len(read.binding.logical_shape)
                    different_cells = read.coordinates[:rank] != write.coordinates[:rank]
                else:
                    different_cells = read.coordinates != write.coordinates
                if different_cells:
                    raise BlockedLoweringError(
                        "a blocked map may read and write the same array only within its exclusive output cell/tile"
                    )
    return plans


def outer_write_edge(plan: AccessPlan) -> Any:
    if plan.exit_node is None or not isinstance(plan.edge.dst, nodes.MapExit):
        raise BlockedLoweringError("map-output rescale requires writes through the selected map exit")
    inner = plan.edge.dst_conn
    expected = f"OUT_{inner[3:]}" if isinstance(inner, str) and inner.startswith("IN_") else None
    candidates = [
        edge
        for edge in plan.state.out_edges(plan.exit_node)
        if edge.data is not None
        and edge.data.data == plan.binding.values
        and (expected is None or edge.src_conn == expected)
    ]
    if len(candidates) != 1:
        raise BlockedLoweringError("map-output rescale requires one unambiguous outer memlet path per lane")
    return candidates[0]


def validate_map_output_groups(
    plans: list[AccessPlan], entry: nodes.MapEntry
) -> dict[str, list[AccessPlan]]:
    groups: dict[str, list[AccessPlan]] = {}
    for plan in plans:
        if plan.kind == "write" and plan.entry is entry:
            groups.setdefault(plan.binding.values, []).append(plan)
    if not groups:
        raise BlockedLoweringError("selected map has no marked blocked outputs")
    for values_name, output_plans in groups.items():
        binding = output_plans[0].binding
        state = output_plans[0].state
        if any(
            plan.binding.values == values_name and plan.state is state and plan.entry is not entry
            for plan in plans
        ):
            raise BlockedLoweringError(
                "map-output rescale forbids other accesses to a selected output in the same state"
            )
        rank = len(binding.logical_shape)
        tile = logical_tile(binding.tile, rank)
        if len(entry.map.params) != rank or len(entry.map.range) != rank:
            raise BlockedLoweringError("map-output rescale requires one block-grid parameter per logical dimension")
        for dimension, parameter in enumerate(entry.map.params):
            begin, end, step = entry.map.range[dimension]
            expected_end = pystr_to_symbolic(binding.block_grid[dimension]) - 1
            if begin != 0 or step != 1 or not symbolic_expressions_match(end, expected_end):
                raise BlockedLoweringError("map-output rescale requires exactly one iteration per output block")
            if any(plan.coordinates[dimension] != parameter for plan in output_plans):
                raise BlockedLoweringError("map-output rescale requires direct block-grid output coordinates")
        lanes = {}
        for plan in output_plans:
            outer_write_edge(plan)
            lane_parts: list[int] = []
            for coordinate, extent in zip(plan.coordinates[rank:], tile):
                try:
                    parsed = int(pystr_to_symbolic(coordinate))
                except (TypeError, ValueError) as error:
                    raise BlockedLoweringError("map-output rescale requires constant within-tile lanes") from error
                if not 0 <= parsed < extent:
                    raise BlockedLoweringError("map-output rescale lane lies outside the physical tile")
                lane_parts.append(parsed)
            lane = tuple(lane_parts)
            if lane in lanes:
                raise BlockedLoweringError("map-output rescale found duplicate writers of one physical lane")
            lanes[lane] = plan
        expected_lanes = set(product(*(range(extent) for extent in tile)))
        if set(lanes) != expected_lanes:
            raise BlockedLoweringError("map-output rescale requires every lane of every exclusive output tile")
        groups[values_name] = [lanes[lane] for lane in sorted(lanes)]
    return groups


def array_memlet(sdfg: dace.SDFG, name: str) -> dace.Memlet:
    return memlet.Memlet.from_array(name, sdfg.arrays[name])


def add_map_read(
    sdfg: dace.SDFG,
    state: dace.SDFGState,
    entry: nodes.MapEntry | None,
    name: str,
    scalar: str,
    destination: nodes.Tasklet,
    connector: str,
) -> None:
    access = state.add_read(name)
    if entry is None:
        state.add_edge(access, None, destination, connector, dace.Memlet(expr=scalar))
        return
    tag = f"fp_{connector}_{len(entry.in_connectors)}"
    entry.add_in_connector(f"IN_{tag}")
    entry.add_out_connector(f"OUT_{tag}")
    state.add_edge(access, None, entry, f"IN_{tag}", array_memlet(sdfg, name))
    state.add_edge(entry, f"OUT_{tag}", destination, connector, dace.Memlet(expr=scalar))


def add_map_write(
    sdfg: dace.SDFG,
    state: dace.SDFGState,
    exit_node: nodes.MapExit | None,
    name: str,
    expression: str,
    source: nodes.Tasklet,
    connector: str,
    dynamic: bool = False,
) -> None:
    access = state.add_write(name)
    if exit_node is None:
        state.add_edge(source, connector, access, None, dace.Memlet(expr=expression, dynamic=dynamic))
        return
    tag = f"fp_{connector}_{len(exit_node.in_connectors)}"
    exit_node.add_in_connector(f"IN_{tag}")
    exit_node.add_out_connector(f"OUT_{tag}")
    state.add_edge(source, connector, exit_node, f"IN_{tag}", dace.Memlet(expr=expression, dynamic=dynamic))
    state.add_edge(exit_node, f"OUT_{tag}", access, None, array_memlet(sdfg, name))


def codec_names(scale_dtype: str, compute_dtype: str, policy: str) -> tuple[str, str, str]:
    compute = "double" if compute_dtype == "float64" else "float"
    scale = "double" if scale_dtype == "float64" else "float"
    scale_policy = "power_of_two" if policy == "power_of_two" else "linear"
    return compute, scale, scale_policy


def rewrite_read(sdfg: dace.SDFG, plan: AccessPlan, index: int) -> None:
    state, edge, binding = plan.state, plan.edge, plan.binding
    compute, _, _ = codec_names(binding.scale_dtype, binding.compute_dtype, binding.scale_policy)
    compute_type = NATIVE_DTYPES[binding.compute_dtype]
    scale_type = NATIVE_DTYPES[binding.scale_dtype]
    codec = state.add_tasklet(
        f"blocked_decode_{binding.values}_{index}",
        {"_data": dace.int8, "_scale": scale_type},
        {"_out": compute_type},
        f"_out = fp_arena::blocked::decode<{compute}>(_data, _scale);",
        language=dace.Language.CPP,
    )
    codec.in_connectors.update({"_data": dace.int8, "_scale": scale_type})
    codec.out_connectors["_out"] = compute_type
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
    state.add_edge(codec, "_out", temporary, None, dace.Memlet(data=temporary_name))
    state.add_edge(temporary, None, plan.tasklet, destination_connector, dace.Memlet(data=temporary_name))
    plan.tasklet.in_connectors[destination_connector] = compute_type


def rewrite_write(sdfg: dace.SDFG, plan: AccessPlan, index: int, status_name: str) -> None:
    state, edge, binding = plan.state, plan.edge, plan.binding
    compute, _, _ = codec_names(binding.scale_dtype, binding.compute_dtype, binding.scale_policy)
    compute_type = NATIVE_DTYPES[binding.compute_dtype]
    scale_type = NATIVE_DTYPES[binding.scale_dtype]
    code = f"""
        auto fp_result = fp_arena::blocked::encode<{compute}>(_value, _scale);
        _status = _old_status;
        if (fp_result.code == fp_arena::blocked::status::ok) {{
            _data[0] = fp_result.value;
        }} else if (_status == 0) {{
            _status = static_cast<std::int32_t>(fp_result.code);
        }}
    """
    codec = state.add_tasklet(
        f"blocked_encode_{binding.values}_{index}",
        {"_value": compute_type, "_scale": scale_type, "_old_status": dace.int32},
        {"_data": dace.pointer(dace.int8), "_status": dace.int32},
        code,
        language=dace.Language.CPP,
    )
    codec.in_connectors.update({"_value": compute_type, "_scale": scale_type, "_old_status": dace.int32})
    codec.out_connectors.update({"_data": dace.pointer(dace.int8), "_status": dace.int32})
    destination, destination_connector = edge.dst, edge.dst_conn
    source_connector = edge.src_conn
    original_memlet = dace.Memlet.from_memlet(edge.data)
    original_memlet.dynamic = True
    state.remove_edge(edge)
    temporary_name, _ = sdfg.add_scalar(
        f"blocked_compute_{binding.values}_{index}", compute_type, transient=True, find_new_name=True
    )
    temporary = state.add_access(temporary_name)
    state.add_edge(plan.tasklet, source_connector, temporary, None, dace.Memlet(data=temporary_name))
    state.add_edge(temporary, None, codec, "_value", dace.Memlet(data=temporary_name))
    plan.tasklet.out_connectors[source_connector] = compute_type
    rank = len(binding.logical_shape)
    scale_expression = f"{binding.scales}[{', '.join(plan.coordinates[:rank])}]"
    add_map_read(sdfg, state, plan.entry, binding.scales, scale_expression, codec, "_scale")
    status_expression = f"{status_name}[{', '.join(plan.coordinates)}]"
    add_map_read(sdfg, state, plan.entry, status_name, status_expression, codec, "_old_status")
    new_edge = state.add_edge(codec, "_data", destination, destination_connector, original_memlet)
    if isinstance(destination, nodes.MapExit):
        destination.in_connectors[destination_connector] = _connector_type(
            destination, sdfg.arrays[binding.values], new_edge.data, dace.int8, output=False
        )
    add_map_write(sdfg, state, plan.exit_node, status_name, status_expression, codec, "_status")


def map_output_rescale_code(binding: BlockedBinding, blocks: list[str]) -> str:
    compute, scale, policy = codec_names(binding.scale_dtype, binding.compute_dtype, binding.scale_policy)
    rank = len(binding.logical_shape)
    volume = binding.tile[0] * binding.tile[1] * binding.tile[2]
    _, _, valid = lane_geometry(binding, blocks)
    native_values = ", ".join(f"_value_{index}" for index in range(volume))
    old_statuses = ", ".join(f"_old_status_{index}" for index in range(volume))
    lines = [
        f"const {compute} fp_native[{volume}] = {{{native_values}}};",
        f"const std::int32_t fp_prior[{volume}] = {{{old_statuses}}};",
        "bool fp_prior_ok = true;",
        f"for (std::size_t fp_offset = 0; fp_offset < {volume}; ++fp_offset) {{",
        "_status[fp_offset] = fp_prior[fp_offset];",
        "fp_prior_ok = fp_prior_ok && fp_prior[fp_offset] == 0;",
        "}",
        "if (fp_prior_ok) {",
        f"{compute} fp_max = 0;",
        f"for (std::size_t fp_offset = 0; fp_offset < {volume}; ++fp_offset) {{",
        *lane_declarations(rank, binding.tile),
        f"if ({valid}) {{",
        "if (!std::isfinite(fp_native[fp_offset])) {",
        "_status[fp_offset] = static_cast<std::int32_t>(fp_arena::blocked::status::non_finite);",
        "} else {",
        "fp_max = std::max(fp_max, std::abs(fp_native[fp_offset]));",
        "}",
        "}",
        "}",
        f"auto fp_fitted = fp_arena::blocked::fit_scale<{scale}, std::int8_t, "
        f"fp_arena::blocked::scale_policy::{policy}>(fp_max);",
        "if (fp_fitted.code != fp_arena::blocked::status::ok && _status[0] == 0) {",
        "_status[0] = static_cast<std::int32_t>(fp_fitted.code);",
        "}",
        f"for (std::size_t fp_offset = 0; fp_offset < {volume}; ++fp_offset) {{",
        *lane_declarations(rank, binding.tile),
        f"if ({valid} && _status[fp_offset] == 0) {{",
        f"auto fp_result = fp_arena::blocked::encode<{compute}>(fp_native[fp_offset], fp_fitted.value);",
        "if (fp_result.code != fp_arena::blocked::status::ok) {",
        "_status[fp_offset] = static_cast<std::int32_t>(fp_result.code);",
        "}",
        "}",
        "}",
        "bool fp_ok = true;",
        f"for (std::size_t fp_offset = 0; fp_offset < {volume}; ++fp_offset) {{",
        "fp_ok = fp_ok && _status[fp_offset] == 0;",
        "}",
        "if (fp_ok) {",
        f"for (std::size_t fp_offset = 0; fp_offset < {volume}; ++fp_offset) {{",
        *lane_declarations(rank, binding.tile),
        f"if ({valid}) {{",
        "_values[fp_offset] = fp_arena::blocked::encode<"
        f"{compute}>(fp_native[fp_offset], fp_fitted.value).value;",
        "} else {",
        "_values[fp_offset] = 0;",
        "}",
        "}",
        "_scale = fp_fitted.value;",
        "}",
        "}",
    ]
    return "\n".join(lines)


def rewrite_map_output_group(
    sdfg: dace.SDFG,
    output_plans: list[AccessPlan],
    status_name: str,
) -> None:
    first = output_plans[0]
    state, entry, binding = first.state, first.entry, first.binding
    assert entry is not None  # Guaranteed by validate_map_output_groups.
    rank = len(binding.logical_shape)
    tile = logical_tile(binding.tile, rank)
    volume = binding.tile[0] * binding.tile[1] * binding.tile[2]
    blocks = list(entry.map.params)
    compute_type = NATIVE_DTYPES[binding.compute_dtype]
    inputs = {f"_value_{index}": compute_type for index in range(volume)}
    inputs.update({f"_old_status_{index}": dace.int32 for index in range(volume)})
    codec = state.add_tasklet(
        f"blocked_rescale_output_{binding.values}",
        inputs,
        {
            "_values": dace.pointer(dace.int8),
            "_scale": NATIVE_DTYPES[binding.scale_dtype],
            "_status": dace.pointer(dace.int32),
        },
        map_output_rescale_code(binding, blocks),
        language=dace.Language.CPP,
    )
    for index, plan in enumerate(output_plans):
        assert plan.exit_node is not None  # Guaranteed by outer_write_edge.
        edge = plan.edge
        outer = outer_write_edge(plan)
        outer_access = outer.dst
        source_connector = edge.src_conn
        inner_connector = edge.dst_conn
        outer_connector = outer.src_conn
        state.remove_edge(edge)
        state.remove_edge(outer)
        plan.exit_node.remove_in_connector(inner_connector)
        plan.exit_node.remove_out_connector(outer_connector)
        if isinstance(outer_access, nodes.AccessNode) and state.degree(outer_access) == 0:
            state.remove_node(outer_access)
        temporary_name, _ = sdfg.add_scalar(
            f"blocked_rescale_native_{binding.values}_{index}", compute_type, transient=True, find_new_name=True
        )
        temporary = state.add_access(temporary_name)
        state.add_edge(plan.tasklet, source_connector, temporary, None, dace.Memlet(data=temporary_name))
        state.add_edge(temporary, None, codec, f"_value_{index}", dace.Memlet(data=temporary_name))
        plan.tasklet.out_connectors[source_connector] = compute_type
        status_expression = f"{status_name}[{', '.join(plan.coordinates)}]"
        add_map_read(sdfg, state, entry, status_name, status_expression, codec, f"_old_status_{index}")
    suffix = ", ".join(f"0:{extent}" for extent in tile)
    values_expression = f"{binding.values}[{', '.join(blocks)}, {suffix}]"
    scale_expression = f"{binding.scales}[{', '.join(blocks)}]"
    status_expression = f"{status_name}[{', '.join(blocks)}, {suffix}]"
    exit_node = state.exit_node(entry)
    add_map_write(sdfg, state, exit_node, binding.values, values_expression, codec, "_values")
    add_map_write(sdfg, state, exit_node, binding.scales, scale_expression, codec, "_scale")
    add_map_write(sdfg, state, exit_node, status_name, status_expression, codec, "_status")


def refresh_boundaries(sdfg: dace.SDFG, bindings: Mapping[str, BlockedBinding]) -> None:
    for state in _states_in_order(sdfg):
        for edge in state.edges():
            if edge.data is None or edge.data.data not in bindings:
                continue
            dtype = sdfg.arrays[edge.data.data].dtype
            if isinstance(edge.dst, (nodes.MapEntry, nodes.Tasklet)) and edge.dst_conn in edge.dst.in_connectors:
                edge.dst.in_connectors[edge.dst_conn] = _connector_type(
                    edge.dst, sdfg.arrays[edge.data.data], edge.data, dtype, output=False
                )
            if isinstance(edge.src, (nodes.MapExit, nodes.Tasklet)) and edge.src_conn in edge.src.out_connectors:
                edge.src.out_connectors[edge.src_conn] = _connector_type(
                    edge.src, sdfg.arrays[edge.data.data], edge.data, dtype, output=True
                )


def native_flat_index(logical_shape: tuple[str, ...], parameters: list[str]) -> str:
    terms = []
    for dimension, parameter in enumerate(parameters):
        factors = [f"({extent})" for extent in logical_shape[dimension + 1 :]]
        terms.append("*".join([f"({parameter})", *factors]) if factors else f"({parameter})")
    return " + ".join(terms)


def physical_indices(binding: BlockedBinding, parameters: list[str]) -> tuple[list[str], list[str]]:
    tile = logical_tile(binding.tile, len(parameters))
    blocks = [f"int_floor({parameter}, {extent})" for parameter, extent in zip(parameters, tile)]
    within = [f"({parameter}) % {extent}" for parameter, extent in zip(parameters, tile)]
    return blocks, within


def lane_declarations(rank: int, tile: tuple[int, int, int]) -> list[str]:
    x, y, _ = tile
    lines = [f"const std::int64_t fp_lane_{rank - 1} = fp_offset % {x};"]
    if rank >= 2:
        lines.append(f"const std::int64_t fp_lane_{rank - 2} = (fp_offset / {x}) % {y};")
    if rank == 3:
        lines.append(f"const std::int64_t fp_lane_0 = fp_offset / {x * y};")
    return lines


def lane_geometry(binding: BlockedBinding, blocks: list[str]) -> tuple[list[str], list[str], str]:
    rank = len(blocks)
    tile = logical_tile(binding.tile, rank)
    lanes = [f"fp_lane_{dimension}" for dimension in range(rank)]
    logical = [f"({blocks[dimension]} * {tile[dimension]} + {lanes[dimension]})" for dimension in range(rank)]
    valid = " && ".join(f"{logical[dimension]} < {binding.logical_shape[dimension]}" for dimension in range(rank))
    return lanes, logical, valid


def add_output_decoder(sdfg: dace.SDFG, state: dace.SDFGState, binding: BlockedBinding) -> None:
    rank = len(binding.logical_shape)
    parameters = [f"fp_out_{dimension}" for dimension in range(rank)]
    ranges = {parameter: f"0:{extent}" for parameter, extent in zip(parameters, binding.logical_shape)}
    blocks, within = physical_indices(binding, parameters)
    value_expression = f"{binding.values}[{', '.join(blocks + within)}]"
    scale_expression = f"{binding.scales}[{', '.join(blocks)}]"
    output_expression = f"{binding.source}[{', '.join(parameters)}]"
    compute, _, _ = codec_names(binding.scale_dtype, binding.compute_dtype, binding.scale_policy)
    compute_type = NATIVE_DTYPES[binding.compute_dtype]
    entry, exit_node = state.add_map(f"blocked_decode_map_{binding.source}", ranges)
    codec = state.add_tasklet(
        f"blocked_output_decode_{binding.source}",
        {"_data": dace.int8, "_scale": NATIVE_DTYPES[binding.scale_dtype]},
        {"_out": compute_type},
        f"_out = fp_arena::blocked::decode<{compute}>(_data, _scale);",
        language=dace.Language.CPP,
    )
    add_map_read(sdfg, state, entry, binding.values, value_expression, codec, "_data")
    add_map_read(sdfg, state, entry, binding.scales, scale_expression, codec, "_scale")
    add_map_write(sdfg, state, exit_node, binding.source, output_expression, codec, "_out")


def input_encoder_code(binding: BlockedBinding, parameters: list[str]) -> str:
    compute, scale, policy = codec_names(binding.scale_dtype, binding.compute_dtype, binding.scale_policy)
    rank = len(parameters)
    volume = binding.tile[0] * binding.tile[1] * binding.tile[2]
    _, logical, valid = lane_geometry(binding, parameters)
    flat = native_flat_index(binding.logical_shape, list(logical))
    lines = [
        f"{compute} fp_max = 0;",
        f"for (std::size_t fp_offset = 0; fp_offset < {volume}; ++fp_offset) {{",
        "_status[fp_offset] = 0;",
        *lane_declarations(rank, binding.tile),
        f"if ({valid}) {{",
        f"const {compute} fp_value = static_cast<{compute}>(_input[{flat}]);",
        "if (!std::isfinite(fp_value)) {",
        "_status[fp_offset] = static_cast<std::int32_t>(fp_arena::blocked::status::non_finite);",
        "} else {",
        "fp_max = std::max(fp_max, std::abs(fp_value));",
        "}",
        "}",
        "}",
        f"auto fp_fitted = fp_arena::blocked::fit_scale<{scale}, std::int8_t, "
        f"fp_arena::blocked::scale_policy::{policy}>(fp_max);",
        "if (fp_fitted.code != fp_arena::blocked::status::ok) {",
        "_status[0] = static_cast<std::int32_t>(fp_fitted.code);",
        "}",
        f"for (std::size_t fp_offset = 0; fp_offset < {volume}; ++fp_offset) {{",
        *lane_declarations(rank, binding.tile),
        f"if ({valid} && _status[fp_offset] == 0) {{",
        f"const {compute} fp_value = static_cast<{compute}>(_input[{flat}]);",
        f"auto fp_result = fp_arena::blocked::encode<{compute}>(fp_value, fp_fitted.value);",
        "if (fp_result.code != fp_arena::blocked::status::ok) {",
        "_status[fp_offset] = static_cast<std::int32_t>(fp_result.code);",
        "}",
        "}",
        "}",
        "bool fp_ok = true;",
        f"for (std::size_t fp_offset = 0; fp_offset < {volume}; ++fp_offset) {{",
        "fp_ok = fp_ok && _status[fp_offset] == 0;",
        "}",
        "if (fp_ok) {",
        f"for (std::size_t fp_offset = 0; fp_offset < {volume}; ++fp_offset) {{",
        *lane_declarations(rank, binding.tile),
        f"if ({valid}) {{",
        f"const {compute} fp_value = static_cast<{compute}>(_input[{flat}]);",
        f"_values[fp_offset] = fp_arena::blocked::encode<{compute}>(fp_value, fp_fitted.value).value;",
        "} else {",
        "_values[fp_offset] = 0;",
        "}",
        "}",
        "_scale = fp_fitted.value;",
        "}",
    ]
    return "\n".join(lines)


def add_input_encoder(sdfg: dace.SDFG, state: dace.SDFGState, binding: BlockedBinding, status_name: str) -> None:
    rank = len(binding.logical_shape)
    parameters = [f"fp_block_{dimension}" for dimension in range(rank)]
    ranges = {parameter: f"0:{extent}" for parameter, extent in zip(parameters, binding.block_grid)}
    tile = logical_tile(binding.tile, rank)
    tile_suffix = ", ".join(f"0:{extent}" for extent in tile)
    value_expression = f"{binding.values}[{', '.join(parameters)}, {tile_suffix}]"
    status_expression = f"{status_name}[{', '.join(parameters)}, {tile_suffix}]"
    scale_expression = f"{binding.scales}[{', '.join(parameters)}]"
    entry, exit_node = state.add_map(f"blocked_input_encode_map_{binding.source}", ranges)
    compute_type = NATIVE_DTYPES[binding.compute_dtype]
    scale_type = NATIVE_DTYPES[binding.scale_dtype]
    codec = state.add_tasklet(
        f"blocked_input_encode_{binding.source}",
        {"_input": dace.pointer(compute_type)},
        {
            "_values": dace.pointer(dace.int8),
            "_scale": scale_type,
            "_status": dace.pointer(dace.int32),
        },
        input_encoder_code(binding, parameters),
        language=dace.Language.CPP,
    )
    input_access = state.add_read(binding.source)
    entry.add_in_connector("IN_fp_input")
    entry.add_out_connector("OUT_fp_input")
    state.add_edge(input_access, None, entry, "IN_fp_input", array_memlet(sdfg, binding.source))
    state.add_edge(entry, "OUT_fp_input", codec, "_input", array_memlet(sdfg, binding.source))
    add_map_write(sdfg, state, exit_node, binding.values, value_expression, codec, "_values")
    add_map_write(sdfg, state, exit_node, binding.scales, scale_expression, codec, "_scale")
    add_map_write(sdfg, state, exit_node, status_name, status_expression, codec, "_status")


def add_status_initializer(sdfg: dace.SDFG, state: dace.SDFGState, status_name: str) -> None:
    rank = len(sdfg.arrays[status_name].shape)
    parameters = [f"fp_status_{dimension}" for dimension in range(rank)]
    ranges = {parameter: f"0:{extent}" for parameter, extent in zip(parameters, sdfg.arrays[status_name].shape)}
    entry, exit_node = state.add_map(f"blocked_status_init_map_{status_name}", ranges)
    codec = state.add_tasklet(
        f"blocked_status_init_{status_name}", {}, {"_status": dace.int32}, "_status = 0;", language=dace.Language.CPP
    )
    state.add_edge(entry, None, codec, None, dace.Memlet())
    add_map_write(sdfg, state, exit_node, status_name, f"{status_name}[{', '.join(parameters)}]", codec, "_status")


def lower_blocked_storage(
    sdfg: dace.SDFG,
    bindings: Mapping[str, BlockedBinding],
    *,
    preserve_interface: bool = True,
    _tile_rescale: tuple[int, int] | None = None,
) -> BlockedLoweringResult:
    """Lower split native SoA pairs using paired decode/checked encode tasklets.

    :param sdfg: Program whose values/scales pairs are already tiled and split by the caller.
    :param bindings: Values-name to in-memory binding records.
    :param preserve_interface: Recreate native logical arguments and convert at both boundaries.
    :returns: A transformed deep copy; any exception leaves the caller's SDFG untouched.

    Fixed-scale lowering consumes every preserved source as initialized, including output-only arrays whose
    scales and unwritten cells must survive. Complete pure-output tiles can instead use map-output rescaling,
    which does not read their source buffers. Callers must reduce the returned status arrays with
    :func:`check_blocked_status` before using outputs.
    """
    if not preserve_interface:
        raise BlockedLoweringError("caller-supplied SoA interfaces are not implemented; use preserve_interface=True")
    normalized = dict(bindings)
    if not normalized or set(normalized) != {binding.values for binding in normalized.values()}:
        raise BlockedLoweringError("bindings must be nonempty and keyed by their exact values names")
    validate_values_scales_ownership({name: binding.scales for name, binding in normalized.items()})
    if len({binding.source for binding in normalized.values()}) != len(normalized):
        raise BlockedLoweringError("blocked bindings must have distinct preserved source names")
    working = copy.deepcopy(sdfg)
    for binding in normalized.values():
        validate_binding(working, binding)
    tile_rescale_entry = None
    if _tile_rescale is not None:
        state_id, entry_id = _tile_rescale
        tile_rescale_entry = working.node(state_id).node(entry_id)
        if not isinstance(tile_rescale_entry, nodes.MapEntry):
            raise BlockedLoweringError("map-output rescale target is not a map entry")
    plans = collect_access_plans(working, normalized, tile_rescale_entry)
    output_groups = validate_map_output_groups(plans, tile_rescale_entry) if tile_rescale_entry is not None else {}
    rescaled_plans = {id(plan) for group in output_groups.values() for plan in group}
    written_values = {plan.binding.values for plan in plans if plan.kind == "write"}
    write_only_rescale_values = set()
    for binding in normalized.values():
        binding_plans = [plan for plan in plans if plan.binding.values == binding.values]
        writes = [plan for plan in binding_plans if plan.kind == "write"]
        if not writes or any(plan.kind == "read" for plan in binding_plans):
            continue
        if tile_rescale_entry is not None and all(id(plan) in rescaled_plans for plan in writes):
            write_only_rescale_values.add(binding.values)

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

    for index, plan in enumerate(plans):
        if id(plan) in rescaled_plans:
            continue
        if plan.kind == "read":
            rewrite_read(working, plan, index)
        else:
            rewrite_write(working, plan, index, statuses[plan.binding.values])
    for values_name, output_plans in output_groups.items():
        rewrite_map_output_group(working, output_plans, statuses[values_name])
    refresh_boundaries(working, normalized)

    original_start = working.start_block
    entry_state = working.add_state_before(original_start, label="blocked_encode_inputs", is_start_block=True)
    _add_fusion_barrier(entry_state)
    for binding in normalized.values():
        if binding.values in write_only_rescale_values:
            add_status_initializer(working, entry_state, statuses[binding.values])
        else:
            add_input_encoder(working, entry_state, binding, statuses[binding.values])

    for sink in list(working.sink_nodes()):
        outputs = [binding for binding in normalized.values() if binding.values in written_values]
        if not outputs:
            continue
        exit_state = working.add_state_after(sink, label=f"blocked_decode_outputs_{sink.label}")
        _add_fusion_barrier(exit_state)
        for binding in outputs:
            add_output_decoder(working, exit_state, binding)

    lowered = {}
    for binding in normalized.values():
        record = binding_record(binding)
        register_blocked_array(working, binding.values, record)
        lowered[binding.source] = LoweredBlockedArray(
            binding.source, binding.values, binding.scales, statuses[binding.values], copy.deepcopy(record)
        )
    _apply_connector_types(working, {name: descriptor.dtype for name, descriptor in working.arrays.items()})
    working.validate()
    return BlockedLoweringResult(working, lowered)


def rescale_blocked_map_outputs(
    sdfg: dace.SDFG,
    bindings: Mapping[str, BlockedBinding],
    map_entry: nodes.MapEntry,
    *,
    preserve_interface: bool = True,
) -> BlockedLoweringResult:
    """Lower a map with newly fitted scales for all of its blocked outputs.

    Every map iteration must exclusively compute complete physical tiles for each
    blocked output. Ordinary pointwise/stencil maps are rejected transactionally.
    """
    states = [state for state in sdfg.states() if map_entry in state.nodes()]
    if not isinstance(map_entry, nodes.MapEntry) or len(states) != 1:
        raise BlockedLoweringError("map-output rescale requires one top-level map entry")
    state = states[0]
    return lower_blocked_storage(
        sdfg,
        bindings,
        preserve_interface=preserve_interface,
        _tile_rescale=(sdfg.node_id(state), state.node_id(map_entry)),
    )


def rescale_code(
    record: Mapping[str, Any],
    blocks: list[str],
    proposed_name: str | None,
    policy: str,
) -> str:
    compute, scale, policy_name = codec_names(record["scale_dtype"], record["compute_dtype"], policy)
    rank = record["rank"]
    tile = tuple(record["tile"])
    volume = tile[0] * tile[1] * tile[2]
    temporary_binding = BlockedBinding(
        values="unused",
        scales="unused",
        source="unused",
        original_descriptor=None,
        logical_shape=tuple(record["logical_shape"]),
        block_grid=tuple(record["block_grid"]),
        tile=tile,
        scale_dtype=record["scale_dtype"],
        compute_dtype=record["compute_dtype"],
        scale_policy=policy,
    )
    _, _, valid = lane_geometry(temporary_binding, blocks)
    lines = [
        f"for (std::size_t fp_offset = 0; fp_offset < {volume}; ++fp_offset) {{ _status[fp_offset] = 0; }}",
        f"{compute} fp_max = 0;",
        f"const {scale} fp_old_scale = _old_scale;",
        "const bool fp_old_ok = std::isfinite(fp_old_scale) && fp_old_scale > 0;",
        "if (!fp_old_ok) {",
        "_status[0] = static_cast<std::int32_t>(fp_arena::blocked::status::invalid_scale);",
        "}",
        f"for (std::size_t fp_offset = 0; fp_offset < {volume}; ++fp_offset) {{",
        *lane_declarations(rank, tile),
        f"if (fp_old_ok && {valid}) {{",
        f"const {compute} fp_value = fp_arena::blocked::decode<{compute}>(_old_values[fp_offset], fp_old_scale);",
        "if (!std::isfinite(fp_value)) {",
        "_status[fp_offset] = static_cast<std::int32_t>(fp_arena::blocked::status::non_finite);",
        "} else {",
        "fp_max = std::max(fp_max, std::abs(fp_value));",
        "}",
        "}",
        "}",
    ]
    if proposed_name is None:
        lines.extend(
            [
                f"auto fp_fitted = fp_arena::blocked::fit_scale<{scale}, std::int8_t, "
                f"fp_arena::blocked::scale_policy::{policy_name}>(fp_max);",
                f"const {scale} fp_new_scale = fp_fitted.value;",
                "if (fp_fitted.code != fp_arena::blocked::status::ok && _status[0] == 0) {",
                "_status[0] = static_cast<std::int32_t>(fp_fitted.code);",
                "}",
            ]
        )
    else:
        lines.append(f"const {scale} fp_new_scale = _proposed_scale;")
    lines.extend(
        [
            f"for (std::size_t fp_offset = 0; fp_offset < {volume}; ++fp_offset) {{",
            *lane_declarations(rank, tile),
            f"if (_status[fp_offset] == 0 && {valid}) {{",
            f"const {compute} fp_value = fp_arena::blocked::decode<{compute}>(_old_values[fp_offset], fp_old_scale);",
            f"auto fp_result = fp_arena::blocked::encode<{compute}>(fp_value, fp_new_scale);",
            "if (fp_result.code != fp_arena::blocked::status::ok) {",
            "_status[fp_offset] = static_cast<std::int32_t>(fp_result.code);",
            "}",
            "}",
            "}",
            "bool fp_ok = true;",
            f"for (std::size_t fp_offset = 0; fp_offset < {volume}; ++fp_offset) {{",
            "fp_ok = fp_ok && _status[fp_offset] == 0;",
            "}",
            "if (fp_ok) {",
            f"for (std::size_t fp_offset = 0; fp_offset < {volume}; ++fp_offset) {{",
            *lane_declarations(rank, tile),
            f"if ({valid}) {{",
            f"const {compute} fp_value = fp_arena::blocked::decode<{compute}>(_old_values[fp_offset], fp_old_scale);",
            f"_values[fp_offset] = fp_arena::blocked::encode<{compute}>(fp_value, fp_new_scale).value;",
            "} else {",
            "_values[fp_offset] = 0;",
            "}",
            "}",
            "_scale = fp_new_scale;",
            "}",
        ]
    )
    return "\n".join(lines)


def add_rescale_map(
    sdfg: dace.SDFG,
    state: dace.SDFGState,
    values_name: str,
    record: Mapping[str, Any],
    status_name: str,
    proposed_name: str | None,
    policy: str,
) -> None:
    rank = record["rank"]
    blocks = [f"fp_rescale_block_{dimension}" for dimension in range(rank)]
    ranges = {parameter: f"0:{extent}" for parameter, extent in zip(blocks, record["block_grid"])}
    tile = logical_tile(record["tile"], rank)
    suffix = ", ".join(f"0:{extent}" for extent in tile)
    values_expression = f"{values_name}[{', '.join(blocks)}, {suffix}]"
    scale_expression = f"{record['scales']}[{', '.join(blocks)}]"
    status_expression = f"{status_name}[{', '.join(blocks)}, {suffix}]"
    entry, exit_node = state.add_map(f"blocked_rescale_map_{values_name}", ranges)
    scale_type = NATIVE_DTYPES[record["scale_dtype"]]
    inputs = {
        "_old_values": dace.pointer(dace.int8),
        "_old_scale": scale_type,
    }
    if proposed_name is not None:
        inputs["_proposed_scale"] = scale_type
    codec = state.add_tasklet(
        f"blocked_rescale_{values_name}",
        inputs,
        {
            "_values": dace.pointer(dace.int8),
            "_scale": scale_type,
            "_status": dace.pointer(dace.int32),
        },
        rescale_code(record, blocks, proposed_name, policy),
        language=dace.Language.CPP,
    )
    add_map_read(sdfg, state, entry, values_name, values_expression, codec, "_old_values")
    add_map_read(sdfg, state, entry, record["scales"], scale_expression, codec, "_old_scale")
    if proposed_name is not None:
        proposed_expression = f"{proposed_name}[{', '.join(blocks)}]"
        add_map_read(sdfg, state, entry, proposed_name, proposed_expression, codec, "_proposed_scale")
    add_map_write(sdfg, state, exit_node, values_name, values_expression, codec, "_values")
    add_map_write(sdfg, state, exit_node, record["scales"], scale_expression, codec, "_scale")
    add_map_write(sdfg, state, exit_node, status_name, status_expression, codec, "_status")


def output_decode_states(sdfg: dace.SDFG, source: str) -> list[dace.SDFGState]:
    expected = f"blocked_output_decode_{source}"
    result = []
    for state in _states_in_order(sdfg):
        if any(isinstance(node, nodes.Tasklet) and node.label == expected for node in state.nodes()):
            result.append(state)
    return result


def rescale_blocked_array(
    sdfg: dace.SDFG,
    values_name: str,
    *,
    new_scales: str | None = None,
    scale_policy: str | None = None,
) -> BlockedRescaleResult:
    """Refit every block from current decoded values before native output decoding.

    :param sdfg: A program returned by :func:`lower_blocked_storage`.
    :param values_name: Registered physical values array to rescale.
    :param new_scales: Optional existing descriptor with one proposed scale per block.
    :param scale_policy: Optional replacement for this operation and its serialized metadata.
    :returns: A transformed deep copy and a new non-transient per-element status array.
    """
    working = copy.deepcopy(sdfg)
    record = blocked_array_metadata(working, values_name)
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
    destinations = output_decode_states(working, record["source"])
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
        rescale_state = working.add_state_before(destination, label=f"blocked_rescale_{values_name}")
        _add_fusion_barrier(rescale_state)
        add_rescale_map(working, rescale_state, values_name, record, status_name, new_scales, policy)
    updated = copy.deepcopy(record)
    updated["scale_policy"] = policy
    remove_blocked_array(working, values_name)
    register_blocked_array(working, values_name, updated)
    _apply_connector_types(working, {name: descriptor.dtype for name, descriptor in working.arrays.items()})
    working.validate()
    return BlockedRescaleResult(working, values_name, record["scales"], status_name)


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
