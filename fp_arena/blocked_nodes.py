# Copyright 2026 ETH Zurich and the FP-Arena authors. All rights reserved.
"""
DaCe library nodes for whole-array blocked storage (the SoA layout).

A blocked array is two arrays: ``values`` (int8 payload, shape ``block_grid + logical tile``)
and ``scales`` (one native scale per tile, shape ``block_grid``). Three nodes convert whole arrays:

- :class:`BlockedDecode`: ``_values``, ``_scales`` -> ``_out`` (native, logical shape);
- :class:`BlockedEncode`: ``_in`` (native) -> ``_values``, ``_scales``, ``_status`` (fits every tile's scale);
- :class:`BlockedRescale`: ``_values``, ``_scales`` in place, plus ``_status`` (refits every tile's scale,
  or applies ``_proposed`` scales).

Their ``pure`` expansion is a map over tiles (decode: over elements) whose C++ tasklets call the
``fp_arena::blocked::`` codec. The same builders serve :func:`fp_arena.lower_blocked_storage`, so
there is one implementation. Encode and rescale are checked: each tile computes every status first
and commits its payload and scale only if all are zero, otherwise it keeps its old payload and scale.
Read the int32 ``_status`` array (one entry per payload element) with
:func:`fp_arena.check_blocked_status`, which raises on the first failure.
"""

from __future__ import annotations

import copy
from collections.abc import Iterable, Sequence
from typing import Any

import dace
from dace import library, memlet, nodes, properties, symbolic
from dace.symbolic import pystr_to_symbolic
from dace.transformation.interstate import InlineSDFG
from dace.transformation.transformation import ExpandTransformation

from fp_arena.dtypes import BlockedFloat
from fp_arena.environments import FPArenaBlocked


def normalize_symbolic_expression(expression: Any) -> Any:
    """Normalize canonical DaCe floor spellings used by packed storage contracts."""
    expression = pystr_to_symbolic(str(expression)).replace(
        symbolic.__int_floor, symbolic.int_floor
    )
    # DaCe 2.0.0b4 and dace-extended 1.2.0 read `//` as Python's floor; on the nonnegative extents here both agree.
    expression = expression.replace(symbolic.py_floor, symbolic.int_floor)

    def biased_floor_to_ceil(numerator: Any, factor: Any) -> Any:
        if factor.is_Integer and factor.is_positive:
            bias = factor - 1
            if numerator.is_Add and bias in numerator.args:
                return symbolic.int_ceil(numerator - bias, factor)
        return symbolic.int_floor(numerator, factor)

    return expression.replace(symbolic.int_floor, biased_floor_to_ceil)


def symbolic_expressions_match(left: Any, right: Any) -> bool:
    return (
        symbolic.equal(
            normalize_symbolic_expression(left), normalize_symbolic_expression(right)
        )
        is True
    )


def symbolic_dimensions_match(actual: Iterable[Any], expected: Iterable[Any]) -> bool:
    actual_dimensions = tuple(actual)
    expected_dimensions = tuple(expected)
    return len(actual_dimensions) == len(expected_dimensions) and all(
        symbolic_expressions_match(left, right)
        for left, right in zip(actual_dimensions, expected_dimensions)
    )


def logical_tile(tile: Iterable[int], rank: int) -> tuple[int, ...]:
    return tuple(reversed(tuple(tile)))[3 - rank :]


def symbolic_ceil_grid(
    shape: Iterable[str], tile: Iterable[int], rank: int
) -> tuple[str, ...]:
    return tuple(
        f"int_ceil({extent}, {extent_tile})"
        for extent, extent_tile in zip(shape, logical_tile(tile, rank))
    )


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
    state.add_edge(
        entry, f"OUT_{tag}", destination, connector, dace.Memlet(expr=scalar)
    )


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
        state.add_edge(
            source,
            connector,
            access,
            None,
            dace.Memlet(expr=expression, dynamic=dynamic),
        )
        return
    tag = f"fp_{connector}_{len(exit_node.in_connectors)}"
    exit_node.add_in_connector(f"IN_{tag}")
    exit_node.add_out_connector(f"OUT_{tag}")
    state.add_edge(
        source,
        connector,
        exit_node,
        f"IN_{tag}",
        dace.Memlet(expr=expression, dynamic=dynamic),
    )
    state.add_edge(exit_node, f"OUT_{tag}", access, None, array_memlet(sdfg, name))


def native_flat_index(logical_shape: Sequence[str], parameters: list[str]) -> str:
    terms = []
    for dimension, parameter in enumerate(parameters):
        factors = [f"({extent})" for extent in logical_shape[dimension + 1 :]]
        terms.append(
            "*".join([f"({parameter})", *factors]) if factors else f"({parameter})"
        )
    return " + ".join(terms)


def physical_indices(
    tile: tuple[int, int, int], parameters: list[str]
) -> tuple[list[str], list[str]]:
    extents = logical_tile(tile, len(parameters))
    blocks = [
        f"int_floor({parameter}, {extent})"
        for parameter, extent in zip(parameters, extents)
    ]
    within = [
        f"({parameter}) % {extent}" for parameter, extent in zip(parameters, extents)
    ]
    return blocks, within


def lane_declarations(rank: int, tile: tuple[int, int, int]) -> list[str]:
    x, y, _ = tile
    lines = [f"const std::int64_t fp_lane_{rank - 1} = fp_offset % {x};"]
    if rank >= 2:
        lines.append(
            f"const std::int64_t fp_lane_{rank - 2} = (fp_offset / {x}) % {y};"
        )
    if rank == 3:
        lines.append(f"const std::int64_t fp_lane_0 = fp_offset / {x * y};")
    return lines


def lane_geometry(
    tile: tuple[int, int, int], logical_shape: Sequence[str], blocks: list[str]
) -> tuple[list[str], list[str], str]:
    rank = len(blocks)
    extents = logical_tile(tile, rank)
    lanes = [f"fp_lane_{dimension}" for dimension in range(rank)]
    logical = [
        f"({blocks[dimension]} * {extents[dimension]} + {lanes[dimension]})"
        for dimension in range(rank)
    ]
    valid = " && ".join(
        f"{logical[dimension]} < {logical_shape[dimension]}"
        for dimension in range(rank)
    )
    return lanes, logical, valid


def fit_scale_call(dtype: BlockedFloat, maximum: str) -> str:
    policy = dtype.format.policy
    return (
        f"fp_arena::blocked::fit_scale<{dtype.scale_ctype}, {dtype.payload_ctype}, "
        f"fp_arena::blocked::scale_policy::{policy}>({maximum})"
    )


def decode_code(dtype: BlockedFloat) -> str:
    return (
        f"_decoded = fp_arena::blocked::decode<{dtype.compute_ctype}>(_data, _scale);"
    )


def encode_code(
    dtype: BlockedFloat, logical_shape: Sequence[str], blocks: list[str]
) -> str:
    """One tile of a checked encode: fit the scale, check every lane, commit only if all are ok."""
    compute = dtype.compute_ctype
    tile = dtype.format.tile
    rank = len(blocks)
    volume = dtype.format.volume
    _, logical, valid = lane_geometry(tile, logical_shape, blocks)
    flat = native_flat_index(logical_shape, list(logical))
    lines = [
        f"{compute} fp_max = 0;",
        f"for (std::size_t fp_offset = 0; fp_offset < {volume}; ++fp_offset) {{",
        "_lane_status[fp_offset] = 0;",
        *lane_declarations(rank, tile),
        f"if ({valid}) {{",
        f"const {compute} fp_value = static_cast<{compute}>(_input[{flat}]);",
        "if (!std::isfinite(fp_value)) {",
        "_lane_status[fp_offset] = static_cast<std::int32_t>(fp_arena::blocked::status::non_finite);",
        "} else {",
        "fp_max = std::max(fp_max, std::abs(fp_value));",
        "}",
        "}",
        "}",
        f"auto fp_fitted = {fit_scale_call(dtype, 'fp_max')};",
        "if (fp_fitted.code != fp_arena::blocked::status::ok) {",
        "_lane_status[0] = static_cast<std::int32_t>(fp_fitted.code);",
        "}",
        f"for (std::size_t fp_offset = 0; fp_offset < {volume}; ++fp_offset) {{",
        *lane_declarations(rank, tile),
        f"if ({valid} && _lane_status[fp_offset] == 0) {{",
        f"const {compute} fp_value = static_cast<{compute}>(_input[{flat}]);",
        f"auto fp_result = fp_arena::blocked::encode<{compute}>(fp_value, fp_fitted.value);",
        "if (fp_result.code != fp_arena::blocked::status::ok) {",
        "_lane_status[fp_offset] = static_cast<std::int32_t>(fp_result.code);",
        "}",
        "}",
        "}",
        "bool fp_ok = true;",
        f"for (std::size_t fp_offset = 0; fp_offset < {volume}; ++fp_offset) {{",
        "fp_ok = fp_ok && _lane_status[fp_offset] == 0;",
        "}",
        "if (fp_ok) {",
        f"for (std::size_t fp_offset = 0; fp_offset < {volume}; ++fp_offset) {{",
        *lane_declarations(rank, tile),
        f"if ({valid}) {{",
        f"const {compute} fp_value = static_cast<{compute}>(_input[{flat}]);",
        f"_payload[fp_offset] = fp_arena::blocked::encode<{compute}>(fp_value, fp_fitted.value).value;",
        "} else {",
        "_payload[fp_offset] = 0;",
        "}",
        "}",
        "_new_scale = fp_fitted.value;",
        "} else {",
        # A refused tile keeps its scale: the scalar output is written back on every path
        "_new_scale = _prior_scale;",
        "}",
    ]
    return "\n".join(lines)


def rescale_code(
    dtype: BlockedFloat, logical_shape: Sequence[str], blocks: list[str], proposed: bool
) -> str:
    """One tile of a checked rescale: decode, refit (or take the proposed scale), commit only if all lanes fit."""
    compute = dtype.compute_ctype
    scale = dtype.scale_ctype
    tile = dtype.format.tile
    rank = len(blocks)
    volume = dtype.format.volume
    _, _, valid = lane_geometry(tile, logical_shape, blocks)
    lines = [
        f"for (std::size_t fp_offset = 0; fp_offset < {volume}; ++fp_offset) {{ _lane_status[fp_offset] = 0; }}",
        f"{compute} fp_max = 0;",
        f"const {scale} fp_old_scale = _old_scale;",
        "const bool fp_old_ok = std::isfinite(fp_old_scale) && fp_old_scale > 0;",
        "if (!fp_old_ok) {",
        "_lane_status[0] = static_cast<std::int32_t>(fp_arena::blocked::status::invalid_scale);",
        "}",
        f"for (std::size_t fp_offset = 0; fp_offset < {volume}; ++fp_offset) {{",
        *lane_declarations(rank, tile),
        f"if (fp_old_ok && {valid}) {{",
        f"const {compute} fp_value = fp_arena::blocked::decode<{compute}>(_old_values[fp_offset], fp_old_scale);",
        "if (!std::isfinite(fp_value)) {",
        "_lane_status[fp_offset] = static_cast<std::int32_t>(fp_arena::blocked::status::non_finite);",
        "} else {",
        "fp_max = std::max(fp_max, std::abs(fp_value));",
        "}",
        "}",
        "}",
    ]
    if proposed:
        lines.append(f"const {scale} fp_new_scale = _proposed_scale;")
    else:
        lines.extend(
            [
                f"auto fp_fitted = {fit_scale_call(dtype, 'fp_max')};",
                f"const {scale} fp_new_scale = fp_fitted.value;",
                "if (fp_fitted.code != fp_arena::blocked::status::ok && _lane_status[0] == 0) {",
                "_lane_status[0] = static_cast<std::int32_t>(fp_fitted.code);",
                "}",
            ]
        )
    lines.extend(
        [
            f"for (std::size_t fp_offset = 0; fp_offset < {volume}; ++fp_offset) {{",
            *lane_declarations(rank, tile),
            f"if (_lane_status[fp_offset] == 0 && {valid}) {{",
            f"const {compute} fp_value = fp_arena::blocked::decode<{compute}>(_old_values[fp_offset], fp_old_scale);",
            f"auto fp_result = fp_arena::blocked::encode<{compute}>(fp_value, fp_new_scale);",
            "if (fp_result.code != fp_arena::blocked::status::ok) {",
            "_lane_status[fp_offset] = static_cast<std::int32_t>(fp_result.code);",
            "}",
            "}",
            "}",
            "bool fp_ok = true;",
            f"for (std::size_t fp_offset = 0; fp_offset < {volume}; ++fp_offset) {{",
            "fp_ok = fp_ok && _lane_status[fp_offset] == 0;",
            "}",
            "if (fp_ok) {",
            f"for (std::size_t fp_offset = 0; fp_offset < {volume}; ++fp_offset) {{",
            *lane_declarations(rank, tile),
            f"if ({valid}) {{",
            f"const {compute} fp_value = fp_arena::blocked::decode<{compute}>(_old_values[fp_offset], fp_old_scale);",
            f"_payload[fp_offset] = fp_arena::blocked::encode<{compute}>(fp_value, fp_new_scale).value;",
            "} else {",
            "_payload[fp_offset] = 0;",
            "}",
            "}",
            "_new_scale = fp_new_scale;",
            "} else {",
            # A refused block keeps its old payload and scale: every output is written on both paths
            f"for (std::size_t fp_offset = 0; fp_offset < {volume}; ++fp_offset) {{ "
            "_payload[fp_offset] = _old_values[fp_offset]; }",
            "_new_scale = fp_old_scale;",
            "}",
        ]
    )
    return "\n".join(lines)


def build_decode_map(
    sdfg: dace.SDFG,
    state: dace.SDFGState,
    dtype: BlockedFloat,
    names: tuple[str, str, str],
    logical_shape: Sequence[str],
    label: str,
) -> None:
    """Add the elementwise decode map ``values, scales -> output`` (``names`` in that order) to ``state``."""
    values, scales, output = names
    rank = len(logical_shape)
    parameters = [f"fp_out_{dimension}" for dimension in range(rank)]
    ranges = {
        parameter: f"0:{extent}" for parameter, extent in zip(parameters, logical_shape)
    }
    blocks, within = physical_indices(dtype.format.tile, parameters)
    entry, exit_node = state.add_map(f"{label}_map", ranges)
    codec = state.add_tasklet(
        label,
        {"_data": dace.int8, "_scale": dtype.scale_typeclass},
        {"_decoded": dtype.compute_typeclass},
        decode_code(dtype),
        language=dace.Language.CPP,
    )
    add_map_read(
        sdfg,
        state,
        entry,
        values,
        f"{values}[{', '.join(blocks + within)}]",
        codec,
        "_data",
    )
    add_map_read(
        sdfg, state, entry, scales, f"{scales}[{', '.join(blocks)}]", codec, "_scale"
    )
    add_map_write(
        sdfg,
        state,
        exit_node,
        output,
        f"{output}[{', '.join(parameters)}]",
        codec,
        "_decoded",
    )


def build_encode_map(
    sdfg: dace.SDFG,
    state: dace.SDFGState,
    dtype: BlockedFloat,
    names: tuple[str, str, str, str],
    logical_shape: Sequence[str],
    block_grid: Sequence[str],
    label: str,
) -> None:
    """Add the per-tile checked encode map ``source -> values, scales, status`` (``names`` in that order)."""
    source, values, scales, status = names
    rank = len(logical_shape)
    parameters = [f"fp_block_{dimension}" for dimension in range(rank)]
    ranges = {
        parameter: f"0:{extent}" for parameter, extent in zip(parameters, block_grid)
    }
    tile_suffix = ", ".join(
        f"0:{extent}" for extent in logical_tile(dtype.format.tile, rank)
    )
    entry, exit_node = state.add_map(f"{label}_map", ranges)
    codec = state.add_tasklet(
        label,
        {
            "_input": dace.pointer(dtype.compute_typeclass),
            "_prior_scale": dtype.scale_typeclass,
        },
        {
            "_payload": dace.pointer(dace.int8),
            "_new_scale": dtype.scale_typeclass,
            "_lane_status": dace.pointer(dace.int32),
        },
        encode_code(dtype, logical_shape, parameters),
        language=dace.Language.CPP,
    )
    entry.add_in_connector("IN_fp_input")
    entry.add_out_connector("OUT_fp_input")
    state.add_edge(
        state.add_read(source), None, entry, "IN_fp_input", array_memlet(sdfg, source)
    )
    state.add_edge(entry, "OUT_fp_input", codec, "_input", array_memlet(sdfg, source))
    blocks = ", ".join(parameters)
    add_map_write(
        sdfg,
        state,
        exit_node,
        values,
        f"{values}[{blocks}, {tile_suffix}]",
        codec,
        "_payload",
    )
    add_map_read(
        sdfg, state, entry, scales, f"{scales}[{blocks}]", codec, "_prior_scale"
    )
    add_map_write(
        sdfg, state, exit_node, scales, f"{scales}[{blocks}]", codec, "_new_scale"
    )
    add_map_write(
        sdfg,
        state,
        exit_node,
        status,
        f"{status}[{blocks}, {tile_suffix}]",
        codec,
        "_lane_status",
    )


def build_rescale_map(
    sdfg: dace.SDFG,
    state: dace.SDFGState,
    dtype: BlockedFloat,
    names: tuple[str, str, str, str | None],
    logical_shape: Sequence[str],
    block_grid: Sequence[str],
    label: str,
) -> None:
    """Add the per-tile checked in-place rescale map of ``values, scales, status, proposed`` (``proposed`` optional)."""
    values, scales, status, proposed = names
    rank = len(logical_shape)
    blocks = [f"fp_rescale_block_{dimension}" for dimension in range(rank)]
    ranges = {parameter: f"0:{extent}" for parameter, extent in zip(blocks, block_grid)}
    suffix = ", ".join(
        f"0:{extent}" for extent in logical_tile(dtype.format.tile, rank)
    )
    values_expression = f"{values}[{', '.join(blocks)}, {suffix}]"
    scale_expression = f"{scales}[{', '.join(blocks)}]"
    status_expression = f"{status}[{', '.join(blocks)}, {suffix}]"
    entry, exit_node = state.add_map(f"{label}_map", ranges)
    inputs: dict[str, Any] = {
        "_old_values": dace.pointer(dace.int8),
        "_old_scale": dtype.scale_typeclass,
    }
    if proposed is not None:
        inputs["_proposed_scale"] = dtype.scale_typeclass
    codec = state.add_tasklet(
        label,
        inputs,
        {
            "_payload": dace.pointer(dace.int8),
            "_new_scale": dtype.scale_typeclass,
            "_lane_status": dace.pointer(dace.int32),
        },
        rescale_code(dtype, logical_shape, blocks, proposed is not None),
        language=dace.Language.CPP,
    )
    add_map_read(sdfg, state, entry, values, values_expression, codec, "_old_values")
    add_map_read(sdfg, state, entry, scales, scale_expression, codec, "_old_scale")
    if proposed is not None:
        add_map_read(
            sdfg,
            state,
            entry,
            proposed,
            f"{proposed}[{', '.join(blocks)}]",
            codec,
            "_proposed_scale",
        )
    add_map_write(sdfg, state, exit_node, values, values_expression, codec, "_payload")
    add_map_write(sdfg, state, exit_node, scales, scale_expression, codec, "_new_scale")
    add_map_write(
        sdfg, state, exit_node, status, status_expression, codec, "_lane_status"
    )


def connector_descriptor(
    node: nodes.LibraryNode, state: dace.SDFGState, sdfg: dace.SDFG, connector: str
) -> Any:
    """The whole outer array on ``connector``; a partial memlet is refused."""
    inputs = [edge for edge in state.in_edges(node) if edge.dst_conn == connector]
    outputs = [edge for edge in state.out_edges(node) if edge.src_conn == connector]
    edges = inputs or outputs
    if len(edges) != 1 or edges[0].data.data is None:
        raise ValueError(
            f"{type(node).__name__} {node.label!r}: connector {connector!r} needs exactly one memlet"
        )
    edge = edges[0]
    descriptor = sdfg.arrays[edge.data.data]
    if (
        edge.data.subset is None
        or not symbolic_dimensions_match(edge.data.subset.size(), descriptor.shape)
        or any(begin != 0 for begin, _, _ in edge.data.subset)
    ):
        raise ValueError(
            f"{type(node).__name__} {node.label!r}: connector {connector!r} must cover the whole array"
        )
    return descriptor


def check_pair(
    node: nodes.LibraryNode,
    dtype: BlockedFloat,
    values: Any,
    scales: Any,
    logical_shape: Sequence[Any],
) -> None:
    """Refuse a values/scales pair whose dtypes or shapes disagree with ``dtype`` and ``logical_shape``."""
    name = f"{type(node).__name__} {node.label!r}"
    rank = len(logical_shape)
    if not 1 <= rank <= 3:
        raise ValueError(f"{name}: logical rank must be 1, 2 or 3, got {rank}")
    if values.dtype not in (dace.int8, dtype):
        raise ValueError(
            f"{name}: values dtype must be int8 or {dtype.typename}, got {values.dtype}"
        )
    if scales.dtype != dtype.scale_typeclass:
        raise ValueError(
            f"{name}: scales dtype must be {dtype.scale_typeclass}, got {scales.dtype}"
        )
    grid = symbolic_ceil_grid(
        [str(extent) for extent in logical_shape], dtype.format.tile, rank
    )
    expected_values = [*grid, *logical_tile(dtype.format.tile, rank)]
    if not symbolic_dimensions_match(values.shape, expected_values):
        raise ValueError(
            f"{name}: values shape {tuple(values.shape)} is not {tuple(expected_values)}"
        )
    if not symbolic_dimensions_match(scales.shape, grid):
        raise ValueError(f"{name}: scales shape {tuple(scales.shape)} is not {grid}")


def nested_sdfg(
    node: nodes.LibraryNode, state: dace.SDFGState, sdfg: dace.SDFG
) -> dace.SDFG:
    """A new SDFG holding one non-transient copy of every connected outer array, named by its connector.

    It declares every symbol of those shapes and of ``node.free_symbols`` with the parent's type.
    """
    nested = dace.SDFG(f"{node.label}_sdfg")
    descriptors = {}
    for connector in [*node.in_connectors, *node.out_connectors]:
        if connector not in descriptors:
            descriptors[connector] = copy.deepcopy(
                connector_descriptor(node, state, sdfg, connector)
            )
    symbols = [
        *node.free_symbols,
        *(
            symbol
            for descriptor in descriptors.values()
            for symbol in descriptor.free_symbols
        ),
    ]
    for name in sorted({str(symbol) for symbol in symbols}):
        if name not in sdfg.symbols:
            raise ValueError(
                f"{type(node).__name__} {node.label!r}: symbol {name!r} is not declared in the SDFG"
            )
        nested.add_symbol(name, sdfg.symbols[name])
    for connector, descriptor in descriptors.items():
        descriptor.transient = False
        nested.add_datadesc(connector, descriptor)
    return nested


def shape_strings(shape: Iterable[Any]) -> tuple[str, ...]:
    return tuple(str(extent) for extent in shape)


@library.expansion
class ExpandBlockedDecodePure(ExpandTransformation):
    """An elementwise map of ``fp_arena::blocked::decode`` calls."""

    environments: list[type] = [FPArenaBlocked]

    @staticmethod
    def expansion(
        node: BlockedDecode,
        parent_state: dace.SDFGState,
        parent_sdfg: dace.SDFG,
        **kwargs: Any,
    ) -> dace.SDFG:
        node.validate(parent_sdfg, parent_state)
        sdfg = nested_sdfg(node, parent_state, parent_sdfg)
        state = sdfg.add_state(f"{node.label}_state")
        logical_shape = shape_strings(sdfg.arrays["_out"].shape)
        build_decode_map(
            sdfg,
            state,
            node.dtype,
            ("_values", "_scales", "_out"),
            logical_shape,
            node.label,
        )
        return sdfg


@library.expansion
class ExpandBlockedEncodePure(ExpandTransformation):
    """A map over tiles; each tile fits its scale and commits its checked payload."""

    environments: list[type] = [FPArenaBlocked]

    @staticmethod
    def expansion(
        node: BlockedEncode,
        parent_state: dace.SDFGState,
        parent_sdfg: dace.SDFG,
        **kwargs: Any,
    ) -> dace.SDFG:
        node.validate(parent_sdfg, parent_state)
        sdfg = nested_sdfg(node, parent_state, parent_sdfg)
        state = sdfg.add_state(f"{node.label}_state")
        logical_shape = shape_strings(sdfg.arrays["_in"].shape)
        block_grid = shape_strings(sdfg.arrays["_scales"].shape)
        names = ("_in", "_values", "_scales", "_status")
        build_encode_map(
            sdfg, state, node.dtype, names, logical_shape, block_grid, node.label
        )
        return sdfg


@library.expansion
class ExpandBlockedRescalePure(ExpandTransformation):
    """A map over tiles; each tile decodes, refits its scale and commits its checked payload."""

    environments: list[type] = [FPArenaBlocked]

    @staticmethod
    def expansion(
        node: BlockedRescale,
        parent_state: dace.SDFGState,
        parent_sdfg: dace.SDFG,
        **kwargs: Any,
    ) -> dace.SDFG:
        node.validate(parent_sdfg, parent_state)
        sdfg = nested_sdfg(node, parent_state, parent_sdfg)
        state = sdfg.add_state(f"{node.label}_state")
        proposed = "_proposed" if "_proposed" in node.in_connectors else None
        names = ("_values", "_scales", "_status", proposed)
        block_grid = shape_strings(sdfg.arrays["_scales"].shape)
        build_rescale_map(
            sdfg,
            state,
            node.dtype,
            names,
            shape_strings(node.logical_shape),
            block_grid,
            node.label,
        )
        return sdfg


def checked_dtype(node: nodes.LibraryNode) -> BlockedFloat:
    if not isinstance(node.dtype, BlockedFloat):
        raise ValueError(
            f"{type(node).__name__} {node.label!r}: dtype must be a blocked_float(...), got {node.dtype!r}"
        )
    return node.dtype


@library.node
class BlockedDecode(nodes.LibraryNode):
    """Decode a whole blocked array: ``_values``, ``_scales`` -> ``_out`` (native compute dtype, logical shape)."""

    implementations = {"pure": ExpandBlockedDecodePure}
    default_implementation = "pure"

    dtype = properties.TypeClassProperty(
        default=None, allow_none=True, desc="The blocked_float format"
    )

    def __init__(
        self, name: str, dtype: BlockedFloat | None = None, **kwargs: Any
    ) -> None:
        super().__init__(
            name, inputs={"_values", "_scales"}, outputs={"_out"}, **kwargs
        )
        self.dtype = dtype

    def validate(self, sdfg: dace.SDFG, state: dace.SDFGState) -> None:
        dtype = checked_dtype(self)
        output = connector_descriptor(self, state, sdfg, "_out")
        if output.dtype != dtype.compute_typeclass:
            raise ValueError(
                f"BlockedDecode {self.label!r}: _out dtype must be {dtype.compute_typeclass}"
            )
        values = connector_descriptor(self, state, sdfg, "_values")
        scales = connector_descriptor(self, state, sdfg, "_scales")
        check_pair(self, dtype, values, scales, output.shape)


@library.node
class BlockedEncode(nodes.LibraryNode):
    """Encode a whole native array: ``_in`` -> ``_values``, ``_scales`` and the int32 ``_status`` (values shape)."""

    implementations = {"pure": ExpandBlockedEncodePure}
    default_implementation = "pure"

    dtype = properties.TypeClassProperty(
        default=None, allow_none=True, desc="The blocked_float format"
    )

    def __init__(
        self, name: str, dtype: BlockedFloat | None = None, **kwargs: Any
    ) -> None:
        super().__init__(
            name, inputs={"_in"}, outputs={"_values", "_scales", "_status"}, **kwargs
        )
        self.dtype = dtype

    def validate(self, sdfg: dace.SDFG, state: dace.SDFGState) -> None:
        dtype = checked_dtype(self)
        source = connector_descriptor(self, state, sdfg, "_in")
        if source.dtype != dtype.compute_typeclass:
            raise ValueError(
                f"BlockedEncode {self.label!r}: _in dtype must be {dtype.compute_typeclass}"
            )
        values = connector_descriptor(self, state, sdfg, "_values")
        check_pair(
            self,
            dtype,
            values,
            connector_descriptor(self, state, sdfg, "_scales"),
            source.shape,
        )
        check_status(self, connector_descriptor(self, state, sdfg, "_status"), values)


@library.node
class BlockedRescale(nodes.LibraryNode):
    """Refit every tile's scale of a blocked array in place: ``_values``, ``_scales`` in and out, ``_status`` out.

    With ``proposed=True`` an extra ``_proposed`` input (block-grid shape) supplies the new scales.
    """

    implementations = {"pure": ExpandBlockedRescalePure}
    default_implementation = "pure"

    dtype = properties.TypeClassProperty(
        default=None, allow_none=True, desc="The blocked_float format"
    )
    logical_shape = properties.ShapeProperty(
        default=(), desc="Logical (native) shape of the array"
    )

    def __init__(
        self,
        name: str,
        dtype: BlockedFloat | None = None,
        logical_shape: Sequence[Any] = (),
        proposed: bool = False,
        **kwargs: Any,
    ) -> None:
        inputs = (
            {"_values", "_scales", "_proposed"} if proposed else {"_values", "_scales"}
        )
        super().__init__(
            name, inputs=inputs, outputs={"_values", "_scales", "_status"}, **kwargs
        )
        self.dtype = dtype
        self.logical_shape = tuple(
            pystr_to_symbolic(str(extent)) for extent in logical_shape
        )

    @property
    def free_symbols(self) -> set[str]:
        result: set[str] = set(super().free_symbols)
        for extent in self.logical_shape:
            result.update(str(symbol) for symbol in symbolic.symlist(extent))
        return result

    def validate(self, sdfg: dace.SDFG, state: dace.SDFGState) -> None:
        dtype = checked_dtype(self)
        values = connector_descriptor(self, state, sdfg, "_values")
        scales = connector_descriptor(self, state, sdfg, "_scales")
        check_pair(self, dtype, values, scales, self.logical_shape)
        check_status(self, connector_descriptor(self, state, sdfg, "_status"), values)
        if "_proposed" in self.in_connectors:
            proposed = connector_descriptor(self, state, sdfg, "_proposed")
            if proposed.dtype != scales.dtype or not symbolic_dimensions_match(
                proposed.shape, scales.shape
            ):
                raise ValueError(
                    f"BlockedRescale {self.label!r}: _proposed must match the scales dtype and shape"
                )


def check_status(node: nodes.LibraryNode, status: Any, values: Any) -> None:
    if status.dtype != dace.int32 or not symbolic_dimensions_match(
        status.shape, values.shape
    ):
        raise ValueError(
            f"{type(node).__name__} {node.label!r}: _status must be int32 with the values shape"
        )


def add_blocked_decode(
    state: dace.SDFGState,
    dtype: BlockedFloat,
    values: str,
    scales: str,
    output: str,
    label: str = "blocked_decode",
) -> BlockedDecode:
    """Add ``output = decode(values, scales)`` as a :class:`BlockedDecode` over whole arrays."""
    sdfg = state.sdfg
    node = BlockedDecode(label, dtype)
    state.add_node(node)
    state.add_edge(
        state.add_read(values), None, node, "_values", array_memlet(sdfg, values)
    )
    state.add_edge(
        state.add_read(scales), None, node, "_scales", array_memlet(sdfg, scales)
    )
    state.add_edge(
        node, "_out", state.add_write(output), None, array_memlet(sdfg, output)
    )
    return node


def add_blocked_encode(
    state: dace.SDFGState,
    dtype: BlockedFloat,
    source: str,
    values: str,
    scales: str,
    status: str,
    label: str = "blocked_encode",
) -> BlockedEncode:
    """Add ``values, scales, status = encode(source)`` as a :class:`BlockedEncode` over whole arrays."""
    sdfg = state.sdfg
    node = BlockedEncode(label, dtype)
    state.add_node(node)
    state.add_edge(
        state.add_read(source), None, node, "_in", array_memlet(sdfg, source)
    )
    for connector, name in (
        ("_values", values),
        ("_scales", scales),
        ("_status", status),
    ):
        state.add_edge(
            node, connector, state.add_write(name), None, array_memlet(sdfg, name)
        )
    return node


def add_blocked_rescale(
    state: dace.SDFGState,
    dtype: BlockedFloat,
    names: tuple[str, str, str],
    logical_shape: Sequence[Any],
    proposed: str | None = None,
    label: str = "blocked_rescale",
) -> BlockedRescale:
    """Add an in-place :class:`BlockedRescale` of ``names = (values, scales, status)``, optionally to ``proposed``."""
    values, scales, status = names
    sdfg = state.sdfg
    node = BlockedRescale(label, dtype, logical_shape, proposed=proposed is not None)
    state.add_node(node)
    inputs = [("_values", values), ("_scales", scales)] + (
        [("_proposed", proposed)] if proposed is not None else []
    )
    for connector, name in inputs:
        state.add_edge(
            state.add_read(name), None, node, connector, array_memlet(sdfg, name)
        )
    for connector, name in (
        ("_values", values),
        ("_scales", scales),
        ("_status", status),
    ):
        state.add_edge(
            node, connector, state.add_write(name), None, array_memlet(sdfg, name)
        )
    return node


def expand_inline(
    sdfg: dace.SDFG, state: dace.SDFGState, node: nodes.LibraryNode
) -> None:
    """Expand ``node`` with its default implementation and inline the resulting nested SDFG into ``state``."""
    before = set(state.nodes())
    node.expand(state)
    added = [candidate for candidate in state.nodes() if candidate not in before]
    nested = [
        candidate for candidate in added if isinstance(candidate, nodes.NestedSDFG)
    ]
    if len(nested) != 1:
        raise RuntimeError(
            f"expanding {node.label!r} gave {len(nested)} nested SDFGs, expected one"
        )
    InlineSDFG.apply_to(sdfg, nested_sdfg=nested[0])


dace.library.register_library(__name__, "fp_arena_blocked")
