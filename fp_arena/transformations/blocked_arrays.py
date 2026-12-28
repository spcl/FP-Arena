# Copyright 2026 ETH Zurich and the FP-Arena authors. All rights reserved.
"""Store named arrays of a program in blocked floating-point storage."""

from __future__ import annotations

import copy
from collections.abc import Collection, Mapping

import dace
from dace import nodes, subsets
from dace.sdfg import memlet_utils

from fp_arena.blocked_nodes import array_memlet, physical_indices, shape_strings, symbolic_ceil_grid
from fp_arena.dtypes import BlockedFloat
from fp_arena.transformations.blocked_storage import (
    BlockedBinding,
    BlockedLoweringError,
    BlockedLoweringResult,
    RescaleMode,
    check_control_flow,
    lower_blocked_storage,
)


def copies_to_maps(sdfg: dace.SDFG, names: Collection[str]) -> None:
    """Turn every plain copy from or to one of ``names`` into a map over its elements, which can encode and decode."""
    for state in sdfg.states():
        for edge in state.edges():
            ends = [end.data for end in (edge.src, edge.dst) if isinstance(end, nodes.AccessNode)]
            if len(ends) != 2 or not set(ends) & set(names) or edge.data.wcr is not None or edge.data.dynamic:
                continue
            if memlet_utils.can_memlet_be_turned_into_a_map(edge, state, sdfg):
                memlet_utils.memlet_to_map(edge, state, sdfg)


def tile_array(sdfg: dace.SDFG, name: str, dtype: BlockedFloat) -> BlockedBinding:
    """Replace ``name`` by a tiled values array and a scales array, and point every access at its tile and lane.

    Only element accesses are rewritten to one element. Every other memlet covers the whole tiled array: that is
    exact at a map boundary, and the lowering refuses the rest.
    """
    original = sdfg.arrays[name]
    if not isinstance(original, dace.data.Array) or original.transient:
        raise BlockedLoweringError(f"blocked storage takes an array argument of the program, {name!r} is not one")
    rank = len(original.shape)
    try:
        tile = dtype.format.logical_tile(rank)
    except ValueError as error:
        raise BlockedLoweringError(f"array {name!r}: {error}") from error
    shape = shape_strings(original.shape)
    grid = symbolic_ceil_grid(shape, dtype.format.tile, rank)
    values, _ = sdfg.add_array(
        f"{name}_values", [*grid, *tile], dtype.compute_typeclass, transient=True, find_new_name=True
    )
    scales, _ = sdfg.add_array(f"{name}_scales", grid, dtype.scale_typeclass, transient=True, find_new_name=True)
    for state in sdfg.states():
        for edge in state.edges():
            if edge.data.is_empty() or edge.data.data != name:
                continue
            boundary = isinstance(edge.dst, nodes.MapEntry) or isinstance(edge.src, nodes.MapExit)
            subset = edge.data.subset
            if boundary or subset is None or subset.num_elements() != 1:
                edge.data.subset = array_memlet(sdfg, values).subset
            else:
                blocks, lanes = physical_indices(dtype.format.tile, [str(index) for index in subset.min_element()])
                edge.data.subset = subsets.Range.from_string(", ".join(blocks + lanes))
            edge.data.data = values
        for node in state.data_nodes():
            if node.data == name:
                node.data = values
    del sdfg.arrays[name]
    return BlockedBinding(
        values=values,
        scales=scales,
        source=name,
        original_descriptor=original,
        logical_shape=shape,
        block_grid=grid,
        tile=dtype.format.tile,
        data_dtype=dtype.format.data_dtype.name,
        scale_dtype=dtype.format.scale_dtype.name,
        compute_dtype=dtype.compute_dtype.name,
        scale_policy=dtype.format.policy,
    )


def apply_blocked_storage(
    sdfg: dace.SDFG,
    arrays: Mapping[str, BlockedFloat],
    *,
    rescale: RescaleMode = RescaleMode.ON_WRITE,
    gpu: bool = False,
) -> BlockedLoweringResult:
    """Store array arguments of a program in blocked storage. Only the storage changes.

    The pass fuses and reorders no map. It turns a plain copy of a named array into a map over its elements.

    :param sdfg: A program that reads and writes the arrays element by element or in plain copies.
    :param arrays: The blocked format of each array, by argument name.
    :param rescale: ``ON_WRITE`` refits a tile whenever a map writes it. ``EXPLICIT`` keeps every scale until a
        rescale step that :func:`rescale_blocked_array` adds.
    :param gpu: As in :func:`lower_blocked_storage`.
    :returns: A transformed deep copy with the same arguments plus one status array per blocked array.
    """
    missing = sorted(set(arrays) - set(sdfg.arrays))
    if missing:
        raise BlockedLoweringError(f"the program has no arrays {missing}")
    working = copy.deepcopy(sdfg)
    check_control_flow(working, arrays)
    copies_to_maps(working, arrays)
    bindings = [tile_array(working, name, dtype) for name, dtype in arrays.items()]
    return lower_blocked_storage(working, {binding.values: binding for binding in bindings}, rescale=rescale, gpu=gpu)
