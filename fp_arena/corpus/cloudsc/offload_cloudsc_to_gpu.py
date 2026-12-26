# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Adapted from https://github.com/spcl/dace/blob/extended/tests/corpus/cloudsc/offload_cloudsc_to_gpu.py

CloudSC GPU offload, in five phases:

1. Schedule the outermost maps on the GPU and everything below them ``Sequential``.
2. Find the constant arrays (:func:`constant_offload_data`): their host copy stays valid.
3. Mirror every non-transient a kernel uses to ``gpu_<name>``, copied in at the start and, unless constant, out at the
   end.
4. Promote transients to ``GPU_Global``, also inside nested SDFGs. A transient that host code accesses stays on the
   host and gets a mirror (:func:`mirror_host_needed_transients`).
5. Turn kernels over the levels into kernels over the columns (:func:`parallelize_level_kernels`): a kernel over the
   levels fits into one block and would run all columns on one SM.
"""

import copy
from collections.abc import Iterable
from typing import Any

import dace
from dace import data, dtypes, subsets, symbolic
from dace.config import Config
from dace.memlet import Memlet
from dace.sdfg import nodes
from dace.sdfg.analysis.writeset_underapproximation import UnderapproximateWrites
from dace.sdfg.graph import MultiConnectorEdge
from dace.sdfg.sdfg import InterstateEdge
from dace.sdfg.state import SDFGState
from dace.transformation.passes.analysis.analysis import (
    FindAccessNodes,
    StateReachability,
)
from dace.transformation.passes.length_one_array_scalar_conversion import (
    ConvertLengthOneArraysToScalars,
)

#: ``state.scope_dict()``: each node's enclosing map entry, ``None`` at the top level.
ScopeDict = dict[nodes.Node, nodes.EntryNode | None]

CPU_STORAGES = (
    dtypes.StorageType.Default,
    dtypes.StorageType.CPU_Heap,
    dtypes.StorageType.Register,
)


def offload_cloudsc_to_gpu(sdfg: dace.SDFG) -> None:
    """Make the canonicalized CloudSC ``sdfg`` GPU-compilable."""
    pin_default_gpu_stream()
    # A length-1 input (ptsphy) read on both sides becomes a Register scalar, which kernels take by value.
    # preserve_abi reaches the non-transient inputs and keeps the signature.
    ConvertLengthOneArraysToScalars(preserve_abi=True, recursive=True).apply_pass(
        sdfg, {}
    )
    symbolize_readonly_range_scalars(sdfg)
    assign_schedules(sdfg)
    mirror_nontransients_to_gpu(sdfg)
    mirror_host_needed_transients(sdfg)
    promote_transients_to_gpu(sdfg)
    propagate_gpu_storage_into_nested_sdfgs(sdfg)
    parallelize_level_kernels(sdfg)
    sdfg.validate()


# Phase 5: level kernels


def parallelize_level_kernels(sdfg: dace.SDFG) -> int:
    """Turn every kernel over the levels whose body walks the columns into a kernel over the columns.

    Two shapes occur: a level map around a sequential column map, whose ranges are swapped, and a
    level map around ``Fill`` nodes of a column range, which becomes a column map around ``Fill``
    nodes of a level range. Each thread then writes only its own column. Any other kernel over the
    levels stays as it is.

    :param sdfg: The offloaded SDFG.
    :return: The number of kernels rewritten.
    """
    rewritten = 0
    for state in sdfg.states():
        scope_children = state.scope_children()
        for entry in state.nodes():
            if not is_level_kernel(entry):
                continue
            children = scope_children[entry]
            inner = [n for n in children if isinstance(n, nodes.MapEntry)]
            fills = [n for n in children if isinstance(n, nodes.LibraryNode)]
            if len(inner) == 1 and not fills:
                rewritten += swap_level_and_column_maps(entry, inner[0])
            elif fills and not inner:
                rewritten += fill_one_column_per_thread(state, entry, fills)
    return rewritten


def is_level_kernel(node: nodes.Node) -> bool:
    """Whether ``node`` opens a one-dimensional kernel over the levels."""
    if not isinstance(node, nodes.MapEntry):
        return False
    level_range = str(node.map.range)
    return (
        node.map.schedule == dtypes.ScheduleType.GPU_Device
        and len(node.map.params) == 1
        and "klev" in level_range
        and "kfdia" not in level_range
    )


def swap_level_and_column_maps(level: nodes.MapEntry, column: nodes.MapEntry) -> bool:
    """Swap the ranges of a level map and the column map right inside it, if they are independent."""
    column_range = str(column.map.range)
    independent = (
        len(column.map.params) == 1
        and "kfdia" in column_range
        and level.map.params[0] not in column_range
    )
    if not independent:
        return False
    level.map.params, column.map.params = column.map.params, level.map.params
    level.map.range, column.map.range = column.map.range, level.map.range
    return True


def fill_one_column_per_thread(
    state: SDFGState, level: nodes.MapEntry, fills: list[nodes.LibraryNode]
) -> bool:
    """Make ``level`` a column map around ``fills``, if each fills one column range per level.

    The map keeps its parameter, which now names the column.
    """
    param = symbolic.pystr_to_symbolic(level.map.params[0])
    written = [
        edge
        for fill in fills
        for edge in state.out_edges(fill)
        if edge.data.data is not None
    ]
    # Compared as text: the same symbol can differ in its assumptions between two expressions.
    level_index = str(param - 1)
    if not all(
        len(edge.data.subset) == 3
        and str(edge.data.subset[1][0]) == level_index
        and str(edge.data.subset[1][1]) == level_index
        and "kfdia" in str(edge.data.subset[2])
        for edge in written
    ):
        return False
    first, last, _ = level.map.range[0]
    column = written[0].data.subset[2]
    for edge in written:
        species = edge.data.subset[0]
        edge.data.subset = subsets.Range(
            [species, (first - 1, last - 1, 1), (param - 1, param - 1, 1)]
        )
    level.map.range = subsets.Range([(column[0] + 1, column[1] + 1, 1)])
    return True


# Phase 0: default stream and dynamic map ranges


def pin_default_gpu_stream() -> None:
    """Put every launch and async transfer on the default stream, wherever the graph is built."""
    Config.set("compiler", "cuda", "max_concurrent_streams", value=-1)


def readonly_range_scalars(graph: dace.SDFG) -> set[str]:
    """Integer Scalars that nothing writes and only map ranges read, through a dynamic-range connector.

    One ordinary reader disqualifies a name: as a symbol it would leave that reader without a container.
    """
    candidates = {
        name
        for name, desc in graph.arrays.items()
        if isinstance(desc, data.Scalar) and desc.dtype in (dace.int32, dace.int64)
    }
    if not candidates:
        return set()
    in_range: set[str] = set()
    for state in graph.states():
        for node in state.nodes():
            if isinstance(node, nodes.MapEntry):
                in_range |= {str(s) for s in node.map.range.free_symbols}
    candidates &= in_range

    for state in graph.states():
        for node in state.nodes():
            if not (isinstance(node, nodes.AccessNode) and node.data in candidates):
                continue
            if any(not edge.data.is_empty() for edge in state.in_edges(node)):
                candidates.discard(node.data)
                continue
            for edge in state.out_edges(node):
                if edge.data.is_empty():
                    continue
                if not (
                    isinstance(edge.dst, nodes.MapEntry) and edge.dst_conn == node.data
                ):
                    candidates.discard(node.data)
                    break
    return candidates


def symbolize_readonly_range_scalars(sdfg: dace.SDFG) -> int:
    """Turn read-only dynamic map ranges into SDFG symbols. Returns how many were converted.

    The CUDA code generator mishandles a kernel range read through a connector named after its container: the launch
    site declares ``int kidia = kidia[0];``, and a symbol used only in the grid expression is missing from the wrapper's
    signature. A symbol is passed like ``klev`` and has neither problem. The caller still passes ``kidia=``.
    """
    converted = 0
    for graph in sdfg.all_sdfgs_recursive():
        names = readonly_range_scalars(graph)
        if not names:
            continue
        for state in graph.states():
            for node in list(state.nodes()):
                if not (isinstance(node, nodes.AccessNode) and node.data in names):
                    continue
                for edge in list(state.out_edges(node)):
                    if edge.data.is_empty():
                        continue
                    edge.dst.remove_in_connector(edge.dst_conn)
                    state.remove_edge(edge)
                if state.out_degree(node) > 0:
                    continue
                for edge in list(state.in_edges(node)):
                    state.remove_edge(edge)
                state.remove_node(node)
        for name in sorted(names):
            dtype = graph.arrays[name].dtype
            graph.remove_data(name, validate=False)
            graph.add_symbol(name, dtype)
            converted += 1
    return converted


# Phase 1: schedules


def assign_schedules(sdfg: dace.SDFG, in_kernel: bool = False) -> None:
    """Offload the outermost maps and library nodes, and make everything below them sequential.

    ``in_kernel`` carries the enclosing kernel into nested SDFGs, where the scope dict restarts.
    """
    for state in sdfg.states():
        sdict = state.scope_dict()
        for node in state.nodes():
            below = in_kernel or sdict[node] is not None
            schedule = dtypes.ScheduleType.Sequential if below else dtypes.ScheduleType.GPU_Device
            if isinstance(node, nodes.MapEntry):
                node.map.schedule = schedule
            elif isinstance(node, nodes.LibraryNode):
                node.schedule = schedule
            elif isinstance(node, nodes.NestedSDFG):
                assign_schedules(node.sdfg, below)


# Phase 2: constant classification


def constant_offload_data(
    sdfg: dace.SDFG, candidates: set[str]
) -> dict[str, SDFGState | None]:
    """Which of ``candidates`` are constant, and the state that produces each (``None`` if read-only).

    Constant: the host copy is complete before the first device read and never invalidated, so one copy-in suffices.
    That holds for an array nobody writes, and for one written once, by the host, in a state that runs at most once,
    fully covered under the write-set under-approximation and read only in states reachable from it. Anything unproven
    makes the normal round trip. Needs the schedules (:func:`assign_schedules`) to tell host from device writes.
    """
    access = FindAccessNodes().apply_pass(sdfg, {})[sdfg.cfg_id]
    reachable = StateReachability().apply_pass(sdfg, {})[sdfg.cfg_id]
    approximation = (
        UnderapproximateWrites().apply_pass(sdfg, {})[sdfg.cfg_id].approximation
    )
    acyclic = not sdfg.has_cycles()

    constants: dict[str, SDFGState | None] = {}
    for name in candidates:
        per_state = access[name]
        writers = [
            (state, node) for state, (_, writes) in per_state.items() for node in writes
        ]
        if not writers:
            constants[name] = None
            continue
        if len(writers) != 1 or not acyclic:
            continue
        state, node = writers[0]
        # Runs at most once: directly in the root graph (not in a loop or branch region) and the root
        # graph itself has no back edges.
        if state.parent_graph is not sdfg:
            continue
        # A read in the producing state would be served by a mirror that does not exist yet.
        if per_state[state][0]:
            continue
        # A device-side write leaves the host copy stale, so copying host -> device would clobber it.
        if is_kernel_side(node, state, state.scope_dict()):
            continue
        if not fully_written(state, node, sdfg.arrays[name], approximation):
            continue
        readers = {s for s, (reads, _) in per_state.items() if reads}
        if not readers <= reachable[state]:
            continue
        constants[name] = state
    return constants


def fully_written(
    state: SDFGState, node: nodes.AccessNode, desc: data.Data, approximation: dict[MultiConnectorEdge[Memlet], Memlet]
) -> bool:
    """True iff the incoming edges provably write the whole of ``desc``: one edge covers it, or
    single-element writes enumerate it (:func:`elementwise_writes_cover`)."""
    full = subsets.Range.from_array(desc)
    written = []
    for edge in state.in_edges(node):
        approximated = approximation.get(edge)
        if approximated is None or approximated.subset is None:
            continue  # unknown writes only ADD coverage, so dropping them stays under-approximate
        if approximated.subset.covers(full):
            return True
        written.append(approximated.subset)
    return elementwise_writes_cover(written, desc)


def elementwise_writes_cover(
    written: Iterable[subsets.Subset], desc: data.Data
) -> bool:
    """True iff ``written`` is a set of constant single-element writes hitting every element.

    ``SubsetUnion.covers`` asks whether one member covers the argument, so it cannot prove this for the writes an
    unrolled loop leaves behind.
    """
    maybe_shape = [as_constant(dim) for dim in desc.shape]
    shape = [dim for dim in maybe_shape if dim is not None]
    if len(shape) != len(maybe_shape):
        return False
    total = 1
    for dim in shape:
        total *= dim
    if total == 0:
        return False

    covered: set[tuple[int, ...]] = set()
    for subset in written:
        members = (
            subset.subset_list if isinstance(subset, subsets.SubsetUnion) else [subset]
        )
        for member in members:
            if member.num_elements() != 1 or member.dims() != len(shape):
                return False
            maybe_index = [as_constant(begin) for begin, _, _ in member.ranges]
            index = tuple(i for i in maybe_index if i is not None)
            if len(index) != len(maybe_index):
                return False
            if any(not 0 <= i < dim for i, dim in zip(index, shape)):
                return False
            covered.add(index)
    return len(covered) == total


def as_constant(expression: Any) -> int | None:
    """``expression`` as a Python int, or None if it is not a compile-time constant."""
    value = symbolic.simplify(symbolic.pystr_to_symbolic(expression))
    return int(value) if value.is_Integer else None


# Phase 3: mirror kernel-side non-transients


def mirror_nontransients_to_gpu(sdfg: dace.SDFG) -> None:
    """Give every non-transient Array a kernel uses a ``gpu_<name>`` sibling on ``GPU_Global``: copied in in a
    new head state (a produced constant after its producer) and, unless constant, out in a new terminal state."""
    mirrored = arrays_needing_gpu_mirror(sdfg)
    if not mirrored:
        return
    constants = constant_offload_data(sdfg, mirrored)

    old_start = sdfg.start_block
    head = sdfg.add_state("gpu_copy_in", is_start_block=True)
    sdfg.add_edge(head, old_start, InterstateEdge())
    sinks = sdfg.sink_nodes()
    tail = sdfg.add_state("gpu_copy_out")
    for sink in sinks:
        sdfg.add_edge(sink, tail, InterstateEdge())
    # One copy-in state per constant producer, so the mirror is filled after the host value is final.
    after_producer = {
        state: sdfg.add_state_after(state, "gpu_const_copy_in")
        for state in set(constants.values()) - {None}
    }
    copy_states = {head, tail} | set(after_producer.values())

    for name in sorted(mirrored):
        desc = sdfg.arrays[name]
        gpu_name = add_gpu_mirror(sdfg, name)
        producer = constants.get(name)
        copy_in = head if producer is None else after_producer[producer]
        add_full_copy(copy_in, name, desc, gpu_name)
        if name not in constants:
            add_full_copy(tail, gpu_name, sdfg.arrays[gpu_name], name)

    retargeted = set()
    for state in sdfg.states():
        if state in copy_states:
            continue
        sdict = state.scope_dict()
        for node in state.nodes():
            if (
                isinstance(node, nodes.AccessNode)
                and node.data in mirrored
                and is_kernel_side(node, state, sdict)
            ):
                node.data = "gpu_" + node.data
                retargeted.add(id(node))

    for state in sdfg.states():
        if state in copy_states:
            continue
        sdict = state.scope_dict()
        for edge in state.edges():
            if edge.data is None or edge.data.data not in mirrored:
                continue
            if edge_is_kernel_side(edge, state, sdict, retargeted):
                edge.data.data = "gpu_" + edge.data.data


def add_gpu_mirror(graph: dace.SDFG, name: str) -> str:
    """Add the ``GPU_Global`` sibling of ``name`` and return its name."""
    gpu_name = f"gpu_{name}"
    if gpu_name in graph.arrays:
        raise ValueError(f"{gpu_name!r} already exists in {graph.name!r}: is it offloaded already?")
    desc = copy.deepcopy(graph.arrays[name])
    desc.transient = True
    desc.storage = dtypes.StorageType.GPU_Global
    desc.lifetime = dtypes.AllocationLifetime.SDFG
    graph.add_datadesc(gpu_name, desc)
    return gpu_name


def add_full_copy(state: SDFGState, src: str, src_desc: data.Data, dst: str) -> None:
    """A whole-array AccessNode -> AccessNode copy."""
    state.add_edge(
        state.add_read(src),
        None,
        state.add_write(dst),
        None,
        Memlet.from_array(src, src_desc),
    )


def arrays_needing_gpu_mirror(sdfg: dace.SDFG) -> set[str]:
    """Non-transient CPU-storage Arrays that a kernel reads or writes."""
    candidates = {
        name
        for name, desc in sdfg.arrays.items()
        if isinstance(desc, data.Array)
        and not desc.transient
        and desc.storage in CPU_STORAGES
    }
    return candidates & device_touched_per_sdfg(sdfg)[id(sdfg)]


def is_device_boundary(node: nodes.Node) -> bool:
    """A Map/Library boundary node scheduled on ``GPU_Device`` -- data crossing it is device data."""
    if isinstance(node, (nodes.MapEntry, nodes.MapExit)):
        return bool(node.map.schedule == dtypes.ScheduleType.GPU_Device)
    if isinstance(node, nodes.LibraryNode):
        return bool(node.schedule == dtypes.ScheduleType.GPU_Device)
    return False


def in_device_scope(node: nodes.Node, sdict: ScopeDict) -> bool:
    """Whether a ``GPU_Device`` map of the node's own state encloses it."""
    parent = sdict[node]
    while parent is not None:
        if isinstance(parent, nodes.MapEntry) and is_device_boundary(parent):
            return True
        parent = sdict[parent]
    return False


def touches_device(
    node: nodes.Node, state: SDFGState, sdict: ScopeDict, in_kernel: bool = False
) -> bool:
    """Whether ``node`` runs on the device or is an access node next to a ``GPU_Device`` map or library node.

    ``in_kernel`` carries the enclosing kernel into nested SDFGs, where the scope dict restarts.
    """
    if in_kernel or in_device_scope(node, sdict):
        return True
    if not isinstance(node, nodes.AccessNode):
        return False
    return any(is_device_boundary(e.src) for e in state.in_edges(node)) or any(
        is_device_boundary(e.dst) for e in state.out_edges(node)
    )


def device_touched_per_sdfg(
    graph: dace.SDFG, in_kernel: bool = False, out: dict[int, set[str]] | None = None
) -> dict[int, set[str]]:
    """Map ``id(sdfg)`` to the data names a ``GPU_Device`` computation uses, for ``graph`` and every SDFG below it.

    One top-down walk, so nested SDFGs know the kernel around them. Edges count as well as nodes: an array can reach a
    kernel through a memlet path without an access node of its own next to it.
    """
    if out is None:
        out = {}
    touched: set[str] = set()
    for state in graph.states():
        sdict = state.scope_dict()
        for edge in state.edges():
            if edge.data is None or edge.data.data is None:
                continue
            if any(
                is_device_boundary(end) or touches_device(end, state, sdict, in_kernel)
                for end in (edge.src, edge.dst)
            ):
                touched.add(edge.data.data)
        for node in state.nodes():
            if isinstance(node, nodes.AccessNode):
                if touches_device(node, state, sdict, in_kernel):
                    touched.add(node.data)
            elif isinstance(node, nodes.NestedSDFG):
                below = in_kernel or touches_device(node, state, sdict)
                device_touched_per_sdfg(node.sdfg, below, out)
                inner = out[id(node.sdfg)]
                for edge in list(state.in_edges(node)) + list(state.out_edges(node)):
                    if edge.data is None or edge.data.data is None:
                        continue
                    conn = edge.dst_conn if edge.dst is node else edge.src_conn
                    if conn in inner:
                        touched.add(edge.data.data)
    out[id(graph)] = touched
    return out


def device_written_per_sdfg(
    graph: dace.SDFG, in_kernel: bool = False, out: dict[int, set[str]] | None = None
) -> dict[int, set[str]]:
    """Names written by device code, per SDFG, following NestedSDFG connector bindings."""
    if out is None:
        out = {}
    written: set[str] = set()
    for state in graph.states():
        sdict = state.scope_dict()
        for node in state.nodes():
            if isinstance(node, nodes.AccessNode):
                if state.in_degree(node) == 0:
                    continue
                # Not touches_device: that also holds when the host writes and only a kernel reads.
                if (
                    in_kernel
                    or in_device_scope(node, sdict)
                    or any(is_device_boundary(edge.src) for edge in state.in_edges(node))
                ):
                    written.add(node.data)
            elif isinstance(node, nodes.NestedSDFG):
                below = in_kernel or touches_device(node, state, sdict)
                device_written_per_sdfg(node.sdfg, below, out)
                inner = out[id(node.sdfg)]
                # Only out-edges: a NestedSDFG writes an outer array through an output connector.
                for edge in state.out_edges(node):
                    if (
                        edge.data is not None
                        and edge.data.data is not None
                        and edge.src_conn in inner
                    ):
                        written.add(edge.data.data)
    out[id(graph)] = written
    return out


def sdfgs_inside_kernels(
    graph: dace.SDFG, in_kernel: bool = False, out: set[int] | None = None
) -> set[int]:
    """``id(sdfg)`` of every SDFG below ``graph`` that runs inside a ``GPU_Device`` kernel."""
    if out is None:
        out = set()
    if in_kernel:
        out.add(id(graph))
    for state in graph.states():
        sdict = state.scope_dict()
        for node in state.nodes():
            if isinstance(node, nodes.NestedSDFG):
                sdfgs_inside_kernels(
                    node.sdfg, in_kernel or touches_device(node, state, sdict), out
                )
    return out


def device_facing(node: nodes.Node, state: SDFGState, sdict: ScopeDict) -> bool:
    """Whether ``node`` runs device code, or is a NestedSDFG whose interior may: its inner storage is settled by
    :func:`propagate_gpu_storage_into_nested_sdfgs`."""
    if isinstance(node, nodes.NestedSDFG) or is_device_boundary(node):
        return True
    return touches_device(node, state, sdict)


def is_kernel_side(node: nodes.AccessNode, state: SDFGState, sdict: ScopeDict) -> bool:
    """Whether the device produces or consumes this access, following the memlet path through map connectors."""
    if touches_device(node, state, sdict):
        return True
    if any(
        device_facing(state.memlet_path(e)[0].src, state, sdict)
        for e in state.in_edges(node)
    ):
        return True
    return any(
        device_facing(state.memlet_path(e)[-1].dst, state, sdict)
        for e in state.out_edges(node)
    )


def edge_is_kernel_side(
    edge: MultiConnectorEdge[Memlet],
    state: SDFGState,
    sdict: ScopeDict,
    retargeted: set[int]
) -> bool:
    """Whether an endpoint was retargeted or the edge's memlet path ends in device code."""
    if id(edge.src) in retargeted or id(edge.dst) in retargeted:
        return True
    path = state.memlet_path(edge)
    return device_facing(path[0].src, state, sdict) or device_facing(
        path[-1].dst, state, sdict
    )


# Phase 4: transient promotion and NSDFG storage propagation


def interstate_read_arrays(graph: dace.SDFG) -> set[str]:
    """Transient Array names an interstate edge within ``graph`` reads, which happens on the host."""
    names: set[str] = set()
    arrays = set(graph.arrays)
    for edge in graph.all_interstate_edges():
        for name in edge.data.free_symbols & arrays:
            desc = graph.arrays[name]
            if isinstance(desc, data.Array) and desc.transient:
                names.add(name)
    return names


def host_tasklet_arrays(graph: dace.SDFG, in_kernel: bool) -> set[str]:
    """Transient Array names that host tasklets of ``graph`` read or write, also through map connectors.

    ``in_kernel`` comes from :func:`sdfgs_inside_kernels`: inside a kernel every tasklet is device code.
    """
    names: set[str] = set()
    for state in graph.states():
        sdict = state.scope_dict()
        for node in state.nodes():
            if not isinstance(node, nodes.AccessNode):
                continue
            desc = graph.arrays.get(node.data)
            if not (isinstance(desc, data.Array) and desc.transient):
                continue
            for edge in state.all_edges(node):
                # An empty memlet orders the tasklet after the array; it accesses nothing.
                if edge.data.is_empty():
                    continue
                path = state.memlet_path(edge)
                tasklet = path[0].src if edge.dst is node else path[-1].dst
                if isinstance(tasklet, nodes.Tasklet) and not touches_device(tasklet, state, sdict, in_kernel):
                    names.add(node.data)
                    break
    return names


def host_pinned_arrays(graph: dace.SDFG, in_kernel: bool) -> set[str]:
    """Transient Arrays that must stay on the host because an interstate edge or a host tasklet accesses them."""
    return interstate_read_arrays(graph) | host_tasklet_arrays(graph, in_kernel)


def mirror_host_needed_transients(sdfg: dace.SDFG) -> int:
    """Give a transient that host code touches and a kernel reads a ``gpu_<name>`` mirror.

    The host array keeps its writers and host readers, and every state that writes it is followed by a copy to the
    mirror, which the kernels read. An array the device also writes is skipped: the host copy would go stale.
    Returns the number of transients mirrored.
    """
    count = 0
    per_graph = device_touched_per_sdfg(sdfg)
    written_per_graph = device_written_per_sdfg(sdfg)
    inside = sdfgs_inside_kernels(sdfg)
    for graph in sdfg.all_sdfgs_recursive():
        in_kernel = id(graph) in inside
        device_written = written_per_graph.get(id(graph), set())
        mirrored = (
            host_pinned_arrays(graph, in_kernel) & per_graph.get(id(graph), set())
        ) - device_written
        if not mirrored:
            continue
        copy_states: set[SDFGState] = set()
        for name in sorted(mirrored):
            gpu_name = add_gpu_mirror(graph, name)
            writer_states = [
                state
                for state in graph.states()
                if any(
                    isinstance(n, nodes.AccessNode)
                    and n.data == name
                    and state.in_edges(n)
                    for n in state.nodes()
                )
            ]
            for wstate in writer_states:
                cstate = wstate.parent_graph.add_state_after(wstate, f"gpu_copy_{name}")
                add_full_copy(cstate, name, graph.arrays[name], gpu_name)
                copy_states.add(cstate)
        for name in sorted(mirrored):
            retarget_kernel_side_reads(graph, name, "gpu_" + name, copy_states)
        count += len(mirrored)
    return count


def retarget_kernel_side_reads(
    graph: dace.SDFG, name: str, gpu_name: str, skip: set[SDFGState]
) -> None:
    """Point kernel-side accesses of ``name`` at ``gpu_name``, except in the copy states ``skip``.

    An access node with both host and device edges is split: a new ``gpu_name`` node takes the device edges.
    """
    retargeted: set[int] = set()
    for state in graph.states():
        if state in skip:
            continue
        sdict = state.scope_dict()
        for node in list(state.nodes()):
            if not (isinstance(node, nodes.AccessNode) and node.data == name):
                continue
            # Empty memlets only order nodes. A data name would turn one into a copy.
            in_edges = [e for e in state.in_edges(node) if not e.data.is_empty()]
            out_edges = [e for e in state.out_edges(node) if not e.data.is_empty()]
            in_device = [
                device_facing(state.memlet_path(e)[0].src, state, sdict)
                for e in in_edges
            ]
            out_device = [
                device_facing(state.memlet_path(e)[-1].dst, state, sdict)
                for e in out_edges
            ]
            if not any(in_device) and not any(out_device):
                continue
            if all(in_device) and all(out_device):
                node.data = gpu_name
                retargeted.add(id(node))
                continue
            mirror = state.add_access(gpu_name)
            retargeted.add(id(mirror))
            if not all(in_device):
                # The kernel runs before the copy state that follows this state's host write.
                state.add_nedge(node, mirror, Memlet.from_array(gpu_name, graph.arrays[gpu_name]))
            for edge, device in zip(in_edges, in_device):
                if not device:
                    continue
                memlet = copy.deepcopy(edge.data)
                memlet.data = gpu_name
                state.remove_edge(edge)
                state.add_edge(edge.src, edge.src_conn, mirror, edge.dst_conn, memlet)
            for edge, device in zip(out_edges, out_device):
                if not device:
                    continue
                memlet = copy.deepcopy(edge.data)
                memlet.data = gpu_name
                state.remove_edge(edge)
                state.add_edge(mirror, edge.src_conn, edge.dst, edge.dst_conn, memlet)
    for state in graph.states():
        if state in skip:
            continue
        sdict = state.scope_dict()
        for edge in state.edges():
            if edge.data is None or edge.data.data != name:
                continue
            if edge_is_kernel_side(edge, state, sdict, retargeted):
                edge.data.data = gpu_name


def promote_transients_to_gpu(sdfg: dace.SDFG) -> None:
    """Transient Arrays -> ``GPU_Global``; Scalars -> ``Register`` at ``State`` lifetime.

    Non-transient scalars too: a CPU_Heap scalar of a nested SDFG cannot be passed into a kernel. ``State`` lifetime,
    because at ``Scope`` lifetime the C++ declaration lands in the block of the component that writes the scalar, out of
    reach of a kernel launch in another component of the state.
    """
    per_graph = device_touched_per_sdfg(sdfg)
    inside = sdfgs_inside_kernels(sdfg)
    for graph in sdfg.all_sdfgs_recursive():
        host_needed = host_pinned_arrays(graph, id(graph) in inside)
        device = per_graph.get(id(graph), set())
        for name, desc in graph.arrays.items():
            if desc.storage not in CPU_STORAGES:
                continue
            if isinstance(desc, data.Array) and desc.transient:
                if name not in device or name in host_needed:
                    continue
                desc.storage = dtypes.StorageType.GPU_Global
            elif isinstance(desc, data.Scalar):
                desc.storage = dtypes.StorageType.Register
                desc.lifetime = dtypes.AllocationLifetime.State


def propagate_gpu_storage_into_nested_sdfgs(
    sdfg: dace.SDFG, inside: set[int] | None = None
) -> None:
    """Give an NSDFG's inner descriptor the ``GPU_Global`` storage of its outer binding, unless one of its
    interstate edges reads the name on the host. Inside a kernel those edges run on the device."""
    if inside is None:
        inside = sdfgs_inside_kernels(sdfg)
    for state in sdfg.states():
        for node in state.nodes():
            if not isinstance(node, nodes.NestedSDFG):
                continue
            host_only = (
                set()
                if id(node.sdfg) in inside
                else names_used_on_interstate_edges(node.sdfg)
            )
            for edge in list(state.in_edges(node)) + list(state.out_edges(node)):
                if edge.data is None or edge.data.data is None:
                    continue
                outer = state.sdfg.arrays.get(edge.data.data)
                if outer is None or outer.storage != dtypes.StorageType.GPU_Global:
                    continue
                conn = edge.dst_conn if edge.dst is node else edge.src_conn
                if conn is None or conn in host_only:
                    continue
                inner = node.sdfg.arrays.get(conn)
                if isinstance(inner, data.Array):
                    inner.storage = dtypes.StorageType.GPU_Global
            propagate_gpu_storage_into_nested_sdfgs(node.sdfg, inside)


def names_used_on_interstate_edges(sdfg: dace.SDFG) -> set[str]:
    """Data names referenced by any interstate edge in ``sdfg`` or its descendants."""
    names: set[str] = set()
    for graph in sdfg.all_sdfgs_recursive():
        arrays = set(graph.arrays)
        for edge in graph.all_interstate_edges():
            names |= edge.data.free_symbols & arrays
    return names
