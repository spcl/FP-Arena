# Copyright 2026 ETH Zurich and the FP-Arena authors. All rights reserved.
"""Lowering of storage-only containers to their base type plus explicit casts.

A storage-only container stores a narrow type while every use computes at a
wider one. ``lower_storage_only`` gives each such container its narrow type and
makes the conversions explicit: an upcast (storage -> compute) at each read and
a downcast (compute -> storage) before each store.

Each conversion is a scalar cast tasklet on the edge of the tasklet that reads or
writes the container, so a cast inside a map runs per element. A copy to or from a
container of another type is cast directly, elementwise. A read in control flow
converts to the type the container had.
"""

from __future__ import annotations

from typing import Any

import dace
from dace import subsets
from dace.sdfg import nodes
from dace.sdfg import utils as sdfg_utils
from dace.sdfg.state import SDFGState
from networkx.utils import UnionFind

from fp_arena.dtypes import StorageOnly
from fp_arena.transformations.change_and_propagate_fp_types import (
    DEFAULT_PROMOTION_RULES,
    QKey,
    _cast_control_flow_reads,
    _class_types,
    _connector_type,
    _is_fp,
    _promote,
    _unify_message_buffers,
    cast_copy,
    copy_ends,
    find_storage_only,
    moves_one_fp_type,
    splice_cast,
)

#: Array name -> typeclass.
TypeMap = dict[str, dace.dtypes.typeclass]
#: A memlet edge of an SDFG state (DaCe is untyped).
Edge = Any


# Gives the untyped and storage-only connectors of every tasklet that uses a
# storage-only container the type their container had, so that it counts.
def type_connectors(sdfg: dace.SDFG, storage: TypeMap, original: TypeMap) -> None:
    for state in sdfg.states():
        for node in state.nodes():
            if not isinstance(node, nodes.Tasklet):
                continue
            edges = [e for e in state.all_edges(node) if e.data.data is not None]
            if not any(e.data.data in storage for e in edges):
                continue
            for e in edges:
                output = e.src is node
                conn = e.src_conn if output else e.dst_conn
                connectors = node.out_connectors if output else node.in_connectors
                if conn in connectors and (
                    connectors[conn].type is None or find_storage_only(connectors[conn])
                ):
                    name = e.data.data
                    connectors[conn] = _connector_type(
                        node, sdfg.arrays[name], e.data, original[name], output
                    )


# The storage types reaching a tasklet's input (or output) connectors.
def storage_connectors(
    state: SDFGState, tasklet: nodes.Tasklet, storage: TypeMap, outputs: bool
) -> TypeMap:
    found: TypeMap = {}
    edges = state.out_edges(tasklet) if outputs else state.in_edges(tasklet)
    for edge in edges:
        conn = edge.src_conn if outputs else edge.dst_conn
        if conn is None or edge.data.data not in storage:
            continue
        dtype = storage[edge.data.data]
        if found.get(conn, dtype) != dtype:
            raise NotImplementedError(
                f"lower_storage_only: connector {conn!r} of tasklet {tasklet.label!r} "
                f"is fed by storage-only containers of different storage types "
                f"({found[conn]} and {dtype})"
            )
        found[conn] = dtype
    return found


# The type a tasklet computes at on the side of *conn*: the join of the strong
# floating-point connectors on that side, else on the other side, else the
# connector's own type; never narrower than the widest storage type on the tasklet.
def tasklet_compute_type(
    state: SDFGState,
    tasklet: nodes.Tasklet,
    conn: str,
    read: bool,
    storage: TypeMap,
) -> dace.dtypes.typeclass | None:
    inputs = storage_connectors(state, tasklet, storage, outputs=False)
    outputs = storage_connectors(state, tasklet, storage, outputs=True)
    sides = [(tasklet.in_connectors, inputs), (tasklet.out_connectors, outputs)]
    if not read:
        sides.reverse()
    target: dace.dtypes.typeclass | None = None
    for connectors, stored in sides:
        for name, dtype in connectors.items():
            if name not in stored and _is_fp(dtype):
                target = _promote(target, dtype, DEFAULT_PROMOTION_RULES)
        if target is not None:
            break
    own = sides[0][0].get(conn)
    if target is None and _is_fp(own):
        target = own
    for dtype in (*inputs.values(), *outputs.values()):
        target = _promote(target, dtype, DEFAULT_PROMOTION_RULES)
    return target


# Casts storage-only container *edge.data.data* at the tasklet that reads (*read*)
# or writes it through *edge*.
def lower_access(
    state: SDFGState,
    sdfg: dace.SDFG,
    edge: Edge,
    read: bool,
    storage: TypeMap,
    compute: TypeMap,
    original: TypeMap,
) -> None:
    name, node = edge.data.data, edge.dst if read else edge.src
    conn = edge.dst_conn if read else edge.src_conn
    if conn is None:
        return
    target = compute.get(name) or tasklet_compute_type(state, node, conn, read, storage)
    if not read and target == storage[name] and _is_fp(node.out_connectors[conn]):
        # The store itself still converts from the connector's type
        target = node.out_connectors[conn]
    volume = 1 if edge.data.subset is None else edge.data.num_elements()
    if volume != 1 and original[name] != storage[name]:
        target = original[name]
    if target is None or target == storage[name]:
        return
    if volume != 1:
        raise NotImplementedError(
            f"lower_storage_only: {node.label!r} accesses storage-only container "
            f"{name!r} as a whole subset ({volume} elements); a scalar cast "
            "cannot mirror it"
        )
    splice_cast(state, sdfg, edge, target, read)


# Rejects every storage-only access this pass cannot lower safely.
def reject_unsupported(
    state: SDFGState, sdfg: dace.SDFG, edge: Edge, storage: TypeMap
) -> None:
    names = {
        node.data
        for node in (edge.src, edge.dst)
        if isinstance(node, nodes.AccessNode) and node.data in storage
    }
    if edge.data.data in storage:
        names.add(edge.data.data)
    if not names:
        return
    label = ", ".join(sorted(names))
    for node in (edge.src, edge.dst):
        if moves_one_fp_type(state, node, sdfg):
            continue
        if isinstance(node, (nodes.LibraryNode, nodes.NestedSDFG)):
            kind = "library node" if isinstance(node, nodes.LibraryNode) else "nested SDFG"
            raise NotImplementedError(
                f"lower_storage_only: {kind} {node.label!r} reads or writes "
                f"storage-only container(s) {label} as a whole subset"
            )
    if edge.data.wcr is not None:
        raise NotImplementedError(
            f"lower_storage_only: write-conflict resolution on an edge of storage-only "
            f"container(s) {label} would compute at the storage type"
        )
    if edge.data.dynamic:
        raise NotImplementedError(
            f"lower_storage_only: dynamic memlet on an edge of storage-only "
            f"container(s) {label}"
        )
    for subset in (edge.data.subset, edge.data.other_subset):
        if subset is not None and not isinstance(subset, subsets.Range):
            raise NotImplementedError(
                f"lower_storage_only: unsupported memlet subset {subset!r} on an edge "
                f"of storage-only container(s) {label}"
            )
    if (
        isinstance(edge.src, nodes.AccessNode)
        and isinstance(edge.dst, nodes.AccessNode)
        and edge.src.data == edge.dst.data
    ):
        raise NotImplementedError(
            f"lower_storage_only: storage-only container {edge.src.data!r} is both "
            "read and written on the same edge"
        )


# Lowers one state: rejects unsupported accesses, then casts each one.
def lower_state(
    state: SDFGState, sdfg: dace.SDFG, storage: TypeMap, compute: TypeMap, original: TypeMap
) -> None:
    for edge in list(state.edges()):
        if edge.data.data is None:
            continue
        reject_unsupported(state, sdfg, edge, storage)
        ends = copy_ends(state, edge)
        if ends is not None:
            stored = ends[0] in storage or ends[1] in storage
            if stored and sdfg.arrays[ends[0]].dtype != sdfg.arrays[ends[1]].dtype:
                cast_copy(state, sdfg, edge, ends)
        elif edge.data.data in storage:
            if isinstance(edge.dst, nodes.Tasklet):
                lower_access(state, sdfg, edge, True, storage, compute, original)
            elif isinstance(edge.src, nodes.Tasklet):
                lower_access(state, sdfg, edge, False, storage, compute, original)


# Gives each View of a storage-only container the container's storage type; a
# storage-only View of a strong container is rejected.
def resolve_views(sdfg: dace.SDFG, storage: TypeMap) -> None:
    for state in sdfg.states():
        for node in state.data_nodes():
            if not isinstance(sdfg.arrays[node.data], dace.data.View):
                continue
            container = node
            visited = {node.data}
            while isinstance(sdfg.arrays[container.data], dace.data.View):
                container = sdfg_utils.get_view_node(state, container)
                if container is None:
                    raise ValueError(
                        f"lower_storage_only: View {node.data!r} in state "
                        f"{state.label!r} does not view any container"
                    )
                if container.data in visited:
                    raise ValueError(
                        f"lower_storage_only: cyclic View chain at {container.data!r}"
                    )
                visited.add(container.data)
            if container.data not in storage:
                if node.data in storage:
                    raise ValueError(
                        f"lower_storage_only: storage-only View {node.data!r} aliases "
                        f"strong container {container.data!r}"
                    )
                continue
            if storage.setdefault(node.data, storage[container.data]) != storage[
                container.data
            ]:
                raise ValueError(
                    f"lower_storage_only: View {node.data!r} stores {storage[node.data]} "
                    f"but its container {container.data!r} stores "
                    f"{storage[container.data]}"
                )
            if sdfg.arrays[node.data].dtype != sdfg.arrays[container.data].dtype:
                raise ValueError(
                    f"lower_storage_only: View {node.data!r} "
                    f"({sdfg.arrays[node.data].dtype}) aliases storage-only container "
                    f"{container.data!r} ({sdfg.arrays[container.data].dtype})"
                )


def lower_storage_only(
    sdfg: dace.SDFG,
    storage_types: TypeMap | None = None,
    compute_types: TypeMap | None = None,
) -> None:
    """Give every storage-only container its storage type and insert explicit
    up/down casts at the innermost memlet scope.

    ``storage_types`` maps an array name to the narrow type it stores; it
    defaults to every array whose descriptor is ``storage_only(<base>)``, which
    stores ``<base>``. ``compute_types`` optionally maps a storage-only array to
    the type the tasklets that use it compute at; without it, a tasklet computes at
    the join of its strong connectors, else at its connector type.
    """
    if storage_types is None:
        storage_types = {
            name: desc.dtype.base
            for name, desc in sdfg.arrays.items()
            if isinstance(desc.dtype, StorageOnly)
        }
    storage = dict(storage_types)
    compute = dict(compute_types or {})
    for name, dtype in storage.items():
        if name not in sdfg.arrays:
            raise ValueError(
                f"lower_storage_only: array {name!r} not found in SDFG {sdfg.name!r}"
            )
        if not isinstance(dtype, dace.dtypes.typeclass):
            raise TypeError(
                f"lower_storage_only: storage type of {name!r} is {dtype!r}, not a "
                "DaCe typeclass"
            )
    for name, dtype in compute.items():
        if name not in storage:
            raise ValueError(
                f"lower_storage_only: compute type given for {name!r}, which is not "
                "a storage-only array"
            )
        if not isinstance(dtype, dace.dtypes.typeclass):
            raise TypeError(
                f"lower_storage_only: compute type of {name!r} is {dtype!r}, not a "
                "DaCe typeclass"
            )

    resolve_views(sdfg, storage)
    original = {
        name: desc.dtype.base if isinstance(desc.dtype, StorageOnly) else desc.dtype
        for name, desc in sdfg.arrays.items()
    }
    type_connectors(sdfg, storage, original)
    # A storage-only descriptor names no compute type: control flow that reads it is refused
    decoded = {name: compute.get(name, sdfg.arrays[name].dtype) for name in storage}
    _cast_control_flow_reads(
        sdfg, {name for name, dtype in decoded.items() if dtype != storage[name]}, decoded
    )
    # Before retyping: messages are grouped by their original type
    sdfgs = list(sdfg.all_sdfgs_recursive())
    messages: UnionFind[QKey] = UnionFind()
    _unify_message_buffers(sdfgs, messages)
    for name, dtype in storage.items():
        sdfg.arrays[name].dtype = dtype
    for state in sdfg.states():
        lower_state(state, sdfg, storage, compute, original)
    _class_types(sdfgs, messages)
