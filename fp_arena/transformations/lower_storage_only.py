# Copyright 2026 ETH Zurich and the FP-Arena authors. All rights reserved.
"""Lowering of storage-only containers to their base type plus explicit casts.

A storage-only container stores a narrow type while every use computes at a
wider one. ``lower_storage_only`` gives each such container its narrow type and
makes the conversions explicit: an upcast (storage -> compute) at each read and
a downcast (compute -> storage) before each store.

Each conversion is a scalar ``_out = dace.<T>(_in)`` tasklet on the innermost
edge of the access's memlet tree, so a cast inside a map runs per element.
A direct container-to-container copy gets an elementwise cast map instead.
"""

from __future__ import annotations

import itertools
from collections.abc import Iterator
from typing import Any

import dace
from dace import subsets
from dace.sdfg import nodes
from dace.sdfg import utils as sdfg_utils
from dace.sdfg.state import SDFGState

from fp_arena.dtypes import StorageOnly, mpfr
from fp_arena.environments import FPArenaSR
from fp_arena.transformations.change_and_propagate_fp_types import (
    DEFAULT_PROMOTION_RULES,
    moves_one_fp_type,
)

#: Array name -> typeclass.
TypeMap = dict[str, dace.dtypes.typeclass]
#: A memlet edge of an SDFG state (DaCe is untyped).
Edge = Any

# Native low-precision types whose only constructor takes a float: casting a
# wider source through them would round twice.
FLOAT_CONSTRUCTOR_TYPES = (
    dace.float16,
    dace.bfloat16,
    dace.float8_e4m3fn,
    dace.float8_e5m2,
)


# Whether *dtype* names a scalar type (DaCe's default connector type is void).
def is_scalar_type(dtype: dace.dtypes.typeclass | None) -> bool:
    return (
        dtype is not None
        and dtype.type is not None
        and not isinstance(dtype, dace.dtypes.pointer)
    )


# The join of two optional typeclasses: the wider one wins.
def join(
    first: dace.dtypes.typeclass | None,
    second: dace.dtypes.typeclass | None,
) -> dace.dtypes.typeclass | None:
    if not is_scalar_type(first):
        return second if is_scalar_type(second) else None
    if not is_scalar_type(second) or first == second:
        return first
    rule = DEFAULT_PROMOTION_RULES.get(frozenset({first, second}))
    if rule is not None:
        return rule
    try:
        return dace.dtypes.result_type_of(first, second)
    except (TypeError, ValueError) as error:
        raise ValueError(
            f"lower_storage_only: no promotion rule for types {first} and {second}"
        ) from error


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
# connectors on that side, else on the other side, else the connector's own
# type; never narrower than the widest storage type on the tasklet.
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
            if name not in stored:
                target = join(target, dtype)
        if target is not None:
            break
    if target is None:
        target = join(None, sides[0][0].get(conn))
    for dtype in (*inputs.values(), *outputs.values()):
        target = join(target, dtype)
    return target


# The type the value of storage-only *name* has at *node*, the other end of
# *edge*, or None when no cast applies.
def value_type(
    name: str,
    node: nodes.Node,
    edge: Edge,
    read: bool,
    sdfg: dace.SDFG,
    state: SDFGState,
    storage: TypeMap,
    compute: TypeMap,
) -> dace.dtypes.typeclass | None:
    if name in compute:
        return compute[name]
    if isinstance(node, nodes.Tasklet):
        conn = edge.dst_conn if read else edge.src_conn
        return tasklet_compute_type(state, node, conn, read, storage)
    if isinstance(node, nodes.AccessNode) and node.data not in storage:
        return compute.get(node.data, sdfg.arrays[node.data].dtype)
    return None


# A scalar ``_out = dace.<out>(_in)`` cast tasklet.
def cast_tasklet(
    state: SDFGState,
    name: str,
    in_dtype: dace.dtypes.typeclass,
    out_dtype: dace.dtypes.typeclass,
) -> nodes.Tasklet:
    language = dace.Language.Python
    if isinstance(out_dtype, mpfr):
        code = f"_out = dace.mpfr(_in, {out_dtype.precision})"
    elif out_dtype in FLOAT_CONSTRUCTOR_TYPES and in_dtype.bytes > dace.float32.bytes:
        if out_dtype != dace.float16 or in_dtype != dace.float64:
            raise NotImplementedError(
                f"lower_storage_only: no single-rounding cast from {in_dtype} to "
                f"{out_dtype}; the native constructor would round through float"
            )
        # dace::half has only a float constructor: round once onto the half
        # grid so the float -> half step is exact.
        code = "_out = dace::half(fp_arena::round_to_half(_in));"
        language = dace.Language.CPP
    else:
        code = f"_out = dace.{out_dtype.to_string()}(_in)"
    tasklet = state.add_tasklet(
        name=name,
        inputs={"_in": in_dtype},
        outputs={"_out": out_dtype},
        code=code,
        language=language,
    )
    if language == dace.Language.CPP:
        tasklet.environments = {nodes.full_class_path(FPArenaSR)}
    return tasklet


# Splices *cast* into *edge* through a transient scalar, so every memlet tree
# stays rooted at an AccessNode: ``src -> cast -> tmp -> dst`` for a read,
# ``src -> tmp -> cast -> dst`` for a write.
def splice(
    state: SDFGState, sdfg: dace.SDFG, edge: Edge, cast: nodes.Tasklet, read: bool
) -> None:
    compute_type = cast.out_connectors["_out"] if read else cast.in_connectors["_in"]
    tmp_name, _ = sdfg.add_scalar(
        f"{cast.label}_tmp", compute_type, transient=True, find_new_name=True
    )
    tmp = state.add_access(tmp_name)
    memlet = dace.Memlet.from_memlet(edge.data)
    state.remove_edge(edge)
    if read:
        state.add_edge(edge.src, edge.src_conn, cast, "_in", memlet)
        state.add_edge(cast, "_out", tmp, None, dace.Memlet(data=tmp_name))
        state.add_edge(tmp, None, edge.dst, edge.dst_conn, dace.Memlet(data=tmp_name))
    else:
        state.add_edge(edge.src, edge.src_conn, tmp, None, dace.Memlet(data=tmp_name))
        state.add_edge(tmp, None, cast, "_in", dace.Memlet(data=tmp_name))
        state.add_edge(cast, "_out", edge.dst, edge.dst_conn, memlet)


# Casts every innermost use of storage-only *name* reached through *edge*: an
# upcast before each reader (read) or a downcast after each writer (write).
def lower_access(
    state: SDFGState,
    sdfg: dace.SDFG,
    edge: Edge,
    name: str,
    read: bool,
    storage: TypeMap,
    compute: TypeMap,
    counter: Iterator[int],
) -> None:
    for leaf in state.memlet_tree(edge).leaves():
        node = leaf.dst if read else leaf.src
        conn = leaf.dst_conn if read else leaf.src_conn
        if isinstance(node, nodes.Tasklet) and conn is None:
            continue
        target = value_type(name, node, leaf, read, sdfg, state, storage, compute)
        if target is None or target == storage[name]:
            continue
        volume = 1 if leaf.data.subset is None else leaf.data.num_elements()
        if volume != 1:
            raise NotImplementedError(
                f"lower_storage_only: {node.label!r} accesses storage-only container "
                f"{name!r} as a whole subset ({volume} elements); a scalar cast "
                "cannot mirror it"
            )
        in_dtype, out_dtype = (storage[name], target) if read else (target, storage[name])
        cast = cast_tasklet(state, f"cast_{name}_{next(counter)}", in_dtype, out_dtype)
        splice(state, sdfg, leaf, cast, read)
        if isinstance(node, nodes.Tasklet):
            connectors = node.in_connectors if read else node.out_connectors
            connectors[conn] = target


# The index expression of one element of *subset*, with map parameter ``_ik``
# running along the k-th dimension in *kept*.
def element_index(subset: subsets.Range, kept: list[int]) -> str:
    params = {dim: f"_i{k}" for k, dim in enumerate(kept)}
    return ", ".join(
        f"({begin}) + ({step})*{params[dim]}" if dim in params else f"{begin}"
        for dim, (begin, _, step) in enumerate(subset)
    )


# Replaces a direct copy *edge* by an elementwise cast map over the copied subset.
def add_cast_copy_map(
    state: SDFGState,
    sdfg: dace.SDFG,
    edge: Edge,
    in_dtype: dace.dtypes.typeclass,
    out_dtype: dace.dtypes.typeclass,
    counter: Iterator[int],
) -> None:
    src_name, dst_name = edge.src.data, edge.dst.data
    label = f"cast_copy_{src_name}_to_{dst_name}_{next(counter)}"
    scopes = state.scope_dict()
    if scopes[edge.src] is not scopes[edge.dst]:
        # DaCe resolves a memlet's symbols in its edge's scope, so the cast
        # map's endpoint edges could not name the inner map's indices.
        raise NotImplementedError(
            f"lower_storage_only: copy {src_name!r} -> {dst_name!r} crosses a map boundary"
        )
    src_desc, dst_desc = sdfg.arrays[src_name], sdfg.arrays[dst_name]
    src_scalar = isinstance(src_desc, dace.data.Scalar)
    if src_scalar != isinstance(dst_desc, dace.data.Scalar):
        raise NotImplementedError(
            f"lower_storage_only: copy {src_name!r} -> {dst_name!r} mixes a scalar "
            "and an array container"
        )
    if src_scalar:
        tasklet = cast_tasklet(state, label, in_dtype, out_dtype)
        state.remove_edge(edge)
        state.add_edge(edge.src, edge.src_conn, tasklet, "_in", dace.Memlet(data=src_name))
        state.add_edge(tasklet, "_out", edge.dst, edge.dst_conn, dace.Memlet(data=dst_name))
        return

    if edge.data.data == src_name:
        src_subset, dst_subset = edge.data.subset, edge.data.other_subset
    else:
        src_subset, dst_subset = edge.data.other_subset, edge.data.subset
    if src_subset is None:
        src_subset = subsets.Range.from_array(src_desc)
    if dst_subset is None:
        dst_subset = subsets.Range.from_array(dst_desc)
    src_sizes = [(d, size) for d, size in enumerate(src_subset.size()) if size != 1]
    dst_sizes = [(d, size) for d, size in enumerate(dst_subset.size()) if size != 1]
    if [size for _, size in src_sizes] != [size for _, size in dst_sizes]:
        raise NotImplementedError(
            f"lower_storage_only: reshaping copy {src_name}[{src_subset}] -> "
            f"{dst_name}[{dst_subset}] is not supported"
        )
    ranges = {f"_i{k}": f"0:{size}" for k, (_, size) in enumerate(src_sizes)} or {
        "_i0": "0:1"
    }
    tasklet = cast_tasklet(state, label, in_dtype, out_dtype)
    state.remove_edge(edge)
    entry, exit_ = state.add_map(f"{label}_map", ranges)
    entry.add_in_connector(f"IN_{src_name}")
    entry.add_out_connector(f"OUT_{src_name}")
    exit_.add_in_connector(f"IN_{dst_name}")
    exit_.add_out_connector(f"OUT_{dst_name}")
    src_index = element_index(src_subset, [d for d, _ in src_sizes])
    dst_index = element_index(dst_subset, [d for d, _ in dst_sizes])
    state.add_edge(
        edge.src,
        edge.src_conn,
        entry,
        f"IN_{src_name}",
        dace.Memlet(data=src_name, subset=src_subset),
    )
    state.add_edge(
        entry, f"OUT_{src_name}", tasklet, "_in", dace.Memlet(f"{src_name}[{src_index}]")
    )
    state.add_edge(
        tasklet, "_out", exit_, f"IN_{dst_name}", dace.Memlet(f"{dst_name}[{dst_index}]")
    )
    state.add_edge(
        exit_,
        f"OUT_{dst_name}",
        edge.dst,
        edge.dst_conn,
        dace.Memlet(data=dst_name, subset=dst_subset),
    )


# Casts a direct copy between a storage-only and a strong container.
def lower_copy(
    state: SDFGState,
    sdfg: dace.SDFG,
    edge: Edge,
    storage: TypeMap,
    compute: TypeMap,
    counter: Iterator[int],
) -> None:
    src_name, dst_name = edge.src.data, edge.dst.data
    if (src_name in storage) == (dst_name in storage):
        return
    if src_name in storage:
        in_dtype = storage[src_name]
        out_dtype = compute.get(src_name, sdfg.arrays[dst_name].dtype)
    else:
        in_dtype = compute.get(dst_name, sdfg.arrays[src_name].dtype)
        out_dtype = storage[dst_name]
    if in_dtype != out_dtype:
        add_cast_copy_map(state, sdfg, edge, in_dtype, out_dtype, counter)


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
    state: SDFGState, sdfg: dace.SDFG, storage: TypeMap, compute: TypeMap
) -> None:
    counter = itertools.count()
    for edge in list(state.edges()):
        if edge.data.data is None:
            continue
        reject_unsupported(state, sdfg, edge, storage)
        src, dst = edge.src, edge.dst
        if isinstance(src, nodes.AccessNode) and isinstance(dst, nodes.AccessNode):
            lower_copy(state, sdfg, edge, storage, compute, counter)
        elif (
            isinstance(src, nodes.AccessNode)
            and src.data in storage
            and isinstance(dst, (nodes.Tasklet, nodes.MapEntry))
        ):
            lower_access(state, sdfg, edge, src.data, True, storage, compute, counter)
        elif (
            isinstance(dst, nodes.AccessNode)
            and dst.data in storage
            and isinstance(src, (nodes.Tasklet, nodes.MapExit))
        ):
            lower_access(state, sdfg, edge, dst.data, False, storage, compute, counter)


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
    the type its uses compute at; without it, a use computes at the join of the
    tasklet's strong connectors, else at its connector type.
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
    for state in sdfg.states():
        lower_state(state, sdfg, storage, compute)
    for name, dtype in storage.items():
        sdfg.arrays[name].dtype = dtype
