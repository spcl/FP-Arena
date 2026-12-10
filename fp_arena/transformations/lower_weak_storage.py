# Copyright 2026 ETH Zurich and the FP-Arena authors. All rights reserved.
"""Storage-only lowering for weak containers.

A *weak* container stores a narrow type while every use computes at a wider
one. ``lower_weak_storage`` replaces the weak descriptors by their base type
and makes the conversions explicit: an upcast (storage -> compute) at the
first use of the value and a downcast (compute -> storage) before the store.

Each conversion becomes a scalar ``_out = dace.<T>(_in)`` tasklet placed in the
innermost scope of its memlet, found through ``state.memlet_tree``: a cast
that belongs inside a map is spliced on the innermost edge of the memlet path,
so the narrow container never feeds a whole-subset computation. Direct
container-to-container copies get an elementwise cast map over the copied
subset instead.
"""

from __future__ import annotations

import itertools
from collections.abc import Iterator
from typing import cast

import dace
from dace import subsets
from dace.sdfg import nodes
from dace.sdfg import utils as sdfg_utils
from dace.sdfg.scope import ScopeDictType, common_parent_scope
from dace.sdfg.state import SDFGState

from fp_arena.dtypes import mpfr
from fp_arena.environments import FPArenaSR
from fp_arena.transformations.change_and_propagate_fp_types import (
    DEFAULT_PROMOTION_RULES,
)

#: Array name -> typeclass.
TypeMap = dict[str, dace.dtypes.typeclass]

# Native low-precision types whose only constructor takes a float: casting a
# wider source through them would round twice.
FLOAT_CONSTRUCTOR_TYPES = (
    dace.float16,
    dace.bfloat16,
    dace.float8_e4m3fn,
    dace.float8_e5m2,
)


# Whether *dtype* names a real type (DaCe's default connector type is void).
def _is_type(dtype: dace.dtypes.typeclass | None) -> bool:
    return dtype is not None and dtype.type is not None


# The join of two optional typeclasses: the wider one wins.
def _join(
    first: dace.dtypes.typeclass | None,
    second: dace.dtypes.typeclass | None,
) -> dace.dtypes.typeclass | None:
    if first is None or not _is_type(first):
        return second if second is not None and _is_type(second) else None
    if second is None or not _is_type(second):
        return first
    if first == second:
        return first
    rule = DEFAULT_PROMOTION_RULES.get(frozenset({first, second}))
    if rule is not None:
        return rule
    try:
        return dace.dtypes.result_type_of(first, second)
    except (TypeError, ValueError) as error:
        raise ValueError(
            f"lower_weak_storage: no promotion rule for types {first} and {second}"
        ) from error


# The join of a tasklet's connectors, skipping weak and pointer connectors.
def _strong_join(
    connectors: dict[str, dace.dtypes.typeclass | None],
    weak: dict[str, dace.dtypes.typeclass],
) -> dace.dtypes.typeclass | None:
    joined: dace.dtypes.typeclass | None = None
    for name, dtype in connectors.items():
        if name in weak or not _is_type(dtype):
            continue
        if isinstance(dtype, dace.dtypes.pointer):
            continue
        joined = _join(joined, dtype)
    return joined


# The weak storage types reaching a tasklet's input (or output) connectors.
def _weak_connectors(
    state: SDFGState,
    tasklet: nodes.Tasklet,
    storage: TypeMap,
    outputs: bool = False,
) -> dict[str, dace.dtypes.typeclass]:
    weak: dict[str, dace.dtypes.typeclass] = {}
    edges = state.out_edges(tasklet) if outputs else state.in_edges(tasklet)
    for edge in edges:
        if edge.data is None or edge.data.data not in storage:
            continue
        conn = edge.src_conn if outputs else edge.dst_conn
        if conn is None:
            continue
        dtype = storage[edge.data.data]
        previous = weak.get(conn)
        if previous is not None and previous != dtype:
            raise NotImplementedError(
                f"lower_weak_storage: connector {conn!r} of tasklet "
                f"{tasklet.label!r} is fed by weak containers of different storage "
                f"types ({previous} and {dtype})"
            )
        weak[conn] = dtype
    return weak


# The wider of *dtype* and *floor*, so a weak value is never narrowed.
def _at_least(
    dtype: dace.dtypes.typeclass | None,
    floor: dace.dtypes.typeclass | None,
) -> dace.dtypes.typeclass | None:
    if floor is None:
        return dtype
    return _join(dtype, floor)


# The widest weak storage type on *tasklet*, or None.
def _widest_weak(
    state: SDFGState, tasklet: nodes.Tasklet, storage: TypeMap
) -> dace.dtypes.typeclass | None:
    types = [
        *_weak_connectors(state, tasklet, storage).values(),
        *_weak_connectors(state, tasklet, storage, outputs=True).values(),
    ]
    return max(types, key=lambda dtype: dtype.bytes) if types else None


# A scalar ``_out = dace.<out>(_in)`` cast tasklet.
def _cast_tasklet(
    state: SDFGState,
    name: str,
    in_dtype: dace.dtypes.typeclass,
    out_dtype: dace.dtypes.typeclass,
) -> nodes.Tasklet:
    language = dace.Language.Python
    environments: frozenset[str] = frozenset()
    if isinstance(out_dtype, mpfr):
        code = f"_out = dace.mpfr(_in, {out_dtype.precision})"
    elif out_dtype in FLOAT_CONSTRUCTOR_TYPES and in_dtype.bytes > dace.float32.bytes:
        if out_dtype != dace.float16 or in_dtype != dace.float64:
            raise NotImplementedError(
                f"lower_weak_storage: no single-rounding cast from {in_dtype} to "
                f"{out_dtype}; the native constructor would round through float"
            )
        # dace::half only has a float constructor, so a double would round
        # twice (double -> float -> half). Round once onto the half grid first;
        # the float -> half step is then exact.
        code = "_out = dace::half(fp_arena::round_to_half(_in));"
        language = dace.Language.CPP
        environments = frozenset({nodes.full_class_path(FPArenaSR)})
    else:
        code = f"_out = dace.{out_dtype.to_string()}(_in)"
    tasklet = state.add_tasklet(
        name=name,
        inputs={"_in": in_dtype},
        outputs={"_out": out_dtype},
        code=code,
        language=language,
    )
    tasklet.environments = environments
    tasklet.in_connectors["_in"] = in_dtype
    tasklet.out_connectors["_out"] = out_dtype
    return tasklet


# Splices *cast* into *edge* with a transient scalar in between, so every
# memlet tree stays rooted at an AccessNode: ``src -> cast -> tmp -> dst`` for a
# read, ``src -> tmp -> cast -> dst`` for a write.
def _splice(
    state: SDFGState,
    sdfg: dace.SDFG,
    edge,
    cast: nodes.Tasklet,
    read: bool,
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


# The type a use of *name* computes at, or None when it cannot be told.
def _compute_type(
    name: str,
    consumer: nodes.Node,
    edge,
    sdfg: dace.SDFG,
    state: SDFGState,
    storage: TypeMap,
    compute: TypeMap,
) -> dace.dtypes.typeclass | None:
    if name in compute:
        return compute[name]
    storage_type = storage[name]
    if isinstance(consumer, nodes.Tasklet):
        conn = edge.dst_conn
        dtype = consumer.in_connectors.get(conn)
        # A weak input contributes no compute type: join the strong inputs,
        # then the strong outputs, then fall back to the original connector.
        target = _strong_join(
            consumer.in_connectors, _weak_connectors(state, consumer, storage)
        )
        if target is None:
            target = _strong_join(
                consumer.out_connectors,
                _weak_connectors(state, consumer, storage, outputs=True),
            )
        if target is None and _is_type(dtype):
            if not isinstance(dtype, dace.dtypes.pointer):
                target = dtype
        target = _at_least(target, _widest_weak(state, consumer, storage))
        return None if target is None or target == storage_type else target
    if isinstance(consumer, nodes.AccessNode):
        if consumer.data in storage:
            return None
        return compute.get(consumer.data, sdfg.arrays[consumer.data].dtype)
    return None


# The type a value stored in *name* is produced at, or None when it cannot be told.
def _source_type(
    name: str,
    producer: nodes.Node,
    edge,
    sdfg: dace.SDFG,
    state: SDFGState,
    storage: TypeMap,
    compute: TypeMap,
) -> dace.dtypes.typeclass | None:
    if name in compute:
        return compute[name]
    storage_type = storage[name]
    if isinstance(producer, nodes.Tasklet):
        conn = edge.src_conn
        dtype = producer.out_connectors.get(conn)
        # A weak output contributes no compute type: join the strong outputs,
        # then the strong inputs, then fall back to the original connector.
        target = _strong_join(
            producer.out_connectors,
            _weak_connectors(state, producer, storage, outputs=True),
        )
        if target is None:
            target = _strong_join(
                producer.in_connectors, _weak_connectors(state, producer, storage)
            )
        if target is None and _is_type(dtype):
            if not isinstance(dtype, dace.dtypes.pointer):
                target = dtype
        target = _at_least(target, _widest_weak(state, producer, storage))
        return None if target is None or target == storage_type else target
    if isinstance(producer, nodes.AccessNode):
        if producer.data in storage:
            return None
        return compute.get(producer.data, sdfg.arrays[producer.data].dtype)
    return None


# Rejects a cast that would have to mirror a whole subset instead of one element.
def _check_scalar(edge, name: str, node: nodes.Tasklet | nodes.AccessNode) -> None:
    volume = 1 if edge.data.subset is None else edge.data.num_elements()
    if volume != 1:
        raise NotImplementedError(
            f"lower_weak_storage: {node.label!r} accesses weak container {name!r} as a "
            f"whole subset ({volume} elements); a scalar cast cannot mirror it"
        )


# Casts a read of weak *name* by a tasklet: upcast storage -> compute.
def _lower_read(
    state: SDFGState,
    sdfg: dace.SDFG,
    edge,
    name: str,
    storage: TypeMap,
    compute: TypeMap,
    counter: Iterator[int],
) -> None:
    tasklet = edge.dst
    conn = edge.dst_conn
    if conn is None:
        return
    dtype = tasklet.in_connectors.get(conn)
    if isinstance(dtype, dace.dtypes.pointer):
        raise NotImplementedError(
            f"lower_weak_storage: {tasklet.label!r} reads weak container {name!r} through "
            f"the pointer connector {conn!r}; a scalar cast cannot mirror a whole subset"
        )
    _check_scalar(edge, name, tasklet)
    target = _compute_type(name, tasklet, edge, sdfg, state, storage, compute)
    if target is None or target == storage[name]:
        return
    cast = _cast_tasklet(state, f"cast_{name}_{next(counter)}", storage[name], target)
    _splice(state, sdfg, edge, cast, read=True)
    if dtype is not None and dtype != target:
        tasklet.in_connectors[conn] = target


# Casts a write into weak *name*: downcast compute -> storage.
def _lower_write(
    state: SDFGState,
    sdfg: dace.SDFG,
    edge,
    name: str,
    storage: TypeMap,
    compute: TypeMap,
    counter: Iterator[int],
) -> None:
    tasklet = edge.src
    conn = edge.src_conn
    if conn is None:
        return
    dtype = tasklet.out_connectors.get(conn)
    if isinstance(dtype, dace.dtypes.pointer):
        raise NotImplementedError(
            f"lower_weak_storage: {tasklet.label!r} writes weak container {name!r} through "
            f"the pointer connector {conn!r}; a scalar cast cannot mirror a whole subset"
        )
    _check_scalar(edge, name, tasklet)
    source = _source_type(name, tasklet, edge, sdfg, state, storage, compute)
    if source is None or source == storage[name]:
        return
    cast = _cast_tasklet(state, f"cast_{name}_{next(counter)}", source, storage[name])
    _splice(state, sdfg, edge, cast, read=False)
    if dtype is not None and dtype != source:
        tasklet.out_connectors[conn] = source


# Inserts the upcast on the innermost edges of a read crossing a map boundary.
def _lower_into_map(
    state: SDFGState,
    sdfg: dace.SDFG,
    edge,
    name: str,
    storage: TypeMap,
    compute: TypeMap,
    handled: set[int],
    counter: Iterator[int],
) -> None:
    for leaf in state.memlet_tree(edge).leaves():
        if id(leaf) in handled or leaf.data is None:
            continue
        dst = leaf.dst
        if isinstance(dst, nodes.AccessNode) and dst.data in storage:
            continue
        if not isinstance(dst, (nodes.Tasklet, nodes.AccessNode)):
            continue
        target = _compute_type(name, dst, leaf, sdfg, state, storage, compute)
        if target is None or target == storage[name]:
            continue
        _check_scalar(leaf, name, dst)
        cast = _cast_tasklet(
            state, f"cast_{name}_{next(counter)}", storage[name], target
        )
        _splice(state, sdfg, leaf, cast, read=True)
        handled.add(id(leaf))
        if isinstance(dst, nodes.Tasklet) and leaf.dst_conn is not None:
            dst.in_connectors[leaf.dst_conn] = target


# Inserts the downcast on the innermost edges of a write crossing a map boundary.
def _lower_out_of_map(
    state: SDFGState,
    sdfg: dace.SDFG,
    edge,
    name: str,
    storage: TypeMap,
    compute: TypeMap,
    handled: set[int],
    counter: Iterator[int],
) -> None:
    for leaf in state.memlet_tree(edge).leaves():
        if id(leaf) in handled or leaf.data is None:
            continue
        src = leaf.src
        if isinstance(src, nodes.AccessNode) and src.data in storage:
            continue
        if not isinstance(src, (nodes.Tasklet, nodes.AccessNode)):
            continue
        source = _source_type(name, src, leaf, sdfg, state, storage, compute)
        if source is None or source == storage[name]:
            continue
        _check_scalar(leaf, name, src)
        cast = _cast_tasklet(
            state, f"cast_{name}_{next(counter)}", source, storage[name]
        )
        _splice(state, sdfg, leaf, cast, read=False)
        handled.add(id(leaf))
        if isinstance(src, nodes.Tasklet) and leaf.src_conn is not None:
            src.out_connectors[leaf.src_conn] = source


# Reads *subset* as a Range.
def _as_range(subset: subsets.Subset) -> subsets.Range:
    if isinstance(subset, subsets.Range):
        return subset
    raise NotImplementedError(
        f"lower_weak_storage: unsupported memlet subset {subset!r}; a plain element or "
        "section is required"
    )


# The (source, destination) subsets of a direct copy edge.
def _copy_subsets(
    edge, src_name: str, dst_name: str, sdfg: dace.SDFG
) -> tuple[subsets.Range, subsets.Range]:
    if edge.data.data == src_name:
        src_subset, dst_subset = edge.data.subset, edge.data.other_subset
    elif edge.data.data == dst_name:
        src_subset, dst_subset = edge.data.other_subset, edge.data.subset
    else:
        raise NotImplementedError(
            f"lower_weak_storage: copy edge names {edge.data.data!r}, neither "
            f"{src_name!r} nor {dst_name!r}"
        )
    if src_subset is None:
        src_subset = subsets.Range.from_array(sdfg.arrays[src_name])
    if dst_subset is None:
        dst_subset = subsets.Range.from_array(sdfg.arrays[dst_name])
    return _as_range(src_subset), _as_range(dst_subset)


# Adds an elementwise cast map over the copied subset of a direct copy.
def _add_cast_copy_map(
    state: SDFGState,
    sdfg: dace.SDFG,
    edge,
    src_name: str,
    dst_name: str,
    in_dtype: dace.dtypes.typeclass,
    out_dtype: dace.dtypes.typeclass,
    counter: Iterator[int],
) -> None:
    scopes = state.scope_dict()
    # DaCe annotates ScopeDictType as node -> children, but scope_dict maps a
    # node to its parent scope.
    common = common_parent_scope(cast(ScopeDictType, scopes), edge.src, edge.dst)
    if scopes.get(edge.src) is not scopes.get(edge.dst):
        # The design asks for the innermost common scope, but a cast map there
        # cannot be expressed: its endpoint edges would cross a map, where the
        # inner map's index symbols are undefined, and DaCe resolves a memlet's
        # symbols in the scope of its edge. A direct edge between AccessNodes of
        # different scopes only arises from an ambiguous, order-dependent scope
        # assignment, so this is rejected loudly instead.
        scope_label = "top level" if common is None else str(common)
        raise NotImplementedError(
            f"lower_weak_storage: copy {src_name!r} -> {dst_name!r} crosses a map "
            f"boundary (innermost common scope {scope_label!r}); the cast map's "
            "endpoint edges would cross a map, where the inner map's index "
            "symbols are not defined"
        )
    src_desc, dst_desc = sdfg.arrays[src_name], sdfg.arrays[dst_name]
    if isinstance(src_desc, dace.data.Scalar) or isinstance(dst_desc, dace.data.Scalar):
        if not (
            isinstance(src_desc, dace.data.Scalar)
            and isinstance(dst_desc, dace.data.Scalar)
        ):
            raise NotImplementedError(
                f"lower_weak_storage: copy {src_name!r} -> {dst_name!r} mixes a scalar "
                "and an array container"
            )
        cast_tasklet = _cast_tasklet(
            state,
            f"cast_copy_{src_name}_to_{dst_name}_{next(counter)}",
            in_dtype,
            out_dtype,
        )
        state.remove_edge(edge)
        state.add_edge(
            edge.src, edge.src_conn, cast_tasklet, "_in", dace.Memlet(data=src_name)
        )
        state.add_edge(
            cast_tasklet, "_out", edge.dst, edge.dst_conn, dace.Memlet(data=dst_name)
        )
        return
    src_subset, dst_subset = _copy_subsets(edge, src_name, dst_name, sdfg)
    src_nd = [(d, size) for d, size in enumerate(src_subset.size()) if size != 1]
    dst_nd = [(d, size) for d, size in enumerate(dst_subset.size()) if size != 1]
    if len(src_nd) != len(dst_nd) or any(
        first != second for (_, first), (_, second) in zip(src_nd, dst_nd)
    ):
        raise NotImplementedError(
            f"lower_weak_storage: reshaping copy {src_name}[{src_subset}] -> "
            f"{dst_name}[{dst_subset}] is not supported"
        )

    index = next(counter)
    tasklet = _cast_tasklet(
        state,
        f"cast_copy_{src_name}_to_{dst_name}_{index}",
        in_dtype,
        out_dtype,
    )
    map_ranges: dict[str, str | subsets.Subset] = {
        f"_i{k}": f"0:{size}" for k, (_, size) in enumerate(src_nd)
    }
    if not map_ranges:  # single-element copy
        map_ranges = {"_i0": "0:1"}
    map_entry, map_exit = state.add_map(
        name=f"cast_copy_map_{src_name}_to_{dst_name}_{index}",
        ndrange=map_ranges,
    )
    map_entry.add_in_connector(f"IN_{src_name}")
    map_entry.add_out_connector(f"OUT_{src_name}")
    map_exit.add_in_connector(f"IN_{dst_name}")
    map_exit.add_out_connector(f"OUT_{dst_name}")

    def elem_idx(subset: subsets.Range, nondegenerate) -> str:
        param_of = {d: f"_i{k}" for k, (d, _) in enumerate(nondegenerate)}
        return ", ".join(
            f"({rb}) + ({rs})*{param_of[d]}" if d in param_of else f"{rb}"
            for d, (rb, _, rs) in enumerate(subset)
        )

    src_idx = elem_idx(src_subset, src_nd)
    dst_idx = elem_idx(dst_subset, dst_nd)

    state.remove_edge(edge)
    state.add_edge(
        edge.src,
        edge.src_conn,
        map_entry,
        f"IN_{src_name}",
        dace.Memlet(data=src_name, subset=src_subset),
    )
    state.add_edge(
        map_entry,
        f"OUT_{src_name}",
        tasklet,
        "_in",
        dace.Memlet(expr=f"{src_name}[{src_idx}]"),
    )
    state.add_edge(
        tasklet,
        "_out",
        map_exit,
        f"IN_{dst_name}",
        dace.Memlet(expr=f"{dst_name}[{dst_idx}]"),
    )
    state.add_edge(
        map_exit,
        f"OUT_{dst_name}",
        edge.dst,
        edge.dst_conn,
        dace.Memlet(data=dst_name, subset=dst_subset),
    )


# Casts a direct container-to-container copy between weak and strong.
def _lower_copy(
    state: SDFGState,
    sdfg: dace.SDFG,
    edge,
    storage: TypeMap,
    compute: TypeMap,
    counter: Iterator[int],
) -> None:
    src_name, dst_name = edge.src.data, edge.dst.data
    src_weak = src_name in storage
    dst_weak = dst_name in storage
    if src_weak == dst_weak:
        return
    in_dtype: dace.dtypes.typeclass | None
    out_dtype: dace.dtypes.typeclass | None
    if src_weak:
        in_dtype = storage[src_name]
        out_dtype = compute.get(
            src_name, compute.get(dst_name, sdfg.arrays[dst_name].dtype)
        )
    else:
        out_dtype = storage[dst_name]
        in_dtype = compute.get(dst_name, sdfg.arrays[src_name].dtype)
    if in_dtype is None or out_dtype is None or in_dtype == out_dtype:
        return
    _add_cast_copy_map(
        state, sdfg, edge, src_name, dst_name, in_dtype, out_dtype, counter
    )


# The weak array names an edge touches.
def _weak_names(edge, storage: TypeMap) -> set[str]:
    names: set[str] = set()
    if isinstance(edge.src, nodes.AccessNode) and edge.src.data in storage:
        names.add(edge.src.data)
    if isinstance(edge.dst, nodes.AccessNode) and edge.dst.data in storage:
        names.add(edge.dst.data)
    if edge.data is not None and edge.data.data in storage:
        names.add(edge.data.data)
    return names


# Rejects every weak access this pass cannot lower safely.
def _reject_unsupported(edge, storage: TypeMap) -> None:
    names = _weak_names(edge, storage)
    if not names:
        return
    label = ", ".join(sorted(names))
    for node in (edge.src, edge.dst):
        if isinstance(node, nodes.LibraryNode):
            raise NotImplementedError(
                f"lower_weak_storage: library node {node.label!r} reads or writes weak "
                f"container(s) {label} as a whole subset; expand the library node first"
            )
        if isinstance(node, nodes.NestedSDFG):
            raise NotImplementedError(
                f"lower_weak_storage: nested SDFG {node.label!r} reads or writes weak "
                f"container(s) {label} as a whole subset"
            )
    if edge.data.wcr is not None:
        raise NotImplementedError(
            f"lower_weak_storage: write-conflict resolution on an edge of weak "
            f"container(s) {label} would compute at the storage type"
        )
    if edge.data.dynamic:
        raise NotImplementedError(
            f"lower_weak_storage: dynamic memlet on an edge of weak container(s) {label}"
        )
    for subset in (edge.data.subset, edge.data.other_subset):
        if subset is not None and not isinstance(subset, subsets.Range):
            raise NotImplementedError(
                f"lower_weak_storage: unsupported memlet subset {subset!r} on an edge of "
                f"weak container(s) {label}"
            )
    if isinstance(edge.src, nodes.AccessNode) and isinstance(
        edge.dst, nodes.AccessNode
    ):
        if edge.src.data == edge.dst.data and edge.src.data in storage:
            raise NotImplementedError(
                f"lower_weak_storage: weak container {edge.src.data!r} is both read and "
                "written on the same edge"
            )


# Lowers one state: rejects unsupported weak accesses, then casts each one.
def _lower_state(
    state: SDFGState,
    sdfg: dace.SDFG,
    storage: TypeMap,
    compute: TypeMap,
) -> None:
    counter = itertools.count()
    handled: set[int] = set()
    for edge in list(state.edges()):
        if edge.data is None or edge.data.data is None:
            continue
        if id(edge) in handled:
            continue
        _reject_unsupported(edge, storage)
        src, dst = edge.src, edge.dst
        if isinstance(src, nodes.AccessNode) and isinstance(dst, nodes.AccessNode):
            _lower_copy(state, sdfg, edge, storage, compute, counter)
        elif isinstance(src, nodes.AccessNode) and isinstance(dst, nodes.Tasklet):
            if src.data in storage:
                _lower_read(state, sdfg, edge, src.data, storage, compute, counter)
        elif isinstance(src, nodes.Tasklet) and isinstance(dst, nodes.AccessNode):
            if dst.data in storage:
                _lower_write(state, sdfg, edge, dst.data, storage, compute, counter)
        elif isinstance(src, nodes.AccessNode) and isinstance(dst, nodes.MapEntry):
            if src.data in storage:
                _lower_into_map(
                    state, sdfg, edge, src.data, storage, compute, handled, counter
                )
        elif isinstance(src, nodes.MapExit) and isinstance(dst, nodes.AccessNode):
            if dst.data in storage:
                _lower_out_of_map(
                    state, sdfg, edge, dst.data, storage, compute, handled, counter
                )


# Propagates a weak type from a container to its Views; a View cannot make a
# strong container weak.
def _resolve_views(sdfg: dace.SDFG, storage: TypeMap) -> None:
    for state in sdfg.states():
        for node in state.data_nodes():
            if not isinstance(sdfg.arrays[node.data], dace.data.View):
                continue
            container = node
            visited = {node.data}
            while isinstance(sdfg.arrays[container.data], dace.data.View):
                viewed = sdfg_utils.get_view_node(state, container)
                if viewed is None:
                    raise ValueError(
                        f"lower_weak_storage: View {container.data!r} in state "
                        f"{state.label!r} of SDFG {sdfg.name!r} does not view any container"
                    )
                if viewed.data in visited:
                    raise ValueError(
                        f"lower_weak_storage: cyclic View chain at {viewed.data!r}"
                    )
                visited.add(viewed.data)
                container = viewed
            view_desc = sdfg.arrays[node.data]
            container_desc = sdfg.arrays[container.data]
            weak_container = container.data in storage
            weak_view = node.data in storage
            if weak_container:
                if not weak_view:
                    storage[node.data] = storage[container.data]
                elif storage[node.data] != storage[container.data]:
                    raise ValueError(
                        f"lower_weak_storage: View {node.data!r} is weak "
                        f"({storage[node.data]}) but its container {container.data!r} is "
                        f"{storage[container.data]}"
                    )
                if view_desc.dtype != container_desc.dtype:
                    raise ValueError(
                        f"lower_weak_storage: View {node.data!r} ({view_desc.dtype}) aliases "
                        f"weak container {container.data!r} ({container_desc.dtype})"
                    )
            elif weak_view:
                raise ValueError(
                    f"lower_weak_storage: weak View {node.data!r} aliases strong container "
                    f"{container.data!r}"
                )


def lower_weak_storage(
    sdfg: dace.SDFG,
    storage_types: TypeMap,
    compute_types: TypeMap | None = None,
) -> None:
    """Replace every weak-typed container in ``storage_types`` by its base type and insert explicit
    up/down casts at the innermost memlet scope.

    ``storage_types`` maps a top-level array name to the narrow type it stores.
    ``compute_types`` optionally maps an array name to the type its uses compute
    at; without it the expected type comes from the consumer's connector, then
    from the join of its other inputs.
    """
    storage = dict(storage_types)
    compute = dict(compute_types or {})
    for name, dtype in storage.items():
        if name not in sdfg.arrays:
            raise ValueError(
                f"lower_weak_storage: array {name!r} not found in SDFG {sdfg.name!r}"
            )
        if not isinstance(dtype, dace.dtypes.typeclass):
            raise TypeError(
                f"lower_weak_storage: storage type of {name!r} is {dtype!r}, not a DaCe "
                "typeclass"
            )
    for name, dtype in compute.items():
        if name not in storage:
            raise ValueError(
                f"lower_weak_storage: compute type given for {name!r}, which is not a "
                "weak storage array"
            )
        if not isinstance(dtype, dace.dtypes.typeclass):
            raise TypeError(
                f"lower_weak_storage: compute type of {name!r} is {dtype!r}, not a DaCe "
                "typeclass"
            )

    _resolve_views(sdfg, storage)
    for state in sdfg.states():
        _lower_state(state, sdfg, storage, compute)

    # Every weak descriptor becomes its base type: no weak type leaves the pass.
    for name, dtype in storage.items():
        sdfg.arrays[name].dtype = dtype
