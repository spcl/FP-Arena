# Copyright 2026 ETH Zurich and the FP-Arena authors. All rights reserved.
from __future__ import annotations

import ast
import copy
import itertools
from collections import defaultdict, deque
from collections.abc import Callable, Iterable, Iterator
from collections.abc import Set as AbstractSet
from typing import Any, ClassVar

import dace
import dace.library
import numpy as np
from dace import subsets, symbolic
from dace.libraries.comm import nodes as comm
from dace.libraries.standard.nodes import FillLibraryNode
from dace.properties import CodeBlock
from dace.sdfg import nodes, type_inference
from dace.sdfg import utils as sdfg_utils
from dace.sdfg.graph import MultiConnectorEdge
from dace.sdfg.state import (
    ConditionalBlock,
    LoopRegion,
    SDFGState,
)
from dace.transformation.transformation import ExpandTransformation
from networkx.utils import UnionFind
from tqdm.auto import tqdm

from fp_arena import flavour
from fp_arena.blocked_symbolic import round_to_half
from fp_arena.dtypes import (
    SRFloat,
    StorageFloat,
    StorageOnly,
    Weak,
    float16sr,
    float32sr,
    float64sr,
    mpfr,
)
from fp_arena.environments import FPArenaSR
from fp_arena.transformations.boundary_states import add_entry_state, add_exit_states

# Default promotion rules for the standard float/SR types.
DEFAULT_PROMOTION_RULES: dict[frozenset[dace.dtypes.typeclass], dace.dtypes.typeclass] = {
    # Exact IEEE floats: widen.
    frozenset({dace.float16, dace.float32}): dace.float32,
    frozenset({dace.float16, dace.float64}): dace.float64,
    frozenset({dace.float32, dace.float64}): dace.float64,
    # Exact float mixed with an SR float: widen, result stays stochastic.
    frozenset({dace.float16, float32sr}): float32sr,
    frozenset({dace.float32, float32sr}): float32sr,
    frozenset({dace.float64, float32sr}): float64sr,
    frozenset({dace.float16, float64sr}): float64sr,
    frozenset({dace.float32, float64sr}): float64sr,
    frozenset({dace.float64, float64sr}): float64sr,
    # Two SR floats: widen.
    frozenset({float32sr, float64sr}): float64sr,
    # float16sr: an exact half joins it; wider types widen it.
    frozenset({dace.float16, float16sr}): float16sr,
    frozenset({dace.float32, float16sr}): float32sr,
    frozenset({dace.float64, float16sr}): float64sr,
    frozenset({float16sr, float32sr}): float32sr,
    frozenset({float16sr, float64sr}): float64sr,
}


#: Qualified array identity: ``(id(sdfg), array_name)``.
QKey = tuple[int, str]

# Native low-precision types that only convert from float.
FLOAT_CONSTRUCTOR_TYPES = (
    dace.float16,
    dace.bfloat16,
    dace.float8_e4m3fn,
    dace.float8_e5m2,
)


# Whether *tc* is a floating-point typeclass this pass may retarget.
def _is_fp(tc: dace.dtypes.typeclass | None) -> bool:
    if tc is None:
        return False
    if isinstance(tc, StorageOnly):
        return _is_fp(tc.base)
    if isinstance(tc, (dace.mpfr, StorageFloat)):
        return True
    return tc in (
        dace.float16,
        dace.float32,
        dace.float64,
        float16sr,
        float32sr,
        float64sr,
    )


def _promote(
    t1: dace.dtypes.typeclass | None,
    t2: dace.dtypes.typeclass | None,
    rules: dict[frozenset[dace.dtypes.typeclass], dace.dtypes.typeclass],
) -> dace.dtypes.typeclass | None:
    if t1 is None:
        return t2
    if t2 is None:
        return t1
    # A storage float never computes: it joins as the native type it decodes to,
    # also under user-supplied rules.
    if isinstance(t1, StorageFloat):
        t1 = t1.compute_typeclass
    if isinstance(t2, StorageFloat):
        t2 = t2.compute_typeclass
    # A storage-only type is the identity of the join. Two of them join their bases.
    if isinstance(t1, StorageOnly) or isinstance(t2, StorageOnly):
        if isinstance(t1, StorageOnly) and isinstance(t2, StorageOnly):
            return StorageOnly(_promote(t1.base, t2.base, rules))
        return t2 if isinstance(t1, StorageOnly) else t1
    if t1 == t2:
        return t1
    key = frozenset({t1, t2})
    if key not in rules and (isinstance(t1, mpfr) or isinstance(t2, mpfr)):
        # MPFR is parametric, so no table can list it: it outranks every other
        # float, and the higher precision wins.
        if isinstance(t1, mpfr) and isinstance(t2, mpfr):
            return t1 if t1.precision >= t2.precision else t2
        return t1 if isinstance(t1, mpfr) else t2
    if key not in rules:
        raise ValueError(f"No promotion rule defined for types {t1} and {t2}")
    return rules[key]


# None-safe equality for optional typeclasses (``dace.typeclass != None`` is unreliable).
def _types_equal(
    a: dace.dtypes.typeclass | None,
    b: dace.dtypes.typeclass | None,
) -> bool:
    if a is None or b is None:
        return a is b
    return bool(a == b)


# All SDFGs in the hierarchy, root first. Rejects a nested SDFG object shared by
# several nodes (retyping it would affect every call site) and References (the
# container they alias is bound at run time).
def _collect_sdfgs(sdfg: dace.SDFG) -> list[dace.SDFG]:
    sdfgs = list(sdfg.all_sdfgs_recursive())
    seen: set[int] = set()
    for sd in sdfgs:
        if id(sd) in seen:
            raise NotImplementedError(
                f"Nested SDFG object {sd.name!r} is referenced by more than one "
                "NestedSDFG node; retyping it once would affect every call site."
            )
        seen.add(id(sd))
        for name, desc in sd.arrays.items():
            if isinstance(desc, dace.data.Reference):
                raise NotImplementedError(
                    f"Reference descriptor {name!r} in SDFG {sd.name!r} is not supported."
                )
    return sdfgs


# Union-find over array keys that merges the two sides of every NestedSDFG
# boundary edge, so both always infer the same type.
def _unify_nested_boundaries(sdfgs: list[dace.SDFG]) -> UnionFind[QKey]:
    uf: UnionFind[QKey] = UnionFind()
    for sd in sdfgs:
        sid = id(sd)
        for state in sd.states():
            for node in state.nodes():
                if not isinstance(node, nodes.NestedSDFG):
                    continue
                iid = id(node.sdfg)
                for e in state.in_edges(node):
                    if e.dst_conn and e.data.data is not None:
                        uf.union((sid, e.data.data), (iid, e.dst_conn))
                for e in state.out_edges(node):
                    if e.src_conn and e.data.data is not None:
                        uf.union((sid, e.data.data), (iid, e.src_conn))
    return uf


# Merges every View with the container it views.
def _unify_views(sdfgs: list[dace.SDFG], uf: UnionFind[QKey]) -> None:
    for sd in sdfgs:
        sid = id(sd)
        for state in sd.states():
            for node in state.data_nodes():
                if not isinstance(sd.arrays[node.data], dace.data.View):
                    continue
                viewed = sdfg_utils.get_view_node(state, node)
                if viewed is None:
                    raise ValueError(
                        f"View {node.data!r} in state {state.label!r} of SDFG "
                        f"{sd.name!r} does not view any container"
                    )
                uf.union((sid, viewed.data), (sid, node.data))


# Merges the floating-point buffers that MPI messages connect: those of one node
# that only moves elements, and all point-to-point buffers of one original type,
# because tags and ranks match sends to receives only at run time. A receive
# buffer has no producer, so it would otherwise keep its original type.
def _unify_message_buffers(sdfgs: list[dace.SDFG], uf: UnionFind[QKey]) -> None:
    point_to_point: dict[dace.dtypes.typeclass, QKey] = {}
    for sd in sdfgs:
        sid = id(sd)
        for state in sd.states():
            for node in state.nodes():
                if not isinstance(node, MOVING_COMM_NODES):
                    continue
                buffers = list(
                    dict.fromkeys(
                        e.data.data
                        for e in state.all_edges(node)
                        if e.data.data is not None
                        and _is_fp(sd.arrays[e.data.data].dtype)
                    )
                )
                for name in buffers:
                    dtype = sd.arrays[name].dtype
                    uf.union((sid, buffers[0]), (sid, name))
                    if isinstance(node, POINT_TO_POINT_NODES):
                        anchor = point_to_point.setdefault(dtype, (sid, name))
                        uf.union(anchor, (sid, name))


# The members and the single original dtype of every class. Members that disagree
# on their dtype already reinterpret memory across a boundary or view: rejected.
def _class_types(
    sdfgs: list[dace.SDFG],
    uf: UnionFind[QKey],
) -> tuple[dict[QKey, list[tuple[dace.SDFG, str]]], dict[QKey, dace.dtypes.typeclass]]:
    members: dict[QKey, list[tuple[dace.SDFG, str]]] = defaultdict(list)
    for sd in sdfgs:
        for name in sd.arrays:
            members[uf[id(sd), name]].append((sd, name))

    original: dict[QKey, dace.dtypes.typeclass] = {}
    for rep, mem in members.items():
        dtypes = {sd.arrays[name].dtype for sd, name in mem}
        if len(dtypes) > 1:
            names = ", ".join(f"{sd.name}.{name}" for sd, name in mem)
            raise ValueError(
                f"Arrays sharing a NestedSDFG boundary, a view or an MPI message disagree on dtype: "
                f"{names} "
                f"({sorted(t.to_string() for t in dtypes)})"
            )
        original[rep] = next(iter(dtypes))
    return members, original


# The containers of the memlets on *edges*.
def _data_of(edges: Iterable[MultiConnectorEdge[dace.Memlet]]) -> set[str]:
    return {e.data.data for e in edges if e.data.data is not None}


# The source and destination containers of *edge* if it copies between two access
# nodes, directly or across a map boundary.
def copy_ends(
    state: SDFGState, edge: MultiConnectorEdge[dace.Memlet]
) -> tuple[str, str] | None:
    src, dst = edge.src, edge.dst
    if edge.data.data is None:
        return None
    if isinstance(src, nodes.AccessNode) and isinstance(dst, nodes.MapExit):
        dst = state.memlet_path(edge)[-1].dst
    elif isinstance(src, nodes.MapEntry) and isinstance(dst, nodes.AccessNode):
        src = state.memlet_path(edge)[0].src
    if isinstance(src, nodes.AccessNode) and isinstance(dst, nodes.AccessNode):
        return src.data, dst.data
    return None


# The array-level dataflow graph: array -> arrays feeding a computation or copy
# that writes it, and the reverse map.
def _build_dataflow(
    sdfgs: list[dace.SDFG],
    uf: UnionFind[QKey],
) -> tuple[dict[QKey, set[QKey]], dict[QKey, set[QKey]]]:
    producers: dict[QKey, set[QKey]] = defaultdict(set)
    consumers: dict[QKey, set[QKey]] = defaultdict(set)

    def link(src: QKey, dst: QKey) -> None:
        producers[dst].add(src)
        consumers[src].add(dst)

    for sd in sdfgs:
        sid = id(sd)
        for state in sd.states():
            for node in state.nodes():
                if isinstance(node, (nodes.Tasklet, nodes.LibraryNode)):
                    for out in _data_of(state.out_edges(node)):
                        for inp in _data_of(state.in_edges(node)):
                            link(uf[sid, inp], uf[sid, out])
            for e in state.edges():
                ends = copy_ends(state, e)
                # A view edge stays within one class: no copy.
                if ends is not None and uf[sid, ends[0]] != uf[sid, ends[1]]:
                    link(uf[sid, ends[0]], uf[sid, ends[1]])

    return producers, consumers


# Arrays reachable in the producer graph from any *seed*, following the producer -> consumer direction.
def _reachable_from(
    seeds: set[QKey],
    consumers: dict[QKey, set[QKey]],
) -> set[QKey]:
    reached = set(seeds)
    stack = list(seeds)
    while stack:
        cur = stack.pop()
        for nxt in consumers.get(cur, ()):
            if nxt not in reached:
                reached.add(nxt)
                stack.append(nxt)
    return reached


# The type of every class: the join of its producers' types. Constant are the
# pins, and at their original dtype the non-fp classes (an integer input must not
# widen a float output), the sources, and cycles that no constant reaches. All
# others start undefined and only widen, so demotion propagates and the worklist
# terminates.
def _infer_types(
    members: dict[QKey, list[tuple[dace.SDFG, str]]],
    producers: dict[QKey, set[QKey]],
    consumers: dict[QKey, set[QKey]],
    initial_types: dict[QKey, dace.dtypes.typeclass],
    original_types: dict[QKey, dace.dtypes.typeclass],
    rules: dict[frozenset[dace.dtypes.typeclass], dace.dtypes.typeclass],
) -> dict[QKey, dace.dtypes.typeclass]:

    seeds = {
        name
        for name in members
        if name in initial_types
        or not _is_fp(original_types[name])
        or not producers.get(name)
    }
    reachable = _reachable_from(seeds, consumers)

    inferred: dict[QKey, dace.dtypes.typeclass | None] = {}
    pinned = {name for name in members if name in seeds or name not in reachable}
    for name in members:
        inferred[name] = (
            initial_types.get(name, original_types[name]) if name in pinned else None
        )

    worklist = deque(name for name in members if name not in pinned)
    queued = set(worklist)
    while worklist:
        name = worklist.popleft()
        queued.discard(name)

        new: dace.dtypes.typeclass | None = None
        for prod in producers[name]:
            t = inferred[prod]
            if t is None or not _is_fp(t):
                continue
            new = _promote(new, t, rules)

        if not _types_equal(new, inferred[name]):
            inferred[name] = new
            for cons in consumers.get(name, ()):
                if cons in pinned or cons in queued:
                    continue
                worklist.append(cons)
                queued.add(cons)

    # Fed exclusively by non-fp producers: keep the original dtype.
    for name in members:
        if inferred[name] is None:
            inferred[name] = original_types[name]

    return inferred


def _print_type_report(
    original_types: dict[str, dace.dtypes.typeclass],
    inferred: dict[str, dace.dtypes.typeclass],
) -> None:
    name_w = max((len(n) for n in original_types), default=0)
    name_w = max(name_w, len("array"))
    lines = [
        "change_and_propagate_fp_types: precision report",
        f"  {'array':<{name_w}}  {'original':<9}  {'final':<9}",
    ]
    for name in sorted(original_types):
        orig = original_types[name]
        final = inferred[name]
        marker = "" if _types_equal(final, orig) else "  (changed)"
        lines.append(
            f"  {name:<{name_w}}  {orig.to_string():<9}  {final.to_string():<9}{marker}"
        )
    tqdm.write("\n".join(lines))


def _connector_type(
    node: nodes.Node,
    desc: dace.data.Data,
    memlet: dace.Memlet,
    dtype: dace.dtypes.typeclass,
    output: bool,
) -> dace.dtypes.typeclass:
    scalar = bool(memlet.subset) and memlet.subset.num_elements() == 1
    if output:
        scalar = scalar and (not memlet.dynamic or memlet.wcr is not None)
    scalar = scalar or isinstance(desc, dace.data.Scalar)
    if isinstance(node, nodes.LibraryNode):
        scalar = scalar and desc.storage is not dace.dtypes.StorageType.GPU_Global
    return dtype if scalar else dace.dtypes.pointer(dtype)


def _apply_connector_types(
    sdfg: dace.SDFG,
    inferred: dict[str, dace.dtypes.typeclass],
) -> None:
    for state in sdfg.states():
        for node in state.nodes():
            if not isinstance(
                node,
                (nodes.Tasklet, nodes.LibraryNode, nodes.EntryNode, nodes.ExitNode),
            ):
                continue
            sides = [(e, e.dst_conn, node.in_connectors) for e in state.in_edges(node)]
            sides += [(e, e.src_conn, node.out_connectors) for e in state.out_edges(node)]
            for e, conn, connectors in sides:
                if conn in connectors and e.data.data is not None:
                    connectors[conn] = _connector_type(
                        node,
                        sdfg.arrays[e.data.data],
                        e.data,
                        inferred[e.data.data],
                        output=e.src is node,
                    )


def cast_tasklet(
    state: SDFGState,
    name: str,
    in_dtype: dace.dtypes.typeclass,
    out_dtype: dace.dtypes.typeclass,
) -> nodes.Tasklet:
    """A scalar ``_out = out_dtype(_in)`` cast tasklet that rounds once."""
    language = dace.Language.Python
    environments: set[str] = set()
    decoded = isinstance(in_dtype, StorageFloat)
    if out_dtype in FLOAT_CONSTRUCTOR_TYPES and (
        decoded or in_dtype.bytes > dace.float32.bytes
    ):
        if out_dtype != dace.float16 or isinstance(in_dtype, mpfr):
            raise NotImplementedError(
                f"no single-rounding cast from {in_dtype} to {out_dtype}: the native "
                "constructor would round through float"
            )
        # On the half grid already, so the float its constructor takes is exact.
        value = "static_cast<double>(_in)" if decoded else "_in"
        code = f"_out = dace::float16(fp_arena::round_to_half({value}));"
        language = dace.Language.CPP
        environments = {nodes.full_class_path(FPArenaSR)}
    else:
        native = (dace.float32, dace.float64)
        expr = "_in"
        if (decoded or isinstance(out_dtype, StorageFloat)) and not (
            in_dtype in native or out_dtype in native
        ):
            # A storage float converts only to and from float and double.
            expr = "dace.float64(_in)"
        code = f"_out = dace.{out_dtype.to_string()}({expr})"
    tasklet = state.add_tasklet(
        name, {"_in": in_dtype}, {"_out": out_dtype}, code, language=language
    )
    tasklet.environments = environments
    return tasklet


# The join of a tasklet's floating-point input types, including the float symbols it reads.
def _input_join(
    state: SDFGState,
    node: nodes.Tasklet,
    sdfg: dace.SDFG,
    rules: dict[frozenset[dace.dtypes.typeclass], dace.dtypes.typeclass],
    compute_types: dict[str, dace.dtypes.typeclass],
    strict: bool = False,
    storage_types: AbstractSet[str] = frozenset(),
) -> dace.dtypes.typeclass | None:
    """With ``strict`` a missing promotion rule raises instead of giving ``None``.

    A container in *storage_types* only stores: it counts only when no other input
    has a type. A ``ValueError`` is raised if even then only storage-only types join.
    """
    inputs = [
        (e.data.data, compute_types.get(e.data.data, sdfg.arrays[e.data.data].dtype))
        for e in state.in_edges(node)
        if e.dst_conn is not None and e.data.data is not None
    ]
    symbols = [sdfg.symbols[name] for name in _tasklet_symbols(sdfg, node)]

    def join(types: Iterable[dace.dtypes.typeclass]) -> dace.dtypes.typeclass | None:
        result: dace.dtypes.typeclass | None = None
        for dtype in types:
            if not _is_fp(dtype):
                continue
            try:
                result = _promote(result, dtype, rules)
            except ValueError:
                if strict:
                    raise
                return None
        return result

    strong = join([t for name, t in inputs if name not in storage_types] + symbols)
    if strong is not None and not isinstance(strong, StorageOnly):
        return strong
    if not any(name in storage_types for name, _ in inputs):
        return None
    fallback = join([t for _, t in inputs] + symbols)
    if fallback is None or isinstance(fallback, StorageOnly):
        raise ValueError(
            "the use reads only storage-only types and no strong input determines "
            "its compute type"
        )
    return fallback


# MPI nodes that move elements between ranks without computing on them.
MOVING_COMM_NODES = (
    comm.Alltoall,
    comm.Alltoallv,
    comm.Allgather,
    comm.Gather,
    comm.Gatherv,
    comm.BlockGather,
    comm.Scatter,
    comm.BlockScatter,
    comm.Bcast,
    comm.Send,
    comm.Isend,
    comm.Recv,
    comm.Irecv,
    comm.Redistribute,
)

# MPI nodes whose message is matched with a peer's node at run time.
POINT_TO_POINT_NODES = (comm.Send, comm.Isend, comm.Recv, comm.Irecv)


# Whether *node* is an MPI node that only moves elements of one floating-point type.
def moves_one_fp_type(
    state: SDFGState, node: nodes.Node, sdfg: dace.SDFG
) -> bool:
    if not isinstance(node, MOVING_COMM_NODES):
        return False
    dtypes = [sdfg.arrays[name].dtype for name in _data_of(state.all_edges(node))]
    fp = [dtype for dtype in dtypes if _is_fp(dtype)]
    return all(_types_equal(dtype, fp[0]) for dtype in fp)


# Whether a float value crosses one of *node*'s connectors as a pointer: the
# tasklet then reads or writes a whole subset, which a scalar cast cannot mirror.
def _has_bulk_fp_connector(
    state: SDFGState,
    node: nodes.Tasklet,
    sdfg: dace.SDFG,
) -> bool:
    edges = [(e.dst_conn, e, node.in_connectors) for e in state.in_edges(node)]
    edges += [(e.src_conn, e, node.out_connectors) for e in state.out_edges(node)]
    for conn, e, connectors in edges:
        if conn is None or e.data.data is None:
            continue
        if not _is_fp(sdfg.arrays[e.data.data].dtype):
            continue
        if isinstance(connectors.get(conn), dace.dtypes.pointer):
            return True
    return False


# A write-conflict resolution into a retyped container would add at the storage
# type. Each one accumulates instead into a transient of the original type that is
# read from the container before and written back once after.
def _accumulate_at_compute_type(
    sdfg: dace.SDFG,
    retyped: set[str],
    original: dict[str, dace.dtypes.typeclass],
) -> None:
    for state in sdfg.states():
        for e in list(state.edges()):
            dst = e.dst
            if e.data.wcr is None or not isinstance(dst, nodes.AccessNode):
                continue
            if dst.data not in retyped or e.data.data != dst.data:
                continue
            _accumulate_wcr(sdfg, state, e, original[dst.data])


def _accumulate_wcr(
    sdfg: dace.SDFG,
    state: SDFGState,
    edge: MultiConnectorEdge,
    dtype: dace.dtypes.typeclass,
) -> None:
    name, subset = edge.dst.data, edge.data.subset
    others = [n for n in state.data_nodes() if n.data == name and n is not edge.dst]
    if others or state.in_degree(edge.dst) != 1:
        raise NotImplementedError(
            f"storage_only: {name!r} takes a write-conflict resolution in a state "
            "that also accesses it elsewhere"
        )
    acc, _ = sdfg.add_array(
        f"{name}_acc", sdfg.arrays[name].shape, dtype, transient=True, find_new_name=True
    )
    for tree_edge in state.memlet_tree(edge):
        tree_edge.data.data = acc
    for leaf in state.memlet_tree(edge).leaves():
        if isinstance(leaf.src, nodes.Tasklet):
            leaf.src.out_connectors[leaf.src_conn] = dtype

    def copy_memlet(data: str) -> dace.Memlet:
        return dace.Memlet(
            data=data, subset=copy.deepcopy(subset), other_subset=copy.deepcopy(subset)
        )

    acc_in, acc_out = state.add_access(acc), state.add_access(acc)
    state.add_edge(state.add_read(name), None, acc_in, None, copy_memlet(name))
    first = state.entry_node(edge.src) if isinstance(edge.src, nodes.MapExit) else edge.src
    state.add_edge(acc_in, None, first, None, dace.Memlet())
    state.remove_edge(edge)
    state.add_edge(edge.src, edge.src_conn, acc_out, None, edge.data)
    state.add_edge(acc_out, None, edge.dst, None, copy_memlet(acc))


# Rejects what would still compute on a retyped container in place.
def _check_storage_only(sdfg: dace.SDFG, retyped: set[str]) -> None:
    for state in sdfg.states():
        for node in state.nodes():
            if not isinstance(node, (nodes.Tasklet, nodes.LibraryNode)):
                continue
            if isinstance(node, nodes.Tasklet) and not _has_bulk_fp_connector(
                state, node, sdfg
            ):
                continue
            if moves_one_fp_type(state, node, sdfg):
                continue
            touched = _data_of(state.all_edges(node)) & retyped
            if touched:
                raise NotImplementedError(
                    f"storage_only: {node.label!r} reads or writes {sorted(touched)} "
                    "as a whole subset; expand library nodes or split the tasklet first"
                )
        for e in state.edges():
            if e.data.wcr is not None and e.data.data in retyped:
                raise NotImplementedError(
                    f"storage_only: a write-conflict resolution into {e.data.data!r} would "
                    "compute at the storage type"
                )
        for node in state.nodes():
            if isinstance(node, nodes.NestedSDFG):
                for name, expr in node.symbol_mapping.items():
                    read = _expr_names(str(expr)) & retyped
                    if read:
                        raise NotImplementedError(
                            f"storage_only: symbol {name!r} of {node.label!r} is defined from "
                            f"{sorted(read)}"
                        )


# Wraps each read of a retyped container in *expr* (Python source) in a cast to
# its original type: ``A[i] > 0.5`` becomes ``float64(A[i]) > 0.5``.
def _cast_reads_in_expr(
    expr: str, retyped: set[str], original: dict[str, dace.dtypes.typeclass]
) -> str:
    tree = ast.parse(expr)
    reads = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)} & retyped
    if not reads:
        return expr
    # A container that was already storage-only has no compute type to decode to.
    storage_only_reads = {name for name in reads if isinstance(original[name], StorageOnly)}
    if storage_only_reads:
        raise ValueError(
            f"storage_only: control flow reads storage-only container(s) {sorted(storage_only_reads)}; "
            "no strong compute type is available to decode them"
        )

    class _Wrap(ast.NodeTransformer):
        def _cast(self, node: ast.expr, name: str) -> ast.Call:
            call = ast.Call(
                func=ast.Name(id=original[name].to_string(), ctx=ast.Load()),
                args=[node],
                keywords=[],
            )
            return ast.copy_location(call, node)

        def visit_Subscript(self, node: ast.Subscript) -> ast.AST:
            if isinstance(node.value, ast.Name) and node.value.id in retyped:
                node.slice = self.visit(node.slice)
                return self._cast(node, node.value.id)
            return self.generic_visit(node)

        def visit_Name(self, node: ast.Name) -> ast.AST:
            if node.id in retyped and isinstance(node.ctx, ast.Load):
                return self._cast(node, node.id)
            return node

    tree = _Wrap().visit(tree)
    ast.fix_missing_locations(tree)
    return ast.unparse(tree)


# Storage-only: interstate assignments and conditions, loop statements and branch
# conditions that read a retyped container decode it first (to its original type).
def _cast_control_flow_reads(
    sd: dace.SDFG, retyped: set[str], original: dict[str, dace.dtypes.typeclass]
) -> None:
    if not retyped:
        return

    def cast_code(code: CodeBlock | None) -> CodeBlock | None:
        if code is None or code.language != dace.Language.Python:
            return code
        new = _cast_reads_in_expr(code.as_string, retyped, original)
        return code if new == code.as_string else CodeBlock(new)

    for e in sd.all_interstate_edges():
        if e.data.assignments:
            e.data.assignments = {
                name: _cast_reads_in_expr(str(expr), retyped, original)
                for name, expr in e.data.assignments.items()
            }
        e.data.condition = cast_code(e.data.condition)
    for region in sd.all_control_flow_regions():
        if isinstance(region, LoopRegion):
            region.loop_condition = cast_code(region.loop_condition)
            region.init_statement = cast_code(region.init_statement)
            region.update_statement = cast_code(region.update_statement)
        elif isinstance(region, ConditionalBlock):
            region.branches[:] = [
                (cast_code(cond), body) for cond, body in region.branches
            ]


# Splices a cast into tasklet edge *edge*, so that the tasklet reads (*read*) or
# writes the edge's container at *dtype*, through a transient scalar.
def splice_cast(
    state: SDFGState,
    sdfg: dace.SDFG,
    edge: MultiConnectorEdge[dace.Memlet],
    dtype: dace.dtypes.typeclass,
    read: bool,
) -> None:
    name = edge.data.data
    stored = sdfg.arrays[name].dtype
    tmp_name, _ = sdfg.add_scalar(
        f"{name}_at_{dtype.to_string()}", dtype, transient=True, find_new_name=True
    )
    tmp = state.add_access(tmp_name)
    memlet = dace.Memlet.from_memlet(edge.data)
    state.remove_edge(edge)
    if read:
        cast = cast_tasklet(state, f"cast_{name}_to_{tmp_name}", stored, dtype)
        edge.dst.in_connectors[edge.dst_conn] = dtype
        state.add_edge(edge.src, edge.src_conn, cast, "_in", memlet)
        state.add_edge(cast, "_out", tmp, None, dace.Memlet(data=tmp_name))
        state.add_edge(tmp, None, edge.dst, edge.dst_conn, dace.Memlet(data=tmp_name))
    else:
        cast = cast_tasklet(state, f"cast_{tmp_name}_to_{name}", dtype, stored)
        edge.src.out_connectors[edge.src_conn] = dtype
        state.add_edge(edge.src, edge.src_conn, tmp, None, dace.Memlet(data=tmp_name))
        state.add_edge(tmp, None, cast, "_in", dace.Memlet(data=tmp_name))
        state.add_edge(cast, "_out", edge.dst, edge.dst_conn, memlet)


# Makes every tasklet read and write one floating-point dtype, the join of the
# types it reads (from *compute_types* where given), and puts each conversion to or
# from it into a cast tasklet.
def _homogenize_tasklet_dtypes(
    sdfg: dace.SDFG,
    rules: dict[frozenset[dace.dtypes.typeclass], dace.dtypes.typeclass],
    constant_tasklets: AbstractSet[int] = frozenset(),
    constant_type: dace.dtypes.typeclass | None = None,
    compute_types: dict[str, dace.dtypes.typeclass] | None = None,
    retyped: AbstractSet[str] = frozenset(),
    storage_types: AbstractSet[str] = frozenset(),
) -> None:
    compute_types = compute_types or {}
    for state in sdfg.states():
        for node in list(state.nodes()):
            if not isinstance(node, nodes.Tasklet):
                continue
            touched = _data_of(state.all_edges(node)) & (retyped | storage_types)
            try:
                join = _input_join(
                    state,
                    node,
                    sdfg,
                    rules,
                    compute_types,
                    strict=bool(touched),
                    storage_types=storage_types,
                )
            except ValueError as err:
                # Skipping the tasklet would leave it computing on storage floats.
                raise ValueError(
                    f"storage_only: {node.label!r} reads or writes {sorted(touched)} but its "
                    f"compute type cannot be determined: {err}"
                ) from err
            if id(node) in constant_tasklets and isinstance(constant_type, Weak):
                # Weak literals take the operation's type and never widen it.
                if _is_python_tasklet(node):
                    literal = constant_type.base if join is None else join
                    _transform_body(node, _FloatConstantCaster(literal.to_string()))
            elif join is not None and id(node) in constant_tasklets:
                # The tasklet's literals take part in the operation at the
                # constant type too (see _add_constant_sources).
                join = _promote(join, constant_type, rules)
            if join is None or _has_bulk_fp_connector(state, node, sdfg):
                continue
            for e in [*state.in_edges(node), *state.out_edges(node)]:
                read = e.dst is node
                conn = e.dst_conn if read else e.src_conn
                if conn is None or e.data.data is None:
                    continue
                if not read and e.data.dynamic:
                    # A conditional write: a cast would also store when it is not taken.
                    continue
                dtype = sdfg.arrays[e.data.data].dtype
                if _is_fp(dtype) and not _types_equal(dtype, join):
                    splice_cast(state, sdfg, e, join, read)


# The index of one element of *subset*, with the k-th of *names* running along the
# k-th dimension in *kept*.
def _element_index(subset: subsets.Range, kept: list[int], names: list[str]) -> str:
    params = dict(zip(kept, names))
    return ", ".join(
        f"({begin}) + ({step})*{params[dim]}" if dim in params else f"{begin}"
        for dim, (begin, _, step) in enumerate(subset)
    )


# Replaces copy *edge* between the containers *ends* (see copy_ends) by a cast
# tasklet, inside an elementwise map unless it copies one element within a map or
# between scalars. Non-degenerate dimensions are paired in order.
def cast_copy(
    state: SDFGState,
    sdfg: dace.SDFG,
    edge: MultiConnectorEdge[dace.Memlet],
    ends: tuple[str, str],
    prefix: str = "cast_copy",
) -> None:
    src_name, dst_name = ends
    descs = [sdfg.arrays[name] for name in ends]
    memlet = edge.data
    in_map = not (
        isinstance(edge.src, nodes.AccessNode) and isinstance(edge.dst, nodes.AccessNode)
    )
    if memlet.wcr is not None and not in_map:
        raise NotImplementedError(
            f"WCR copy between differently-typed containers "
            f"{src_name!r} -> {dst_name!r} is not supported"
        )

    def both_subsets(memlet: dace.Memlet) -> list[subsets.Range]:
        given = [memlet.subset, memlet.other_subset]
        if memlet.data != src_name:
            given.reverse()
        return [
            subsets.Range.from_array(desc) if subset is None else subset
            for subset, desc in zip(given, descs)
        ]

    src_subset, dst_subset = both_subsets(memlet)
    src_dims = [d for d, size in enumerate(src_subset.size()) if size != 1]
    dst_dims = [d for d, size in enumerate(dst_subset.size()) if size != 1]
    sizes = [src_subset.size()[d] for d in src_dims]
    if sizes != [dst_subset.size()[d] for d in dst_dims]:
        raise NotImplementedError(
            f"Reshaping copy between differently-typed containers "
            f"{src_name}[{src_subset}] -> {dst_name}[{dst_subset}] is not supported"
        )

    all_scalar = all(isinstance(desc, dace.data.Scalar) for desc in descs)
    elementwise = bool(sizes) or not (in_map or all_scalar)
    for name, desc in zip(ends, descs):
        if elementwise and not isinstance(desc, (dace.data.Array, dace.data.Scalar)):
            raise TypeError(f"cannot cast a copy of {name!r}, a {type(desc).__name__}")

    def write(subset: subsets.Range | str) -> dace.Memlet:
        return dace.Memlet(
            data=dst_name, subset=subset, wcr=memlet.wcr, wcr_nonatomic=memlet.wcr_nonatomic
        )

    cast = cast_tasklet(
        state, f"{prefix}_{src_name}_to_{dst_name}", descs[0].dtype, descs[1].dtype
    )
    # Beyond the cast, the path only knows the container at its far end.
    for outer in state.memlet_path(edge) if in_map else ():
        if isinstance(edge.src, nodes.MapEntry) and outer.data.data == dst_name:
            outer.data = dace.Memlet(data=src_name, subset=both_subsets(outer.data)[0])
        elif isinstance(edge.dst, nodes.MapExit) and outer.data.data == src_name:
            outer.data = write(both_subsets(outer.data)[1])
    state.remove_edge(edge)
    read = dace.Memlet(data=src_name, subset=src_subset)
    if not elementwise:
        state.add_edge(edge.src, edge.src_conn, cast, "_in", read)
        state.add_edge(cast, "_out", edge.dst, edge.dst_conn, write(dst_subset))
        return

    # An enclosing map's parameter in a subset must not be captured
    taken = {str(name) for subset in (src_subset, dst_subset) for name in subset.free_symbols}
    free = (name for name in (f"_i{k}" for k in itertools.count()) if name not in taken)
    ranges = {name: f"0:{size}" for size, name in zip(sizes or [1], free)}
    params = list(ranges)
    entry, exit_ = state.add_map(f"{prefix}_map_{src_name}_to_{dst_name}", ranges)
    entry.add_in_connector(f"IN_{src_name}")
    entry.add_out_connector(f"OUT_{src_name}")
    exit_.add_in_connector(f"IN_{dst_name}")
    exit_.add_out_connector(f"OUT_{dst_name}")
    element = dace.Memlet(data=src_name, subset=_element_index(src_subset, src_dims, params))
    state.add_edge(edge.src, edge.src_conn, entry, f"IN_{src_name}", read)
    state.add_edge(entry, f"OUT_{src_name}", cast, "_in", element)
    stored = write(_element_index(dst_subset, dst_dims, params))
    state.add_edge(cast, "_out", exit_, f"IN_{dst_name}", stored)
    state.add_edge(exit_, f"OUT_{dst_name}", edge.dst, edge.dst_conn, write(dst_subset))


# Casts every copy between differently-typed containers.
def _insert_edge_casts(sdfg: dace.SDFG) -> None:
    for state in sdfg.states():
        for edge in list(state.edges()):
            ends = copy_ends(state, edge)
            if ends is not None and sdfg.arrays[ends[0]].dtype != sdfg.arrays[ends[1]].dtype:
                cast_copy(state, sdfg, edge, ends)


# Copies and casts all of *src_name* to *dst_name*. fp_arena.search.timers finds
# the map by its ``cast_map_`` label.
def _add_interface_copy(
    state: SDFGState, sdfg: dace.SDFG, src_name: str, dst_name: str
) -> None:
    edge = state.add_edge(
        state.add_access(src_name),
        None,
        state.add_access(dst_name),
        None,
        dace.Memlet(data=src_name),
    )
    cast_copy(state, sdfg, edge, (src_name, dst_name), prefix="cast")


@dace.library.expansion
class _ExpandFusionBarrier(ExpandTransformation):
    environments: ClassVar[list[str]] = []

    @staticmethod
    def expansion(
        node: nodes.LibraryNode,
        parent_state: SDFGState,
        parent_sdfg: dace.SDFG,
        **kwargs: Any,
    ) -> nodes.Tasklet:
        return nodes.Tasklet(
            node.name,
            set(),
            set(),
            "pass",
            language=dace.Language.Python,
            side_effects=True,
        )


@dace.library.node
class FusionBarrier(nodes.LibraryNode):
    """Empty, side-effecting library node used to prevent state fusion."""

    implementations: ClassVar[dict[str, type]] = {"pure": _ExpandFusionBarrier}
    default_implementation = "pure"

    def __init__(
        self, name: str = "fusion_barrier", *args: Any, **kwargs: Any
    ) -> None:
        super().__init__(name, *args, inputs=set(), outputs=set(), **kwargs)

    def has_side_effects(self, sdfg: dace.SDFG) -> bool:
        return True


# Adds an empty side-effecting library node to prevent state fusion.
def _add_fusion_barrier(state: SDFGState) -> None:
    state.add_node(FusionBarrier("fusion_barrier"))


# The expression ``dace.<typename>(node)``.
def _dace_cast(node: ast.expr, typename: str) -> ast.Call:
    return ast.Call(
        func=ast.Attribute(
            value=ast.Name(id="dace", ctx=ast.Load()), attr=typename, ctx=ast.Load()
        ),
        args=[node],
        keywords=[],
    )


# Wraps every float literal as ``dace.<typename>(literal)``.
class _FloatConstantCaster(ast.NodeTransformer):
    def __init__(self, typename: str) -> None:
        self._typename = typename

    def visit_Constant(self, node: ast.Constant) -> ast.AST:
        if not isinstance(node.value, float):
            return node
        if self._typename == dace.float16.to_string():
            once = np.float16(node.value)
            if once != np.float16(np.float32(node.value)):
                # dace::half takes a float, so round the literal to the half grid here.
                node = ast.Constant(float(once))
        return _dace_cast(node, self._typename)


def _is_python_tasklet(node: nodes.Node) -> bool:
    return isinstance(node, nodes.Tasklet) and node.language == dace.Language.Python


# The Python tasklets of *sdfgs*.
def _python_tasklets(sdfgs: list[dace.SDFG]) -> Iterator[nodes.Tasklet]:
    for sd in sdfgs:
        for state in sd.states():
            yield from filter(_is_python_tasklet, state.nodes())


# Rewrites the body of Python tasklet *node* with *transformer*.
def _transform_body(node: nodes.Tasklet, transformer: ast.NodeTransformer) -> None:
    tree = ast.fix_missing_locations(transformer.visit(ast.parse(node.code.as_string)))
    node.code = CodeBlock(ast.unparse(tree), dace.Language.Python)


# ``k ? half : double`` is ambiguous in C++ (a half converts to and from every
# built-in, and ``?:`` cannot be overloaded), so both arms of a conditional with
# a half arm and an arm of another type are cast to their common type. The same
# holds for a stochastic type, which both arms then take.
class _HalfTernaryCaster(ast.NodeTransformer):
    def __init__(self, symbols: dict[str, dace.dtypes.typeclass]) -> None:
        self._symbols = symbols

    def visit_IfExp(self, node: ast.IfExp) -> ast.AST:
        self.generic_visit(node)
        arms = (node.body, node.orelse)
        stochastic = [dtype for a in arms if (dtype := self.stochastic_type(a)) is not None]
        if stochastic:
            common = max(stochastic, key=lambda dtype: dtype.bytes).to_string()
            node.body, node.orelse = (_dace_cast(a, common) for a in arms)
            return node
        types = [type_inference.infer_expr_type(ast.unparse(a), self._symbols) for a in arms]
        if dace.float16 not in types or types[0] == types[1]:
            return node
        common = dace.dtypes.result_type_of(*types).to_string()
        node.body, node.orelse = (_dace_cast(a, common) for a in arms)
        return node

    def stochastic_type(self, expr: ast.AST) -> SRFloat | None:
        """The stochastic type that C++ gives *expr*, if any. DaCe's inference says double for ``x * 2.0``."""
        if isinstance(expr, ast.Name):
            dtype = self._symbols.get(expr.id)
            return dtype.base_type if dtype is not None and isinstance(dtype.base_type, SRFloat) else None
        if isinstance(expr, (ast.Compare, ast.BoolOp)) or (isinstance(expr, ast.UnaryOp) and isinstance(expr.op, ast.Not)):
            return None
        parts: Iterable[ast.AST] = ast.iter_child_nodes(expr)
        if isinstance(expr, ast.Call):
            cast = ast.unparse(expr.func).removeprefix("dace.")
            if cast in dace.dtypes.TYPECLASS_STRINGS:
                dtype = type_inference.infer_expr_type(ast.unparse(expr), self._symbols)
                return dtype if isinstance(dtype, SRFloat) else None
            parts = expr.args
        elif isinstance(expr, ast.IfExp):
            parts = (expr.body, expr.orelse)
        elif isinstance(expr, ast.Subscript):
            parts = (expr.value,)
        found = [dtype for part in parts if (dtype := self.stochastic_type(part)) is not None]
        return max(found, key=lambda dtype: dtype.bytes, default=None)


# ``pow(half, double)`` is ambiguous on the CPU
class _HalfPowCaster(ast.NodeTransformer):
    def __init__(self, symbols: dict[str, dace.dtypes.typeclass]) -> None:
        self._symbols = symbols

    def visit_BinOp(self, node: ast.BinOp) -> ast.AST:
        self.generic_visit(node)
        if not isinstance(node.op, ast.Pow):
            return node
        node.left = self.widen_half(node.left)
        node.right = self.widen_half(node.right)
        return node

    def widen_half(self, operand: ast.expr) -> ast.expr:
        """``operand``, cast to float32 if it is a half."""
        dtype = type_inference.infer_expr_type(ast.unparse(operand), self._symbols)
        return _dace_cast(operand, "float32") if dtype == dace.float16 else operand


# Rounds what a tasklet stores in a half once: an assignment converts through float.
class _HalfStoreRounder(ast.NodeTransformer):
    def __init__(self, halves: set[str], symbols: dict[str, dace.dtypes.typeclass]) -> None:
        self._halves = halves
        self._symbols = symbols

    def visit_Assign(self, node: ast.Assign) -> ast.AST:
        target = node.targets[0]
        stored = target.value if isinstance(target, ast.Subscript) else target
        if isinstance(stored, ast.Name) and stored.id in self._halves:
            dtype = type_inference.infer_expr_type(ast.unparse(node.value), self._symbols)
            if isinstance(dtype, dace.dtypes.pointer):
                dtype = dtype.base_type
            if dtype not in (dace.float16, dace.float32):
                node.value = _round_to_half(node.value)
        return node

    def visit_AugAssign(self, node: ast.AugAssign) -> ast.AST:
        value = ast.parse(ast.unparse(node.target), mode="eval").body
        assign = ast.Assign([node.target], ast.BinOp(value, node.op, node.value))
        rounded = self.visit_Assign(ast.copy_location(assign, node))
        return rounded if _calls_round_to_half(rounded) else node


def _round_to_half(value: ast.expr) -> ast.Call:
    return ast.Call(ast.Name(round_to_half.__name__, ast.Load()), [value], [])


def _calls_round_to_half(tree: ast.AST) -> bool:
    return any(isinstance(n, ast.Name) and n.id == round_to_half.__name__ for n in ast.walk(tree))


def _round_half_stores(sdfg: dace.SDFG) -> None:
    for node in _python_tasklets([sdfg]):
        halves = {
            name
            for name, dtype in node.out_connectors.items()
            if (dtype.base_type if isinstance(dtype, dace.dtypes.pointer) else dtype) == dace.float16
        }
        if not halves:
            continue
        # Locals stay untyped: rounding a value that is a half already changes nothing
        connectors = {**node.in_connectors, **node.out_connectors}
        _transform_body(node, _HalfStoreRounder(halves, connectors))
        if _calls_round_to_half(ast.parse(node.code.as_string)):
            node.environments = {*node.environments, nodes.full_class_path(FPArenaSR)}


def _cast_half_operands(sdfg: dace.SDFG) -> None:
    for node in _python_tasklets([sdfg]):
        for needle, caster in (("if", _HalfTernaryCaster), ("**", _HalfPowCaster)):
            code = node.code.as_string
            if needle in code:
                symbols = {**node.in_connectors, **node.out_connectors}
                symbols.update(type_inference.infer_types(code, symbols))
                _transform_body(node, caster(symbols))


# Names an expression reads, minus the functions it calls.
def _expr_names(expr: str) -> set[str]:
    tree = ast.parse(str(expr), mode="eval")
    called = {
        n.func.id
        for n in ast.walk(tree)
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
    }
    return {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)} - called


# Whether the parsed code contains a float literal.
def _has_float_literal(tree: ast.AST) -> bool:
    return any(
        isinstance(n, ast.Constant) and isinstance(n.value, float)
        for n in ast.walk(tree)
    )


def _defines_literal(expr: str) -> bool:
    return not _expr_names(expr) or _has_float_literal(ast.parse(str(expr)))


# Whether the control flow holds a constant the constant type lowers.
def _has_control_flow_constants(sdfgs: list[dace.SDFG]) -> bool:
    for sd in sdfgs:
        if any(_is_fp(d.dtype) for d, _ in sd.constants_prop.values()):
            return True
        for e in sd.all_interstate_edges():
            inferred = e.data.new_symbols(sd, sd.symbols)
            for name, expr in e.data.assignments.items():
                stype = sd.symbols.get(name) or inferred.get(name)
                if _is_fp(stype) and _defines_literal(expr):
                    return True
        for state in sd.states():
            for node in state.nodes():
                if isinstance(node, nodes.NestedSDFG) and any(
                    _is_fp(node.sdfg.symbols.get(name)) and _defines_literal(str(outer))
                    for name, outer in node.symbol_mapping.items()
                ):
                    return True
    return False


# Declares every float symbol that is only assigned on interstate edges at the
# type it has in the unmodified SDFG.
def _declare_interstate_symbols(sdfgs: list[dace.SDFG]) -> None:
    for sd in sdfgs:
        found: dict[str, list[dace.dtypes.typeclass]] = {}
        for e in sd.all_interstate_edges():
            for name, stype in e.data.new_symbols(sd, sd.symbols).items():
                if name not in sd.symbols and name not in sd.arrays and _is_fp(stype):
                    found.setdefault(name, []).append(stype)
        for name, stypes in found.items():
            # Several assignments may infer different floats; keep the widest.
            sd.add_symbol(name, max(stypes, key=lambda t: t.bytes))


# Whether *dtype* is strictly wider than double under *rules* (e.g. MPFR).
def _widens_double(
    dtype: dace.dtypes.typeclass, rules: dict[frozenset[dace.dtypes.typeclass], dace.dtypes.typeclass]
) -> bool:
    if _types_equal(dtype, dace.float64):
        return False
    return _types_equal(_promote(dace.float64, dtype, rules), dtype)


# ids of the Python tasklets whose code contains a float literal.
def _tasklets_with_literals(sdfgs: list[dace.SDFG]) -> set[int]:
    return {
        id(node)
        for node in _python_tasklets(sdfgs)
        if _has_float_literal(ast.parse(node.code.as_string))
    }


# Whether *node* fills its output with a constant.
def _is_constant_fill(state: SDFGState, node: nodes.Node) -> bool:
    return isinstance(node, FillLibraryNode) and state.in_degree(node) == 0


# The float symbols a Python tasklet reads
def _tasklet_symbols(sd: dace.SDFG, node: nodes.Node) -> set[str]:
    if not _is_python_tasklet(node):
        return set()
    names = {
        n.id
        for n in ast.walk(ast.parse(node.code.as_string))
        if isinstance(n, ast.Name)
    }
    names -= set(node.in_connectors) | set(node.out_connectors)
    return {n for n in names if _is_fp(sd.symbols.get(n))}


# The float symbols of the root's interface (its free symbols).
def _interface_fp_symbols(sdfg: dace.SDFG) -> list[str]:
    return sorted(
        name for name in map(str, sdfg.free_symbols) if _is_fp(sdfg.symbols.get(name))
    )


# Constants of the computation passed in by the caller.
def _constant_scalars(sdfg: dace.SDFG) -> list[str]:
    reads, writes = sdfg.read_and_write_sets()
    used = set(reads)
    for e in sdfg.all_interstate_edges():
        used |= set(map(str, e.data.free_symbols))
    return sorted(
        name
        for name, desc in sdfg.arrays.items()
        if isinstance(desc, dace.data.Scalar)
        and not desc.transient
        and _is_fp(desc.dtype)
        and name in used
        and name not in writes
    )


def _set_symbol_type(sdfg: dace.SDFG, name: str, dtype: dace.dtypes.typeclass) -> None:
    """Retype the declared symbol ``name`` of ``sdfg``."""
    # shortcut: spcl's dace keeps symbols in a plain dictionary until the symbol registry (spcl/dace#2673) lands
    # there; then only ``symbol_repo.set_type`` stays and this branch goes.
    if flavour.EXTENDED:
        sdfg.symbol_repo.set_type(name, dtype)
    else:
        sdfg.symbols[name] = dtype


# Gives every float interface symbol of the root a copy of *dtype*, assigned on
# entry, and makes the body read the copy; the signature keeps the original.
# Returns the names of the copies.
def _lower_interface_symbols(sdfg: dace.SDFG, dtype: dace.dtypes.typeclass) -> set[str]:
    repl = {
        name: sdfg.find_new_symbol(f"{name}_{dtype.to_string()}")
        for name in _interface_fp_symbols(sdfg)
    }
    if not repl:
        return set()
    original = {name: sdfg.symbols[name] for name in repl}
    sdfg.replace_dict(repl)
    for name, new in repl.items():
        # replace_dict renames the declaration too (DaCe extended's registry); retype it there.
        if new in sdfg.symbols:
            _set_symbol_type(sdfg, new, dtype)
        else:
            sdfg.add_symbol(new, dtype)
        sdfg.add_symbol(name, original[name])
    add_entry_state(sdfg, "lower_interface_symbols", {new: name for name, new in repl.items()})
    return set(repl.values())


# *expr* converted to *dtype* in one rounding.
def _converted(expr: str, dtype: dace.dtypes.typeclass) -> str:
    value = f"{round_to_half.__name__}({expr})" if dtype == dace.float16 else expr
    return f"{dtype.to_string()}({value})"


# Casts every float assignment of another type to the symbol's declared type:
# constant propagation (e.g. in a later simplify) replaces the symbol by its
# expression and drops the declared type. A half is rounded once, so the header of
# round_to_half goes to every code node: any of them may end up with the expression.
def _cast_symbol_definitions(sdfgs: list[dace.SDFG]) -> None:
    native = (dace.float16, dace.float32, dace.float64)
    rounds = False
    for sd in sdfgs:
        for e in sd.all_interstate_edges():
            if not e.data.assignments:
                continue
            inferred = e.data.new_symbols(sd, sd.symbols)
            assignments = dict(e.data.assignments)
            for name, expr in assignments.items():
                declared = sd.symbols.get(name)
                if declared not in native or _types_equal(inferred.get(name), declared):
                    continue
                assignments[name] = _converted(expr, declared)
                rounds |= declared == dace.float16
            e.data.assignments = assignments
        for state in sd.states():
            for node in state.nodes():
                if not isinstance(node, nodes.NestedSDFG):
                    continue
                for name, outer in node.symbol_mapping.items():
                    if node.sdfg.symbols.get(name) != dace.float16:
                        continue
                    if type_inference.infer_expr_type(str(outer), sd.symbols) != dace.float16:
                        node.symbol_mapping[name] = symbolic.pystr_to_symbolic(_converted(str(outer), dace.float16))
                        rounds = True
    for sd in sdfgs if rounds else ():
        for state in sd.states():
            for node in state.nodes():
                if isinstance(node, nodes.CodeNode):
                    node.environments = {*node.environments, nodes.full_class_path(FPArenaSR)}


#: Pseudo-class standing for "a float literal" in the dataflow graph.
_LITERAL: QKey = (0, "__fp_literal__")


# The class of float symbol *name* of *sd*.
def _sym(sd: dace.SDFG, name: str) -> QKey:
    return (id(sd), f"sym:{name}")


# Makes the literal pseudo-class, pinned at the constant type, a producer of every
# class that a literal-bearing tasklet or a constant Fill writes.
def _add_constant_sources(
    sdfgs: list[dace.SDFG],
    uf: UnionFind[QKey],
    literal_tasklets: set[int],
    original_types: dict[QKey, dace.dtypes.typeclass],
    producers: dict[QKey, set[QKey]],
    consumers: dict[QKey, set[QKey]],
) -> None:
    for sd in sdfgs:
        sid = id(sd)
        for state in sd.states():
            for node in state.nodes():
                if id(node) not in literal_tasklets and not _is_constant_fill(
                    state, node
                ):
                    continue
                for name in _data_of(state.out_edges(node)):
                    out = uf[sid, name]
                    if _is_fp(original_types.get(out)):
                        producers[out].add(_LITERAL)
                        consumers[_LITERAL].add(out)


# Adds float symbols to the dataflow graph: a symbol gets the type of what it is
# defined from, and passes it on to the tasklets that read it.
def _add_symbol_classes(
    sdfgs: list[dace.SDFG],
    uf: UnionFind[QKey],
    members: dict[QKey, list[tuple[dace.SDFG, str]]],
    original_types: dict[QKey, dace.dtypes.typeclass],
    producers: dict[QKey, set[QKey]],
    consumers: dict[QKey, set[QKey]],
    literal: bool,
) -> None:
    def link(src: QKey, dst: QKey) -> None:
        producers[dst].add(src)
        consumers[src].add(dst)

    def link_definition(sd: dace.SDFG, expr: str, dst: QKey) -> None:
        for ref in _expr_names(expr):
            if _is_fp(sd.symbols.get(ref)):
                link(_sym(sd, ref), dst)
            elif ref in sd.arrays and _is_fp(sd.arrays[ref].dtype):
                link(uf[id(sd), ref], dst)
        if literal and _defines_literal(expr):
            link(_LITERAL, dst)

    for sd in sdfgs:
        for name, stype in sd.symbols.items():
            if _is_fp(stype):
                members[_sym(sd, name)] = []
                original_types[_sym(sd, name)] = stype

    for sd in sdfgs:
        sid = id(sd)
        for e in sd.all_interstate_edges():
            for name, expr in e.data.assignments.items():
                if _is_fp(sd.symbols.get(name)):
                    link_definition(sd, expr, _sym(sd, name))
        for state in sd.states():
            for node in state.nodes():
                if isinstance(node, nodes.NestedSDFG):
                    inner = node.sdfg
                    for name, outer in node.symbol_mapping.items():
                        if _is_fp(inner.symbols.get(name)):
                            link_definition(sd, str(outer), _sym(inner, name))
                for name in _tasklet_symbols(sd, node):
                    for written in _data_of(state.out_edges(node)):
                        if _is_fp(original_types.get(uf[sid, written])):
                            link(_sym(sd, name), uf[sid, written])


# The StorageOnly type inside *dtype* (itself or behind pointers), if any.
def find_storage_only(dtype: Any) -> StorageOnly | None:
    while isinstance(dtype, dace.dtypes.pointer):
        dtype = dtype.base_type
    return dtype if isinstance(dtype, StorageOnly) else None


# Rejects an SDFG that still holds a storage-only type: it would fail late in C++
# codegen or compute at the storage type.
def check_no_storage_only_left(sdfgs: list[dace.SDFG]) -> None:
    def check(where: str, *dtypes: Any) -> None:
        for dtype in dtypes:
            leftover = find_storage_only(dtype)
            if leftover is not None:
                raise ValueError(
                    f"storage_only: storage-only type {leftover} survived lowering in "
                    f"{where}; the SDFG must only hold its base type"
                )

    for sd in sdfgs:
        level = f"of SDFG {sd.name!r}"
        for name, desc in sd.arrays.items():
            check(f"descriptor {name!r} {level}", desc.dtype)
        for name, (desc, _value) in sd.constants_prop.items():
            check(f"constant {name!r} {level}", desc, desc.dtype)
        for name, stype in sd.symbols.items():
            check(f"symbol {name!r} {level}", stype)
        for state in sd.states():
            for node in state.nodes():
                where = f"of {node.label!r} in state {state.label!r} {level}"
                for conn, ctype in node.in_connectors.items():
                    check(f"in connector {conn!r} {where}", ctype)
                for conn, ctype in node.out_connectors.items():
                    check(f"out connector {conn!r} {where}", ctype)


# Preserves the external interface of *sdfg*: each non-transient array in
# *changed_interface* is renamed to an internal transient, and copy maps convert
# it to and from an original-typed argument at the boundaries.
def wrap_interface(
    sdfg: dace.SDFG,
    changed_interface: set[str],
    original_nontransients: dict[str, dace.dtypes.typeclass],
) -> None:
    repl_dict = {
        name: f"fp_casted_{name}_{sdfg.arrays[name].dtype.to_string()}"
        for name in changed_interface
    }

    # Snapshot read/write sets before renaming so orig_name is still meaningful.
    _, sdfg_outputs = sdfg.read_and_write_sets()
    sdfg.replace_dict(repl_dict)

    for orig_name, casted_name in repl_dict.items():
        casted_desc = sdfg.arrays[casted_name]
        casted_desc.transient = True
        orig_desc = casted_desc.clone()
        orig_desc.transient = False
        orig_desc.dtype = original_nontransients[orig_name]
        # spcl's dace keeps a renamed scalar's old descriptor; drop it.
        if orig_name in sdfg.arrays:
            sdfg.remove_data(orig_name, validate=False)
        sdfg.add_datadesc(name=orig_name, datadesc=orig_desc)

    outputs = [name for name in repl_dict if name in sdfg_outputs]
    for copy_out_state in add_exit_states(sdfg, "copy_out") if outputs else ():
        _add_fusion_barrier(copy_out_state)
        for name in outputs:
            _add_interface_copy(copy_out_state, sdfg, repl_dict[name], name)

    # Copy in every renamed array -- even pure outputs may be overwritten only partially.
    copy_in_state = add_entry_state(sdfg, "copy_in")
    _add_fusion_barrier(copy_in_state)
    for orig_name, casted_name in repl_dict.items():
        _add_interface_copy(copy_in_state, sdfg, orig_name, casted_name)


def change_and_propagate_fp_types(
    sdfg: dace.SDFG,
    initial_types: dict[str, dace.dtypes.typeclass],
    promotion_rules: dict[frozenset[dace.dtypes.typeclass], dace.dtypes.typeclass]
    | None = None,
    constant_type: dace.dtypes.typeclass | None = None,
    report: bool = False,
    preserve_interface: bool = True,
    storage_only: bool = False,
) -> None:
    """Retarget the floating-point types of ``sdfg``: pin ``initial_types`` (top-level array name ->
    type), propagate them through the dataflow under ``promotion_rules`` and insert the casts the result
    needs.

    With ``preserve_interface`` (the default) a non-transient array of the root SDFG whose type changed
    keeps its type for the caller: the program works on a transient ``fp_casted_<name>_<type>`` copied
    in at the start and out at the end. Without it the argument itself takes the new type, and the
    caller passes (and reads back) data of that type.

    With ``storage_only`` only the pinned containers change type: nothing propagates, and every
    tasklet computes at the join of the types its inputs had before the pass. A value stored in a
    pinned container is converted on store and widened back on load, e.g. pinning the fp64 inputs to
    fp16 keeps every operation in fp64 and only rounds the stored data. Pin an array with
    ``storage_only(<type>)`` to keep its type out of the compute type of the uses that read it.

    ``constant_type`` types the float literals of Python tasklets. A plain type is strong: it joins
    each operation's type, so ``constant_type=dace.float64`` widens ``0.5 * a`` to fp64. ``weak(<type>)``
    makes the literals weak: each takes the type of its operation, or ``<type>`` when the operation
    has no float operand.
    """
    rules = DEFAULT_PROMOTION_RULES if promotion_rules is None else promotion_rules

    if isinstance(constant_type, (StorageFloat, StorageOnly)):
        raise ValueError(
            f"constant_type {constant_type} is a storage-only type; constants must compute"
        )
    if isinstance(constant_type, Weak) and not _is_fp(constant_type.base):
        raise ValueError(f"constant_type {constant_type} is not a floating-point type")
    # Weak literals are typed per operation in _homogenize_tasklet_dtypes; they
    # pin nothing and take no part in inference.
    strong_constant = None if isinstance(constant_type, Weak) else constant_type

    sdfgs = _collect_sdfgs(sdfg)

    if not storage_only:
        for sd in sdfgs:
            for name, desc in sd.arrays.items():
                if isinstance(desc.dtype, StorageOnly):
                    raise ValueError(
                        f"Array {name!r} in SDFG {sd.name!r} has storage-only type "
                        f"{desc.dtype}; pass storage_only=True"
                    )

    _declare_interstate_symbols(sdfgs)

    # Optionally give the constants of the computation a fixed precision.
    initial_types = dict(initial_types)
    literal_tasklets: set[int] = set()
    widens = strong_constant is not None and _widens_double(strong_constant, rules)
    constant_symbols: set[str] = set()
    if isinstance(constant_type, Weak):
        literal_tasklets = _tasklets_with_literals(sdfgs)
    if strong_constant is not None:
        if not widens:
            constant_symbols = _lower_interface_symbols(sdfg, strong_constant)
            for name in _constant_scalars(sdfg):
                initial_types.setdefault(name, strong_constant)
        for tasklet in _python_tasklets(sdfgs):
            _transform_body(tasklet, _FloatConstantCaster(strong_constant.to_string()))
        literal_tasklets = _tasklets_with_literals(sdfgs)
        for sd in sdfgs:
            for desc, _value in sd.constants_prop.values():
                if _is_fp(desc.dtype):
                    desc.dtype = strong_constant

    # Unify the two sides of every NestedSDFG boundary, views and MPI message
    # buffers, then resolve classes.
    uf = _unify_nested_boundaries(sdfgs)
    _unify_views(sdfgs, uf)
    _unify_message_buffers(sdfgs, uf)
    members, original_types = _class_types(sdfgs, uf)

    # Resolve pins (top-level array names) to classes.
    pins: dict[QKey, dace.dtypes.typeclass] = {}
    for name, dtype in initial_types.items():
        if name not in sdfg.arrays:
            raise ValueError(
                f"Pinned array {name!r} not found in the top-level SDFG "
                f"{sdfg.name!r} (nested-only arrays cannot be pinned directly)"
            )
        if not _is_fp(sdfg.arrays[name].dtype):
            raise ValueError(f"Pinned array {name!r} is not a floating-point array")
        if not _is_fp(dtype):
            raise ValueError(
                f"Pinned type {dtype} for array {name!r} is not a floating-point type"
            )
        if isinstance(dtype, (StorageFloat, StorageOnly)) and not storage_only:
            raise ValueError(
                f"Pinned type {dtype} for array {name!r} is a storage-only type; "
                "pass storage_only=True"
            )
        rep = uf[id(sdfg), name]
        if rep in pins and not _types_equal(pins[rep], dtype):
            raise ValueError(
                f"Conflicting pins for arrays sharing a NestedSDFG boundary "
                f"(class of {name!r}): {pins[rep]} vs {dtype}"
            )
        pins[rep] = dtype

    original_nontransients: dict[str, dace.dtypes.typeclass] = {
        name: desc.dtype.base if isinstance(desc.dtype, StorageOnly) else desc.dtype
        for name, desc in sdfg.arrays.items()
        if not desc.transient
    }

    # Build the array-level dataflow graph and solve the precision fixed point.
    producers, consumers = _build_dataflow(sdfgs, uf)
    if strong_constant is not None:
        members[_LITERAL] = []
        original_types[_LITERAL] = strong_constant
        pins[_LITERAL] = strong_constant
        _add_constant_sources(
            sdfgs, uf, literal_tasklets, original_types, producers, consumers
        )
    _add_symbol_classes(
        sdfgs,
        uf,
        members,
        original_types,
        producers,
        consumers,
        literal=strong_constant is not None,
    )
    # Symbols with a fixed type: the interface (the caller passes it) and its
    # copies at the constant type keep their declared type; with a constant type
    # wider than double (a reference) every other float symbol takes it.
    fixed = set(map(str, sdfg.free_symbols)) | constant_symbols
    for sd in sdfgs:
        for name, stype in sd.symbols.items():
            if not _is_fp(stype):
                continue
            if sd is sdfg and name in fixed:
                pins[_sym(sd, name)] = stype
            elif widens:
                pins[_sym(sd, name)] = strong_constant

    storage_only_classes: set[QKey] = set()
    if storage_only:
        inferred = {}
        for rep in members:
            dtype = pins.get(rep, original_types[rep])
            if isinstance(dtype, StorageOnly):
                storage_only_classes.add(rep)
                dtype = dtype.base
            inferred[rep] = dtype
    else:
        inferred = _infer_types(
            members,
            producers,
            consumers,
            pins,
            original_types,
            rules,
        )

    # Containers of storage-only classes, per SDFG level: they never join into a
    # use's compute type.
    storage_only_names: dict[int, set[str]] = {
        id(sd): {name for name in sd.arrays if uf[id(sd), name] in storage_only_classes}
        for sd in sdfgs
    }

    # Optional report, with level-qualified names (the root level stays unqualified).
    if report:
        report_orig: dict[str, dace.dtypes.typeclass] = {}
        report_final: dict[str, dace.dtypes.typeclass] = {}
        for i, sd in enumerate(sdfgs):
            prefix = "" if i == 0 else f"{sd.name}@{i}/"
            for name, desc in sd.arrays.items():
                report_orig[prefix + name] = desc.dtype
                report_final[prefix + name] = inferred[uf[id(sd), name]]
            for name, stype in sd.symbols.items():
                if _is_fp(stype):
                    report_orig[f"{prefix}sym:{name}"] = stype
                    report_final[f"{prefix}sym:{name}"] = inferred[_sym(sd, name)]
        _print_type_report(report_orig, report_final)

    for sd in sdfgs:
        for name, stype in list(sd.symbols.items()):
            if _is_fp(stype):
                _set_symbol_type(sd, name, inferred[_sym(sd, name)])
    _cast_symbol_definitions(sdfgs)

    for sd in sdfgs:
        level_inferred = {name: inferred[uf[id(sd), name]] for name in sd.arrays}
        level_original = {name: desc.dtype for name, desc in sd.arrays.items()}
        for name, dtype in level_inferred.items():
            sd.arrays[name].dtype = dtype

        _apply_connector_types(sd, level_inferred)
        retyped = {
            name
            for name, dtype in level_inferred.items()
            if not _types_equal(dtype, level_original[name])
        }
        if storage_only:
            _accumulate_at_compute_type(sd, retyped, level_original)
            _check_storage_only(sd, retyped)
            _cast_control_flow_reads(sd, retyped, level_original)

        # Give every conversion a node of its own: first the ones a tasklet body
        # would otherwise hide, then those on edges between differently-typed
        # containers.
        _homogenize_tasklet_dtypes(
            sd,
            rules,
            literal_tasklets,
            constant_type,
            level_original if storage_only else None,
            retyped if storage_only else frozenset(),
            storage_only_names[id(sd)] if storage_only else frozenset(),
        )
        _insert_edge_casts(sd)
        _cast_half_operands(sd)
        _round_half_stores(sd)

    changed_interface = {
        name
        for name, orig_dtype in original_nontransients.items()
        if sdfg.arrays[name].dtype != orig_dtype
    }
    if changed_interface and preserve_interface:
        wrap_interface(sdfg, changed_interface, original_nontransients)

    check_no_storage_only_left(sdfgs)
