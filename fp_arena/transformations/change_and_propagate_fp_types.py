# Copyright 2026 ETH Zurich and the FP-Arena authors. All rights reserved.
from __future__ import annotations

import ast
import copy
from collections import defaultdict, deque
from collections.abc import Callable, Iterable, Iterator
from collections.abc import Set as AbstractSet
from typing import Any, ClassVar

import dace
import dace.library
from dace import subsets
from dace.libraries.comm import nodes as comm
from dace.libraries.standard.nodes import FillLibraryNode
from dace.properties import CodeBlock
from dace.sdfg import nodes, type_inference
from dace.sdfg import utils as sdfg_utils
from dace.sdfg.graph import MultiConnectorEdge
from dace.sdfg.state import (
    AbstractControlFlowRegion,
    ConditionalBlock,
    LoopRegion,
    SDFGState,
)
from dace.transformation.transformation import ExpandTransformation
from networkx.utils import UnionFind
from tqdm.auto import tqdm

from fp_arena.dtypes import (
    StorageFloat,
    StorageOnly,
    Weak,
    float16sr,
    float32sr,
    float64sr,
    mpfr,
)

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


# Returns the promoted type of *t1* and *t2* according to *rules*.
def _promote(
    t1: dace.dtypes.typeclass | None,
    t2: dace.dtypes.typeclass | None,
    rules: dict[frozenset[dace.dtypes.typeclass], dace.dtypes.typeclass],
) -> dace.dtypes.typeclass | None:
    if t1 is None:
        return t2
    if t2 is None:
        return t1
    # A storage float never computes: it takes part in a join as the native type
    # it decodes to. The rule is general (code, not a table entry), so it also
    # holds for user-supplied rules.
    if isinstance(t1, StorageFloat):
        t1 = t1.compute_typeclass
    if isinstance(t2, StorageFloat):
        t2 = t2.compute_typeclass
    # A storage-only type only stores: it is the identity of the join, so the strong
    # side decides; two storage-only types join their bases.
    if isinstance(t1, StorageOnly) or isinstance(t2, StorageOnly):
        if isinstance(t1, StorageOnly) and isinstance(t2, StorageOnly):
            return StorageOnly(_promote(t1.base, t2.base, rules))
        return t2 if isinstance(t1, StorageOnly) else t1
    if t1 == t2:
        return t1
    key = frozenset({t1, t2})
    if key not in rules and (isinstance(t1, mpfr) or isinstance(t2, mpfr)):
        # MPFR is parametric, so the rule is general rather than tabulated: it
        # outranks every native and SR float, and the higher precision wins.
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


# Returns states using topological_sort, visiting nested regions recursively
def _states_in_order(cfg: AbstractControlFlowRegion) -> Iterator[SDFGState]:
    if isinstance(cfg, ConditionalBlock):
        # Its branches are not graph nodes (no edges): visit them in branch order.
        for _, branch in cfg.branches:
            yield from _states_in_order(branch)
        return
    for block in sdfg_utils.dfs_topological_sort(cfg):
        if isinstance(block, SDFGState):
            yield block
        elif isinstance(block, AbstractControlFlowRegion):
            yield from _states_in_order(block)


# All SDFGs in the hierarchy, root first. Rejects the two structures the
# pass cannot handle safely: a nested SDFG object shared by several
# NestedSDFG nodes (one descriptor mutation would silently retype every
# call site) and Reference descriptors (the container they alias is bound at
# runtime by set-reference edges, which this pass does not model).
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


# Union-find over qualified array keys. Merging the two sides of every
# NestedSDFG boundary edge makes "outer array" and "inner connector array"
# a single node in the dataflow graph, so both sides always infer the same
# type.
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
                    if e.dst_conn and e.data is not None and e.data.data is not None:
                        uf.union((sid, e.data.data), (iid, e.dst_conn))
                for e in state.out_edges(node):
                    if e.src_conn and e.data is not None and e.data.data is not None:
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


# Merges the floating-point buffers that MPI messages connect. A message
# carries one type from sender to receiver, so:
# - the buffers of one node that only moves elements (an Alltoall's send and
#   receive buffer) share a class;
# - every point-to-point send and receive buffer of one original type shares a
#   class across the whole program: on any rank, a receive takes the message a
#   peer's send of the same code sent, and which send matches which receive is
#   decided by tags and ranks at run time. A receive buffer has no producer in
#   the dataflow graph, so without this it keeps its original type while the
#   matching send buffer is lowered.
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


# Class membership and per-class original dtype.
#
# Returns:
#   members: class representative -> [(sdfg, name), ...]
#   original: class representative -> the (single) original dtype
# Raises if the members of one class disagree on their original dtype -- the
# input SDFG would already be reinterpreting memory across that boundary or view.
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


# Builds the array-level dataflow graph of the SDFG.
#
# Returns:
#   producers: array -> set of arrays that feed any computation writing it
#   consumers: the reverse map (array -> arrays it feeds into)
def _build_dataflow(
    sdfgs: list[dace.SDFG],
    uf: UnionFind[QKey],
) -> tuple[dict[QKey, set[QKey]], dict[QKey, set[QKey]]]:
    producers: dict[QKey, set[QKey]] = defaultdict(set)
    consumers: dict[QKey, set[QKey]] = defaultdict(set)

    for sd in sdfgs:
        sid = id(sd)
        for state in _states_in_order(sd):
            for node in state.nodes():
                if isinstance(node, (nodes.Tasklet, nodes.LibraryNode)):
                    ins = {
                        uf[sid, e.data.data]
                        for e in state.in_edges(node)
                        if e.data is not None and e.data.data is not None
                    }
                    outs = {
                        uf[sid, e.data.data]
                        for e in state.out_edges(node)
                        if e.data is not None and e.data.data is not None
                    }
                    for out in outs:
                        producers[out].update(ins)
                        for inp in ins:
                            consumers[inp].add(out)

            # Direct AccessNode -> AccessNode copies.
            for e in state.edges():
                if e.data is None or e.data.data is None:
                    continue
                if isinstance(e.src, nodes.AccessNode) and isinstance(
                    e.dst, nodes.AccessNode
                ):
                    src = uf[sid, e.src.data]
                    dst = uf[sid, e.dst.data]
                    if src == dst:  # view edge: one container, no copy
                        continue
                    producers[dst].add(src)
                    consumers[src].add(dst)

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


# Computes a fixed-point precision for every class of arrays.
#
# Each class's type is the join (widest, via *rules*) of its producers' types.
# Classes are classified once up front:
#   - pinned classes (in *initial_types*) are constants;
#   - non-floating-point classes are constants at their original dtype and
#     never contribute to a join (an int/bool input must not widen an fp output);
#   - source classes (no producers) are constants at their original dtype;
#   - classes not reachable from any pinned/source seed can never receive a type
#     from the fixpoint (uninitialized-transient cycles); they keep their
#     original dtype as constants;
#   - all remaining (reachable, derived) classes start at None (bottom) and only
#     ever widen, so demotion propagates correctly and the monotone worklist
#     terminates. A class still None afterwards (fed exclusively by non-fp
#     producers) falls back to its original dtype.
# Returns class representative -> dtype for every class.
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
    pinned: set[QKey] = set()
    for name in members:
        if name in initial_types:
            inferred[name] = initial_types[name]  # pin: constant
            pinned.add(name)
        elif not _is_fp(original_types[name]):
            inferred[name] = original_types[name]  # non-fp: constant
            pinned.add(name)
        elif not producers.get(name):
            inferred[name] = original_types[name]  # source: constant at original
            pinned.add(name)
        elif name not in reachable:
            inferred[name] = original_types[name]  # unreachable cycle: unchanged
            pinned.add(name)
        else:
            inferred[name] = None  # reachable derived: bottom, widened below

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


# Prints a report of each array's original and final (inferred) precision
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


# Writes inferred types onto tasklet/map/library-node connectors.
def _apply_connector_types(
    sdfg: dace.SDFG,
    inferred: dict[str, dace.dtypes.typeclass],
) -> None:
    for state in _states_in_order(sdfg):
        for node in state.nodes():
            if not isinstance(
                node,
                (nodes.Tasklet, nodes.LibraryNode, nodes.EntryNode, nodes.ExitNode),
            ):
                continue
            for e in state.in_edges(node):
                if e.dst_conn is None or e.data is None or e.data.data is None:
                    continue
                if e.dst_conn not in node.in_connectors:
                    continue
                node.in_connectors[e.dst_conn] = _connector_type(
                    node,
                    sdfg.arrays[e.data.data],
                    e.data,
                    inferred[e.data.data],
                    output=False,
                )

            for e in state.out_edges(node):
                if e.src_conn is None or e.data is None or e.data.data is None:
                    continue
                if e.src_conn not in node.out_connectors:
                    continue
                node.out_connectors[e.src_conn] = _connector_type(
                    node,
                    sdfg.arrays[e.data.data],
                    e.data,
                    inferred[e.data.data],
                    output=True,
                )


def _cast_tasklet(
    state: dace.SDFGState,
    name: str,
    in_dtype: dace.dtypes.typeclass,
    out_dtype: dace.dtypes.typeclass,
) -> nodes.Tasklet:
    """A scalar ``_out = out_dtype(_in)`` cast tasklet.

    A storage float converts only to and from ``float``/``double`` directly (its
    decode is explicit, and e.g. ``dace::half`` takes a float parameter); any
    other pairing goes through ``double``, which holds both sides exactly, so
    the value is still rounded once.
    """

    expr = "_in"
    native = (dace.float32, dace.float64)
    storage = isinstance(in_dtype, StorageFloat) or isinstance(out_dtype, StorageFloat)
    if storage and not (in_dtype in native or out_dtype in native):
        expr = f"dace.float64({expr})"
    t = state.add_tasklet(
        name=name,
        inputs={"_in": in_dtype},
        outputs={"_out": out_dtype},
        code=f"_out = dace.{out_dtype.to_string()}({expr})",
        language=dace.Language.Python,
    )
    t.in_connectors["_in"] = in_dtype
    t.out_connectors["_out"] = out_dtype
    return t


# The join of a tasklet's floating-point input types, including the float symbols it reads.
def _input_join(
    state: dace.SDFGState,
    node: nodes.Tasklet,
    sdfg: dace.SDFG,
    rules: dict[frozenset[dace.dtypes.typeclass], dace.dtypes.typeclass],
    compute_types: dict[str, dace.dtypes.typeclass],
    strict: bool = False,
    storage_types: AbstractSet[str] = frozenset(),
) -> dace.dtypes.typeclass | None:
    """With ``strict`` a missing promotion rule raises instead of giving ``None``.

    A container in *storage_types* has a storage-only type: it contributes no compute
    type, so the use computes at the join of the other inputs, or at the join of all
    inputs (the site's original type) when there is no other input. If that fallback
    join is itself storage-only (or empty), the use has no representable compute type and a
    ``ValueError`` is raised rather than computing at the storage type.
    """
    inputs = [
        (e.data.data, compute_types.get(e.data.data, sdfg.arrays[e.data.data].dtype))
        for e in state.in_edges(node)
        if e.dst_conn is not None and e.data is not None and e.data.data is not None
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
        # No storage-only input: nothing determines a compute type (e.g. an integer-only
        # tasklet), so leave the use alone as before.
        return None
    # The use reads storage-only data and nothing strong. Joining the pre-pass
    # originals would only give the StorageOnly back, and unwrapping it to its base
    # would silently compute at the storage type: reject instead.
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


# Whether *node* is an MPI node that only moves elements, all of one
# floating-point type: it then moves the storage type as it is.
def moves_one_fp_type(
    state: dace.SDFGState, node: nodes.Node, sdfg: dace.SDFG
) -> bool:
    if not isinstance(node, MOVING_COMM_NODES):
        return False
    fp = [
        sdfg.arrays[e.data.data].dtype
        for e in state.all_edges(node)
        if e.data.data is not None and _is_fp(sdfg.arrays[e.data.data].dtype)
    ]
    return all(_types_equal(dtype, fp[0]) for dtype in fp)


# Whether a float value crosses one of *node*'s connectors as a pointer: the
# tasklet then reads or writes a whole subset, which a scalar cast cannot mirror.
def _has_bulk_fp_connector(
    state: dace.SDFGState,
    node: nodes.Tasklet,
    sdfg: dace.SDFG,
) -> bool:
    edges = [(e.dst_conn, e, node.in_connectors) for e in state.in_edges(node)]
    edges += [(e.src_conn, e, node.out_connectors) for e in state.out_edges(node)]
    for conn, e, connectors in edges:
        if conn is None or e.data is None or e.data.data is None:
            continue
        if not _is_fp(sdfg.arrays[e.data.data].dtype):
            continue
        if isinstance(connectors.get(conn), dace.dtypes.pointer):
            return True
    return False


# Storage-only retyping leaves a library node or a bulk (pointer) tasklet
# reading a retyped container in place, so it would compute at the storage type.
# A write-conflict resolution into a retyped container would add at the storage
# type. Each one accumulates instead into a transient of the container's
# original type: the state reads the container into it, the writers add into
# it, and it is written back once, so the storage type rounds only the result.
def _accumulate_at_compute_type(
    sdfg: dace.SDFG,
    retyped: set[str],
    original: dict[str, dace.dtypes.typeclass],
) -> None:
    for state in _states_in_order(sdfg):
        for e in list(state.edges()):
            dst = e.dst
            if e.data.wcr is None or not isinstance(dst, nodes.AccessNode):
                continue
            if dst.data not in retyped or e.data.data != dst.data:
                continue
            _accumulate_wcr(sdfg, state, e, original[dst.data])


def _accumulate_wcr(
    sdfg: dace.SDFG,
    state: dace.SDFGState,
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
    desc = sdfg.arrays[name]
    acc, _ = sdfg.add_array(
        f"{name}_acc", desc.shape, dtype, transient=True, find_new_name=True
    )
    for tree_edge in state.memlet_tree(edge):
        tree_edge.data.data = acc
    for leaf in state.memlet_tree(edge).leaves():
        if isinstance(leaf.src, nodes.Tasklet):
            leaf.src.out_connectors[leaf.src_conn] = dtype

    read, acc_in = state.add_read(name), state.add_access(acc)
    state.add_edge(
        read,
        None,
        acc_in,
        None,
        dace.Memlet(data=name, subset=copy.deepcopy(subset), other_subset=copy.deepcopy(subset)),
    )
    first = state.entry_node(edge.src) if isinstance(edge.src, nodes.MapExit) else edge.src
    state.add_edge(acc_in, None, first, None, dace.Memlet())

    acc_out = state.add_access(acc)
    state.add_edge(
        edge.src,
        edge.src_conn,
        acc_out,
        None,
        dace.Memlet(data=acc, subset=copy.deepcopy(subset), wcr=edge.data.wcr),
    )
    state.add_edge(
        acc_out,
        None,
        edge.dst,
        None,
        dace.Memlet(data=acc, subset=copy.deepcopy(subset), other_subset=copy.deepcopy(subset)),
    )
    state.remove_edge(edge)


def _check_storage_only(sdfg: dace.SDFG, retyped: set[str]) -> None:
    for state in _states_in_order(sdfg):
        for node in state.nodes():
            if not isinstance(node, (nodes.Tasklet, nodes.LibraryNode)):
                continue
            if isinstance(node, nodes.Tasklet) and not _has_bulk_fp_connector(
                state, node, sdfg
            ):
                continue
            if moves_one_fp_type(state, node, sdfg):
                continue
            touched = {
                e.data.data for e in state.all_edges(node) if e.data.data is not None
            } & retyped
            if touched:
                raise NotImplementedError(
                    f"storage_only: {node.label!r} reads or writes {sorted(touched)} "
                    "as a whole subset; expand library nodes or split the tasklet first"
                )
        for e in state.edges():
            if e.data is not None and e.data.wcr is not None and e.data.data in retyped:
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
    # Decoding to the original type is only possible when it is a compute type:
    # for a container that was already storage-only there is none, and casting to its
    # base would silently compute at the storage type.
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


# Reads edge *e*'s array, converts it to *dtype*, and feeds that to the tasklet.
def _cast_before(
    state: dace.SDFGState,
    sdfg: dace.SDFG,
    e: MultiConnectorEdge[dace.Memlet],
    dtype: dace.dtypes.typeclass,
) -> None:
    src_name = e.data.data
    tmp_name, _ = sdfg.add_scalar(
        f"{src_name}_at_{dtype.to_string()}", dtype, transient=True, find_new_name=True
    )
    cast = _cast_tasklet(
        state, f"cast_{src_name}_to_{tmp_name}", sdfg.arrays[src_name].dtype, dtype
    )
    tmp = state.add_access(tmp_name)
    state.remove_edge(e)
    e.dst.in_connectors[e.dst_conn] = dtype
    state.add_edge(e.src, e.src_conn, cast, "_in", dace.Memlet.from_memlet(e.data))
    state.add_edge(cast, "_out", tmp, None, dace.Memlet(data=tmp_name))
    state.add_edge(tmp, None, e.dst, e.dst_conn, dace.Memlet(data=tmp_name))


# Takes the tasklet's result at *dtype* and converts it into edge *e*'s array.
def _cast_after(
    state: dace.SDFGState,
    sdfg: dace.SDFG,
    e: MultiConnectorEdge[dace.Memlet],
    dtype: dace.dtypes.typeclass,
) -> None:
    dst_name = e.data.data
    tmp_name, _ = sdfg.add_scalar(
        f"{dst_name}_at_{dtype.to_string()}", dtype, transient=True, find_new_name=True
    )
    cast = _cast_tasklet(
        state, f"cast_{tmp_name}_to_{dst_name}", dtype, sdfg.arrays[dst_name].dtype
    )
    tmp = state.add_access(tmp_name)
    state.remove_edge(e)
    e.src.out_connectors[e.src_conn] = dtype
    state.add_edge(e.src, e.src_conn, tmp, None, dace.Memlet(data=tmp_name))
    state.add_edge(tmp, None, cast, "_in", dace.Memlet(data=tmp_name))
    state.add_edge(cast, "_out", e.dst, e.dst_conn, dace.Memlet.from_memlet(e.data))


# Gives every conversion hidden inside a tasklet a node of its own: a tasklet
# reads and writes exactly one floating-point dtype -- the join of the types it
# reads (taken from *compute_types* where given) -- and each conversion to or
# from it lives in a cast tasklet.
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
    for state in _states_in_order(sdfg):
        for node in list(state.nodes()):
            if not isinstance(node, nodes.Tasklet):
                continue
            touched = {
                e.data.data for e in state.all_edges(node) if e.data.data is not None
            } & (set(retyped) | set(storage_types))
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
                _cast_tasklet_literals(node, constant_type.base if join is None else join)
            elif join is not None and id(node) in constant_tasklets:
                # The tasklet's literals take part in the operation at the
                # constant type too (see _add_constant_sources).
                join = _promote(join, constant_type, rules)
            if join is None or _has_bulk_fp_connector(state, node, sdfg):
                continue
            for e in list(state.in_edges(node)):
                if e.dst_conn is None or e.data is None or e.data.data is None:
                    continue
                dtype = sdfg.arrays[e.data.data].dtype
                if _is_fp(dtype) and not _types_equal(dtype, join):
                    _cast_before(state, sdfg, e, join)
            for e in list(state.out_edges(node)):
                if e.src_conn is None or e.data is None or e.data.data is None:
                    continue
                dtype = sdfg.arrays[e.data.data].dtype
                if _is_fp(dtype) and not _types_equal(dtype, join):
                    _cast_after(state, sdfg, e, join)


# Inserts a cast wherever an edge connects two differently-typed containers:
# map-boundary copies (AccessNode <-> MapExit/MapEntry) get a scalar cast
# tasklet spliced into the enclosing map's iteration; direct
# AccessNode -> AccessNode copies get an elementwise cast map over the
# copied subset.
def _insert_edge_casts(sdfg: dace.SDFG) -> None:
    for state in sdfg.states():
        for i, e in enumerate(list(state.edges())):
            if e.data is None or e.data.data is None:
                continue
            mem = e.data.data
            mem_dtype = sdfg.arrays[mem].dtype

            # Write: AccessNode X -> MapExit, memlet writes a different array.
            if isinstance(e.src, nodes.AccessNode) and isinstance(e.dst, nodes.MapExit):
                x = e.src.data
                if mem == x or sdfg.arrays[x].dtype == mem_dtype:
                    continue
                t = _cast_tasklet(
                    state, f"cast_{x}_to_{mem}_{i}", sdfg.arrays[x].dtype, mem_dtype
                )
                read = (
                    dace.Memlet(data=x, subset=e.data.other_subset)
                    if e.data.other_subset is not None
                    else dace.Memlet(data=x)
                )
                write = dace.Memlet(data=mem, subset=e.data.subset)
                state.remove_edge(e)
                state.add_edge(e.src, None, t, "_in", read)
                state.add_edge(t, "_out", e.dst, e.dst_conn, write)

            # Read: MapEntry -> AccessNode X, memlet reads a different array.
            elif isinstance(e.src, nodes.MapEntry) and isinstance(
                e.dst, nodes.AccessNode
            ):
                x = e.dst.data
                if mem == x or sdfg.arrays[x].dtype == mem_dtype:
                    continue
                t = _cast_tasklet(
                    state, f"cast_{mem}_to_{x}_{i}", mem_dtype, sdfg.arrays[x].dtype
                )
                read = dace.Memlet(data=mem, subset=e.data.subset)
                write = (
                    dace.Memlet(data=x, subset=e.data.other_subset)
                    if e.data.other_subset is not None
                    else dace.Memlet(data=x)
                )
                state.remove_edge(e)
                state.add_edge(e.src, e.src_conn, t, "_in", read)
                state.add_edge(t, "_out", e.dst, None, write)

            # Direct copy: AccessNode -> AccessNode.
            elif isinstance(e.src, nodes.AccessNode) and isinstance(
                e.dst, nodes.AccessNode
            ):
                src_name, dst_name = e.src.data, e.dst.data
                src_desc, dst_desc = sdfg.arrays[src_name], sdfg.arrays[dst_name]
                if src_desc.dtype == dst_desc.dtype:
                    continue
                if e.data.wcr is not None:
                    raise NotImplementedError(
                        f"WCR copy between differently-typed containers "
                        f"{src_name!r} -> {dst_name!r} is not supported"
                    )

                if mem == src_name:
                    src_subset, dst_subset = e.data.subset, e.data.other_subset
                elif mem == dst_name:
                    src_subset, dst_subset = e.data.other_subset, e.data.subset
                else:
                    continue  # not a plain copy of these two containers
                if src_subset is None:
                    src_subset = subsets.Range.from_array(src_desc)
                if dst_subset is None:
                    dst_subset = subsets.Range.from_array(dst_desc)

                src_nd = [(d, sz) for d, sz in enumerate(src_subset.size()) if sz != 1]
                dst_nd = [(d, sz) for d, sz in enumerate(dst_subset.size()) if sz != 1]
                if len(src_nd) != len(dst_nd) or any(
                    s1 != s2 for (_, s1), (_, s2) in zip(src_nd, dst_nd)
                ):
                    raise NotImplementedError(
                        f"Reshaping copy between differently-typed containers "
                        f"{src_name}[{src_subset}] -> {dst_name}[{dst_subset}] is "
                        "not supported"
                    )

                t = _cast_tasklet(
                    state,
                    f"cast_copy_{src_name}_to_{dst_name}_{i}",
                    src_desc.dtype,
                    dst_desc.dtype,
                )
                map_ranges = {f"_i{k}": f"0:{sz}" for k, (_, sz) in enumerate(src_nd)}
                if not map_ranges:  # single-element copy
                    map_ranges = {"_i0": "0:1"}
                map_entry, map_exit = state.add_map(
                    name=f"cast_copy_map_{src_name}_to_{dst_name}_{i}",
                    ndrange=map_ranges,
                )
                map_entry.add_in_connector(f"IN_{src_name}")
                map_entry.add_out_connector(f"OUT_{src_name}")
                map_exit.add_in_connector(f"IN_{dst_name}")
                map_exit.add_out_connector(f"OUT_{dst_name}")

                def _elem_idx(
                    subset: subsets.Range, nondegenerate: list[tuple[int, Any]]
                ) -> str:
                    param_of = {d: f"_i{k}" for k, (d, _) in enumerate(nondegenerate)}
                    return ", ".join(
                        f"({rb}) + ({rs})*{param_of[d]}" if d in param_of else f"{rb}"
                        for d, (rb, _, rs) in enumerate(subset)
                    )

                src_idx = _elem_idx(src_subset, src_nd)
                dst_idx = _elem_idx(dst_subset, dst_nd)

                state.remove_edge(e)
                state.add_edge(
                    e.src,
                    e.src_conn,
                    map_entry,
                    f"IN_{src_name}",
                    dace.Memlet(data=src_name, subset=src_subset),
                )
                state.add_edge(
                    map_entry,
                    f"OUT_{src_name}",
                    t,
                    "_in",
                    dace.Memlet(expr=f"{src_name}[{src_idx}]"),
                )
                state.add_edge(
                    t,
                    "_out",
                    map_exit,
                    f"IN_{dst_name}",
                    dace.Memlet(expr=f"{dst_name}[{dst_idx}]"),
                )
                state.add_edge(
                    map_exit,
                    f"OUT_{dst_name}",
                    e.dst,
                    e.dst_conn,
                    dace.Memlet(data=dst_name, subset=dst_subset),
                )


# Adds a map that copies and casts *src_name* to *dst_name*
def _add_copy_map(
    state: dace.SDFGState,
    src_name: str,
    src_arr: dace.data.Data,
    dst_name: str,
    dst_arr: dace.data.Data,
) -> None:

    if src_arr.shape != dst_arr.shape:
        raise ValueError(
            f"Shape mismatch in _add_copy_map: "
            f"{src_name}{src_arr.shape} vs {dst_name}{dst_arr.shape}"
        )

    tasklet = _cast_tasklet(
        state, f"cast_{src_name}_to_{dst_name}", src_arr.dtype, dst_arr.dtype
    )

    if isinstance(src_arr, dace.data.Array):
        if not isinstance(dst_arr, dace.data.Array):
            raise TypeError(
                f"_add_copy_map: src '{src_name}' is an Array but dst '{dst_name}' is "
                f"{type(dst_arr).__name__}"
            )
        map_ranges = {f"_i{d}": f"0:{s}" for d, s in enumerate(src_arr.shape)}
        idx = ", ".join(map_ranges)

        map_entry, map_exit = state.add_map(
            name=f"cast_map_{src_name}_to_{dst_name}",
            ndrange=map_ranges,
        )
        map_entry.add_in_connector(f"IN_{src_name}")
        map_entry.add_out_connector(f"OUT_{src_name}")
        map_exit.add_in_connector(f"IN_{dst_name}")
        map_exit.add_out_connector(f"OUT_{dst_name}")

        src_an = state.add_access(src_name)
        dst_an = state.add_access(dst_name)
        state.add_edge(
            src_an,
            None,
            map_entry,
            f"IN_{src_name}",
            dace.memlet.Memlet.from_array(src_name, src_arr),
        )
        state.add_edge(
            map_entry,
            f"OUT_{src_name}",
            tasklet,
            "_in",
            dace.Memlet(expr=f"{src_name}[{idx}]"),
        )
        state.add_edge(
            tasklet,
            "_out",
            map_exit,
            f"IN_{dst_name}",
            dace.Memlet(expr=f"{dst_name}[{idx}]"),
        )
        state.add_edge(
            map_exit,
            f"OUT_{dst_name}",
            dst_an,
            None,
            dace.memlet.Memlet.from_array(dst_name, dst_arr),
        )

    else:
        if not isinstance(src_arr, dace.data.Scalar):
            raise TypeError(
                f"_add_copy_map: unsupported src descriptor type "
                f"{type(src_arr).__name__} for '{src_name}'"
            )
        if not isinstance(dst_arr, dace.data.Scalar):
            raise TypeError(
                f"_add_copy_map: unsupported dst descriptor type "
                f"{type(dst_arr).__name__} for '{dst_name}'"
            )
        src_an = state.add_access(src_name)
        dst_an = state.add_access(dst_name)
        state.add_edge(src_an, None, tasklet, "_in", dace.Memlet(expr=src_name))
        state.add_edge(tasklet, "_out", dst_an, None, dace.Memlet(expr=dst_name))


@dace.library.expansion
class _ExpandFusionBarrier(ExpandTransformation):
    environments: ClassVar[list[str]] = []

    @staticmethod
    def expansion(
        node: nodes.LibraryNode,
        parent_state: dace.SDFGState,
        parent_sdfg: dace.SDFG,
        **kwargs: Any,
    ) -> nodes.Tasklet:
        return nodes.Tasklet(
            node.name,
            set(),
            set(),
            "// Fusion barrier",
            language=dace.Language.CPP,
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
def _add_fusion_barrier(state: dace.SDFGState) -> None:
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
        return _dace_cast(node, self._typename)


# Casts the float literals in the body of *node*, if a Python tasklet, to *dtype*.
def _cast_tasklet_literals(node: nodes.Node, dtype: dace.dtypes.typeclass) -> None:
    if not (isinstance(node, nodes.Tasklet) and node.language == dace.Language.Python):
        return
    caster = _FloatConstantCaster(dtype.to_string())
    tree = ast.fix_missing_locations(caster.visit(ast.parse(node.code.as_string)))
    node.code = CodeBlock(ast.unparse(tree), dace.Language.Python)


# Casts all float literals in Python tasklet bodies to *dtype*.
def _cast_float_constants(sdfgs: list[dace.SDFG], dtype: dace.dtypes.typeclass) -> None:
    for sd in sdfgs:
        for state in sd.states():
            for node in state.nodes():
                _cast_tasklet_literals(node, dtype)


# ``k ? half : double`` is ambiguous in C++ (a half converts to and from every
# built-in, and ``?:`` cannot be overloaded), so both arms of a conditional with
# a half arm and an arm of another type are cast to their common type.
class _HalfTernaryCaster(ast.NodeTransformer):
    def __init__(self, symbols: dict[str, dace.dtypes.typeclass]) -> None:
        self._symbols = symbols

    def visit_IfExp(self, node: ast.IfExp) -> ast.AST:
        self.generic_visit(node)
        arms = (node.body, node.orelse)
        try:
            types = [
                type_inference.infer_expr_type(ast.unparse(a), self._symbols)
                for a in arms
            ]
            if dace.float16 not in types or types[0] == types[1]:
                return node
            common = dace.dtypes.result_type_of(*types).to_string()
        except Exception:
            return node
        node.body, node.orelse = (_dace_cast(a, common) for a in arms)
        return node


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
        try:
            dtype = type_inference.infer_expr_type(ast.unparse(operand), self._symbols)
        except Exception:
            return operand
        return _dace_cast(operand, "float32") if dtype == dace.float16 else operand


def _cast_half_operands(
    sdfg: dace.SDFG,
    needle: str,
    make_caster: Callable[[dict[str, dace.dtypes.typeclass]], ast.NodeTransformer],
) -> None:
    for state in sdfg.states():
        for node in state.nodes():
            if not (
                isinstance(node, nodes.Tasklet)
                and node.language == dace.Language.Python
            ):
                continue
            code = node.code.as_string
            if needle not in code:
                continue
            symbols = {**node.in_connectors, **node.out_connectors}
            try:
                symbols.update(type_inference.infer_types(code, symbols))
            except Exception:
                continue
            tree = ast.fix_missing_locations(
                make_caster(symbols).visit(ast.parse(code))
            )
            node.code = CodeBlock(ast.unparse(tree), dace.Language.Python)


def _cast_mixed_half_ternaries(sdfg: dace.SDFG) -> None:
    _cast_half_operands(sdfg, "if", _HalfTernaryCaster)


def _cast_half_powers(sdfg: dace.SDFG) -> None:
    _cast_half_operands(sdfg, "**", _HalfPowCaster)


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
        if any(
            _is_fp(getattr(d, "dtype", None)) for d, _ in sd.constants_prop.values()
        ):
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
    found: set[int] = set()
    for sd in sdfgs:
        for state in sd.states():
            for node in state.nodes():
                if not (
                    isinstance(node, nodes.Tasklet)
                    and node.language == dace.Language.Python
                ):
                    continue
                if _has_float_literal(ast.parse(node.code.as_string)):
                    found.add(id(node))
    return found


# Whether *node* fills its output with a constant.
def _is_constant_fill(state: dace.SDFGState, node: nodes.Node) -> bool:
    return isinstance(node, FillLibraryNode) and state.in_degree(node) == 0


# The float symbols a Python tasklet reads
def _tasklet_symbols(sd: dace.SDFG, node: nodes.Node) -> set[str]:
    if not (isinstance(node, nodes.Tasklet) and node.language == dace.Language.Python):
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


# Gives every float interface symbol of the root a copy of *dtype*, assigned on
# entry, and makes the body read the copy; the signature keeps the original.
# Returns the names of the copies.
def _set_symbol_type(sdfg: dace.SDFG, name: str, dtype: dace.dtypes.typeclass) -> None:
    """Retype the declared symbol ``name`` of ``sdfg``. DaCe ``extended`` keeps symbols in a registry whose
    ``symbols`` mapping is read-only; older DaCe exposes a plain dictionary."""
    repo = getattr(sdfg, "symbol_repo", None)
    if repo is not None:
        repo.set_type(name, dtype)
    else:
        sdfg.symbols[name] = dtype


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
    sdfg.add_state_before(
        sdfg.start_block,
        label="lower_interface_symbols",
        is_start_block=True,
        assignments={new: name for name, new in repl.items()},
    )
    return set(repl.values())


# Constant propagation (e.g. in a later simplify) replaces a symbol by its
# defining expression, which drops the symbol's declared type: an uncast
# ``x = 0.1`` turns ``a * x`` into a double operation. Wraps every float
# assignment whose expression has another type in a cast to the declared type.
def _cast_symbol_definitions(sdfgs: list[dace.SDFG]) -> None:
    native = (dace.float16, dace.float32, dace.float64)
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
                assignments[name] = f"{declared.to_string()}({expr})"
            e.data.assignments = assignments


#: Pseudo-class standing for "a float literal" in the dataflow graph.
_LITERAL: QKey = (0, "__fp_literal__")


# The class of float symbol *name* of *sd*.
def _sym(sd: dace.SDFG, name: str) -> QKey:
    return (id(sd), f"sym:{name}")


# Adds every class a constant is written into -- by a literal-bearing tasklet
# or a constant Fill -- as a consumer of the literal pseudo-class, which is
# pinned at the constant type. Promotion then gives those classes the constant
# type (a literal alone), or the join with the data it is combined with.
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
                for e in state.out_edges(node):
                    if e.data is not None and e.data.data is not None:
                        out = uf[sid, e.data.data]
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
                    for e in state.out_edges(node):
                        if e.data is None or e.data.data is None:
                            continue
                        out = uf[sid, e.data.data]
                        if _is_fp(original_types.get(out)):
                            link(_sym(sd, name), out)


# The StorageOnly type inside *dtype* (itself or behind pointers), if any.
def find_storage_only(dtype: Any) -> StorageOnly | None:
    while isinstance(dtype, dace.dtypes.pointer):
        dtype = dtype.base_type
    return dtype if isinstance(dtype, StorageOnly) else None


# Final invariant: a storage-only type is storage, never a computation type, so none may
# survive lowering. Every level is checked -- descriptors, constants, symbols and
# node connectors (pointer element types included) -- because a leftover StorageOnly
# would fail late in C++ codegen, or worse, compute at the narrow storage type.
def check_no_storage_only_left(sdfgs: list[dace.SDFG]) -> None:
    def reject(where: str, dtype: dace.dtypes.typeclass) -> None:
        raise ValueError(
            f"storage_only: storage-only type {dtype} survived lowering in {where}; "
            "the SDFG must only hold its base type"
        )

    for sd in sdfgs:
        for name, desc in sd.arrays.items():
            leftover = find_storage_only(desc.dtype)
            if leftover is not None:
                reject(f"descriptor {name!r} of SDFG {sd.name!r}", leftover)
        for name, (desc, _value) in sd.constants_prop.items():
            leftover = find_storage_only(desc) or find_storage_only(desc.dtype)
            if leftover is not None:
                reject(f"constant {name!r} of SDFG {sd.name!r}", leftover)
        for name, stype in sd.symbols.items():
            leftover = find_storage_only(stype)
            if leftover is not None:
                reject(f"symbol {name!r} of SDFG {sd.name!r}", leftover)
        for state in sd.states():
            for node in state.nodes():
                for direction, connectors in (
                    ("in", node.in_connectors),
                    ("out", node.out_connectors),
                ):
                    for conn, ctype in (connectors or {}).items():
                        leftover = find_storage_only(ctype)
                        if leftover is not None:
                            reject(
                                f"{direction} connector {conn!r} of {node.label!r} in "
                                f"state {state.label!r} of SDFG {sd.name!r}",
                                leftover,
                            )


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

    # Reconstruct original-typed descriptors and add them back to the SDFG.
    orig_descs: dict[str, dace.data.Data] = {}
    for orig_name, casted_name in repl_dict.items():
        casted_desc = sdfg.arrays[casted_name]
        casted_desc.transient = True

        orig_desc = casted_desc.clone()
        orig_desc.transient = False
        orig_desc.dtype = original_nontransients[orig_name]
        orig_descs[orig_name] = orig_desc

        # spcl's dace keeps a renamed scalar's old descriptor; drop it.
        if orig_name in sdfg.arrays:
            sdfg.remove_data(orig_name, validate=False)
        sdfg.add_datadesc(name=orig_name, datadesc=orig_desc)

    for sink in sdfg.sink_nodes():
        copy_out_state = None
        for orig_name, casted_name in repl_dict.items():
            if orig_name in sdfg_outputs:
                if copy_out_state is None:
                    copy_out_state = sdfg.add_state_after(
                        state=sink, label=f"copy_out_{sink.label}"
                    )
                    _add_fusion_barrier(copy_out_state)
                _add_copy_map(
                    copy_out_state,
                    casted_name,
                    sdfg.arrays[casted_name],
                    orig_name,
                    orig_descs[orig_name],
                )

    # Copy in every renamed array -- even pure outputs may be overwritten only partially.
    copy_in_state = None
    for orig_name, casted_name in repl_dict.items():
        if copy_in_state is None:
            copy_in_state = sdfg.add_state_before(
                state=sdfg.start_block, label="copy_in"
            )
            _add_fusion_barrier(copy_in_state)
        _add_copy_map(
            copy_in_state,
            orig_name,
            orig_descs[orig_name],
            casted_name,
            sdfg.arrays[casted_name],
        )


# Main entry point to change and propagate fp types through an SDFG.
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

    # Use default promotion rules if none are provided.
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
        _cast_float_constants(sdfgs, strong_constant)
        literal_tasklets = _tasklets_with_literals(sdfgs)
        for sd in sdfgs:
            for desc, _value in sd.constants_prop.values():
                if _is_fp(getattr(desc, "dtype", None)):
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
        # A storage-only pin is storage: the descriptor takes its base type and the class
        # contributes no compute type (handled per use in _homogenize_tasklet_dtypes).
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

    # Apply inferred dtypes to the symbols, arrays and connectors of every level.
    for sd in sdfgs:
        for name, stype in list(sd.symbols.items()):
            if _is_fp(stype):
                _set_symbol_type(sd, name, inferred[_sym(sd, name)])
    _cast_symbol_definitions(sdfgs)

    for sd in sdfgs:
        level_inferred = {name: inferred[uf[id(sd), name]] for name in sd.arrays}
        level_original = {name: desc.dtype for name, desc in sd.arrays.items()}
        for name, dtype in level_inferred.items():
            if sd.arrays[name].dtype != dtype:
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
        _cast_mixed_half_ternaries(sd)
        _cast_half_powers(sd)

    # Preserve the external interface: non-transient arrays of the *root* SDFG
    # that changed type are renamed to an internal transient. Nested levels
    # need no interface preservation: Inner names and connectors are untouched
    # by the root-level rename.
    changed_interface = {
        name
        for name, orig_dtype in original_nontransients.items()
        if sdfg.arrays[name].dtype != orig_dtype
    }
    if changed_interface and preserve_interface:
        wrap_interface(sdfg, changed_interface, original_nontransients)

    check_no_storage_only_left(sdfgs)
