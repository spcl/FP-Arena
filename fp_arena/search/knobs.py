# Copyright 2019-2026 ETH Zurich and the FP-Arena authors. All rights reserved.
"""
Knobs: the decision variables of the selection search.
"""

from __future__ import annotations

from enum import StrEnum

import dace
from pydantic import BaseModel, ConfigDict

from fp_arena.search import registry
from fp_arena.search.config import (
    CONSTANTS_KEY,
    SCALARS_KEY,
    ExperimentConfig,
    PrecisionMap,
)
from fp_arena.search.retarget import (
    apply_precision,
    fresh_sdfg,
    scalar_classes,
)
from fp_arena.storage import StorageFormat
from fp_arena.transformations.change_and_propagate_fp_types import (
    _class_types,
    _collect_sdfgs,
    _constant_scalars,
    _has_control_flow_constants,
    _interface_fp_symbols,
    _is_constant_fill,
    _is_fp,
    _tasklets_with_literals,
    _unify_nested_boundaries,
    _unify_views,
)

#: Bit width of each precision, low precision to high; the cap and ordering.
_BITS = {"fp16": 16, "fp32": 32, "fp64": 64}

#: The default precision ladder, low precision to high.
DEFAULT_LADDER = ("fp16", "fp32", "fp64")


class KnobKind(StrEnum):
    """What a knob pins."""

    SOURCE = "source"
    OVERRIDE = "override"
    CONSTANTS = "constants"
    SCALARS = "scalars"


class Knob(BaseModel):
    """
    One decision variable of the search.

    :param name: the top-level pin name (an array name, :data:`CONSTANTS_KEY` or
        :data:`SCALARS_KEY`).
    :param kind: ``SOURCE`` is a read input, which screening probes. An in-place kernel may also write it.
        ``OVERRIDE`` is an output or intermediate, whose type otherwise follows propagation. ``CONSTANTS`` is
        the program's constants. ``SCALARS`` is every single-element temporary at once.
    :param original: precision key of the class's original dtype.
    :param domain: the precision this knob may take, low precision to high, capped at ``original``
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str
    kind: KnobKind
    original: str
    domain: tuple[str, ...]

    @property
    def highest(self) -> str:
        """The highest precision this knob may take"""
        return self.domain[-1]


class KnobSelection(BaseModel):
    """
    Which knobs are in scope for the search.

    ``include`` and ``exclude`` name single knobs and go before the scopes.
    ``merge_scalars`` makes one knob of the scalar temporaries that ``include``
    does not name. That knob cannot leave a temporary out, so naming one in
    ``exclude`` keeps the others separate.
    """

    model_config = ConfigDict(extra="forbid")

    sources: bool = True
    constants: bool = False
    overrides: bool = False
    merge_scalars: bool = True
    include: frozenset[str] = frozenset()
    exclude: frozenset[str] = frozenset()

    def wants(self, knob: Knob) -> bool:
        if knob.name in self.exclude:
            return False
        if knob.name in self.include:
            return True
        toggle = {
            KnobKind.SOURCE: self.sources,
            KnobKind.OVERRIDE: self.overrides,
            KnobKind.CONSTANTS: self.constants,
            KnobKind.SCALARS: self.overrides,
        }
        return toggle[knob.kind]


def _has_constants(sdfg: dace.SDFG, sdfgs: list[dace.SDFG]) -> bool:
    """Whether the program has constants for the constants knob to lower: float
    literals, constant Fills, read-only float scalar inputs, float interface
    symbols or constants of the control flow."""
    return bool(
        _tasklets_with_literals(sdfgs)
        or _has_control_flow_constants(sdfgs)
        or _constant_scalars(sdfg)
        or _interface_fp_symbols(sdfg)
        or any(
            _is_constant_fill(state, node)
            for sd in sdfgs
            for state in sd.states()
            for node in state.nodes()
        )
    )


def _bits(key: str) -> int:
    """Bit width of a ladder rung: the native floats, or a storage float's total bits."""
    if key in _BITS:
        return _BITS[key]
    if registry.is_storage(key):
        return StorageFormat.parse(key).total_bits
    raise ValueError(f"Precision {key!r} cannot be a ladder rung")


def _domain(original_key: str, ladder: tuple[str, ...]) -> tuple[str, ...]:
    """The ladder rungs at or below ``original_key``; ``(original_key,)`` if it is off-ladder."""
    if original_key not in _BITS:
        return (original_key,)
    return tuple(f for f in ladder if _bits(f) <= _BITS[original_key])


def _used_containers(sdfgs: list[dace.SDFG]) -> set[tuple[int, str]]:
    """``(id(sdfg), name)`` of every container some SDFG accesses or reads as a
    symbol (conditions, interstate edges, symbol mappings)."""
    used: set[tuple[int, str]] = set()
    for sd in sdfgs:
        names = {node.data for state in sd.states() for node in state.data_nodes()}
        symbols: set[str] = set()
        for edge in sd.all_interstate_edges(recursive=True):
            symbols |= set(map(str, edge.data.used_symbols(all_symbols=True)))
        for region in sd.all_control_flow_regions(recursive=True):
            symbols |= set(
                map(str, region.used_symbols(all_symbols=True, with_contents=False))
            )
        for state in sd.states():
            for node in state.nodes():
                if isinstance(node, dace.nodes.NestedSDFG):
                    for value in node.symbol_mapping.values():
                        symbols |= set(
                            map(str, dace.symbolic.free_symbols_and_functions(value))
                        )
        names |= symbols & set(sd.arrays)
        used |= {(id(sd), name) for name in names}
    return used


def find_knobs(
    sdfg: dace.SDFG,
    selection: KnobSelection | None = None,
    ladder: tuple[str, ...] = DEFAULT_LADDER,
) -> list[Knob]:
    """
    Enumerate the search's knobs from ``sdfg``'s propagation structures.

    :param sdfg: the program under test.
    :param selection: restrict to a subset; ``None`` keeps every knob, the scalar
        temporaries merged.
    :param ladder: the precision ladder, low precision to high.
    :returns: the knobs, sorted by name. Classes the program never accesses are skipped.
    """
    if selection is None:
        selection = KnobSelection(constants=True, overrides=True)
    sdfgs = _collect_sdfgs(sdfg)
    uf = _unify_nested_boundaries(sdfgs)
    _unify_views(sdfgs, uf)
    members, original = _class_types(sdfgs, uf)
    used = _used_containers(sdfgs)
    reads, _ = sdfg.read_and_write_sets()

    knobs: list[Knob] = []
    for rep, mem in members.items():
        if not _is_fp(original[rep]):
            continue
        if not any((id(sd), name) in used for sd, name in mem):
            continue
        top = sorted(name for sd, name in mem if sd is sdfg)
        if not top:  # nested-only class: not pinnable
            continue
        name = top[0]
        try:
            orig_key = registry.key_of(original[rep])
        except ValueError:
            continue
        domain = _domain(orig_key, ladder)
        if len(domain) < 2:  # no lower precision available: decides nothing
            continue
        is_input = name in reads and not sdfg.arrays[name].transient
        knobs.append(
            Knob(
                name=name,
                kind=KnobKind.SOURCE if is_input else KnobKind.OVERRIDE,
                original=orig_key,
                domain=domain,
            )
        )

    known = {knob.name for knob in knobs} | {CONSTANTS_KEY, SCALARS_KEY}
    unknown = (selection.include | selection.exclude) - known
    if unknown:
        raise ValueError(f"KnobSelection names {sorted(unknown)}, which are no knobs; known: {sorted(known)}")

    if _has_constants(sdfg, sdfgs):
        constants = Knob(
            name=CONSTANTS_KEY,
            kind=KnobKind.CONSTANTS,
            original="fp64",
            # Constants compute, so a storage-only precision cannot hold them.
            domain=tuple(f for f in ladder if not registry.is_storage(f)),
        )
        knobs.append(constants)
        if selection.wants(constants):
            scalars = set(_constant_scalars(sdfg)) - selection.include
            knobs = [k for k in knobs if k.name not in scalars]

    temporaries = {name for names in scalar_classes(sdfg) for name in names}
    if selection.merge_scalars and not temporaries & selection.exclude:
        temporaries -= selection.include
        merged = [k for k in knobs if k.name in temporaries]
        if merged:
            knobs = [k for k in knobs if k.name not in temporaries]
            orig_key = max(merged, key=lambda k: _BITS.get(k.original, 0)).original
            knobs.append(
                Knob(
                    name=SCALARS_KEY,
                    kind=KnobKind.SCALARS,
                    original=orig_key,
                    domain=_domain(orig_key, ladder),
                )
            )

    return sorted((k for k in knobs if selection.wants(k)), key=lambda k: k.name)


# A candidate's identity: its inferred per-array (and per-scalar) typing plus the
# constants precision.
# Two pin-maps with the same key compile to the same program.
CanonicalKey = tuple[tuple[tuple[str, str], ...], str | None]


def canonical_typing(
    experiment: ExperimentConfig, pin_map: PrecisionMap
) -> CanonicalKey:
    """
    The canonical key of ``pin_map``: the inferred typing it produces.
    """
    sdfg = fresh_sdfg(experiment)
    apply_precision(sdfg, pin_map, experiment.promotion_rules, experiment.storage_only)
    typing = sorted(precision_typing(sdfg).items())
    return (tuple(typing), pin_map.get(CONSTANTS_KEY))


def precision_typing(sdfg: dace.SDFG) -> dict[str, str]:
    """The precision key of each top-level fp array and scalar of ``sdfg``."""
    typing: dict[str, str] = {}
    for name, desc in sdfg.arrays.items():
        if not isinstance(desc, (dace.data.Array, dace.data.Scalar)):
            continue
        try:
            typing[name] = registry.key_of(desc.dtype)
        except ValueError:
            continue  # non-fp array
    return typing


def inferred_precisions(
    program: dace.SDFG, typing: dict[str, str], pin_map: PrecisionMap
) -> PrecisionMap:
    """The precision of each unpinned array."""
    pinned = set(pin_map)
    if CONSTANTS_KEY in pin_map:
        pinned |= set(_constant_scalars(program))
    if SCALARS_KEY in pin_map:
        pinned.update(*scalar_classes(program))
    original = precision_typing(program)
    inferred = {name: typing[name] for name in original if name in typing}
    for name, fmt in typing.items():
        if name in original:
            continue
        for orig in original:  # else a container the retarget added (a cast temporary)
            if name == f"fp_casted_{orig}_{registry.to_typeclass(fmt).to_string()}":
                inferred[orig] = fmt
                break
    return {name: fmt for name, fmt in inferred.items() if name not in pinned}
