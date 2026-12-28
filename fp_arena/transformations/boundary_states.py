# Copyright 2026 ETH Zurich and the FP-Arena authors. All rights reserved.
"""States that run once when a program starts, or on every way out of it."""

from __future__ import annotations

import dace
import sympy
from dace.sdfg.state import ControlFlowBlock, ReturnBlock, SDFGState
from sympy.logic.boolalg import Boolean


def add_entry_state(
    sdfg: dace.SDFG, label: str, assignments: dict[str, str] | None = None
) -> SDFGState:
    """Add a start state. Loop back edges still go to the old start block."""
    first = sdfg.start_block
    entry = sdfg.add_state(label, is_start_block=True)
    sdfg.add_edge(entry, first, dace.InterstateEdge(assignments=assignments))
    return entry


def add_state_ahead(block: ControlFlowBlock, label: str) -> SDFGState:
    """Add a state that runs right before *block*."""
    region = block.parent_graph
    return region.add_state_before(block, label, is_start_block=region.start_block is block)


def one_always_holds(conditions: list[sympy.Basic]) -> bool:
    """Whether one of *conditions* provably holds, as for the two edges of a loop guard."""
    truths = [c if isinstance(c, Boolean) else sympy.Ne(c, 0) for c in conditions]
    return bool(sympy.Or(*truths) == sympy.true)


def add_exit_states(sdfg: dace.SDFG, label: str) -> list[SDFGState]:
    """Add one empty state before each ``return`` and one after all other ends."""
    returns = [block for block in sdfg.all_control_flow_blocks() if isinstance(block, ReturnBlock)]
    exits = [add_state_ahead(block, label) for block in returns]
    ends: list[tuple[ControlFlowBlock, dace.InterstateEdge]] = []
    for block in sdfg.nodes():
        out_edges = sdfg.out_edges(block)
        if isinstance(block, ReturnBlock) or any(edge.data.is_unconditional() for edge in out_edges):
            continue
        if not out_edges:
            ends.append((block, dace.InterstateEdge()))
        elif not one_always_holds([edge.data.condition_sympy() for edge in out_edges]):
            # The program also ends in a block that none of its conditions leaves
            taken = " or ".join(f"({edge.data.condition.as_string})" for edge in out_edges)
            ends.append((block, dace.InterstateEdge(f"not ({taken})")))
    if ends:
        end = sdfg.add_state(label)
        for block, edge in ends:
            sdfg.add_edge(block, end, edge)
        exits.append(end)
    return exits
