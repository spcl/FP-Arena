# Copyright 2024-2026 ETH Zurich and the FP-Arena authors. All rights reserved.
"""
Make generated code use the FP-Arena runtime.

An SDFG that uses an FP-Arena type needs the type's C++ header (attached as a
DaCe environment). Stochastic rounding, MPFR, and blocked codecs also need a
build without fast-math because their checked rounding/finite operations depend
on exact IEEE behavior; storage floats keep the default flags so storage-only
experiments stay comparable with their baseline. ``import fp_arena`` installs
both automatically for exactly those SDFGs; every other SDFG builds unchanged.
"""

import re
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any

import dace
from dace.codegen import codegen
from dace.config import Config
from dace.sdfg import nodes
from dace.sdfg.nodes import full_class_path

from fp_arena.blocked_nodes import BlockedDecode, BlockedEncode, BlockedRescale
from fp_arena.blocked_symbolic import BLOCKED_CALLS
from fp_arena.environments import (
    MPFR,
    FPArenaBlocked,
    FPArenaSR,
    FPArenaStorage,
)

# Fast-math flags of the GCC, NVHPC, nvcc and MSVC defaults.
FAST_MATH_FLAGS = (
    "-ffast-math",
    "-funsafe-math-optimizations",
    "-fassociative-math",
    "-ffinite-math-only",
    "-freciprocal-math",
    "-fno-signed-zeros",
    "-Mfprelaxed=recip",
    "--use_fast_math",
    "/fp:fast",
)
COMPILER_ARG_PATHS = (
    ("compiler", "cpu", "args"),
    ("compiler", "cuda", "args"),
    ("compiler", "cuda", "hip_args"),
)

# Each environment with the substrings of C types and tasklet code that need it. A name matches both its C++ and its
# Python spelling (``fp_arena::float32sr``, ``dace.float32sr``).
ENVIRONMENTS = (
    (FPArenaSR, ("float16sr", "float32sr", "float64sr")),
    (MPFR, ("mpfr",)),
    (FPArenaStorage, ("storage_float", "sfloat_")),
    # The C++ namespace, and the Python spellings of the codec calls (``blocked_decode(`` ...)
    (FPArenaBlocked, ("fp_arena::blocked::", *(f"{name}(" for name in BLOCKED_CALLS))),
)

# The environments whose types need a build without fast-math.
PRECISE_MATH_ENVIRONMENTS = (FPArenaSR, FPArenaBlocked, MPFR)


def type_strings(sdfg: dace.SDFG) -> Iterator[str]:
    """:returns: every data C type and every expression that can call the runtime, in ``sdfg`` and its nested SDFGs.

    A blocked library node, not yet expanded, stands for its codec calls.
    """
    for nested in sdfg.all_sdfgs_recursive():
        for desc in nested.arrays.values():
            yield desc.dtype.ctype
        for edge in nested.all_interstate_edges():
            yield edge.data.condition.as_string
            yield from edge.data.assignments.values()
        for block in nested.all_control_flow_blocks():
            yield from (code.as_string for code in block.get_meta_codeblocks())
        for state in nested.states():
            for edge in state.edges():
                yield str(edge.data.subset)
                yield str(edge.data.other_subset)
            for node in state.nodes():
                if isinstance(node, nodes.Tasklet):
                    yield node.code.as_string
                elif isinstance(node, nodes.MapEntry):
                    yield str(node.map.range)
                elif isinstance(node, nodes.NestedSDFG):
                    yield from (str(value) for value in node.symbol_mapping.values())
                elif isinstance(node, (BlockedDecode, BlockedEncode, BlockedRescale)):
                    yield "fp_arena::blocked::"


def required_environments(sdfg: dace.SDFG) -> set[str]:
    """:returns: the class paths of the FP-Arena environments ``sdfg`` needs."""
    strings = list(type_strings(sdfg))
    return {
        full_class_path(env)
        for env, markers in ENVIRONMENTS
        if any(marker in s for s in strings for marker in markers)
    }


def uses_fp_arena_types(sdfg: dace.SDFG) -> bool:
    """:returns: whether ``sdfg`` uses any FP-Arena type."""
    return bool(required_environments(sdfg))


def needs_precise_math(sdfg: dace.SDFG) -> bool:
    """:returns: whether ``sdfg`` uses an FP-Arena type that must be built without fast-math."""
    precise = {full_class_path(env) for env in PRECISE_MATH_ENVIRONMENTS}
    return bool(required_environments(sdfg) & precise)


def attach_environments(sdfg: dace.SDFG) -> dace.SDFG:
    """Attach the environments ``sdfg`` needs to all its code nodes; returns ``sdfg``."""
    envs = required_environments(sdfg)
    if not envs:
        return sdfg
    for nested in sdfg.all_sdfgs_recursive():
        for state in nested.states():
            for node in state.nodes():
                if isinstance(node, nodes.CodeNode):
                    node.environments = frozenset(node.environments) | envs
    precisions = {p for s in type_strings(sdfg) for p in re.findall(r"dace::mpfr<(\d+)>", s)}
    declared = sdfg.global_code["frame"].as_string if "frame" in sdfg.global_code else ""
    for line in sorted(f"FP_ARENA_MPFR_REDUCTIONS({p})\n" for p in precisions):
        if line not in declared:
            sdfg.append_global_code(line)
    return sdfg


def strip_fast_math(args: str) -> str:
    """:returns: ``args`` without fast-math flags. ``-Ofast`` is ``-O3`` with them."""
    return " ".join("-O3" if tok == "-Ofast" else tok for tok in args.split() if tok not in FAST_MATH_FLAGS)


def disable_fast_math() -> bool:
    """Remove fast-math flags from DaCe's config for good; returns whether any was removed."""
    changed = False
    for path in COMPILER_ARG_PATHS:
        args = Config.get(*path)
        if args and strip_fast_math(args) != args:
            Config.set(*path, value=strip_fast_math(args))
            changed = True
    return changed


@contextmanager
def precise_math() -> Iterator[None]:
    """Remove fast-math flags from DaCe's config for the duration of the block."""
    saved = {path: Config.get(*path) for path in COMPILER_ARG_PATHS}
    try:
        for path, args in saved.items():
            if args:
                Config.set(*path, value=strip_fast_math(args))
        yield
    finally:
        for path, args in saved.items():
            Config.set(*path, value=args)


def enable_fp_arena_extensions(sdfg: dace.SDFG) -> dace.SDFG:
    """Explicit form of the automatic setup: attach environments, disable fast-math for good."""
    disable_fast_math()
    return attach_environments(sdfg)


# The automatic setup wraps the codegen entry point (environments) and
# SDFG.compile (fast-math); this holds both originals while installed.
originals: tuple[Callable[..., Any], Callable[..., Any]] | None = None


def enable_auto_extensions() -> None:
    """Install the automatic setup (done by ``import fp_arena``); idempotent."""
    global originals
    if originals is not None:
        return
    original_generate_code = codegen.generate_code
    original_compile = dace.SDFG.compile
    originals = (original_generate_code, original_compile)

    def generate_code(sdfg: dace.SDFG, *args: Any, **kwargs: Any) -> Any:
        attach_environments(sdfg)
        return original_generate_code(sdfg, *args, **kwargs)

    def compile_sdfg(self: dace.SDFG, *args: Any, **kwargs: Any) -> Any:
        if not needs_precise_math(self):
            return original_compile(self, *args, **kwargs)
        with precise_math():
            return original_compile(self, *args, **kwargs)

    codegen.generate_code = generate_code
    dace.SDFG.compile = compile_sdfg


def disable_auto_extensions() -> None:
    """Uninstall the automatic setup; idempotent."""
    global originals
    if originals is None:
        return
    codegen.generate_code, dace.SDFG.compile = originals
    originals = None
