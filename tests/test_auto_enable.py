# Copyright 2024-2026 ETH Zurich and the FP-Arena authors. All rights reserved.
"""
Tests for automatic FP-Arena enablement, which is installed by ``import
fp_arena`` and wraps ``SDFG.compile`` so SDFGs using FP-Arena types are enabled
without an explicit call.
"""

import dace
import numpy as np
import pytest
from dace.codegen.exceptions import CompilationError
from dace.sdfg.state import LoopRegion

import fp_arena
from fp_arena.extensions import strip_fast_math


def _cast_sdfg_without_enable(n: int) -> dace.SDFG:
    """A float64 -> float32sr cast SDFG that does NOT call enable_fp_arena_extensions."""
    sdfg = dace.SDFG("auto_cast")
    sdfg.add_array("A", [n], dace.float64)
    sdfg.add_array("C", [n], fp_arena.float32sr)
    state = sdfg.add_state()
    a = state.add_read("A")
    c = state.add_write("C")
    me, mx = state.add_map("cast", {"i": f"0:{n}"})
    tasklet = state.add_tasklet(
        "cast",
        {"inp"},
        {"out"},
        "out = static_cast<fp_arena::float32sr>(inp);",
        dace.Language.CPP,
    )
    state.add_memlet_path(a, me, tasklet, dst_conn="inp", memlet=dace.Memlet("A[i]"))
    state.add_memlet_path(tasklet, mx, c, src_conn="out", memlet=dace.Memlet("C[i]"))
    return sdfg


def test_auto_enable_runs_without_explicit_enable() -> None:
    n = 4096
    sdfg = _cast_sdfg_without_enable(n)
    A = np.full(n, 0.5, np.float64)  # exactly representable in float32
    C = np.zeros(n, np.float32)
    sdfg(A=A, C=C)  # auto-enable injects headers at compile time
    assert np.all(C == np.float32(0.5))


def test_headers_included_at_codegen_not_compile() -> None:
    # Attaching the environment is a codegen concern: invoking codegen directly
    # (no compile) must already contain the FP-Arena includes, by a path
    # relative to the environment's include root rather than an absolute one.
    sdfg = _cast_sdfg_without_enable(8)
    generated = "\n".join(co.code for co in sdfg.generate_code())
    assert '#include "fp_arena/float32sr.h"' in generated
    assert fp_arena.INCLUDE_DIR not in generated


def test_environment_attached_to_code_nodes() -> None:
    sdfg = _cast_sdfg_without_enable(8)
    assert fp_arena.required_environments(sdfg) == {"fp_arena.environments.FPArenaSR"}

    fp_arena.attach_environments(sdfg)
    tasklets = [
        n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, dace.nodes.Tasklet)
    ]
    assert tasklets
    assert all("fp_arena.environments.FPArenaSR" in n.environments for n in tasklets)


def test_mpfr_environment_carries_the_link_flag() -> None:
    sdfg = dace.SDFG("mpfr_env")
    sdfg.add_array("A", [8], dace.mpfr(128))
    assert fp_arena.required_environments(sdfg) == {"fp_arena.environments.MPFR"}
    assert fp_arena.MPFR.cmake_libraries == ["mpfr;gmp"]


def test_uses_fp_arena_types_detection() -> None:
    assert fp_arena.uses_fp_arena_types(_cast_sdfg_without_enable(8)) is True

    plain = dace.SDFG("plain")
    plain.add_array("A", [8], dace.float64)
    assert fp_arena.uses_fp_arena_types(plain) is False


def test_disabling_auto_skips_injection() -> None:
    # With auto disabled and no explicit enable, the headers are absent and
    # compilation of an FP-Arena SDFG must fail (unknown type).
    fp_arena.disable_auto_extensions()
    try:
        sdfg = _cast_sdfg_without_enable(64)
        with pytest.raises(CompilationError):
            sdfg.compile()
    finally:
        fp_arena.enable_auto_extensions()

    # After re-enabling, the same kind of SDFG compiles and runs again.
    n = 256
    sdfg = _cast_sdfg_without_enable(n)
    A = np.full(n, 0.25, np.float64)
    C = np.zeros(n, np.float32)
    sdfg(A=A, C=C)
    assert np.all(C == np.float32(0.25))


@pytest.mark.parametrize("dtype", [fp_arena.float32sr, fp_arena.sfloat_e5m2], ids=str)
def test_a_type_only_a_python_tasklet_names_gets_its_header(dtype: dace.dtypes.typeclass) -> None:
    """Reproducer (never remove): only the C++ names were recognized, so ``dace.float32sr(a)`` found no header."""
    sdfg = dace.SDFG(f"only_in_tasklet_{dtype.typename}")
    sdfg.add_array("A", [4], dace.float64)
    sdfg.add_array("C", [4], dace.float64)
    sdfg.add_state().add_mapped_tasklet(
        "round_trip",
        {"i": "0:4"},
        {"a": dace.Memlet("A[i]")},
        f"c = dace.float64(dace.{dtype.typename}(a))",
        {"c": dace.Memlet("C[i]")},
        external_edges=True,
    )
    assert fp_arena.needs_precise_math(sdfg) == (dtype is fp_arena.float32sr)
    A = np.array([1.0, -1.5, 0.0, 2.0])
    C = np.zeros(4)
    sdfg(A=A, C=C)
    np.testing.assert_array_equal(C, A)


def test_precise_math_removes_every_flag_that_reassociates() -> None:
    """Reproducer (never remove): -Ofast and -funsafe-math-optimizations stayed, and stochastic rounding was off."""
    args = "-O3 -Ofast -funsafe-math-optimizations -fassociative-math -ffast-math -march=native"
    assert strip_fast_math(args) == "-O3 -O3 -march=native"


# Reproducer (never remove): a codec call that only control flow made got no header, and the build failed.
def test_a_codec_call_on_an_interstate_edge_gets_its_header() -> None:
    sdfg = dace.SDFG("interstate_codec_call")
    sdfg.add_array("out", [1], dace.float64)
    sdfg.add_symbol("x", dace.float64)
    first = sdfg.add_state("first", is_start_block=True)
    last = sdfg.add_state("last")
    sdfg.add_edge(first, last, dace.InterstateEdge(assignments={"x": "blocked_decode(3, 0.5)"}))
    tasklet = last.add_tasklet("store", {}, {"o"}, "o = x")
    last.add_edge(tasklet, "o", last.add_write("out"), None, dace.Memlet("out[0]"))
    out = np.zeros(1)

    sdfg(out=out)

    assert out[0] == 1.5


# Reproducer (never remove): a codec call in a loop condition needed no environment.
def test_a_codec_call_in_a_loop_condition_needs_the_blocked_runtime() -> None:
    sdfg = dace.SDFG("loop_codec_call")
    loop = LoopRegion("loop", "i < blocked_decode(3, 2.0)", "i", "i = 0", "i = i + 1")
    sdfg.add_node(loop, is_start_block=True)
    loop.add_state("body", is_start_block=True)

    assert fp_arena.required_environments(sdfg) == {"fp_arena.environments.FPArenaBlocked"}


# Reproducer (never remove): a codec call that only a memlet subset made got no header, and the build failed.
def test_a_codec_call_in_a_memlet_subset_gets_its_header() -> None:
    sdfg = dace.SDFG("subset_codec_call")
    sdfg.add_array("A", [4], dace.float64)
    sdfg.add_array("out", [1], dace.float64)
    state = sdfg.add_state()
    tasklet = state.add_tasklet("copy", {"a"}, {"o"}, "o = a")
    state.add_edge(state.add_read("A"), None, tasklet, "a", dace.Memlet("A[blocked_encode(2.0, 1.0)]"))
    state.add_edge(tasklet, "o", state.add_write("out"), None, dace.Memlet("out[0]"))
    out = np.zeros(1)

    sdfg(A=np.arange(4.0), out=out)

    assert out[0] == 2.0


# Reproducer (never remove): a codec call in a map range needed no environment.
def test_a_codec_call_in_a_map_range_needs_the_blocked_runtime() -> None:
    sdfg = dace.SDFG("range_codec_call")
    state = sdfg.add_state()
    state.add_map("m", {"i": "0:blocked_encode(2.0, 1.0)"})

    assert fp_arena.required_environments(sdfg) == {"fp_arena.environments.FPArenaBlocked"}
