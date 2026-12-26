# Copyright 2019-2026 ETH Zurich and the FP-Arena authors. All rights reserved.
"""
DaCe library environments for the FP-Arena C++ runtime.
"""

from __future__ import annotations

import os
from typing import ClassVar

import dace.library

INCLUDE_DIR = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "runtime", "include"
)


class RuntimeEnvironment:
    """The fields DaCe asks of an environment, for headers of FP-Arena's runtime."""

    cmake_minimum_version: ClassVar[str | None] = None
    cmake_packages: ClassVar[list[str]] = []
    cmake_variables: ClassVar[dict[str, str]] = {}
    cmake_includes: ClassVar[list[str]] = [INCLUDE_DIR]
    cmake_libraries: ClassVar[list[str]] = []
    cmake_compile_flags: ClassVar[list[str]] = []
    cmake_link_flags: ClassVar[list[str]] = []
    cmake_files: ClassVar[list[str]] = []
    headers: ClassVar[dict[str, list[str]]] = {}
    state_fields: ClassVar[list[str]] = []
    init_code: ClassVar[str] = ""
    finalize_code: ClassVar[str] = ""
    dependencies: ClassVar[list[type]] = []


def on_every_device(*headers: str) -> dict[str, list[str]]:
    """``headers`` for the CPU code and the GPU code (DaCe calls both CUDA and HIP ``cuda``)."""
    return {"frame": list(headers), "cuda": list(headers)}


@dace.library.environment
class FPArenaSR(RuntimeEnvironment):
    """The stochastic-rounding value types (``fp_arena::float16sr``, ``float32sr`` and ``float64sr``)."""

    headers: ClassVar[dict[str, list[str]]] = on_every_device(
        "fp_arena/float16sr.h", "fp_arena/float32sr.h", "fp_arena/float64sr.h"
    )


@dace.library.environment
class FPArenaStorage(RuntimeEnvironment):
    """The storage float template (``fp_arena::storage_float<E, M, Signed>``)."""

    headers: ClassVar[dict[str, list[str]]] = on_every_device("fp_arena/storage_float.h")


@dace.library.environment
class FPArenaBlocked(RuntimeEnvironment):
    """The blocked integer-payload codec (``fp_arena::blocked``)."""

    headers: ClassVar[dict[str, list[str]]] = on_every_device("fp_arena/blocked_float.h")


@dace.library.environment
class MPFR(RuntimeEnvironment):
    """The ``dace::mpfr<P>`` wrapper and the ``libmpfr`` it calls into."""

    cmake_libraries: ClassVar[list[str]] = ["mpfr;gmp"]
    headers: ClassVar[dict[str, list[str]]] = {"frame": ["fp_arena/mpfr.h"]}


@dace.library.environment
class Timers(RuntimeEnvironment):
    """The phase timers (``fp_arena::timer::*``) and their ``fp_arena_timer_*`` readback, on every timer tasklet."""

    headers: ClassVar[dict[str, list[str]]] = {"frame": ["fp_arena/timers.h"]}


@dace.library.environment
class TimersGPU(RuntimeEnvironment):
    """Makes :class:`Timers` synchronize the device; attached beside it on GPU experiments."""

    cmake_compile_flags: ClassVar[list[str]] = ["-DFP_ARENA_TIMER_GPU"]
    headers: ClassVar[dict[str, list[str]]] = {"frame": ["cuda_runtime.h"]}
