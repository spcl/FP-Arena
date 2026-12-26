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


@dace.library.environment
class FPArenaSR:
    """
    The header-only stochastic-rounding value types (``fp_arena::float16sr``, ``fp_arena::float32sr`` and ``fp_arena::float64sr``).
    """

    cmake_minimum_version: ClassVar[str | None] = None
    cmake_packages: ClassVar[list[str]] = []
    cmake_variables: ClassVar[dict[str, str]] = {}
    cmake_includes: ClassVar[list[str]] = [INCLUDE_DIR]
    cmake_libraries: ClassVar[list[str]] = []
    cmake_compile_flags: ClassVar[list[str]] = []
    cmake_link_flags: ClassVar[list[str]] = []
    cmake_files: ClassVar[list[str]] = []

    headers: ClassVar[dict[str, list[str]]] = {
        "frame": [
            "fp_arena/float16sr.h",
            "fp_arena/float32sr.h",
            "fp_arena/float64sr.h",
        ],
        "cuda": [
            "fp_arena/float16sr.h",
            "fp_arena/float32sr.h",
            "fp_arena/float64sr.h",
        ],
        "hip": [
            "fp_arena/float16sr.h",
            "fp_arena/float32sr.h",
            "fp_arena/float64sr.h",
        ],
    }
    state_fields: ClassVar[list[str]] = []
    init_code: ClassVar[str] = ""
    finalize_code: ClassVar[str] = ""
    dependencies: ClassVar[list[type]] = []


@dace.library.environment
class FPArenaStorage:
    """
    The header-only storage float template (``fp_arena::storage_float<E, M, Signed>``).
    """

    cmake_minimum_version: ClassVar[str | None] = None
    cmake_packages: ClassVar[list[str]] = []
    cmake_variables: ClassVar[dict[str, str]] = {}
    cmake_includes: ClassVar[list[str]] = [INCLUDE_DIR]
    cmake_libraries: ClassVar[list[str]] = []
    cmake_compile_flags: ClassVar[list[str]] = []
    cmake_link_flags: ClassVar[list[str]] = []
    cmake_files: ClassVar[list[str]] = []

    headers: ClassVar[dict[str, list[str]]] = {
        "frame": ["fp_arena/storage_float.h"],
        "cuda": ["fp_arena/storage_float.h"],
    }
    state_fields: ClassVar[list[str]] = []
    init_code: ClassVar[str] = ""
    finalize_code: ClassVar[str] = ""
    dependencies: ClassVar[list[type]] = []


@dace.library.environment
class FPArenaBlocked:
    """The header-only blocked integer-payload codec (``fp_arena::blocked``)."""

    cmake_minimum_version: ClassVar[str | None] = None
    cmake_packages: ClassVar[list[str]] = []
    cmake_variables: ClassVar[dict[str, str]] = {}
    cmake_includes: ClassVar[list[str]] = [INCLUDE_DIR]
    cmake_libraries: ClassVar[list[str]] = []
    cmake_compile_flags: ClassVar[list[str]] = []
    cmake_link_flags: ClassVar[list[str]] = []
    cmake_files: ClassVar[list[str]] = []

    headers: ClassVar[dict[str, list[str]]] = {
        "frame": ["fp_arena/blocked_float.h"],
        "cuda": ["fp_arena/blocked_float.h"],
        "hip": ["fp_arena/blocked_float.h"],
    }
    state_fields: ClassVar[list[str]] = []
    init_code: ClassVar[str] = ""
    finalize_code: ClassVar[str] = ""
    dependencies: ClassVar[list[type]] = []


@dace.library.environment
class MPFR:
    """
    The ``dace::mpfr<P>`` wrapper and the ``libmpfr`` it calls into.
    """

    cmake_minimum_version: ClassVar[str | None] = None
    cmake_packages: ClassVar[list[str]] = []
    cmake_variables: ClassVar[dict[str, str]] = {}
    cmake_includes: ClassVar[list[str]] = [INCLUDE_DIR]
    cmake_libraries: ClassVar[list[str]] = ["mpfr;gmp"]
    cmake_compile_flags: ClassVar[list[str]] = []
    cmake_link_flags: ClassVar[list[str]] = []
    cmake_files: ClassVar[list[str]] = []

    headers: ClassVar[dict[str, list[str]]] = {"frame": ["fp_arena/mpfr.h"]}
    state_fields: ClassVar[list[str]] = []
    init_code: ClassVar[str] = ""
    finalize_code: ClassVar[str] = ""
    dependencies: ClassVar[list[type]] = []


@dace.library.environment
class Timers:
    """
    The header-only phase timers (``fp_arena::timer::*``) and their
    ``fp_arena_timer_*`` readback. Attached to every timer tasklet.
    """

    cmake_minimum_version: ClassVar[str | None] = None
    cmake_packages: ClassVar[list[str]] = []
    cmake_variables: ClassVar[dict[str, str]] = {}
    cmake_includes: ClassVar[list[str]] = [INCLUDE_DIR]
    cmake_libraries: ClassVar[list[str]] = []
    cmake_compile_flags: ClassVar[list[str]] = []
    cmake_link_flags: ClassVar[list[str]] = []
    cmake_files: ClassVar[list[str]] = []

    headers: ClassVar[dict[str, list[str]]] = {"frame": ["fp_arena/timers.h"]}
    state_fields: ClassVar[list[str]] = []
    init_code: ClassVar[str] = ""
    finalize_code: ClassVar[str] = ""
    dependencies: ClassVar[list[type]] = []


@dace.library.environment
class TimersGPU:
    """
    GPU add-on to :class:`Timers`: defines ``FP_ARENA_TIMER_GPU`` so the header's
    ``cudaDeviceSynchronize`` calls are compiled in. Attached alongside
    :class:`Timers` on GPU experiments.
    """

    cmake_minimum_version: ClassVar[str | None] = None
    cmake_packages: ClassVar[list[str]] = []
    cmake_variables: ClassVar[dict[str, str]] = {}
    cmake_includes: ClassVar[list[str]] = [INCLUDE_DIR]
    cmake_libraries: ClassVar[list[str]] = []
    cmake_compile_flags: ClassVar[list[str]] = ["-DFP_ARENA_TIMER_GPU"]
    cmake_link_flags: ClassVar[list[str]] = []
    cmake_files: ClassVar[list[str]] = []

    headers: ClassVar[dict[str, list[str]]] = {"frame": ["cuda_runtime.h"]}
    state_fields: ClassVar[list[str]] = []
    init_code: ClassVar[str] = ""
    finalize_code: ClassVar[str] = ""
    dependencies: ClassVar[list[type]] = []
