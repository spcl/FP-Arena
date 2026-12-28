# Copyright 2026 ETH Zurich and the FP-Arena authors. All rights reserved.
"""
heat3d with its two arrays in blocked storage: int8 payloads and one scale per tile.

The script runs ``fp_arena.corpus.heat3d`` in three variants:

- ``fp64``: the original program. It is the reference.
- ``on_write``: every store refits the scale of its tile.
- ``explicit``: one rescale ahead of the time loop gives every tile the scale of the global maximum. No store changes it.
  heat3d averages its neighbours, so no value outgrows that scale.

It prints the error of the final A against fp64, the number of refused elements and the median run time.
``--gpu`` runs every variant on an NVIDIA GPU. It needs dace-extended.

    python examples/blocked_heat3d.py --n 24 --steps 4
"""

from __future__ import annotations

import argparse
import time
from typing import Any

import dace
import numpy as np

import fp_arena
from fp_arena.corpus.heat3d import heat3d_kernel

#: The largest int8 payload.
QUANTUM = 127


def native_program(name: str) -> dace.SDFG:
    sdfg = heat3d_kernel.to_sdfg(simplify=True)
    sdfg.name = name
    return sdfg


def on_write_program(dtype: fp_arena.BlockedFloat, gpu: bool) -> tuple[dace.SDFG, list[str]]:
    """The program and the names of its status arrays."""
    result = fp_arena.apply_blocked_storage(native_program("heat3d_on_write"), {"A": dtype, "B": dtype}, gpu=gpu)
    return result.sdfg, [array.status for array in result.arrays.values()]


def explicit_program(dtype: fp_arena.BlockedFloat, gpu: bool) -> tuple[dace.SDFG, list[str]]:
    """As :func:`on_write_program`. The program takes one more argument, ``first_scales``."""
    sdfg = native_program("heat3d_explicit")
    time_loop = sdfg.start_block.label
    x, y, z = dtype.format.tile
    sdfg.add_array("first_scales", [f"int_ceil(N, {extent})" for extent in (z, y, x)], dtype.scale_typeclass)
    result = fp_arena.apply_blocked_storage(
        sdfg, {"A": dtype, "B": dtype}, rescale=fp_arena.RescaleMode.EXPLICIT, gpu=gpu
    )
    program, statuses = result.sdfg, [array.status for array in result.arrays.values()]
    for array in result.arrays.values():
        rescaled = fp_arena.rescale_blocked_array(program, array, before=time_loop, new_scales="first_scales")
        program = rescaled.sdfg
        statuses.append(rescaled.status)
    return program, statuses


def error(actual: np.ndarray, reference: np.ndarray) -> tuple[float, float]:
    """The maximum and the RMS error, relative to max|reference|."""
    scale = float(np.max(np.abs(reference)))
    difference = actual - reference
    return float(np.max(np.abs(difference))) / scale, float(np.sqrt(np.mean(difference**2))) / scale


def timed_runs(
    program: Any, initial_a: np.ndarray, initial_b: np.ndarray, reps: int, **arguments: Any
) -> tuple[np.ndarray, float]:
    """The final A and the median run time in seconds."""
    a, times = initial_a, []
    for _ in range(reps):
        a, b = initial_a.copy(), initial_b.copy()
        start = time.perf_counter()
        program(A=a, B=b, **arguments)
        times.append(time.perf_counter() - start)
    return a, float(np.median(times))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--n", type=int, default=24, help="grid extent N (N^3 cells)")
    parser.add_argument("--steps", type=int, default=4, help="time steps")
    parser.add_argument("--tile", type=int, nargs=3, default=(4, 4, 4), metavar=("X", "Y", "Z"))
    parser.add_argument("--policy", choices=("linear", "power_of_two"), default="linear")
    parser.add_argument("--gpu", action="store_true", help="run every program on the GPU")
    parser.add_argument("--reps", type=int, default=5, help="timed runs per program")
    arguments = parser.parse_args()
    n = arguments.n
    dtype = fp_arena.blocked_float(tile=tuple(arguments.tile), policy=arguments.policy)
    initial_a, initial_b = np.random.default_rng(0).normal(0.0, 10.0, (2, n, n, n))
    grid = [-(-n // extent) for extent in dtype.format.logical_tile(3)]
    maximum = max(np.max(np.abs(initial_a)), np.max(np.abs(initial_b)))
    first_scales = np.full(grid, maximum / QUANTUM, dtype.format.scale_dtype)

    print(f"heat3d N={n} steps={arguments.steps} format={dtype.typename}")
    print(f"{'program':<10} {'max rel err':>12} {'rms rel err':>12} {'refused':>8} {'median ms':>10}")
    reference = np.zeros(0)
    for label, (sdfg, statuses) in (
        ("fp64", (native_program("heat3d_fp64"), [])),
        ("on_write", on_write_program(dtype, arguments.gpu)),
        ("explicit", explicit_program(dtype, arguments.gpu)),
    ):
        if arguments.gpu:
            sdfg.apply_gpu_transformations()
        extra: dict[str, Any] = {name: np.zeros((*grid, *dtype.format.logical_tile(3)), np.int32) for name in statuses}
        if "first_scales" in sdfg.arrays:
            extra["first_scales"] = first_scales
        symbols = {"N": n, "TSTEPS": arguments.steps + 1}
        final, seconds = timed_runs(sdfg.compile(), initial_a, initial_b, arguments.reps, **symbols, **extra)
        if label == "fp64":
            reference = final
        worst, rms = error(final, reference)
        refused = sum(int(np.count_nonzero(extra[name])) for name in statuses)
        print(f"{label:<10} {worst:>12.3e} {rms:>12.3e} {refused:>8} {seconds * 1e3:>10.2f}")


if __name__ == "__main__":
    main()
