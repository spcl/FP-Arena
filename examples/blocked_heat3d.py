# Copyright 2026 ETH Zurich and the FP-Arena authors. All rights reserved.
"""
heat3d with its state arrays stored in blocked floating-point storage (int8 payload, one scale per tile).

Four programs advance the same heat3d stencil (``fp_arena.corpus.heat3d``) by ``--steps`` time steps:

- ``fp64``: the native program, the reference;
- ``whole``: A and B are stored blocked; ``BlockedDecode`` -> the native steps -> ``BlockedEncode``
  (whole-array library nodes);
- ``fused``: every stencil access decodes/encodes in the map (``lower_blocked_storage``); each tile keeps
  the scale fitted when the input was encoded;
- ``fused+rescale``: as ``fused``, with a ``BlockedRescale`` after every half step that refits every tile's
  scale to the values it now holds.

The initial A and B are zero-mean normal fields (seed 0), which diffusion shrinks: fixed scales then spend
fewer payload levels on the shrinking values, which a rescale wins back. It prints, per program, the error of the final A against fp64 (maximum and RMS, relative to max|A|) and the
median wall time of ``--reps`` runs (compiled once, inputs copied outside the timed call). ``--gpu`` transforms
every program to run on an NVIDIA GPU (the times then include the host-device copies).

    python examples/blocked_heat3d.py --n 24 --steps 4
    python examples/blocked_heat3d.py --n 24 --steps 4 --gpu
"""

from __future__ import annotations

import argparse
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import dace
import numpy as np

import fp_arena
from fp_arena.corpus.heat3d import heat3d_kernel

NAMES = ("_c", "_zm", "_zp", "_ym", "_yp", "_xm", "_xp")
OFFSETS = ((0, 0, 0), (-1, 0, 0), (1, 0, 0), (0, -1, 0), (0, 1, 0), (0, 0, -1), (0, 0, 1))
STENCIL = (
    "_out = 0.125 * (_zp - 2.0 * _c + _zm) + 0.125 * (_yp - 2.0 * _c + _ym) "
    "+ 0.125 * (_xp - 2.0 * _c + _xm) + _c"
)


@dataclass(frozen=True)
class Problem:
    n: int
    steps: int
    dtype: fp_arena.BlockedFloat

    @property
    def logical_tile(self) -> tuple[int, int, int]:
        x, y, z = self.dtype.format.tile
        return z, y, x

    @property
    def grid(self) -> tuple[int, int, int]:
        z, y, x = self.logical_tile
        return -(-self.n // z), -(-self.n // y), -(-self.n // x)


def add_steps(
    sdfg: dace.SDFG, problem: Problem, prefix: str, cell: Callable[[str, tuple[str, str, str]], str]
) -> list[Any]:
    """Append ``steps`` pairs of half steps (A -> B, then B -> A) as states.

    The arrays are ``prefix + "A"`` and ``prefix + "B"``; ``cell`` spells one element access of an array.
    """
    states = []
    previous = None
    for step in range(problem.steps):
        for source, destination in ((f"{prefix}A", f"{prefix}B"), (f"{prefix}B", f"{prefix}A")):
            state = sdfg.add_state(f"heat3d_{destination[-1]}_{step}", is_start_block=previous is None)
            if previous is not None:
                sdfg.add_edge(previous, state, dace.InterstateEdge())
            previous = state
            states.append(state)
            entry, exit_node = state.add_map(f"heat_{destination}_{step}", {"z": "1:N-1", "y": "1:N-1", "x": "1:N-1"})
            tasklet = state.add_tasklet(
                f"arithmetic_{destination}_{step}", {name: dace.float64 for name in NAMES}, {"_out": dace.float64}, STENCIL
            )
            for name, (dz, dy, dx) in zip(NAMES, OFFSETS):
                index = (f"z + {dz}", f"y + {dy}", f"x + {dx}")
                state.add_memlet_path(
                    state.add_read(source), entry, tasklet, dst_conn=name, memlet=dace.Memlet(cell(source, index))
                )
            state.add_memlet_path(
                tasklet, exit_node, state.add_write(destination), src_conn="_out",
                memlet=dace.Memlet(cell(destination, ("z", "y", "x"))),
            )
    return states


def native_sdfg(problem: Problem, name: str) -> dace.SDFG:
    sdfg = dace.SDFG(name)
    sdfg.add_symbol("N", dace.int64)
    for array in ("A", "B"):
        sdfg.add_array(array, ["N", "N", "N"], dace.float64)
    add_steps(sdfg, problem, "", lambda array, index: f"{array}[{', '.join(index)}]")
    return sdfg


def whole_sdfg(problem: Problem) -> dace.SDFG:
    """Stored blocked between runs: decode both arrays, run the native steps, encode both arrays."""
    sdfg = native_sdfg(problem, "blocked_heat3d_whole")
    tile = list(problem.logical_tile)
    grid = [f"int_ceil(N, {extent})" for extent in tile]
    for array in ("A", "B"):
        sdfg.arrays[array].transient = True
        sdfg.add_array(f"V{array}", [*grid, *tile], dace.int8)
        sdfg.add_array(f"S{array}", grid, dace.float64)
        sdfg.add_array(f"St{array}", [*grid, *tile], dace.int32)
    first = sdfg.start_block
    last = [block for block in sdfg.sink_nodes()][0]
    decode = sdfg.add_state_before(first, "decode", is_start_block=True)
    encode = sdfg.add_state_after(last, "encode")
    for array in ("A", "B"):
        fp_arena.add_blocked_decode(decode, problem.dtype, f"V{array}", f"S{array}", array, f"decode_{array}")
        fp_arena.add_blocked_encode(
            encode, problem.dtype, array, f"V{array}", f"S{array}", f"St{array}", f"encode_{array}"
        )
    return sdfg


def fused_sdfg(problem: Problem, rescale: bool) -> fp_arena.BlockedLoweringResult:
    """Every stencil access decodes/encodes in its map; with ``rescale``, refit the written array after each half step."""
    name = "blocked_heat3d_fused_rescale" if rescale else "blocked_heat3d_fused"
    sdfg = dace.SDFG(name)
    sdfg.add_symbol("N", dace.int64)
    x, y, z = problem.dtype.format.tile
    grid = [f"int_ceil(N, {extent})" for extent in (z, y, x)]
    bindings = {}
    for array in ("A", "B"):
        bindings[f"V{array}"] = fp_arena.BlockedBinding(
            values=f"V{array}",
            scales=f"S{array}",
            source=array,
            original_descriptor=dace.data.Array(dace.float64, [dace.symbol("N")] * 3),
            logical_shape=("N", "N", "N"),
            block_grid=tuple(grid),
            tile=problem.dtype.format.tile,
            scale_policy=problem.dtype.format.policy,
        )
        sdfg.add_array(f"V{array}", [*grid, z, y, x], dace.float64, transient=True)
        sdfg.add_array(f"S{array}", grid, dace.float64, transient=True)

    def cell(array: str, index: tuple[str, str, str]) -> str:
        blocks = [f"int_floor({coordinate}, {extent})" for coordinate, extent in zip(index, (z, y, x))]
        lanes = [f"({coordinate}) % {extent}" for coordinate, extent in zip(index, (z, y, x))]
        return f"{array}[{', '.join(blocks + lanes)}]"

    states = add_steps(sdfg, problem, "V", cell)
    lowered = fp_arena.lower_blocked_storage(sdfg, bindings)
    if rescale:
        for state_label in [state.label for state in states]:
            array = state_label.split("_")[1]
            state = next(state for state in lowered.sdfg.states() if state.label == state_label)
            status = f"V{array}_rescale_status"
            if status not in lowered.sdfg.arrays:
                lowered.sdfg.add_array(status, lowered.sdfg.arrays[f"V{array}"].shape, dace.int32)
            refit = lowered.sdfg.add_state_after(state, f"rescale_{state_label}")
            fp_arena.add_blocked_rescale(
                refit, problem.dtype, (f"V{array}", f"S{array}", status), ("N", "N", "N"), label=f"rescale_{array}"
            )
        lowered.sdfg.validate()
    return lowered


def median_time(run: Callable[[], Any], reps: int) -> float:
    times = []
    for _ in range(reps):
        start = time.perf_counter()
        run()
        times.append(time.perf_counter() - start)
    return float(np.median(times))


def compile_program(sdfg: dace.SDFG, gpu: bool) -> Any:
    """Compile ``sdfg``, moved to the GPU first when ``gpu``."""
    if gpu:
        sdfg.apply_gpu_transformations()
    return sdfg.compile()


def codec_sdfgs(problem: Problem, gpu: bool) -> tuple[Any, Any]:
    """Compiled whole-array encode (A -> V, S, St) and decode (V, S -> A) programs, for inputs and errors."""
    encoder, _ = blocked_pair_sdfg(problem, "blocked_heat3d_encode")
    encoder.add_array("St", [*problem.grid, *problem.logical_tile], dace.int32)
    fp_arena.add_blocked_encode(encoder.start_state, problem.dtype, "A", "V", "S", "St")
    decoder, _ = blocked_pair_sdfg(problem, "blocked_heat3d_decode")
    fp_arena.add_blocked_decode(decoder.start_state, problem.dtype, "V", "S", "A")
    return compile_program(encoder, gpu), compile_program(decoder, gpu)


def blocked_pair_sdfg(problem: Problem, name: str) -> tuple[dace.SDFG, Any]:
    sdfg = dace.SDFG(name)
    tile = list(problem.logical_tile)
    sdfg.add_array("A", [problem.n] * 3, dace.float64)
    sdfg.add_array("V", [*problem.grid, *tile], dace.int8)
    sdfg.add_array("S", list(problem.grid), dace.float64)
    return sdfg, sdfg.add_state()


def concrete_shape(shape: Any, n: int) -> tuple[int, ...]:
    return tuple(int(dace.symbolic.evaluate(extent, {"N": n})) for extent in shape)


def error(actual: np.ndarray, reference: np.ndarray) -> tuple[float, float]:
    """Maximum and RMS error, relative to max|reference|."""
    scale = float(np.max(np.abs(reference)))
    difference = actual - reference
    return float(np.max(np.abs(difference))) / scale, float(np.sqrt(np.mean(difference**2))) / scale


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--n", type=int, default=24, help="grid extent N (N^3 cells)")
    parser.add_argument("--steps", type=int, default=4, help="time steps (each is two half steps)")
    parser.add_argument("--tile", type=int, nargs=3, default=(4, 4, 4), metavar=("X", "Y", "Z"))
    parser.add_argument("--policy", choices=("linear", "power_of_two"), default="linear")
    parser.add_argument("--gpu", action="store_true", help="run every program on the GPU")
    parser.add_argument("--reps", type=int, default=5, help="timed runs per program (median)")
    arguments = parser.parse_args()
    problem = Problem(arguments.n, arguments.steps, fp_arena.blocked_float(tile=tuple(arguments.tile), policy=arguments.policy))
    n = problem.n
    rng = np.random.default_rng(0)
    initial_a = rng.normal(0.0, 10.0, (n, n, n))
    initial_b = rng.normal(0.0, 10.0, (n, n, n))

    native = compile_program(native_sdfg(problem, "blocked_heat3d_fp64"), arguments.gpu)
    reference_a, reference_b = initial_a.copy(), initial_b.copy()
    native(A=reference_a, B=reference_b, N=n)
    corpus_a, corpus_b = initial_a.copy(), initial_b.copy()
    heat3d_kernel(TSTEPS=problem.steps + 1, A=corpus_a, B=corpus_b, N=n)
    np.testing.assert_allclose(reference_a, corpus_a, rtol=1e-12)

    encoder, decoder = codec_sdfgs(problem, arguments.gpu)

    def encoded(native_array: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        values = np.zeros([*problem.grid, *problem.logical_tile], np.int8)
        scales = np.zeros(problem.grid)
        status = np.zeros(values.shape, np.int32)
        encoder(A=native_array.copy(), V=values, S=scales, St=status)
        fp_arena.check_blocked_status({"encode": status})
        return values, scales

    def decoded(values: np.ndarray, scales: np.ndarray) -> np.ndarray:
        result = np.zeros((n, n, n))
        decoder(A=result, V=values, S=scales)
        return result

    rows = []
    rows.append(("fp64", 0.0, 0.0, 0, median_time(lambda: native(A=initial_a.copy(), B=initial_b.copy(), N=n), arguments.reps)))

    whole = compile_program(whole_sdfg(problem), arguments.gpu)
    stored = {"A": encoded(initial_a), "B": encoded(initial_b)}

    def run_whole() -> dict[str, np.ndarray]:
        arrays: dict[str, np.ndarray] = {}
        for array, (values, scales) in stored.items():
            arrays[f"V{array}"], arrays[f"S{array}"] = values.copy(), scales.copy()
            arrays[f"St{array}"] = np.zeros(values.shape, np.int32)
        whole(N=n, **arrays)
        return arrays

    result = run_whole()
    fp_arena.check_blocked_status({name: result[name] for name in ("StA", "StB")})
    rows.append(
        ("whole", *error(decoded(result["VA"], result["SA"]), reference_a), 0, median_time(run_whole, arguments.reps))
    )

    for label, rescale in (("fused", False), ("fused+rescale", True)):
        lowered = fused_sdfg(problem, rescale)
        program = compile_program(lowered.sdfg, arguments.gpu)
        statuses = [name for name, descriptor in lowered.sdfg.arrays.items() if name.endswith("status")]

        def run_fused() -> tuple[np.ndarray, dict[str, np.ndarray]]:
            arrays = {name: np.zeros(concrete_shape(lowered.sdfg.arrays[name].shape, n), np.int32) for name in statuses}
            actual_a = initial_a.copy()
            program(A=actual_a, B=initial_b.copy(), N=n, **arrays)
            return actual_a, arrays

        actual_a, arrays = run_fused()
        # A refused store keeps its tile's old payload and scale: count them instead of stopping, since a
        # refit to the current maximum leaves no headroom for the next half step (see docs/blocked.md)
        failed = sum(int(np.count_nonzero(status)) for status in arrays.values())
        rows.append((label, *error(actual_a, reference_a), failed, median_time(run_fused, arguments.reps)))

    print(f"heat3d N={n} steps={problem.steps} format={problem.dtype.typename} reps={arguments.reps}")
    print(f"{'program':<15} {'max rel err':>12} {'rms rel err':>12} {'failed stores':>14} {'median ms':>10}")
    for label, maximum, rms, failed, seconds in rows:
        print(f"{label:<15} {maximum:>12.3e} {rms:>12.3e} {failed:>14} {seconds * 1e3:>10.2f}")


if __name__ == "__main__":
    main()
