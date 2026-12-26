# Copyright 2019-2026 ETH Zurich and the FP-Arena authors. All rights reserved.
"""
Selection search

Flow:

0. Enumerate and select the knobs; compile the reference once.
1. Perturb each input at fp16/fp32 magnitude on the baseline SDFG, reserving an
   equal error-amplitude share of the output budget for every searched input.
2. Seed a per-input candidate for each input safe within that share, and start a
   chain for each wide seed (all safe inputs, all fp32, all fp16).
3. Prioritise by benefit (big, low-sensitivity arrays lowered first) defined by the scoring function.
4. Evaluate: error-check each candidate and time it if it meets the numeric
   limits; infeasible prunes its down-set, feasible expands its one-step-lower
   neighbours. A candidate the precision pass refuses or that fails to build is recorded in
   ``SearchResult.failures`` and skipped.
5. Return the fastest measured feasible config, with a log of every config the
   search settled (``SearchResult.evaluations``).

With ``exhaustive``, steps 2-4 are replaced by evaluating and timing every
config of the lattice, the ground truth to compare a search against.

Chains reach deep configs in big steps instead of one knob per round. A chain
keeps a base (its last feasible config) and the knobs of its goal still open. It
tries base + all open knobs; a pass becomes the new base, a fail is split into
halves tried on the base, and a single knob that fails is retried one rung
higher, or kept at its highest rung. A chain's configs do not expand
their one-step neighbours. Only its final base does.
"""

from __future__ import annotations

import concurrent.futures as cf
import heapq
import itertools
import multiprocessing as mp
import os
import shutil
import statistics
import subprocess
import tempfile
import time
import uuid
import warnings
from collections.abc import Hashable, Iterable
from dataclasses import dataclass, field
from multiprocessing.queues import Queue
from pathlib import Path
from typing import Any

import dace
import numpy as np
from dace.codegen.compiler import load_precompiled_sdfg
from dace.codegen.exceptions import CodegenError, CompilationError
from dace.sdfg.validation import InvalidSDFGError

from fp_arena.search.budget import check
from fp_arena.search.config import (
    OBJECTIVES,
    ErrorBudget,
    ExperimentConfig,
    PrecisionMap,
)
from fp_arena.search.inputs import (
    Noise,
    make_call_args,
    materialize_shape,
    zero_call_args,
)
from fp_arena.search.instruction_mix import format_mix, instruction_mix
from fp_arena.search.knobs import (
    _BITS,
    DEFAULT_LADDER,
    CanonicalKey,
    KnobSelection,
    canonical_typing,
    find_knobs,
    inferred_precisions,
)
from fp_arena.search.results import (
    ErrorStats,
    PerfResult,
    SearchCandidate,
    SearchEvaluation,
    SearchFailure,
    SearchResult,
)
from fp_arena.search.retarget import PrecisionRefusedError, resolve_vectorize_config
from fp_arena.search.runner import (
    _accumulate,
    _checked_outputs,
    _collect_outputs,
    _finalize,
    _new_acc,
    _sample_rngs,
    build_candidate_sdfg,
    compile_reference,
    measure,
)
from fp_arena.search.screening import screen
from fp_arena.search.store import ResultStore
from fp_arena.search.timers import insert_timers, timer_categories


@dataclass
class SelectionSearchConfig:
    """
    Search for the fastest per-knob precision assignment meeting ``budget``.

    :param experiment: the program under test.
    :param budget: the accuracy a config must deliver to be feasible.
    :param noise: inputs to perturb for the budget's noise floor (only needed
        when ``budget.from_perturbation`` is set).
    :param knobs: which knobs are in scope (default sources only).
    :param reference: the error analysis' high-precision reference.
    :param ladder: the precision ladder, low precision to high.
    :param n_samples: input realisations for error and screening.
    :param n_warmup: untimed warmup invocations per timed config.
    :param n_reps: timed repetitions per timed config.
    :param objective: the timing phase to minimise, one of :data:`OBJECTIVES`.
    :param compute_budget: max distinct programs to compile; ``None`` runs to
        exhaustion.
    :param measure_workers: number of unpinned *measurement* worker processes when
        ``devices`` is ``None`` (CPU / testing); ignored when ``devices`` is given.
    :param devices: GPU ids to pin measurement workers to via
        ``CUDA_VISIBLE_DEVICES`` -- one worker per id, each owning its device
        exclusively.
    :param compile_workers: size of the compile pool that builds and
        compiles candidates ahead of the measurement workers. ``None`` uses
        ``os.cpu_count() - <measurement workers>``.
    :param compile_ahead: per measurement slot, how many configs being keyed
        plus programs compiling or waiting for a slot are allowed. Bounds how far
        compilation runs ahead of measurement, so configs are picked from the
        queue with recent results (pruning, best-first order) in hand.
    :param grade_cpus_per_device: with ``devices``, each measurement worker is
        pinned to this many CPUs
    :param keep_builds: keep each candidate's build folder after it is graded.
    :param prune_above_feasible: also skip configs a feasible config lowers at
        least as far (covered: known to pass, assumed no faster). Finds the
        most-lowered feasible configs and stops, instead of the fastest overall.
    :param exhaustive: evaluate every config of the lattice, without seeds,
        chains or pruning, and time every config, feasible or not.
    :param name: database/report name; defaults to the experiment's.

    """

    experiment: ExperimentConfig
    budget: ErrorBudget
    noise: dict[str, Noise] = field(default_factory=dict)
    knobs: KnobSelection = field(default_factory=KnobSelection)
    reference: str | dict[str, str] = "fp64"
    ladder: tuple[str, ...] = DEFAULT_LADDER
    n_samples: int = 1
    n_warmup: int = 1
    n_reps: int = 10
    objective: str = "total"
    compute_budget: int | None = None
    measure_workers: int = 1
    devices: list[int] | None = None
    compile_workers: int | None = None
    compile_ahead: int = 8
    grade_cpus_per_device: int = 8
    keep_builds: bool = False
    prune_above_feasible: bool = False
    exhaustive: bool = False
    name: str | None = None

    def __post_init__(self) -> None:
        if self.objective not in OBJECTIVES:
            raise ValueError(
                f"Unknown objective {self.objective!r}; expected one of {list(OBJECTIVES)}"
            )
        if self.exhaustive and self.prune_above_feasible:
            raise ValueError("exhaustive and prune_above_feasible exclude each other")


#: A config: every in-scope knob mapped to a ladder rung.
Config = dict[str, str]


@dataclass(eq=False)
class _Chain:
    """
    One wide seed, lowered in big steps.

    :param label: the seed's name, for the log.
    :param base: the chain's last feasible config.
    :param open: the goal's knobs not lowered in ``base`` yet, with their target rung.
    :param done: nothing is open any more; ``base`` is the chain's result.
    """

    label: str
    base: Config
    open: dict[str, str]
    done: bool = False


class _PriorityQueue:
    """
    Items by rank, lowest first, ties in insertion order. ``put`` inserts an
    item or moves it up to a lower rank; its old entry is skipped when it comes up.
    """

    def __init__(self) -> None:
        self._heap: list[tuple[tuple[bool, float], int, Hashable, Any]] = []
        self._rank: dict[Hashable, tuple[bool, float]] = {}
        self._counter = itertools.count()

    def put(self, ident: Hashable, rank: tuple[bool, float], item: Any) -> None:
        if ident in self._rank and self._rank[ident] <= rank:
            return
        self._rank[ident] = rank
        heapq.heappush(self._heap, (rank, next(self._counter), ident, item))

    def pop(self) -> Any:
        while True:
            rank, _, ident, item = heapq.heappop(self._heap)
            if self._rank.get(ident) == rank:
                del self._rank[ident]
                return item

    def __contains__(self, ident: Hashable) -> bool:
        return ident in self._rank

    def __len__(self) -> int:
        return len(self._rank)


@dataclass(eq=False)
class _Job:
    """
    One program (canonical key) in flight and the configs waiting for its
    result: the first is graded, the others take its result.

    :param state: ``"compiling"``, ``"ready"`` (built, waiting for a slot) or
        ``"grading"``.
    """

    key: CanonicalKey
    configs: list[Config] = field(default_factory=list)
    state: str = "compiling"
    build_folder: str | None = None


def _memory_order(arr: np.ndarray) -> np.ndarray:
    """``arr`` with its axes sorted by stride: C-contiguous for any dense layout."""
    return arr.transpose(tuple(np.argsort(arr.strides, kind="stable")[::-1].tolist()))


def _build_samples(
    experiment: ExperimentConfig,
    reference: str | dict[str, str],
    n_samples: int,
    folder: Path,
) -> None:
    """
    Generate the error samples once and run the reference on each. Sample ``i``'s
    read inputs (in memory order) and reference outputs go to ``folder/i``, for
    all measurement workers to share.
    """
    reads, _ = experiment.program.read_and_write_sets()
    outputs = _checked_outputs(experiment)
    with dace.config.temporary_config():
        _worker_dace_config(experiment)  # same codegen settings as the workers
        ref = compile_reference(experiment, reference)
    for i, rng in enumerate(_sample_rngs(experiment.seed, n_samples)):
        args = make_call_args(experiment.program, experiment, rng, reads=reads)
        sample = folder / str(i)
        sample.mkdir()
        for name, arr in args.items():
            if name in reads and isinstance(arr, np.ndarray):
                np.save(sample / f"in_{name}.npy", _memory_order(arr))
        ref(**args)
        for name, val in _collect_outputs(experiment, args, outputs).items():
            np.save(sample / f"out_{name}.npy", val)
    ref.finalize()


class _Slot:
    """
    One evaluation slot, owning a single device (or a CPU slot).

    The samples are the files :func:`_build_samples` wrote, mapped read-only and
    shared by all slots. Each run gets its arguments in one working buffer
    owned by the slot.
    """

    def __init__(
        self,
        experiment: ExperimentConfig,
        samples_dir: str,
        n_samples: int,
        limits: dict[str, dict[str, float]],
        n_warmup: int,
        n_reps: int,
        time_all: bool = False,
    ) -> None:
        self.experiment = experiment
        self.outputs = _checked_outputs(experiment)
        self.limits = limits
        self.n_warmup = n_warmup
        self.n_reps = n_reps
        self.time_all = time_all
        _, writes = experiment.program.read_and_write_sets()
        self._written = set(writes)
        self._samples: list[tuple[dict[str, np.ndarray], dict[str, np.ndarray]]] = []
        for i in range(n_samples):
            sample = Path(samples_dir) / str(i)
            inputs = {
                p.stem.removeprefix("in_"): np.load(p, mmap_mode="r")
                for p in sample.glob("in_*.npy")
            }
            ref_out = {
                name: np.load(sample / f"out_{name}.npy", mmap_mode="r")
                for name in self.outputs
            }
            self._samples.append((inputs, ref_out))
        self._work = zero_call_args(experiment.program, experiment)

    def _load(self, i: int) -> dict[str, Any]:
        """The working arguments, set to sample ``i``: its inputs copied in, every other array zeroed."""
        inputs = self._samples[i][0]
        for name, buf in self._work.items():
            if isinstance(buf, np.ndarray):
                _memory_order(buf)[...] = inputs.get(name, 0)
        return self._work

    def grade_and_time(
        self, build_folder: str, pin_map: PrecisionMap
    ) -> tuple[dict[str, ErrorStats], PerfResult | None]:
        """
        Grade the candidate compiled into ``build_folder`` against the reference
        and, when it meets the numeric limits (or ``time_all`` is set), time it.
        """
        csdfg = load_precompiled_sdfg(build_folder)
        sdfg = csdfg.sdfg
        accs = {name: _new_acc() for name in self.outputs}
        for i, (_, ref_out) in enumerate(self._samples):
            cand_args = self._load(i)
            csdfg(**cand_args)
            cand_out = _collect_outputs(self.experiment, cand_args, self.outputs)
            for name in self.outputs:
                _accumulate(accs[name], ref_out[name], cand_out[name])
        errors = {name: _finalize(a) for name, a in accs.items()}
        perf: PerfResult | None = None
        if self.time_all or all(c.ok for c in check(errors, self.limits)):
            rng = _sample_rngs(self.experiment.seed, 1)[0]
            # The error samples already ran on this compiled object; measure()
            # resets the timer buffer up front, so only its own reps are timed.
            perf = PerfResult(
                precision=dict(pin_map),
                seed=self.experiment.seed,
                **measure(
                    sdfg,
                    csdfg,
                    timer_categories(sdfg),
                    self.experiment,
                    self.n_warmup,
                    self.n_reps,
                    rng,
                    initial_args=self._load(0),
                    written=self._written,
                ),
            )
        else:
            csdfg.finalize()
        csdfg._lib.unload()
        return errors, perf


_WORKER: dict[str, Any] = {}


def _worker_dace_config(experiment: ExperimentConfig) -> None:
    """DaCe config shared by the compile pool, the measurement workers and the
    reference build. The CUDA stream setting affects codegen, so all must match."""
    dace.Config.set("compiler", "use_cache", value=True)
    if experiment.target == "gpu":
        dace.Config.set("compiler", "cuda", "max_concurrent_streams", value=-1)


def _init_slot(
    experiment: ExperimentConfig,
    samples_dir: str,
    n_samples: int,
    limits: dict[str, dict[str, float]],
    n_warmup: int,
    n_reps: int,
    time_all: bool,
    device_queue: Queue[tuple[int | None, set[int] | None]],
) -> None:
    # Pin the device and the CPU cores
    device, cpus = device_queue.get()
    if device is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(device)
    if cpus:
        os.sched_setaffinity(0, cpus)
    _worker_dace_config(experiment)
    _WORKER["slot"] = _Slot(
        experiment, samples_dir, n_samples, limits, n_warmup, n_reps, time_all
    )


def _init_compiler(experiment: ExperimentConfig, cpus: set[int] | None) -> None:
    if cpus:
        os.sched_setaffinity(0, cpus)
    _worker_dace_config(experiment)
    _WORKER["experiment"] = experiment


def _parse_cpulist(text: str) -> list[int]:
    """Parse a kernel CPU list such as ``"0-71,144-150"``."""
    cpus: list[int] = []
    for part in text.strip().split(","):
        if part:
            lo, _, hi = part.partition("-")
            cpus.extend(range(int(lo), int(hi or lo) + 1))
    return cpus


def _gpu_local_cpus(device: int) -> list[int]:
    """The CPU cores attached to GPU ``device`` (a physical index), ascending."""
    bus_id = subprocess.run(
        [
            "nvidia-smi",
            f"--id={device}",
            "--query-gpu=pci.bus_id",
            "--format=csv,noheader",
        ],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    # nvidia-smi pads the PCI domain to 8 hex digits, sysfs to 4.
    domain, _, rest = bus_id.partition(":")
    path = Path("/sys/bus/pci/devices") / f"{int(domain, 16):04x}:{rest.lower()}"
    return _parse_cpulist((path / "local_cpulist").read_text())


def _partition_cpus(
    devices: list[int | None], per_device: int
) -> tuple[list[set[int] | None], set[int] | None]:
    """Cores for each measurement worker and for the compile pool."""
    gpus = [d for d in devices if d is not None]
    if per_device <= 0 or len(gpus) != len(devices):
        return [None] * len(devices), None
    allowed = os.sched_getaffinity(0)
    grade: list[set[int] | None] = []
    for device in gpus:
        local = [c for c in _gpu_local_cpus(device) if c in allowed]
        grade.append(set(local[-per_device:]) or None)
    reserved = set().union(*(g for g in grade if g))
    rest = allowed - reserved
    if not rest:
        warnings.warn(
            "No cores left for the compile pool; not pinning it.", stacklevel=2
        )
    return grade, rest or None


def _key_task(pin_map: PrecisionMap) -> CanonicalKey:
    """The dedup key of one candidate."""
    return canonical_typing(_WORKER["experiment"], pin_map)


def _compile_task(pin_map: PrecisionMap) -> tuple[str, dict[str, int] | None]:
    """Build and compile one candidate SDFG, timers inserted; its build folder
    and, on GPU, its instruction mix."""
    exp = _WORKER["experiment"]
    sdfg = build_candidate_sdfg(exp, pin_map)
    insert_timers(sdfg, exp.target)
    sdfg.build_folder = os.path.abspath(sdfg.build_folder)
    sdfg.compile()
    mix = instruction_mix(sdfg.build_folder) if exp.target == "gpu" else None
    return sdfg.build_folder, mix


def _grade_task(
    build_folder: str,
    pin_map: PrecisionMap,
) -> tuple[dict[str, ErrorStats], PerfResult | None]:
    graded: tuple[dict[str, ErrorStats], PerfResult | None] = _WORKER[
        "slot"
    ].grade_and_time(build_folder, pin_map)
    return graded


#: Grades per measurement slot before the grade pool restarts, so the build folders its workers mapped can be removed.
GRADES_PER_WORKER = 16

#: Exceptions that condemn one config, not the search. The config is recorded and skipped.
_CONFIG_FAILURES = (PrecisionRefusedError, CompilationError, CodegenError, InvalidSDFGError)


def _format_pins(precision: PrecisionMap) -> str:
    """One config's pins, sorted; ``(root)`` for the unmodified program."""
    return " ".join(f"{k}={v}" for k, v in sorted(precision.items())) or "(root)"


def _format_inferred(inferred: PrecisionMap) -> str:
    """The unpinned arrays' precisions, sorted."""
    return " ".join(f"{k}={v}" for k, v in sorted(inferred.items()))


def _describe(
    precision: PrecisionMap,
    inferred: PrecisionMap | None,
    mix: dict[str, int] | None,
) -> str:
    """The indented lines under a result line: a config's pins, the
    precisions inferred from them and its program's instruction mix."""
    lines = [f"    pinned:   {_format_pins(precision)}"]
    if inferred:
        lines.append(f"    inferred: {_format_inferred(inferred)}")
    if mix is not None:
        lines.append(f"    mix:      {format_mix(mix)}")
    return "\n".join(lines)


def _array_sizes(experiment: ExperimentConfig, names: list[str]) -> dict[str, int]:
    """Element count of each knob's array (1 for constants / unknown)."""
    sizes: dict[str, int] = {}
    for name in names:
        desc = experiment.program.arrays.get(name)
        if not isinstance(desc, dace.data.Array):  # constants / scalars: no shape
            sizes[name] = 1
            continue
        try:
            shape = materialize_shape(desc.shape, experiment.symbols)
            sizes[name] = max(1, int(np.prod(shape)))
        except (ValueError, TypeError):
            sizes[name] = 1
    return sizes


def _feasible(
    errors: dict[str, ErrorStats],
    limits: dict[str, dict[str, float]],
    budget: ErrorBudget,
) -> bool:
    """Whether ``errors`` meets every numeric constraint and the predicate."""
    if not all(c.ok for c in check(errors, limits)):
        return False
    if budget.predicate is not None:
        return bool(budget.predicate(errors))
    return True


def _objective_ms(perf: PerfResult, objective: str) -> float:
    """Median milliseconds of the objective phase over the timed repetitions."""
    series = perf.times(objective)
    if not series:
        raise ValueError(
            f"Objective phase {objective!r} was not timed at precision point "
            f"{perf.precision or '(baseline)'}; the phase does not exist for this "
            f"program (CPU runs have no h2d/d2h, an uncast point has no cast_in/"
            f"cast_out). Pick another objective."
        )
    return statistics.median(series)


def run_search(
    cfg: SelectionSearchConfig, store: ResultStore | None = None
) -> SearchResult:
    """
    Run the selection search and return its :class:`SearchResult`.

    Prints :func:`format_search` of the outcome.
    """
    t0 = time.monotonic()
    run_id = uuid.uuid4().hex
    exp = cfg.experiment
    knobs = find_knobs(exp.program, cfg.knobs, cfg.ladder)
    if not knobs:
        raise ValueError(
            "No knobs in scope: widen KnobSelection or check the program has "
            "lowerable floating-point arrays."
        )
    names = [k.name for k in knobs]
    knob_of = {k.name: k for k in knobs}
    rung = {k.name: {fmt: i for i, fmt in enumerate(k.domain)} for k in knobs}
    highest = {k.name: k.highest for k in knobs}
    sizes = _array_sizes(exp, names)

    source_knobs = [k for k in knobs if k.kind == "source"]
    screening = screen(exp, cfg.budget, cfg.noise, source_knobs, cfg.n_samples, store)
    screening_s = time.monotonic() - t0
    limits = screening.limits

    root: Config = {name: highest[name] for name in names}

    root_key = canonical_typing(exp, root)
    root_pins = {} if root_key == canonical_typing(exp, {}) else root
    # Without its pin, anything the program writes follows its inputs down and only an unwritten input keeps its type.
    _, writes = exp.program.read_and_write_sets()
    implied = {
        k.name
        for k in source_knobs
        if k.name not in writes and k.highest == k.original
    }

    def reported(config: Config) -> PrecisionMap:
        """The pins that rebuild a config's program, without the redundant ones."""
        if config == root:
            return root_pins
        return {n: f for n, f in config.items() if f != highest[n] or n not in implied}

    def vec(config: Config) -> tuple[int, ...]:
        return tuple(rung[n][config[n]] for n in names)

    def score(config: Config) -> float:
        total = 0.0
        for name in names:
            saved = _BITS.get(knob_of[name].original, 64) - _BITS.get(config[name], 64)
            weight = 1.0 / (1.0 + screening.sensitivity.get(name, 0.0))
            total += sizes[name] * max(saved, 0) * weight
        return total

    infeasible: list[tuple[int, ...]] = []
    feasible: list[tuple[int, ...]] = []  # only kept with prune_above_feasible

    def dominated(config: Config) -> bool:
        v = vec(config)
        return any(all(a <= b for a, b in zip(v, iv, strict=True)) for iv in infeasible)

    def covered(config: Config) -> bool:
        v = vec(config)
        return any(all(a >= b for a, b in zip(v, fv, strict=True)) for fv in feasible)

    def neighbors(config: Config) -> list[Config]:
        out: list[Config] = []
        for name in names:
            i = rung[name][config[name]]
            if i > 0:
                nb = dict(config)
                nb[name] = knob_of[name].domain[i - 1]
                out.append(nb)
        return out

    queue = _PriorityQueue()  # configs to key and build, by vec
    visited: set[tuple[int, ...]] = set()  # traversal dedup, over the config lattice
    # evaluated: builds started (the compute budget); compiled/graded: finished;
    # cached: dedup hits, resolved by an earlier config's result; failed: configs
    # whose program does not build (their own build or a known failing one);
    # covered: skipped as known to pass (prune_above_feasible); pruned_built:
    # builds thrown away because all their configs were pruned or covered after it.
    stats = {
        "evaluated": 0,
        "compiled": 0,
        "graded": 0,
        "cached": 0,
        "pruned": 0,
        "pruned_built": 0,
        "covered": 0,
        "failed": 0,
        "timed": 0,
    }
    # Every resolved config's outcome (pruned and failed builds count as
    # infeasible, covered ones as feasible) and the chains waiting on a queued one.
    outcome: dict[tuple[int, ...], bool] = {}
    waiters: dict[tuple[int, ...], list[tuple[_Chain, frozenset[str]]]] = {}
    # What first queued each visited config, and every settled config in order.
    origin: dict[tuple[int, ...], str] = {}
    evaluations: list[SearchEvaluation] = []
    # The precision of each unpinned array and the canonical key, per keyed
    # config, and the instruction mix of each built program.
    inferred_of: dict[tuple[int, ...], PrecisionMap] = {}
    key_of_vec: dict[tuple[int, ...], CanonicalKey] = {}
    mix_of: dict[CanonicalKey, dict[str, int] | None] = {}

    def mix(config: Config) -> dict[str, int] | None:
        key = key_of_vec.get(vec(config))
        return mix_of.get(key) if key is not None else None

    def describe(config: Config) -> str:
        """A config's pins, the precisions inferred from them and its mix."""
        return _describe(reported(config), inferred_of.get(vec(config)), mix(config))

    def record(
        config: Config,
        result: str,
        cached: bool = False,
        errors: dict[str, ErrorStats] | None = None,
        perf: PerfResult | None = None,
    ) -> None:
        """Log one settled config (see :class:`SearchEvaluation`) and store it
        right away, so a search killed before the end keeps its log."""
        ms = _objective_ms(perf, cfg.objective) if perf is not None else None
        evaluation = SearchEvaluation(
            precision=reported(config),
            inferred=inferred_of.get(vec(config), {}),
            instruction_mix=mix(config),
            outcome=result,
            run_id=run_id,
            origin=origin.get(vec(config), "?"),
            time_s=time.monotonic() - t0,
            cached=cached,
            errors=errors,
            objective_ms=ms,
            speedup=(root_ms / ms) if root_ms and ms else None,
            perf=perf,
        )
        evaluations.append(evaluation)
        if store is not None:
            _persist(store, cfg, evaluation)

    def rank(config: Config) -> tuple[bool, float]:
        """Queue order: chain configs first, then highest score."""
        return (vec(config) not in waiters, -score(config))

    def skip(config: Config) -> bool:
        """Settle ``config`` without building it when its outcome is known: pruned
        (fails like an infeasible config it lowers at least as far) or covered
        (passes like a feasible config that lowers it at least as far). A covered
        config is not expanded.
        An exhaustive search skips nothing."""
        if cfg.exhaustive:
            return False
        if dominated(config):
            stats["pruned"] += 1
            record(config, "pruned")
            resolve(config, False)
            return True
        if covered(config):
            stats["covered"] += 1
            record(config, "covered")
            resolve(config, True)
            return True
        return False

    def push(config: Config, source: str) -> None:
        v = vec(config)
        if v in visited:
            return
        visited.add(v)
        origin[v] = source
        if skip(config):
            return
        queue.put(v, rank(config), config)

    def expand(config: Config) -> None:
        for nb in neighbors(config):
            push(nb, "neighbor")

    def resolve(config: Config, ok: bool) -> None:
        """Record a config's outcome and hand it to the chains waiting on it."""
        v = vec(config)
        outcome[v] = ok
        for chain, piece in waiters.pop(v, []):
            chain_result(chain, config, piece, ok)

    def chain_try(chain: _Chain, piece: Iterable[str]) -> None:
        """Queue the chain's base with ``piece``'s open knobs at their target."""
        add = {n: chain.open[n] for n in piece if n in chain.open}
        if chain.done or not add:
            return
        config = {**chain.base, **add}
        v = vec(config)
        if v in outcome:
            chain_result(chain, config, frozenset(add), outcome[v])
            return
        if any(c is chain for c, _ in waiters.get(v, [])):
            return  # already waiting on it
        waiters.setdefault(v, []).append((chain, frozenset(add)))
        if v in visited:
            promote(config)  # already queued or in flight: move it up
        else:
            push(config, f"chain:{chain.label}")

    def waiting(chain: _Chain) -> bool:
        """Whether ``chain`` waits on any config's result."""
        return any(c is chain for ws in waiters.values() for c, _ in ws)

    def chain_result(
        chain: _Chain, config: Config, piece: frozenset[str], ok: bool
    ) -> None:
        """Advance ``chain`` by the outcome of ``config`` (base + ``piece``)."""
        if chain.done:
            return
        # Only the knobs still open at the rung this config tried count.
        tried = [n for n in piece if chain.open.get(n) == config[n]]
        if ok:
            # Adopt it unless it was built on an older, less lowered base.
            if all(rung[n][config[n]] <= rung[n][chain.base[n]] for n in names):
                chain.base = config
                chain.open = {n: f for n, f in chain.open.items() if config[n] != f}
            chain_try(chain, chain.open)
        elif len(tried) < len(piece):
            pass  # stale: some of its knobs changed since, so it tells nothing now
        elif len(tried) > 1:
            # Sensitive knobs land in the same half, so the other half can pass.
            order = sorted(tried, key=lambda n: (screening.sensitivity.get(n, 0.0), n))
            half = len(order) // 2
            chain_try(chain, order[:half])
            chain_try(chain, order[half:])
        else:
            (name,) = tried
            failed = chain.open[name]
            up = knob_of[name].domain[rung[name][failed] + 1]
            if up == chain.base[name]:
                del chain.open[name]
                print(f"[chain {chain.label}] {name}={failed} fails, keeping {up}")
            else:
                chain.open[name] = up
                print(f"[chain {chain.label}] {name}={failed} fails, trying {up}")
            chain_try(chain, chain.open)
        if not chain.open and not chain.done:
            chain.done = True
            print(f"[chain {chain.label}] done\n{describe(chain.base)}", flush=True)
            expand(chain.base)

    ctx = mp.get_context("spawn")
    # Measurement slots: one per device (pinned, exclusive). Compilation runs on a
    # separate pool, pinned to the remaining cores when devices are given.
    devices: list[int | None] = (
        [*cfg.devices] if cfg.devices else [None] * max(1, cfg.measure_workers)
    )
    n_slots = len(devices)
    n_compilers = (
        max(1, cfg.compile_workers)
        if cfg.compile_workers is not None
        else max(1, (os.cpu_count() or 1) - n_slots)
    )
    # Configs allowed between the queue and a measurement slot at once.
    lookahead = max(1, cfg.compile_ahead) * n_slots

    errors_cache: dict[
        CanonicalKey, dict[str, ErrorStats]
    ] = {}  # dedup across pin-maps
    perf_cache: dict[CanonicalKey, PerfResult] = {}
    failed_keys: set[CanonicalKey] = set()  # never recompile a config that failed
    failures: list[SearchFailure] = []
    # Pipeline: a config is keyed, then subscribes to the job of its program (one
    # build and grading per canonical key). The job compiles on the compile pool,
    # waits in ``ready`` for a measurement slot, and its result settles every
    # subscriber. A job ranks as its best subscriber, so a chain waiting on any of
    # them moves it up.
    jobs: dict[CanonicalKey, _Job] = {}
    job_of: dict[tuple[int, ...], _Job] = {}  # subscribed config -> its job
    key_futs: dict[cf.Future[CanonicalKey], Config] = {}
    compile_futs: dict[cf.Future[tuple[str, dict[str, int] | None]], _Job] = {}
    ready = _PriorityQueue()  # built jobs, by key
    grade_futs: dict[
        cf.Future[tuple[dict[str, ErrorStats], PerfResult | None]], _Job
    ] = {}

    def job_rank(job: _Job) -> tuple[bool, float]:
        return min(rank(c) for c in job.configs)

    def promote(config: Config) -> None:
        """Move an already visited config up after a chain started waiting on it."""
        v = vec(config)
        if v in queue:
            queue.put(v, rank(config), config)
        elif v in job_of and job_of[v].state == "ready":
            job = job_of[v]
            ready.put(job.key, job_rank(job), job)

    best: list[Config] = [root]
    best_ms: list[float | None] = [None]
    candidates: list[SearchCandidate] = []

    def note_inferred(config: Config, key: CanonicalKey) -> None:
        """Remember which arrays ``config``'s program retypes without a pin."""
        key_of_vec[vec(config)] = key
        inferred_of[vec(config)] = inferred_precisions(
            exp.program, dict(key[0]), config
        )

    def progress(outcome: str) -> str:
        """A result line's head"""
        return (
            f"[{outcome:<10} | feasible {len(candidates)}, "
            f"infeasible {len(infeasible)}, compiled {stats['compiled']}, "
            f"graded {stats['graded']}, cached {stats['cached']}, "
            f"pruned {stats['pruned']}, covered {stats['covered']} "
            f"({stats['pruned_built']} skipped after build), failed {stats['failed']}]"
        )

    def update_best(config: Config, perf: PerfResult, cached: bool) -> None:
        ms = _objective_ms(perf, cfg.objective)
        pins = reported(config)
        speedup = (root_ms / ms) if root_ms and ms else 0.0
        inferred = inferred_of.get(vec(config), {})
        candidates.append(
            SearchCandidate(
                precision=pins,
                objective_ms=ms,
                speedup=speedup,
                inferred=inferred,
                instruction_mix=mix(config),
            )
        )
        improved = best_ms[0] is None or ms < best_ms[0]
        if improved:
            best_ms[0], best[0] = ms, config
        mark = "<- new best" if improved else "(cached)" if cached else ""
        print(
            f"{progress('feasible')} {ms:>10.4g} ms {speedup:>5.2f}x  {mark}".rstrip()
            + f"\n{describe(config)}",
            flush=True,
        )

    def integrate(
        config: Config,
        key: CanonicalKey,
        errors: dict[str, ErrorStats],
        perf: PerfResult | None,
        cached: bool = False,
    ) -> None:
        """Fold one config's result in. ``perf`` is this config's own timing, or
        ``None`` when it was over the numeric budget or this is a dedup hit (its
        timing, if any, already sits in ``perf_cache``). ``cached``: a dedup hit,
        never built itself."""
        ok = _feasible(errors, limits, cfg.budget)
        if key in perf_cache:
            perf = perf_cache[key]  # dedup: reuse the timing
        elif perf is not None:
            perf_cache[key] = perf
            stats["timed"] += 1
        record(config, "feasible" if ok else "infeasible", cached, errors, perf)
        if ok:
            if cfg.prune_above_feasible:
                feasible.append(vec(config))
            if perf is not None:
                update_best(config, perf, cached)
            # A chain's configs do not expand; its final base does when it ends.
            if vec(config) not in waiters:
                expand(config)
        else:
            infeasible.append(vec(config))
            over = [c for c in check(errors, limits) if not c.ok]
            worst = max(
                over,
                key=lambda c: abs(c.value / c.limit) if c.limit else float("inf"),
                default=None,
            )
            detail = (
                f"{len(over)} over, worst {worst.metric} {worst.array}={worst.value:.3g} "
                f"(limit {worst.limit:.3g})"
                if worst is not None
                else "predicate failed"
            )
            print(
                f"{progress('infeasible')} {'(cached) ' if cached else ''}{detail}\n"
                f"{describe(config)}",
                flush=True,
            )
        resolve(config, ok)

    # Each measurement worker pops one (device, cores) pair from the queue at
    # init and pins to both; the compile pool runs on the remaining cores.
    grade_cpus, compile_cpus = _partition_cpus(devices, cfg.grade_cpus_per_device)
    device_queue = ctx.Queue()
    compile_pool = cf.ProcessPoolExecutor(
        n_compilers,
        mp_context=ctx,
        initializer=_init_compiler,
        initargs=(exp, compile_cpus),
    )
    # The error samples and their reference outputs, built once here and shared by the measurement workers.
    samples_dir = tempfile.mkdtemp(
        prefix="fp_arena_samples_",
        dir="/dev/shm" if os.path.isdir("/dev/shm") else None,
    )
    try:
        _build_samples(exp, cfg.reference, cfg.n_samples, Path(samples_dir))
    except BaseException:
        shutil.rmtree(samples_dir, ignore_errors=True)
        raise

    def start_grade_pool() -> cf.ProcessPoolExecutor:
        """A grade pool whose workers each pop one (device, cores) pair at init."""
        for device, cpus in zip(devices, grade_cpus, strict=True):
            device_queue.put((device, cpus))
        return cf.ProcessPoolExecutor(
            n_slots,
            mp_context=ctx,
            initializer=_init_slot,
            initargs=(
                exp,
                samples_dir,
                cfg.n_samples,
                limits,
                cfg.n_warmup,
                cfg.n_reps,
                cfg.exhaustive,
                device_queue,
            ),
        )

    grade_pool = start_grade_pool()
    # Delete the build folders of configs that were compiled and graded
    cleaner = cf.ThreadPoolExecutor(1, thread_name_prefix="rm-build")
    removals: list[cf.Future[None]] = []

    def discard(folder: str | None) -> None:
        if folder is not None and not cfg.keep_builds:
            removals.append(cleaner.submit(lambda: shutil.rmtree(folder)))

    # A graded candidate's library stays mapped in its grade worker (a C++ library is rarely unloadable), and NFS
    # refuses to remove a folder holding a mapped file. Graded folders wait here until their pool's workers exit:
    # the pool is recycled after GRADES_PER_WORKER grades per slot.
    mapped: list[str] = []
    recycle_after = None if cfg.keep_builds else GRADES_PER_WORKER * n_slots

    def recycle_due() -> bool:
        return recycle_after is not None and len(mapped) + len(grade_futs) >= recycle_after

    def recycle_grade_pool() -> cf.ProcessPoolExecutor:
        grade_pool.shutdown(wait=True)
        for folder in mapped:
            discard(folder)
        mapped.clear()
        return start_grade_pool()

    root_ms = None

    def log_fields() -> dict[str, Any]:
        """The :class:`SearchResult` fields that record how the search went."""
        return {
            "evaluations": evaluations,
            "exhaustive": cfg.exhaustive,
            "root_ms": root_ms,
            "probes": screening.probes,
            "site_limits": screening.site_limits,
            "safe_format": screening.safe_format,
            "sensitivity": screening.sensitivity,
            "screening_s": screening_s,
            "duration_s": time.monotonic() - t0,
            "run_id": run_id,
        }

    try:
        # Root first: the feasibility floor and the speedup denominator.
        visited.add(vec(root))
        origin[vec(root)] = "root"
        note_inferred(root, root_key)
        stats["evaluated"] += 1
        root_folder, mix_of[root_key] = compile_pool.submit(
            _compile_task, root
        ).result()
        stats["compiled"] += 1
        root_errors, root_perf = grade_pool.submit(
            _grade_task, root_folder, reported(root)
        ).result()
        stats["graded"] += 1
        mapped.append(root_folder)
        errors_cache[root_key] = root_errors
        if not _feasible(root_errors, limits, cfg.budget):
            record(root, "infeasible", errors=root_errors, perf=root_perf)
            return _finish(
                SearchResult(
                    best=None,
                    best_ms=None,
                    speedup=None,
                    objective=cfg.objective,
                    knobs=knobs,
                    limits=limits,
                    n_evaluated=stats["evaluated"],
                    n_pruned=0,
                    n_timed=0,
                    unsatisfiable=True,
                    **log_fields(),
                ),
                cfg,
                exp,
                store,
            )
        # Feasible root cleared the numeric limits, so the worker timed it.
        assert root_perf is not None
        perf_cache[root_key] = root_perf
        stats["timed"] += 1
        root_ms = _objective_ms(root_perf, cfg.objective)
        record(root, "feasible", errors=root_errors, perf=root_perf)
        update_best(root, root_perf, cached=False)
        outcome[vec(root)] = True
        if cfg.prune_above_feasible:
            feasible.append(vec(root))

        chains: list[_Chain] = []
        if cfg.exhaustive:
            # Every config of the lattice; the root is already visited.
            for rungs in itertools.product(*(k.domain for k in knobs)):
                push(dict(zip(names, rungs, strict=True)), "exhaustive")
        else:
            # Seeds: per-input safe candidates, a chain per wide seed, then neighbours.
            for name, fmt in screening.safe_format.items():
                if name in root:
                    cand = dict(root)
                    cand[name] = fmt
                    push(cand, "seed")
            goals = {
                "safe": {n: f for n, f in screening.safe_format.items() if n in root}
            }
            for fmt in ("fp32", "fp16"):
                goals[fmt] = {
                    n: fmt for n in names if fmt in rung[n] and fmt != highest[n]
                }
            chains = [
                _Chain(label, base=root, open=goal) for label, goal in goals.items()
            ]
            for chain in chains:
                chain_try(chain, chain.open)
            expand(root)

        def subscribe(config: Config, key: CanonicalKey) -> None:
            """Settle a keyed config: skipped, dedup hit, known build failure, or
            subscribed to its program's job (started if none is in flight)."""
            note_inferred(config, key)
            if skip(config):
                return
            if key in errors_cache:
                stats["cached"] += 1
                integrate(config, key, errors_cache[key], None, cached=True)
                return
            if key in failed_keys:  # same program, same build failure
                stats["failed"] += 1
                record(config, "failed", cached=True)
                resolve(config, False)
                return
            job = jobs.get(key)
            if job is None:
                job = jobs[key] = _Job(key)
                stats["evaluated"] += 1
                compile_futs[compile_pool.submit(_compile_task, config)] = job
            job.configs.append(config)
            job_of[vec(config)] = job
            if job.state == "ready":  # the new subscriber may rank it higher
                ready.put(key, job_rank(job), job)

        def fail(configs: list[Config], exc: Exception) -> None:
            """Record configs whose program never came to be: neither feasible nor infeasible."""
            text = f"{type(exc).__name__}: {exc}"
            pins = reported(configs[0])
            failures.append(SearchFailure(precision=pins, error=text))
            warnings.warn(f"Skipping config {pins}: it failed to build.\n{text}", stacklevel=3)
            for i, config in enumerate(configs):
                stats["failed"] += 1
                record(config, "failed", cached=i > 0)
                resolve(config, False)

        def finish(job: _Job) -> None:
            """Retire ``job``: nothing waits on it any more."""
            del jobs[job.key]
            for v in [v for v, j in job_of.items() if j is job]:
                del job_of[v]

        budget_hit = False
        while True:
            # A chain whose last results all came back stale waits on nothing:
            # it goes on from its current state.
            for chain in chains:
                if not chain.done and not waiting(chain):
                    chain_try(chain, chain.open)
            if not (
                (queue and not budget_hit)
                or key_futs
                or compile_futs
                or ready
                or grade_futs
            ):
                break
            # Hand built jobs to free measurement slots first, re-checking their
            # configs: results that landed while it was building may have pruned
            # or covered them, sparing its measurement.
            if recycle_due() and not grade_futs:
                grade_pool = recycle_grade_pool()
            while ready and len(grade_futs) < n_slots and not recycle_due():
                job = ready.pop()
                job.configs = [c for c in job.configs if not skip(c)]
                if not job.configs:  # all pruned or covered while it was built
                    finish(job)
                    stats["pruned_built"] += 1
                    discard(job.build_folder)
                    continue
                job.state = "grading"
                graded = reported(job.configs[0])
                grade_futs[grade_pool.submit(_grade_task, job.build_folder, graded)] = (
                    job
                )

            # Feed the compile pool from the queue; each config is keyed first.
            # Stop when the compile pool is full, the lookahead is reached, or the budget is hit.
            while (
                queue
                and not budget_hit
                and len(key_futs) + len(compile_futs) < n_compilers
                and len(key_futs) + len(compile_futs) + len(ready) < lookahead
            ):
                if cfg.compute_budget is not None:
                    if stats["evaluated"] >= cfg.compute_budget:
                        budget_hit = True
                        break
                    # Each config still being keyed may use one more unit of the
                    # budget (or turn out a dedup hit); wait for those first.
                    if stats["evaluated"] + len(key_futs) >= cfg.compute_budget:
                        break
                config = queue.pop()
                if skip(config):
                    continue
                key_futs[compile_pool.submit(_key_task, config)] = config

            if not key_futs and not compile_futs and not grade_futs:
                continue  # nothing in flight: back to the top, which may end the search
            in_flight: list[cf.Future[Any]] = [*key_futs, *compile_futs, *grade_futs]
            done, _ = cf.wait(
                in_flight,
                return_when=cf.FIRST_COMPLETED,
            )
            for fut in done:
                if fut in key_futs:
                    config = key_futs.pop(fut)
                    try:
                        key = fut.result()
                    except PrecisionRefusedError as exc:
                        fail([config], exc)
                    else:
                        subscribe(config, key)
                    continue
                if fut in compile_futs:
                    job = compile_futs.pop(fut)
                    try:
                        job.build_folder, mix_of[job.key] = fut.result()
                    except _CONFIG_FAILURES as exc:
                        failed_keys.add(job.key)
                        finish(job)
                        fail(job.configs, exc)
                        continue
                    stats["compiled"] += 1
                    job.state = "ready"
                    ready.put(job.key, job_rank(job), job)
                    continue
                job = grade_futs.pop(fut)
                errors, perf = fut.result()
                stats["graded"] += 1
                assert job.build_folder is not None, "a graded job was compiled"
                mapped.append(job.build_folder)
                errors_cache[job.key] = errors
                finish(job)
                first, *rest = job.configs
                integrate(first, job.key, errors, perf)
                for config in rest:  # same program: a dedup hit on its result
                    subscribe(config, job.key)
        if queue:
            print(
                f"[budget] compute budget reached: {len(queue)} queued configs "
                "left unexplored",
                flush=True,
            )
    finally:
        # cancel_futures: on an interrupt or error, compiles still queued never start
        compile_pool.shutdown(wait=True, cancel_futures=True)
        grade_pool.shutdown(wait=True, cancel_futures=True)
        shutil.rmtree(samples_dir, ignore_errors=True)
        for folder in mapped:
            discard(folder)
        for job in jobs.values():
            if job.build_folder is not None:
                discard(job.build_folder)
        cleaner.shutdown(wait=True)
        for removal in removals:
            removal.result()  # a build folder that cannot be removed is an error, not a leftover

    result = SearchResult(
        best=best[0],
        best_ms=best_ms[0],
        speedup=(root_ms / best_ms[0]) if root_ms and best_ms[0] else None,
        objective=cfg.objective,
        knobs=knobs,
        limits=limits,
        n_evaluated=stats["evaluated"],
        n_pruned=stats["pruned"],
        n_timed=stats["timed"],
        candidates=sorted(candidates, key=lambda c: c.objective_ms),
        failures=failures,
        **log_fields(),
    )
    return _finish(result, cfg, exp, store)


def _finish(
    result: SearchResult,
    cfg: SelectionSearchConfig,
    exp: ExperimentConfig,
    store: ResultStore | None,
) -> SearchResult:
    """Persist (if a store is given), print, and return the result."""
    if store is not None:
        _persist(store, cfg, result)
    print(format_search(result, name=cfg.name or exp.name))
    return result


def _persist(
    store: ResultStore,
    cfg: SelectionSearchConfig,
    record: SearchResult | SearchEvaluation,
) -> None:
    """Append one row of the search under its name."""
    exp = cfg.experiment
    store.add(
        cfg.name or exp.name,
        record,
        symbols=exp.symbols,
        scalars=exp.scalar_args,
        vectorization=resolve_vectorize_config(
            exp.target, exp.gpu_vectorize, exp.gpu_vectorize_config
        ),
    )


def format_search(result: SearchResult, name: str | None = None) -> str:
    """A short human-readable summary of a search."""
    head = f"=== search: {name} ===" if name else "=== search ==="
    out = [head]
    out.append(
        f"knobs={len(result.knobs)}  evaluated={result.n_evaluated}  "
        f"pruned={result.n_pruned}  timed={result.n_timed}  "
        f"failed={len(result.failures)}  objective={result.objective}  "
        f"time={result.duration_s:.0f}s{'  (exhaustive)' if result.exhaustive else ''}"
    )
    if result.unsatisfiable:
        out.append(
            "Budget unsatisfiable: even the all-highest configuration is over "
            "budget. Loosen the budget or raise the reference."
        )
        return "\n".join(out)

    highest = {k.name: k.highest for k in result.knobs}
    lowered = {n: f for n, f in (result.best or {}).items() if f != highest.get(n)}
    assign = (
        " ".join(f"{n}={f}" for n, f in sorted(lowered.items())) or "(nothing lowered)"
    )
    out.append(f"Fastest feasible found: {assign}")
    speed = f", {result.speedup:.2f}x over root" if result.speedup else ""
    out.append(f"  {result.best_ms:.4g} ms {result.objective}{speed}")

    if result.candidates:
        out.append("")
        out.append("--- measured feasible (fastest first) ---")
        mixes = [c.instruction_mix for c in result.candidates if c.instruction_mix]
        count_w = max((len(str(v)) for m in mixes for v in m.values()), default=1)
        rows = [
            [
                f"{c.objective_ms:>10.4g} ms  {c.speedup:>5.2f}x",
                _format_pins(c.precision),
                f"| inferred: {_format_inferred(c.inferred)}" if c.inferred else "",
                f"| mix: {format_mix(c.instruction_mix, count_w)}"
                if c.instruction_mix is not None
                else "",
            ]
            for c in result.candidates
        ]
        widths = [max(len(row[i]) for row in rows) for i in range(len(rows[0]))]
        for row in rows:
            cells = [c.ljust(w) for c, w in zip(row, widths, strict=True)]
            out.append(("  " + "  ".join(cells)).rstrip())

    if result.failures:
        out.append("")
        out.append(f"--- failed to build ({len(result.failures)}), skipped ---")
        for f in result.failures:
            out.append(f"  {_format_pins(f.precision)}")
            out.extend(f"    {line}" for line in f.error.splitlines())
    return "\n".join(out)
