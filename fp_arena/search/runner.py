# Copyright 2019-2026 ETH Zurich and the FP-Arena authors. All rights reserved.
"""
Drivers that execute the experiment kinds.

* :func:`run_performance` -- compile each precision point and time it.
* :func:`run_error` -- dual-execute each point against a high-precision reference (lockstep on identical inputs).
* :func:`run_perturbation` -- perturb one input at a time and compare against the clean run at the same precision point.
"""

from __future__ import annotations

import hashlib
import math
import uuid
from dataclasses import dataclass
from typing import Any

import dace
import numpy as np
from dace.codegen.compiled_sdfg import CompiledSDFG
from tqdm.auto import tqdm

from fp_arena.search.config import (
    ErrorAnalysisConfig,
    ExperimentConfig,
    PerformanceAnalysisConfig,
    PerturbationAnalysisConfig,
    PrecisionMap,
)
from fp_arena.search.inputs import check_noise, make_call_args
from fp_arena.search.results import (
    ErrorResult,
    ErrorStats,
    PerfResult,
    PerturbationResult,
)
from fp_arena.search.retarget import (
    apply_precision,
    apply_reference,
    apply_target,
    fresh_sdfg,
    resolve_vectorize_config,
)
from fp_arena.search.store import ResultStore
from fp_arena.search.timers import (
    insert_timers,
    phase_breakdown,
    read_timers,
    reset_timers,
)


def _copy_args(args: dict[str, Any]) -> dict[str, Any]:
    """Independent copy of the array arguments; scalars/symbols pass through."""
    return {
        k: (np.array(v, copy=True) if isinstance(v, np.ndarray) else v)
        for k, v in args.items()
    }


def _reset_arrays(
    working: dict[str, Any], source: dict[str, Any], names: set[str] | None = None
) -> None:
    """Refill ``working``'s array buffers in place from ``source`` (only ``names``, if given)."""
    for k, v in source.items():
        if isinstance(v, np.ndarray) and (names is None or k in names):
            working[k][...] = v


def _sample_rngs(seed: int, n: int) -> list[np.random.Generator]:
    """
    ``n`` independent, reproducible per-sample generators from one base seed.
    """
    return [
        np.random.default_rng(child) for child in np.random.SeedSequence(seed).spawn(n)
    ]


def merge_moments(
    n: int, mean: float, m2: float, n_b: int, mean_b: float, m2_b: float
) -> tuple[float, float]:
    """Mean and sum of squared deviations of two merged samples (sizes ``n``, ``n_b``)."""
    total = n + n_b
    delta = mean_b - mean
    return mean + delta * n_b / total, m2 + m2_b + delta * delta * n * n_b / total


def ratio(num: float, den: float) -> float:
    """``num/den`` with the zero-reference convention: ``0/0 -> 0``, ``x/0 -> inf``."""
    if den > 0.0:
        return num / den
    return 0.0 if num <= 0.0 else math.inf


@dataclass(slots=True)
class ErrorAccumulator:
    """Running error statistics over (reference, candidate) array pairs."""

    abs_sum: float = 0.0
    abs_count: int = 0
    abs_max: float = 0.0
    rel_sum: float = 0.0
    rel_count: int = 0
    rel_max: float = 0.0
    sq_err_sum: float = 0.0
    sq_ref_sum: float = 0.0
    ref_abs_sum: float = 0.0
    ref_abs_max: float = 0.0
    # Running count, means and sums of squared deviations of r and of e, for snr_var
    var_count: int = 0
    ref_mean: float = 0.0
    ref_m2: float = 0.0
    err_mean: float = 0.0
    err_m2: float = 0.0
    err_nonfinite: bool = False

    def add(self, ref: np.ndarray, cand: np.ndarray) -> None:
        """Fold one array pair into the statistics."""
        r = np.asarray(ref, dtype=np.float64).ravel()
        c = np.asarray(cand, dtype=np.float64).ravel()
        if r.size:
            self.add_moments(r, c - r)
        diff = np.abs(c - r)
        diff = np.where(np.isnan(diff), np.inf, diff)
        denom = np.abs(r)
        if diff.size:
            self.abs_sum += float(diff.sum())
            self.abs_count += int(diff.size)
            self.abs_max = max(self.abs_max, float(diff.max()))
            with np.errstate(over="ignore"):
                self.sq_err_sum += float(np.square(diff).sum())
                self.sq_ref_sum += float(np.square(r).sum())
            self.ref_abs_sum += float(denom.sum())
            self.ref_abs_max = max(self.ref_abs_max, float(denom.max()))
        mask = denom > 0
        with np.errstate(invalid="ignore"):
            rel = diff[mask] / denom[mask]
        rel = np.where(np.isnan(rel), np.inf, rel)
        if rel.size:
            self.rel_sum += float(rel.sum())
            self.rel_count += int(rel.size)
            self.rel_max = max(self.rel_max, float(rel.max()))

    def add_moments(self, r: np.ndarray, err: np.ndarray) -> None:
        if not np.isfinite(err).all():
            self.err_nonfinite = True
            return
        ref_mean, err_mean = float(r.mean()), float(err.mean())
        # Saturation is intentional: stats() maps non-finite variance to the SNR edge cases
        with np.errstate(over="ignore"):
            ref_m2 = float(np.square(r - ref_mean).sum())
            err_m2 = float(np.square(err - err_mean).sum())
        n = self.var_count
        self.ref_mean, self.ref_m2 = merge_moments(
            n, self.ref_mean, self.ref_m2, r.size, ref_mean, ref_m2
        )
        self.err_mean, self.err_m2 = merge_moments(
            n, self.err_mean, self.err_m2, r.size, err_mean, err_m2
        )
        self.var_count = n + r.size

    def stats(self) -> ErrorStats:
        err_power = self.sq_err_sum
        ref_power = self.sq_ref_sum
        if err_power <= 0.0:
            snr = math.inf
        elif (
            ref_power <= 0.0
            or not math.isfinite(ref_power)
            or not math.isfinite(err_power)
        ):
            snr = -math.inf
        else:
            snr = 10.0 * math.log10(ref_power / err_power)

        err_var = self.err_m2 / self.var_count if self.var_count else 0.0
        ref_var = self.ref_m2 / self.var_count if self.var_count else 0.0
        if self.err_nonfinite or not math.isfinite(err_var):
            # A non-finite error, or finite errors whose variance overflows (e.g. near 1e154)
            snr_var = -math.inf
        elif err_var <= 0.0:
            snr_var = math.inf
        elif ref_var <= 0.0 or not math.isfinite(ref_var):
            snr_var = -math.inf
        else:
            snr_var = 10.0 * math.log10(ref_var / err_var)
        l2 = math.sqrt(err_power)
        return ErrorStats(
            abs_mean=self.abs_sum / self.abs_count if self.abs_count else 0.0,
            rel_mean=self.rel_sum / self.rel_count if self.rel_count else 0.0,
            rel_max=self.rel_max,
            l1=self.abs_sum,
            l2=l2,
            linf=self.abs_max,
            l1_norm=ratio(self.abs_sum, self.ref_abs_sum),
            l2_norm=ratio(l2, math.sqrt(ref_power)),
            linf_norm=ratio(self.abs_max, self.ref_abs_max),
            snr=snr,
            snr_var=snr_var,
        )


def format_pins(precision: PrecisionMap) -> str:
    """One config's pins, sorted; ``(root)`` for the unmodified program."""
    return " ".join(f"{k}={v}" for k, v in sorted(precision.items())) or "(root)"


def _output_arrays(sdfg: dace.SDFG) -> list[str]:
    """Non-transient written array names -- the arrays error metrics are reduced over."""
    _, writes = sdfg.read_and_write_sets()
    return sorted(
        name
        for name in writes
        if name in sdfg.arrays
        and isinstance(sdfg.arrays[name], dace.data.Array)
        and not sdfg.arrays[name].transient
    )


def _checked_outputs(
    experiment: ExperimentConfig, sdfg: dace.SDFG | None = None
) -> list[str]:
    """The written arrays of ``sdfg`` (default: the program) plus the experiment's derived outputs."""
    checked = sdfg if sdfg is not None else experiment.program
    written = _output_arrays(checked)
    for name in written:
        if checked.arrays[name].dtype in (dace.complex64, dace.complex128):
            raise TypeError(f"Output {name!r} is complex: the error metrics are defined for real arrays only")
    clash = set(written) & set(experiment.derived_outputs)
    if clash:
        raise ValueError(f"Derived outputs {sorted(clash)} shadow written arrays")
    return written + sorted(experiment.derived_outputs)


def _collect_outputs(
    experiment: ExperimentConfig, args: dict[str, Any], names: list[str]
) -> dict[str, Any]:
    """``names``' values after a run: written arrays from ``args``, derived ones computed from it."""
    derived = experiment.derived_outputs
    return {
        name: derived[name](args) if name in derived else args[name] for name in names
    }


#: Length past which a pin tag becomes a hash.
_TAG_BUDGET = 120


def _pin_tag(pin_map: PrecisionMap) -> str:
    """Identifier-safe tag naming a precision point's build folder."""

    if not pin_map:
        return "baseline"
    tag = "_".join(f"{k}_{v}" for k, v in sorted(pin_map.items()))
    if len(tag) > _TAG_BUDGET:
        tag = f"pins_{hashlib.blake2b(tag.encode(), digest_size=6).hexdigest()}"
    return tag


def finish_build(experiment: ExperimentConfig, sdfg: dace.SDFG, tag: str) -> None:
    """Move ``sdfg`` to the experiment's target and give it its own build folder."""
    apply_target(
        sdfg,
        experiment.target,
        gpu_block_size=experiment.gpu_block_size,
        gpu_vectorize=experiment.gpu_vectorize,
        gpu_vectorize_config=experiment.gpu_vectorize_config,
        gpu_offload=experiment.gpu_offload,
    )
    safe = "".join(ch if ch.isalnum() else "_" for ch in tag)
    sdfg.name = f"{sdfg.name}_{safe}_{uuid.uuid4().hex[:8]}"


def compile_reference(
    experiment: ExperimentConfig, reference: str | dict[str, str]
) -> CompiledSDFG:
    """Build and compile the high-precision reference SDFG once."""
    sdfg = fresh_sdfg(experiment)
    apply_reference(sdfg, reference, experiment.promotion_rules)
    finish_build(experiment, sdfg, "reference")
    return sdfg.compile()


def build_candidate_sdfg(experiment: ExperimentConfig, pin_map: PrecisionMap) -> dace.SDFG:
    """
    Retarget one precision point into its own SDFG (unique build folder).

    Returns the SDFG, not the compiled handle, so the caller can insert timers
    (:func:`fp_arena.search.timers.insert_timers`) before ``.compile()``.
    """
    sdfg = fresh_sdfg(experiment)
    apply_precision(sdfg, pin_map, experiment.promotion_rules, experiment.storage_only)
    finish_build(experiment, sdfg, _pin_tag(pin_map))
    return sdfg


def compile_candidate(
    experiment: ExperimentConfig, pin_map: PrecisionMap
) -> CompiledSDFG:
    """Build and compile one precision point."""
    return build_candidate_sdfg(experiment, pin_map).compile()


def measure(
    sdfg: dace.SDFG,
    csdfg: CompiledSDFG,
    categories: list[str],
    experiment: ExperimentConfig,
    n_warmup: int,
    n_reps: int,
    rng: np.random.Generator,
    noise: dict[str, Any] | None = None,
    initial_args: dict[str, Any] | None = None,
    written: set[str] | None = None,
) -> dict[str, Any]:
    """
    Run ``n_warmup`` untimed then ``n_reps`` timed invocations, then reduce the
    timer buffer into the per-rep :class:`PerfResult` timing kwargs.

    The buffer is reset up front, so earlier invocations of ``csdfg`` (e.g. the
    search's error grading) are discarded -- only the reps here are timed.
    ``csdfg`` is finalized here; the caller must not run or finalize it again.

    ``initial_args`` reuses inputs the caller already built.
    """
    reset_timers(csdfg)
    if initial_args is None:
        initial_args = make_call_args(sdfg, experiment, rng, noise)
    args = _copy_args(initial_args)
    for _ in range(n_warmup):
        _reset_arrays(args, initial_args, written)
        csdfg(**args)
    for _ in range(n_reps):
        _reset_arrays(args, initial_args, written)
        csdfg(**args)
    buf = read_timers(csdfg, len(categories))
    csdfg.finalize()
    return phase_breakdown(categories, buf, n_reps)


def run_performance(
    cfg: PerformanceAnalysisConfig, store: ResultStore | None = None
) -> list[PerfResult]:
    """Time each precision point, optionally appending to ``store``."""
    results: list[PerfResult] = []
    target = cfg.experiment.target
    vectorization = resolve_vectorize_config(
        target, cfg.experiment.gpu_vectorize, cfg.experiment.gpu_vectorize_config
    )
    # Run all GPU work on the default stream, as the search does.
    prev_streams = dace.Config.get("compiler", "cuda", "max_concurrent_streams")
    if target == "gpu":
        dace.Config.set("compiler", "cuda", "max_concurrent_streams", value=-1)

    points = tqdm(cfg.precisions, desc="performance", unit="pt")
    try:
        for pin_map in points:
            points.set_postfix_str(format_pins(pin_map))
            sdfg = build_candidate_sdfg(cfg.experiment, pin_map)
            categories = insert_timers(sdfg, target)
            csdfg = sdfg.compile()
            rng = _sample_rngs(cfg.experiment.seed, 1)[0]
            breakdown = measure(
                sdfg,
                csdfg,
                categories,
                cfg.experiment,
                cfg.n_warmup,
                cfg.n_reps,
                rng,
                cfg.noise,
            )

            result = PerfResult(
                precision=dict(pin_map),
                seed=cfg.experiment.seed,
                **breakdown,
            )
            results.append(result)
            if store is not None:
                store.add(
                    cfg.experiment.name,
                    result,
                    symbols=cfg.experiment.symbols,
                    scalars=cfg.experiment.scalar_args,
                    vectorization=vectorization,
                )
    finally:
        dace.Config.set(
            "compiler", "cuda", "max_concurrent_streams", value=prev_streams
        )
    return results


def run_perturbation(
    cfg: PerturbationAnalysisConfig, store: ResultStore | None = None
) -> list[PerturbationResult]:
    """
    Measure per-array output sensitivity to input noise: for each precision
    point, execute clean and perturbed inputs (one noisy array at a time) on the
    same compiled SDFG and reduce the output deviation over ``cfg.n_samples``
    input realisations. One result per (precision point, perturbed input).
    """
    if not cfg.noise:
        raise ValueError(
            "PerturbationAnalysisConfig.noise must name at least one input array"
        )
    exp = cfg.experiment
    results: list[PerturbationResult] = []
    vectorization = resolve_vectorize_config(
        exp.target, exp.gpu_vectorize, exp.gpu_vectorize_config
    )
    points = tqdm(cfg.precisions, desc="perturbation", unit="pt")
    for pin_map in points:
        points.set_postfix_str(format_pins(pin_map))
        sdfg = build_candidate_sdfg(exp, pin_map)
        csdfg = sdfg.compile()

        reads, _ = sdfg.read_and_write_sets()
        check_noise(sdfg, cfg.noise, reads)
        outputs = _checked_outputs(exp, sdfg)
        acc = {pert: {out: ErrorAccumulator() for out in outputs} for pert in cfg.noise}

        for rng in tqdm(
            _sample_rngs(exp.seed, cfg.n_samples),
            desc="samples",
            unit="smp",
            leave=False,
        ):
            clean_args = make_call_args(sdfg, exp, rng, reads=reads)
            base_args = _copy_args(clean_args)
            csdfg(**base_args)
            base_out = _collect_outputs(exp, base_args, outputs)
            for pert_name, pert_noise in cfg.noise.items():
                pert_args = _copy_args(clean_args)
                pert_args[pert_name] = pert_noise.apply(clean_args[pert_name], rng)
                csdfg(**pert_args)
                pert_out = _collect_outputs(exp, pert_args, outputs)
                for out in outputs:
                    acc[pert_name][out].add(base_out[out], pert_out[out])

        for pert_name in cfg.noise:
            result = PerturbationResult(
                precision=dict(pin_map),
                perturbed=pert_name,
                errors={out: a.stats() for out, a in acc[pert_name].items()},
                n_samples=cfg.n_samples,
                seed=exp.seed,
            )
            results.append(result)
            if store is not None:
                store.add(
                    exp.name,
                    result,
                    symbols=exp.symbols,
                    scalars=exp.scalar_args,
                    vectorization=vectorization,
                )
    return results


def run_error(
    cfg: ErrorAnalysisConfig, store: ResultStore | None = None
) -> list[ErrorResult]:
    """
    Measure per-array error of each precision point, optionally appending to
    ``store`` database.

    Samples are the outer loop: every point is compiled up front, then each
    input realisation is executed by the reference and by every candidate in
    lockstep and folded into that point's accumulator. Only one sample is ever
    resident, so memory is flat in ``n_samples``.
    """
    exp = cfg.experiment
    results: list[ErrorResult] = []
    vectorization = resolve_vectorize_config(
        exp.target, exp.gpu_vectorize, exp.gpu_vectorize_config
    )
    reads, _ = exp.program.read_and_write_sets()
    outputs = _checked_outputs(exp)

    ref_csdfg = compile_reference(exp, cfg.reference)
    candidates = [
        compile_candidate(exp, pin_map)
        for pin_map in tqdm(cfg.precisions, desc="compiling", unit="pt")
    ]
    # One accumulator per (precision point, written array); the samples fold in.
    accs = [{name: ErrorAccumulator() for name in outputs} for _ in cfg.precisions]

    for rng in tqdm(
        _sample_rngs(exp.seed, cfg.n_samples),
        desc="error",
        unit="smp",
        total=cfg.n_samples,
    ):
        args = make_call_args(exp.program, exp, rng, cfg.noise, reads=reads)
        ref_args = _copy_args(args)
        ref_csdfg(**ref_args)
        # Only the reference's written arrays are compared against; dropping the
        # rest keeps the read-only inputs from being held a third time over.
        ref_out = _collect_outputs(exp, ref_args, outputs)
        del ref_args
        cand_args = _copy_args(args)
        points = tqdm(cfg.precisions, desc="points", unit="pt", leave=False)
        for i, pin_map in enumerate(points):
            points.set_postfix_str(format_pins(pin_map))
            _reset_arrays(cand_args, args)
            candidates[i](**cand_args)
            cand_out = _collect_outputs(exp, cand_args, outputs)
            for name in outputs:
                accs[i][name].add(ref_out[name], cand_out[name])

    if cfg.n_samples > 0:
        # Release each point's persistent (on GPU, device-resident) state.
        ref_csdfg.finalize()
        for csdfg in candidates:
            csdfg.finalize()

    for pin_map, acc in zip(cfg.precisions, accs):
        result = ErrorResult(
            precision=dict(pin_map),
            errors={name: a.stats() for name, a in acc.items()},
            n_samples=cfg.n_samples,
            seed=exp.seed,
        )
        results.append(result)
        if store is not None:
            store.add(
                exp.name,
                result,
                symbols=exp.symbols,
                scalars=exp.scalar_args,
                vectorization=vectorization,
            )
    return results
