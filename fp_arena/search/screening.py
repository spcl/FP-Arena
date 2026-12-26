# Copyright 2019-2026 ETH Zurich and the FP-Arena authors. All rights reserved.
"""
Screening: For each source (input) knob, perturb *that input only* on the baseline SDFG
with relative noise at fp16 and fp32 magnitude and measure the induced output
error.
"""

from __future__ import annotations

import math

from scipy import stats

from fp_arena.search.budget import (
    check,
    noise_floor,
    resolve_limits,
    resolve_site_limits,
)
from fp_arena.search.config import (
    ErrorBudget,
    ExperimentConfig,
    PerturbationAnalysisConfig,
)
from fp_arena.search.inputs import Noise
from fp_arena.search.knobs import Knob
from fp_arena.search.results import METRICS, ErrorStats, Record
from fp_arena.search.runner import _checked_outputs, run_perturbation
from fp_arena.search.store import ResultStore

#: Unit roundoff of fp16 / fp32 (half an ulp at 1.0).
FP16_ULP = 2.0**-11
FP32_ULP = 2.0**-24

#: Zero-mean unit noise: uniform on [-1, 1]. Scaled by the ulp per probe.
_UNIT_NOISE = stats.uniform(-1.0, 2.0)


class Screening(Record):
    """
    :param limits: the resolved whole-output budget thresholds, ``{metric: {array: limit}}``.
    :param site_limits: an equal error-amplitude share of ``limits`` for each source site.
    :param safe_format: ``{input: lowest format whose probe stays within its
        per-site budget share}``; inputs with no safe precision are absent.
    :param sensitivity: ``{input: worst fraction of its per-site limits its fp16
        probe consumes}``; ``> 1`` is over share, 1.0 if there is no fp16 probe.
    :param probes: what each probe measured, ``{format: {input: {output: stats}}}``.
    """

    limits: dict[str, dict[str, float]]
    site_limits: dict[str, dict[str, float]]
    safe_format: dict[str, str]
    sensitivity: dict[str, float]
    probes: dict[str, dict[str, dict[str, ErrorStats]]] = {}


def _severity(
    errors: dict[str, ErrorStats], limits: dict[str, dict[str, float]]
) -> float:
    """The worst fraction of any limit the probe consumes, as an error-amplitude ratio."""
    worst = 0.0
    for c in check(errors, limits):
        if not math.isfinite(c.limit):
            continue
        if METRICS[c.metric].higher_is_better:
            if c.value == math.inf:
                continue  # exact match: consumes nothing
            if math.isnan(c.value) or c.value == -math.inf:
                return math.inf
            worst = max(worst, 10.0 ** ((c.limit - c.value) / 20.0))
        else:
            if not math.isfinite(c.value):
                return math.inf
            if c.limit > 0.0:
                worst = max(worst, c.value / c.limit)
    return worst


def screen(
    experiment: ExperimentConfig,
    budget: ErrorBudget,
    noise: dict[str, Noise],
    source_knobs: list[Knob],
    n_samples: int,
    store: ResultStore | None = None,
) -> Screening:
    """
    Resolve the budget thresholds and probe every source knob at fp16 and fp32.
    """
    outputs = _checked_outputs(experiment)
    unknown = set(budget.arrays or ()) - set(outputs)
    if unknown:
        raise ValueError(f"ErrorBudget.arrays names {sorted(unknown)}, which are not checked outputs; known: {outputs}")
    metrics: list[str] = sorted({*budget.limits, *(budget.from_perturbation or {})})
    floor: dict[str, dict[str, float]] = {}
    if budget.from_perturbation:
        base = run_perturbation(
            PerturbationAnalysisConfig(
                experiment, noise=noise, precisions=[{}], n_samples=n_samples
            ),
            store=store,
        )
        floor = noise_floor(base, metrics)
    arrays = budget.arrays or outputs
    limits = resolve_limits(budget, floor, arrays)
    site_limits = resolve_site_limits(limits, max(1, len(source_knobs)))

    probes: dict[str, dict[str, dict[str, ErrorStats]]] = {}
    for fmt, ulp in (("fp16", FP16_ULP), ("fp32", FP32_ULP)):
        wanted = [k.name for k in source_knobs if fmt in k.domain[:-1]]
        probes[fmt] = {}
        for name in wanted:
            results = run_perturbation(
                PerturbationAnalysisConfig(
                    experiment,
                    noise={name: Noise(relative=ulp, relative_dist=_UNIT_NOISE)},
                    precisions=[{}],
                    n_samples=n_samples,
                ),
                store=store,
            )
            probes[fmt].update({r.perturbed: r.errors for r in results})

    safe_format: dict[str, str] = {}
    sensitivity: dict[str, float] = {}
    for knob in source_knobs:
        name = knob.name
        for fmt in knob.domain[:-1]:  # low precision to high, skipping the highest
            errors = probes.get(fmt, {}).get(name)
            if errors is not None and all(c.ok for c in check(errors, site_limits)):
                safe_format[name] = fmt
                break
        errors16 = probes.get("fp16", {}).get(name)
        sensitivity[name] = (
            _severity(errors16, site_limits) if errors16 is not None else 1.0
        )

    _report(source_knobs, site_limits, floor, probes, safe_format, sensitivity)
    return Screening(
        limits=limits,
        site_limits=site_limits,
        safe_format=safe_format,
        sensitivity=sensitivity,
        probes=probes,
    )


def _report(
    source_knobs: list[Knob],
    limits: dict[str, dict[str, float]],
    floor: dict[str, dict[str, float]],
    probes: dict[str, dict[str, dict[str, ErrorStats]]],
    safe_format: dict[str, str],
    sensitivity: dict[str, float],
) -> None:
    """Print per-site budget shares and what each probe measured, least sensitive first."""
    print("=== screening ===", flush=True)
    for metric in sorted(limits):
        for array, limit in sorted(limits[metric].items()):
            value = floor.get(metric, {}).get(array)
            derived = f"  (noise floor {value:.4g})" if value is not None else ""
            relation = ">=" if METRICS[metric].higher_is_better else "<="
            print(
                f"  per-site budget: {metric} {array} {relation} {limit:.4g}{derived}"
            )
    print("  probe severity = worst fraction of a per-site share consumed; 1 is at the share")
    for knob in sorted(source_knobs, key=lambda k: sensitivity.get(k.name, 0.0)):
        cells = []
        for fmt in ("fp16", "fp32"):
            errors = probes.get(fmt, {}).get(knob.name)
            if errors is None:
                continue
            ok = all(c.ok for c in check(errors, limits))
            severity = _severity(errors, limits)
            cells.append(f"{fmt} {severity:>10.3g} {'ok  ' if ok else 'OVER'}")
        probed = "  ".join(cells) or "not probed"
        print(
            f"  {knob.name:<20} {probed:<42} -> {safe_format.get(knob.name, '(none)')}",
            flush=True,
        )
    print(
        f"  {len(safe_format)}/{len(source_knobs)} inputs have a safe format; "
        "each is seeded as a candidate; chains lower all safe, all fp32 and all fp16",
        flush=True,
    )
