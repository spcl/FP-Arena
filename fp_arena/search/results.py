# Copyright 2019-2026 ETH Zurich and the FP-Arena authors. All rights reserved.
"""
Result records returned by the analysis drivers, one per precision point. Each is
a pydantic model, stored and loaded as JSON by the results database.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum

from pydantic import BaseModel, ConfigDict

from fp_arena.search.config import PrecisionMap
from fp_arena.search.knobs import Knob


class Record(BaseModel):
    """
    Base of the stored records. Non-finite floats (a ``-inf`` SNR) are written as
    the JSON constants ``-Infinity`` / ``NaN`` and read back.
    """

    model_config = ConfigDict(extra="forbid", ser_json_inf_nan="constants")


class ErrorStats(Record):
    """
    Error metrics of an array versus a reference, reduced over elements and samples.

    Calculations use the error vector `e` (array - reference) and the reference vector `r`.

    Metrics
    -------
    abs_mean  : Mean(|e|)

    rel_mean  : Mean(|e| / |r|)
    rel_max   : Max(|e| / |r|)

    l1        : sum(|e|)
    l2        : sqrt(sum(e**2))
    linf      : max(|e|)

    l1_norm   : sum(|e|) / sum(|r|)
    l2_norm   : sqrt(sum(e**2)) / sqrt(sum(r**2))
    linf_norm : max(|e|) / max(|r|)
    snr       : 10 * log10(sum(r**2) / sum(e**2))
    snr_var   : 10 * log10(Var(r) / Var(e))
    """

    abs_mean: float
    rel_mean: float
    rel_max: float
    l1: float
    l2: float
    linf: float
    l1_norm: float
    l2_norm: float
    linf_norm: float
    snr: float
    snr_var: float

    def metric(self, name: str) -> float:
        """:returns: the value of the metric ``name`` (a field of this class)."""
        return float(vars(self)[name])


def proportional(floor: float, factor: float) -> float:
    """``factor`` times the error, for a metric that is linear in the error."""
    return floor * factor


def power_decibels(floor: float, factor: float) -> float:
    """
    ``factor`` times the error, for a power ratio in dB: scaling the error
    vector by ``factor`` scales its power by ``factor**2``, i.e. costs
    ``20*log10(factor)`` dB.
    """
    return floor - 20.0 * math.log10(factor)


@dataclass(frozen=True)
class Metric:
    """
    How one :class:`ErrorStats` field behaves as a budget constraint.

    :param higher_is_better: whether a *larger* value means the more accurate
        result. Sets the direction of every comparison against a limit.
    :param scale: turns a measured error into the limit meaning "allow
        ``factor`` times that much error", as ``(floor, factor) -> limit``.
    """

    higher_is_better: bool = False
    scale: Callable[[float, float], float] = proportional

    def better(self, a: float, b: float) -> float:
        """The more accurate of two values."""
        return max(a, b) if self.higher_is_better else min(a, b)

    def worse(self, a: float, b: float) -> float:
        """The less accurate of two values."""
        return min(a, b) if self.higher_is_better else max(a, b)

    def satisfies(self, value: float, limit: float) -> bool:
        """Whether ``value`` is inside ``limit``."""
        return value >= limit if self.higher_is_better else value <= limit


#: Every metric a budget can constrain, i.e. every :class:`ErrorStats` field.
#: A new field has to be entered here before it can be used as a constraint.
METRICS: dict[str, Metric] = {
    "abs_mean": Metric(),
    "rel_mean": Metric(),
    "rel_max": Metric(),
    "l1": Metric(),
    "l2": Metric(),
    "linf": Metric(),
    "l1_norm": Metric(),
    "l2_norm": Metric(),
    "linf_norm": Metric(),
    "snr": Metric(higher_is_better=True, scale=power_decibels),
    "snr_var": Metric(higher_is_better=True, scale=power_decibels),
}


class PerfResult(Record):
    """
    Per-repetition phase timings (milliseconds) for one precision point, with
    ``total = h2d + cast_in + kernel + cast_out + d2h``. Only raw lists are kept;
    derive medians/etc. from them.
    """

    precision: PrecisionMap
    total_times: list[float] = []
    h2d_times: list[float] = []  # host->device transfer (GPU only)
    d2h_times: list[float] = []  # device->host transfer (GPU only)
    cast_in_times: list[float] = []  # input precision cast
    cast_out_times: list[float] = []  # output precision cast
    kernel_times: list[float] = []  # compute
    seed: int = 0

    def times(self, phase: str) -> list[float]:
        """:returns: the repetition timings of ``phase`` (``total``, ``kernel``, ...)."""
        times: list[float] = vars(self)[f"{phase}_times"]
        return times


class ErrorResult(Record):
    """Per-array error for one precision point."""

    precision: PrecisionMap
    errors: dict[str, ErrorStats]
    n_samples: int
    seed: int = 0


class PerturbationResult(Record):
    """
    Per-array output deviation induced by perturbing the single input
    ``perturbed``, versus the clean run at the same precision point.
    """

    precision: PrecisionMap
    perturbed: str
    errors: dict[str, ErrorStats]
    n_samples: int
    seed: int = 0


class ConstraintResult(Record):
    """
    One budget constraint checked on one output array of one precision point.

    ``ok`` is set if ``value`` stays inside ``limit``, in whichever direction
    the metric's :class:`Metric` calls accurate.
    """

    metric: str
    array: str
    value: float
    limit: float
    ok: bool


class SearchCandidate(Record):
    """One feasible config the selection *search* measured."""

    #: The pins that rebuild its program, ``{}`` for the unmodified one. Left out are only
    #: inputs kept at their own precision that the program does not write.
    precision: PrecisionMap
    objective_ms: float
    #: Speedup over the all-highest root.
    speedup: float
    #: The precision the propagation left each unpinned array at.
    inferred: PrecisionMap = {}
    #: Static fp instruction count per precision, from the PTX (GPU builds only).
    instruction_mix: dict[str, int] | None = None


class SearchFailure(Record):
    """One config the search could not evaluate because it failed to build or the precision pass refused."""

    #: The pins of the config that failed.
    precision: PrecisionMap
    #: The exception's type and message.
    error: str


class Outcome(StrEnum):
    """How the search settled a config."""

    FEASIBLE = "feasible"
    INFEASIBLE = "infeasible"
    PRUNED = "pruned"
    COVERED = "covered"
    FAILED = "failed"


class SearchEvaluation(Record):
    """
    One config the search settled, in the order it was settled.

    ``outcome`` is ``FEASIBLE`` or ``INFEASIBLE`` after grading. A ``cached`` config was graded through an
    earlier program of the same canonical key. ``PRUNED`` lowers an infeasible config at least as far.
    ``COVERED`` is lowered at least as far by a feasible config (``prune_above_feasible`` only). ``FAILED`` did
    not build. The last three have no errors and no timing.

    The search stores each one as its own row as soon as it is settled, so the
    log of a search that is killed before it finishes is kept.
    """

    #: The pins that rebuild its program, ``{}`` for the unmodified one. Left out are only
    #: inputs kept at their own precision that the program does not write.
    precision: PrecisionMap
    #: The precision the propagation left each unpinned array at (empty if not keyed).
    inferred: PrecisionMap
    outcome: Outcome
    #: The search run it belongs to, :attr:`SearchResult.run_id`.
    run_id: str
    #: What queued it first: ``root``, ``seed``, ``neighbor``,
    #: ``chain:<label>`` or ``exhaustive``.
    origin: str
    #: Seconds since the search started.
    time_s: float
    #: A dedup hit: it took the result of an earlier config's program.
    cached: bool = False
    #: Per-output errors, if it was graded.
    errors: dict[str, ErrorStats] | None = None
    #: Median objective milliseconds, if it was timed.
    objective_ms: float | None = None
    #: Speedup over the all-highest root, if it was timed.
    speedup: float | None = None
    #: Every repetition of every phase, if it was timed.
    perf: PerfResult | None = None
    #: Static fp instruction count per precision, from the PTX (GPU builds only).
    instruction_mix: dict[str, int] | None = None


class SearchResult(Record):
    """The outcome of a selection search (``fp_arena.search.search``)."""

    #: The fastest feasible config, or ``None`` if none was feasible.
    best: dict[str, str] | None
    #: Objective milliseconds of ``best``.
    best_ms: float | None
    #: ``best`` speedup over the all-highest root.
    speedup: float | None
    objective: str
    #: The knobs searched, in order.
    knobs: list[Knob]
    #: Resolved budget thresholds, ``{metric: {array: limit}}``.
    limits: dict[str, dict[str, float]]
    n_evaluated: int
    n_pruned: int
    n_timed: int
    #: Every feasible config that was measured, fastest first.
    candidates: list[SearchCandidate] = []
    #: Set when even the all-highest root was over budget.
    unsatisfiable: bool = False
    #: Configs that failed to build and were skipped.
    failures: list[SearchFailure] = []
    #: Every config the search settled, in order, root first.
    evaluations: list[SearchEvaluation] = []
    #: The whole lattice was enumerated without pruning, every config timed.
    exhaustive: bool = False
    #: Objective milliseconds of the all-highest root.
    root_ms: float | None = None
    #: The screening's probes, ``{format: {input: {output: stats}}}``.
    probes: dict[str, dict[str, dict[str, ErrorStats]]] = {}
    #: Equal per-source shares of the output budget used by screening.
    site_limits: dict[str, dict[str, float]] = {}
    #: ``{input: lowest format whose probe stays within its per-site budget share}``.
    safe_format: dict[str, str] = {}
    #: ``{input: worst fraction of its per-site limits its fp16 probe consumes}``.
    sensitivity: dict[str, float] = {}
    #: Wall-clock seconds of the screening and of the whole search.
    screening_s: float = 0.0
    duration_s: float = 0.0
    #: Identifies this run's ``search_evaluation`` rows in the database.
    run_id: str = ""

    @property
    def precision(self) -> PrecisionMap:
        """The winning config, or ``{}``"""
        return dict(self.best) if self.best is not None else {}
