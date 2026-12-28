# Copyright 2019-2026 ETH Zurich and the FP-Arena authors. All rights reserved.
# DaCe annotations name symbols (dace.float64[N]): valid DaCe, not type expressions.
# pyright: reportInvalidTypeForm=false

import importlib
import sys
from typing import Any

import dace
import numpy as np
import pytest
from scipy import stats

import fp_arena  # noqa: F401
from fp_arena import flavour
from fp_arena.search import (
    METRICS,
    ErrorAnalysisConfig,
    ErrorBudget,
    ErrorResult,
    ErrorStats,
    ExperimentConfig,
    Knob,
    KnobKind,
    Metric,
    Noise,
    PerformanceAnalysisConfig,
    PerturbationAnalysisConfig,
    PerturbationResult,
    ResultStore,
    Target,
    registry,
    run_error,
    run_performance,
    run_perturbation,
    screen,
)
from fp_arena.search.budget import (
    check,
    noise_floor,
    resolve_limits,
    resolve_site_limits,
)
from fp_arena.search.inputs import make_call_args
from fp_arena.search.retarget import apply_precision, apply_target, fresh_sdfg
from fp_arena.search.runner import ErrorAccumulator
from fp_arena.search.screening import _severity
from fp_arena.search.timers import (
    PHASES,
    insert_timers,
    phase_breakdown,
    timer_categories,
)

N = dace.symbol("N")


@dace.program
def _axpy(a: dace.float64[N], b: dace.float64[N], c: dace.float64[N]) -> None:
    for i in dace.map[0:N]:
        c[i] = a[i] * b[i] + c[i]


_AXPY_SDFG = _axpy.to_sdfg(simplify=True)


def _exp(**kw: Any) -> ExperimentConfig:
    base: dict[str, Any] = {
        "name": "axpy",
        "program": _AXPY_SDFG,
        "inputs": {
            "a": stats.uniform(0.5, 1.0),
            "b": stats.uniform(0.5, 1.0),
            "c": stats.uniform(0.5, 1.0),
        },
        "symbols": {"N": 64},
    }
    base.update(kw)
    return ExperimentConfig(**base)


#: Time-stepped axpy: the kernel runs T times per invocation (tests loop grouping).
T = dace.symbol("T")


@dace.program
def _axpy_loop(a: dace.float64[N], b: dace.float64[N], c: dace.float64[N]) -> None:
    for _ in range(T):
        for i in dace.map[0:N]:
            c[i] = a[i] * b[i] + c[i]


_AXPY_LOOP_SDFG = _axpy_loop.to_sdfg(simplify=True)


def test_precision_roundtrip() -> None:
    for key in ("fp16", "fp32", "fp64", "fp32sr", "fp64sr", "mpfr128"):
        assert registry.key_of(registry.to_typeclass(key)) == key


def test_store_roundtrip() -> None:
    db = ResultStore(":memory:")
    try:
        res = run_error(
            ErrorAnalysisConfig(_exp(), precisions=[{"a": "fp32"}], reference="fp64"),
            store=db,
        )
        rows = db.query(kind="error")
        assert len(rows) == 1
        assert rows[0].precision == {"a": "fp32"}
        payload = rows[0].payload
        assert isinstance(payload, ErrorResult)
        assert payload.errors["c"].rel_mean == res[0].errors["c"].rel_mean
    finally:
        db.close()


def test_error_decreases_with_precision() -> None:
    errs = run_error(
        ErrorAnalysisConfig(
            _exp(),
            precisions=[{"a": "fp16"}, {"a": "fp32"}],
            reference="fp64",
            n_samples=2,
        ),
    )
    e16, e32 = errs[0].errors["c"], errs[1].errors["c"]
    assert e32.rel_mean < e16.rel_mean
    assert e32.rel_mean < 1e-5
    assert e16.linf >= 0 and e16.rel_max >= 0


def test_error_zero_when_candidate_equals_reference() -> None:
    errs = run_error(
        ErrorAnalysisConfig(_exp(), precisions=[{"a": "fp64"}], reference="fp64")
    )
    assert errs[0].errors["c"].linf == 0.0


def _c_minus_b(args: dict[str, Any]) -> np.ndarray:
    """A derived output: the written ``c`` minus the input ``b``."""
    return np.asarray(args["c"] - args["b"])


def test_derived_outputs_are_graded_like_written_arrays() -> None:
    exp = _exp(derived_outputs={"c_minus_b": _c_minus_b})
    errs = run_error(
        ErrorAnalysisConfig(exp, precisions=[{"a": "fp16"}, {}], reference="fp64")
    )
    lowered, same = errs[0].errors, errs[1].errors
    assert set(lowered) == {"c", "c_minus_b"}
    assert lowered["c_minus_b"].linf > 0.0
    assert same["c_minus_b"].linf == 0.0


def test_derived_output_may_not_shadow_a_written_array() -> None:
    exp = _exp(derived_outputs={"c": _c_minus_b})
    with pytest.raises(ValueError, match="shadow"):
        run_error(ErrorAnalysisConfig(exp, precisions=[{}], reference="fp64"))


def test_performance_runs() -> None:
    perfs = run_performance(
        PerformanceAnalysisConfig(
            _exp(),
            precisions=[{"a": "fp32", "b": "fp32", "c": "fp32"}],
            n_warmup=1,
            n_reps=2,
            noise={"a": Noise(absolute=0.1, absolute_dist=stats.norm(0.0, 1.0))},
        ),
    )
    assert len(perfs) == 1
    assert len(perfs[0].total_times) == 2
    assert all(t > 0 for t in perfs[0].total_times)


def test_performance_phase_breakdown() -> None:
    perfs = run_performance(
        PerformanceAnalysisConfig(
            _exp(symbols={"N": 1 << 16}),
            precisions=[{"a": "fp32", "b": "fp32", "c": "fp32"}, {}],
            n_warmup=1,
            n_reps=3,
        ),
    )
    cast, baseline = perfs

    assert len(cast.total_times) == 3
    assert len(cast.cast_in_times) == 3
    assert len(cast.cast_out_times) == 3
    assert len(cast.kernel_times) == 3
    assert all(t > 0 for t in cast.cast_in_times)
    assert all(t >= 0 for t in cast.kernel_times)
    # No transfers on CPU.
    assert cast.h2d_times == []
    assert cast.d2h_times == []
    # total == sum of phases per rep.
    for i in range(3):
        expected = cast.cast_in_times[i] + cast.cast_out_times[i] + cast.kernel_times[i]
        assert cast.total_times[i] == pytest.approx(expected)

    # No cast: total is kernel.
    assert baseline.cast_in_times == []
    assert baseline.cast_out_times == []
    assert baseline.h2d_times == []
    assert baseline.d2h_times == []
    assert baseline.kernel_times == baseline.total_times
    assert all(t > 0 for t in baseline.total_times)


@pytest.mark.gpu
def test_performance_gpu_runs() -> None:
    perfs = run_performance(
        PerformanceAnalysisConfig(
            _exp(symbols={"N": 1 << 16}, target=Target.GPU),
            precisions=[{"a": "fp32", "b": "fp32", "c": "fp32"}],
            n_warmup=1,
            n_reps=3,
        ),
    )
    assert len(perfs) == 1
    assert len(perfs[0].total_times) == 3
    assert all(t > 0 for t in perfs[0].total_times)


@pytest.mark.gpu
def test_performance_gpu_phase_breakdown() -> None:
    perfs = run_performance(
        PerformanceAnalysisConfig(
            _exp(symbols={"N": 1 << 18}, target=Target.GPU),
            precisions=[{"a": "fp32", "b": "fp32", "c": "fp32"}, {}],
            n_warmup=1,
            n_reps=3,
        ),
    )
    cast, baseline = perfs

    # Every phase is populated; transfers/cast/kernel are strictly positive.
    for phase in (
        cast.h2d_times,
        cast.cast_in_times,
        cast.kernel_times,
        cast.cast_out_times,
        cast.d2h_times,
    ):
        assert len(phase) == 3
        assert all(t >= 0 for t in phase)
    assert all(t > 0 for t in cast.h2d_times)
    assert all(t > 0 for t in cast.d2h_times)
    assert all(t > 0 for t in cast.cast_in_times)
    assert all(t > 0 for t in cast.kernel_times)

    # total == sum of phases per rep.
    for i in range(3):
        expected = (
            cast.h2d_times[i]
            + cast.cast_in_times[i]
            + cast.kernel_times[i]
            + cast.cast_out_times[i]
            + cast.d2h_times[i]
        )
        assert cast.total_times[i] == pytest.approx(expected)

    # No cast: transfers + kernel only.
    assert baseline.cast_in_times == []
    assert baseline.cast_out_times == []
    assert all(t > 0 for t in baseline.h2d_times)
    assert all(t > 0 for t in baseline.d2h_times)
    assert all(t > 0 for t in baseline.kernel_times)
    for i in range(3):
        expected = (
            baseline.h2d_times[i] + baseline.kernel_times[i] + baseline.d2h_times[i]
        )
        assert baseline.total_times[i] == pytest.approx(expected)


@pytest.mark.gpu
def test_performance_gpu_loop_kernel_grouped_per_invocation() -> None:
    # Kernel fires T times per invocation; must collapse to one value per rep.
    perfs = run_performance(
        PerformanceAnalysisConfig(
            ExperimentConfig(
                name="axpy_loop",
                program=_AXPY_LOOP_SDFG,
                inputs={
                    "a": stats.uniform(0.5, 1.0),
                    "b": stats.uniform(0.5, 1.0),
                    "c": stats.uniform(0.5, 1.0),
                },
                symbols={"N": 1 << 14, "T": 8},
                target=Target.GPU,
            ),
            precisions=[{"a": "fp32", "b": "fp32", "c": "fp32"}],
            n_warmup=1,
            n_reps=3,
        ),
    )
    (r,) = perfs
    assert len(r.kernel_times) == 3
    assert len(r.total_times) == 3
    assert all(t > 0 for t in r.kernel_times)


@pytest.mark.gpu
def test_error_gpu_zero_when_candidate_equals_reference() -> None:
    errs = run_error(
        ErrorAnalysisConfig(
            _exp(target=Target.GPU), precisions=[{"a": "fp64"}], reference="fp64"
        )
    )
    assert errs[0].errors["c"].linf == 0.0


def test_noise_half_specified_raises() -> None:
    # A term needs both its magnitude and its distribution; an inert Noise is an error.
    with pytest.raises(ValueError, match="half-specified"):
        Noise(absolute=1.0)
    with pytest.raises(ValueError, match="half-specified"):
        Noise(relative_dist=stats.norm(0.0, 1.0))
    with pytest.raises(ValueError, match="perturbs nothing"):
        Noise()


def test_perturbation_error_scales_with_noise() -> None:
    def run(mag: float) -> ErrorStats:
        cfg = PerturbationAnalysisConfig(
            _exp(),
            noise={"a": Noise(relative=mag, relative_dist=stats.uniform(-1.0, 2.0))},
            n_samples=2,
        )
        return run_perturbation(cfg)[0].errors["c"]

    small, big = run(1e-6), run(1e-2)
    assert 0.0 < small.rel_mean < big.rel_mean
    # axpy: c = a*b + c with positive inputs, so a relative perturbation of `a`
    # bounded by mag moves c by at most mag relative.
    assert big.rel_max <= 1e-2 * (1.0 + 1e-9)


def test_perturbation_one_input_at_a_time() -> None:
    noise = Noise(relative=1e-3, relative_dist=stats.uniform(-1.0, 2.0))
    res = run_perturbation(
        PerturbationAnalysisConfig(_exp(), noise={"a": noise, "b": noise})
    )
    assert [r.perturbed for r in res] == ["a", "b"]
    assert all(r.precision == {} for r in res)
    assert all(r.errors["c"].linf > 0.0 for r in res)


def test_perturbation_store_roundtrip() -> None:
    db = ResultStore(":memory:")
    try:
        res = run_perturbation(
            PerturbationAnalysisConfig(
                _exp(),
                noise={"a": Noise(relative=1e-3, relative_dist=stats.norm(0.0, 1.0))},
                precisions=[{"a": "fp32"}],
            ),
            store=db,
        )
        rows = db.query(kind="perturbation")
        assert len(rows) == 1
        assert rows[0].precision == {"a": "fp32"}
        payload = rows[0].payload
        assert isinstance(payload, PerturbationResult)
        assert payload.perturbed == "a"
        assert payload.errors["c"].rel_mean == res[0].errors["c"].rel_mean
    finally:
        db.close()


def test_perturbation_unknown_input_raises() -> None:
    with pytest.raises(ValueError, match="not a read input"):
        run_perturbation(
            PerturbationAnalysisConfig(
                _exp(),
                noise={"z": Noise(absolute=1.0, absolute_dist=stats.norm(0.0, 1.0))},
            )
        )


def test_perturbation_empty_noise_raises() -> None:
    with pytest.raises(ValueError, match="at least one input"):
        run_perturbation(PerturbationAnalysisConfig(_exp(), noise={}))


def test_noise_perturbs_inputs() -> None:
    exp = _exp()
    sdfg = fresh_sdfg(exp)
    a_clean = make_call_args(sdfg, exp, np.random.default_rng(0))["a"]
    a_noisy = make_call_args(
        sdfg,
        exp,
        np.random.default_rng(0),
        {"a": Noise(absolute=10.0, absolute_dist=stats.norm(0.0, 1.0))},
    )["a"]
    assert not np.allclose(a_clean, a_noisy)


def test_noise_terms_take_distinct_distributions() -> None:
    exp = _exp()
    sdfg = fresh_sdfg(exp)
    a_clean = make_call_args(sdfg, exp, np.random.default_rng(0))["a"]
    noisy = make_call_args(
        sdfg,
        exp,
        np.random.default_rng(0),
        {"a": Noise(relative=0.1, relative_dist=stats.uniform(-1.0, 2.0))},
    )["a"]
    assert not np.allclose(a_clean, noisy)
    assert np.all(np.abs(noisy - a_clean) <= 0.1 * np.abs(a_clean) + 1e-6)


def test_error_noise_is_per_analysis() -> None:
    errs = run_error(
        ErrorAnalysisConfig(
            _exp(),
            precisions=[{"a": "fp32"}],
            reference="fp64",
            noise={"a": Noise(relative=1e-2, relative_dist=stats.norm(0.0, 1.0))},
        ),
    )
    s = errs[0].errors["c"]
    assert np.isfinite(s.rel_mean) and s.linf >= 0.0


def test_is_mpfr() -> None:
    assert registry.is_mpfr("mpfr128")
    assert not registry.is_mpfr("fp32")


def test_phase_breakdown_reduces_and_drops_warmup() -> None:
    # Two warmup rows are dropped; same-phase slots sum; total is per-rep sum.
    cats = ["cast_in", "kernel", "kernel", "cast_out"]
    buf = np.array(
        [
            [9.0, 9.0, 9.0, 9.0],  # warmup, dropped
            [8.0, 8.0, 8.0, 8.0],  # warmup, dropped
            [1.0, 2.0, 3.0, 4.0],
            [1.5, 2.5, 3.5, 4.5],
        ]
    )
    out = phase_breakdown(cats, buf, n_reps=2)
    assert out["cast_in_times"] == [1.0, 1.5]
    assert out["kernel_times"] == [5.0, 6.0]  # two kernel slots summed per rep
    assert out["cast_out_times"] == [4.0, 4.5]
    assert out["h2d_times"] == [] and out["d2h_times"] == []
    assert out["total_times"] == [10.0, 12.0]  # sum over the phases present


def test_phase_breakdown_empty_buffer() -> None:
    out = phase_breakdown([], np.zeros((0, 0)), n_reps=3)
    assert out == {"total_times": [], **{f"{p}_times": [] for p in PHASES}}


def test_timer_categories_recovered_from_sdfg() -> None:
    # The slot -> phase list is recoverable from the timed SDFG alone (the search
    # relies on this across the compile/grade process boundary).
    exp = _exp()
    sdfg = fresh_sdfg(exp)
    apply_precision(sdfg, {"a": "fp32", "b": "fp32", "c": "fp32"}, exp.promotion_rules)
    apply_target(sdfg, "cpu")
    cats = insert_timers(sdfg, "cpu")
    assert cats and set(cats) <= set(PHASES)
    assert "kernel" in cats and "cast_in" in cats and "cast_out" in cats
    assert timer_categories(sdfg) == cats


def test_timers_use_one_slot_per_phase_on_the_top_level() -> None:
    # At most one slot per phase, and no timer state inside a loop (each
    # start/stop synchronizes, so a bracket per iteration distorts the timing).
    exp = _exp(program=_AXPY_LOOP_SDFG, symbols={"N": 64, "T": 4})
    sdfg = fresh_sdfg(exp)
    apply_precision(sdfg, {"a": "fp32", "b": "fp32", "c": "fp32"}, exp.promotion_rules)
    apply_target(sdfg, "cpu")
    cats = insert_timers(sdfg, "cpu")
    assert cats == ["cast_in", "kernel", "cast_out"]
    for state in sdfg.states():
        if state.label.startswith(("__fp_timer_start", "__fp_timer_stop")):
            assert state.parent_graph is sdfg, state.label


def test_overflowing_reference_yields_inf_error_not_nan() -> None:
    acc = ErrorAccumulator()
    acc.add(np.array([np.inf, 2.0]), np.array([1.0, 2.0]))
    s = acc.stats()
    assert s.rel_max == np.inf
    assert not np.isnan(s.rel_mean)


def test_error_norms_match_hand_computed_values() -> None:
    # e = cand - ref = [0, -4]; r = [3, 4] -> ||r||_1 = 7, ||r||_2 = 5, max|r| = 4
    acc = ErrorAccumulator()
    acc.add(np.array([3.0, 4.0]), np.array([3.0, 0.0]))
    s = acc.stats()

    assert s.l1 == pytest.approx(4.0)
    assert s.l2 == pytest.approx(4.0)
    assert s.linf == pytest.approx(4.0)

    assert s.l1_norm == pytest.approx(4.0 / 7.0)
    assert s.l2_norm == pytest.approx(0.8)
    assert s.linf_norm == pytest.approx(1.0)

    assert s.snr == pytest.approx(10.0 * np.log10(25.0 / 16.0))
    # snr is the same quantity as the normalized L2 error, in decibels
    assert s.snr == pytest.approx(-20.0 * np.log10(s.l2_norm))


def test_error_norms_concatenate_across_accumulate_calls() -> None:
    # Folding two (ref, cand) pairs must equal one fold over their concatenation,
    # matching the "all elements over all samples" reduction semantics.
    ref1, cand1 = np.array([1.0, 2.0]), np.array([1.5, 2.0])
    ref2, cand2 = np.array([3.0, 4.0]), np.array([3.0, 5.0])

    split = ErrorAccumulator()
    split.add(ref1, cand1)
    split.add(ref2, cand2)
    whole = ErrorAccumulator()
    whole.add(np.concatenate([ref1, ref2]), np.concatenate([cand1, cand2]))

    a, b = split.stats(), whole.stats()
    for f in ("l1", "l2", "linf", "l1_norm", "l2_norm", "linf_norm", "snr", "snr_var"):
        assert getattr(a, f) == pytest.approx(getattr(b, f))


def test_snr_var_matches_hand_computed_value() -> None:
    # r = [1, 2, 3, 4] -> Var(r) = 1.25; e = [0, 0, 0, 1] -> Var(e) = 0.1875
    acc = ErrorAccumulator()
    acc.add(np.array([1.0, 2.0, 3.0, 4.0]), np.array([1.0, 2.0, 3.0, 5.0]))
    s = acc.stats()
    assert s.snr_var == pytest.approx(10.0 * np.log10(1.25 / 0.1875))


def test_snr_var_ignores_a_constant_offset() -> None:
    # A pure bias has no variability: perfect by snr_var, penalised by snr.
    ref = np.array([1.0, 2.0, 3.0, 4.0])
    acc = ErrorAccumulator()
    acc.add(ref, ref + 0.5)
    s = acc.stats()
    assert s.snr_var == np.inf
    assert np.isfinite(s.snr)

    # Adding a bias on top of a varying error leaves snr_var unchanged.
    noisy = ref + np.array([0.0, 0.0, 0.0, 1.0])
    a, b = ErrorAccumulator(), ErrorAccumulator()
    a.add(ref, noisy)
    b.add(ref, noisy + 7.0)
    assert a.stats().snr_var == pytest.approx(b.stats().snr_var)


def test_snr_var_is_accurate_for_a_large_mean() -> None:
    # Variance from running sums of squares would cancel catastrophically here.
    rng = np.random.default_rng(0)
    ref = 250.0 + 1e-3 * rng.standard_normal(100_000)
    cand = ref + 1e-6 * rng.standard_normal(ref.size)
    acc = ErrorAccumulator()
    for chunk in np.array_split(np.arange(ref.size), 7):
        acc.add(ref[chunk], cand[chunk])
    expected = 10.0 * np.log10(ref.var() / (cand - ref).var())
    assert acc.stats().snr_var == pytest.approx(expected, rel=1e-9)


def test_snr_var_edge_cases() -> None:
    acc = ErrorAccumulator()
    acc.add(np.full(3, 2.0), np.array([2.0, 2.0, 3.0]))
    assert acc.stats().snr_var == -np.inf  # constant reference, varying error

    acc = ErrorAccumulator()
    acc.add(np.array([1.0, 2.0]), np.array([np.nan, 2.0]))
    assert acc.stats().snr_var == -np.inf  # non-finite error

    acc = ErrorAccumulator()
    acc.add(np.array([1.0, 2.0]), np.array([1e200, -1e200]))
    assert acc.stats().snr_var == -np.inf  # finite error, variance overflows

    acc = ErrorAccumulator()
    acc.add(np.array([1.0, 2.0]), np.array([1.0, 2.0]))
    assert acc.stats().snr_var == np.inf  # exact match


def test_error_norms_zero_on_exact_match() -> None:
    acc = ErrorAccumulator()
    acc.add(np.array([1.0, 2.0, 3.0]), np.array([1.0, 2.0, 3.0]))
    s = acc.stats()
    assert s.l1 == 0.0 and s.l2 == 0.0 and s.linf == 0.0
    assert s.l1_norm == 0.0 and s.l2_norm == 0.0 and s.linf_norm == 0.0
    assert s.snr == np.inf


def test_error_norms_infinite_when_reference_signal_is_zero() -> None:
    acc = ErrorAccumulator()
    acc.add(np.zeros(2), np.array([0.0, 1.0]))
    s = acc.stats()
    assert s.l1_norm == np.inf
    assert s.l2_norm == np.inf
    assert s.linf_norm == np.inf
    assert s.snr == -np.inf


def test_error_norms_non_finite_error_gives_minus_inf_snr() -> None:
    acc = ErrorAccumulator()
    acc.add(np.array([1.0, 2.0]), np.array([np.nan, 2.0]))
    s = acc.stats()
    assert s.l2 == np.inf
    assert s.snr == -np.inf


def test_error_metrics_persist_to_store() -> None:
    db = ResultStore(":memory:")
    try:
        res = run_error(
            ErrorAnalysisConfig(_exp(), precisions=[{"a": "fp16"}], reference="fp64"),
            store=db,
        )
        payload = db.query(kind="error")[0].payload
        assert isinstance(payload, ErrorResult)
        for f in ErrorStats.model_fields:
            assert payload.errors["c"].metric(f) == pytest.approx(
                res[0].errors["c"].metric(f), nan_ok=True
            )
    finally:
        db.close()


def test_store_keeps_non_finite_stats_and_rejects_unserialisable_values() -> None:
    db = ResultStore(":memory:")
    stats_ = _stats(l2=np.inf, snr=-np.inf, rel_max=np.nan)
    result = ErrorResult(precision={}, errors={"c": stats_}, n_samples=1)
    db.add("x", result, symbols={"N": 4}, scalars={"alpha": 0.5})
    (row,) = db.query(experiment="x")
    assert isinstance(row.payload, ErrorResult)
    assert row.payload.errors["c"].l2 == np.inf
    assert row.payload.errors["c"].snr == -np.inf
    assert np.isnan(row.payload.errors["c"].rel_max)
    assert row.symbols == {"N": 4} and row.scalars == {"alpha": 0.5}
    unserialisable: dict[str, Any] = {"alpha": object()}
    with pytest.raises(ValueError):
        db.add("x", result, scalars=unserialisable)


def test_unknown_target_raises() -> None:
    with pytest.raises(ValueError, match="Unknown target"):
        apply_target(fresh_sdfg(_exp()), "tpu")


def _stats(**kw: float) -> ErrorStats:
    """An ErrorStats with every metric zeroed except the ones named."""
    base = dict.fromkeys(
        ErrorStats.model_fields,
        0.0,
    )
    base.update(kw)
    return ErrorStats(**base)


def test_error_budget_validation() -> None:
    with pytest.raises(ValueError, match="constrains nothing"):
        ErrorBudget()
    with pytest.raises(ValueError, match="Unknown error metric"):
        ErrorBudget(limits={"nonsense": 1.0})
    with pytest.raises(ValueError, match="positive factor"):
        ErrorBudget(from_perturbation={"rel_max": 0.0})


def test_metrics_registry_covers_every_error_stat() -> None:
    # A new ErrorStats field has to declare its direction and scale before a budget can name it.
    assert set(METRICS) == set(ErrorStats.model_fields)


def test_scale_treats_the_factor_as_an_error_multiple() -> None:
    # An error magnitude scales directly...
    assert METRICS["rel_max"].scale(1e-6, 2.0) == pytest.approx(2e-6)
    # ...but snr is a dB ratio, where "2x the error" is a 6.02 dB shift down.
    assert METRICS["snr"].scale(60.0, 2.0) == pytest.approx(60.0 - 20.0 * np.log10(2.0))
    assert METRICS["snr"].scale(60.0, 1.0) == pytest.approx(60.0)


def test_metric_direction_and_scale_are_independent() -> None:
    # The dB scaling belongs to snr, not to "higher is better" in general: a
    # linear higher-is-better metric keeps the proportional scale.
    linear_up = Metric(higher_is_better=True)
    assert linear_up.scale(1e-6, 2.0) == pytest.approx(2e-6)
    assert linear_up.better(1.0, 2.0) == 2.0
    assert linear_up.satisfies(2.0, 1.0)


def test_noise_floor_keeps_the_least_accurate_perturbation() -> None:
    results = [
        PerturbationResult(
            precision={},
            perturbed=name,
            errors={"c": _stats(rel_max=rel, snr=snr)},
            n_samples=1,
        )
        for name, rel, snr in (("a", 1e-3, 40.0), ("b", 1e-6, 90.0))
    ]
    floor = noise_floor(results, ["rel_max", "snr"])
    # Worst case: the largest error magnitude, but the *smallest* snr.
    assert floor["rel_max"]["c"] == 1e-3
    assert floor["snr"]["c"] == 40.0


def test_resolve_limits_tighter_constraint_binds() -> None:
    floor = {"rel_max": {"c": 1e-7}}
    # Derived limit is tighter than the explicit one.
    tight = resolve_limits(
        ErrorBudget(limits={"rel_max": 1e-5}, from_perturbation={"rel_max": 1.0}),
        floor,
        ["c"],
    )
    assert tight["rel_max"]["c"] == 1e-7
    # Explicit limit is tighter than the derived one.
    loose = resolve_limits(
        ErrorBudget(limits={"rel_max": 1e-9}, from_perturbation={"rel_max": 1.0}),
        floor,
        ["c"],
    )
    assert loose["rel_max"]["c"] == 1e-9


def test_resolve_limits_per_array_and_unknown_array() -> None:
    limits = resolve_limits(
        ErrorBudget(limits={"l2_norm": {"c": 1e-8}, "rel_max": 1e-5}),
        {},
        ["b", "c"],
    )
    assert limits["l2_norm"] == {"c": 1e-8}
    # A scalar limit fans out to every checked array.
    assert limits["rel_max"] == {"b": 1e-5, "c": 1e-5}
    with pytest.raises(ValueError, match="not a checked output array"):
        resolve_limits(ErrorBudget(limits={"rel_max": {"zz": 1.0}}), {}, ["c"])


def test_resolve_site_limits_shares_linear_and_decibel_budgets() -> None:
    limits = {"l2_norm": {"c": 0.08}, "snr": {"c": 60.0}}
    shared = resolve_site_limits(limits, 4)
    assert shared["l2_norm"]["c"] == pytest.approx(0.02)
    assert shared["snr"]["c"] == pytest.approx(60.0 + 20.0 * np.log10(4.0))
    assert resolve_site_limits(limits, 1) == limits
    with pytest.raises(ValueError, match="positive number of sites"):
        resolve_site_limits(limits, 0)


def test_screen_selects_formats_against_per_site_budget_shares(monkeypatch: pytest.MonkeyPatch) -> None:
    errors = {
        "a": {"fp16": 0.08, "fp32": 0.03},
        "b": {"fp16": 0.04, "fp32": 0.02},
    }

    def fake_perturbation(
        cfg: PerturbationAnalysisConfig, store: ResultStore | None = None
    ) -> list[PerturbationResult]:
        assert store is None
        ((name, noise),) = cfg.noise.items()
        fmt = "fp16" if noise.relative == 2.0**-11 else "fp32"
        return [
            PerturbationResult(
                precision={},
                perturbed=name,
                errors={"c": _stats(l2_norm=errors[name][fmt])},
                n_samples=cfg.n_samples,
            )
        ]

    monkeypatch.setattr("fp_arena.search.screening.run_perturbation", fake_perturbation)
    knobs = [
        Knob(
            name=name, kind=KnobKind.SOURCE, original="fp64", domain=("fp16", "fp32", "fp64")
        )
        for name in ("a", "b")
    ]
    result = screen(
        _exp(), ErrorBudget(limits={"l2_norm": 0.1}), {}, knobs, n_samples=1
    )

    # Each additive site gets 0.05, not the full 0.1: a's fp16 probe is unsafe.
    assert result.safe_format == {"a": "fp32", "b": "fp16"}
    assert result.site_limits == {"l2_norm": {"c": pytest.approx(0.05)}}


def test_check_direction_depends_on_the_metric() -> None:
    errors = {"c": _stats(rel_max=1e-6, snr=50.0)}
    # rel_max: smaller is better.
    (passed,) = check(errors, {"rel_max": {"c": 1e-5}})
    assert passed.ok and passed.value == 1e-6 and passed.limit == 1e-5
    (failed,) = check(errors, {"rel_max": {"c": 1e-7}})
    assert not failed.ok
    # snr: larger is better, so the comparison flips.
    (passed,) = check(errors, {"snr": {"c": 40.0}})
    assert passed.ok
    (failed,) = check(errors, {"snr": {"c": 60.0}})
    assert not failed.ok


def test_check_treats_non_finite_error_as_infeasible() -> None:
    (c,) = check({"c": _stats(rel_max=np.inf)}, {"rel_max": {"c": 1e-3}})
    assert not c.ok


def test_check_treats_a_missing_output_as_infeasible() -> None:
    (c,) = check({}, {"rel_max": {"c": 1e-3}})
    assert c.array == "c" and c.metric == "rel_max"
    assert np.isnan(c.value) and c.limit == 1e-3
    assert not c.ok


def test_callable_init_function_covers_constant_and_fixed_data() -> None:
    exp = _exp(
        inputs={
            "a": lambda shape, rng: np.full(shape, 2.0),
            "b": stats.uniform(0.5, 1.0),
            "c": stats.uniform(0.5, 1.0),
        }
    )
    args = make_call_args(fresh_sdfg(exp), exp, np.random.default_rng(0))
    assert np.allclose(args["a"], 2.0)


def test_severity_of_a_decibel_metric_is_an_amplitude_ratio() -> None:
    limits = {"snr_var": {"c": 60.0}}
    # 20 dB above the limit is a 10x smaller error amplitude.
    assert _severity({"c": _stats(snr_var=80.0)}, limits) == pytest.approx(0.1)
    assert _severity({"c": _stats(snr_var=60.0)}, limits) == pytest.approx(1.0)
    assert _severity({"c": _stats(snr_var=40.0)}, limits) == pytest.approx(10.0)
    # Exact match consumes nothing; a broken (NaN) output is infinitely severe.
    assert _severity({"c": _stats(snr_var=np.inf)}, limits) == 0.0
    assert _severity({"c": _stats(snr_var=-np.inf)}, limits) == np.inf


def test_severity_of_a_non_finite_linear_error_is_infinite() -> None:
    limits = {"l2_norm": {"c": 1e-2}}
    assert _severity({"c": _stats(l2_norm=5e-3)}, limits) == pytest.approx(0.5)
    assert _severity({"c": _stats(l2_norm=np.inf)}, limits) == np.inf
    assert _severity({"c": _stats(l2_norm=np.nan)}, limits) == np.inf


@pytest.mark.extended
def test_offload_mirrors_a_transient_the_host_writes_for_a_kernel() -> None:
    """Reproducer (never remove): an access node a host tasklet writes and a kernel reads counted as written by the
    device, so it got no mirror and the kernel read host memory."""
    # Imported here: spcl's dace lacks the passes it uses
    from fp_arena.corpus.cloudsc.offload_cloudsc_to_gpu import offload_cloudsc_to_gpu

    sdfg = dace.SDFG("host_written_transient")
    sdfg.add_array("out", [8], dace.float64)
    sdfg.add_transient("phase", [2], dace.float64)
    state = sdfg.add_state()
    phase = state.add_access("phase")
    for i in range(2):
        init = state.add_tasklet(f"init{i}", {}, {"o"}, f"o = {i}.0")
        state.add_edge(init, "o", phase, None, dace.Memlet(f"phase[{i}]"))
    entry, exit_node = state.add_map("kernel", {"i": "0:8"})
    body = state.add_tasklet("body", {"x"}, {"y"}, "y = x")
    state.add_memlet_path(phase, entry, body, dst_conn="x", memlet=dace.Memlet("phase[i % 2]"))
    state.add_memlet_path(body, exit_node, state.add_write("out"), src_conn="y", memlet=dace.Memlet("out[i]"))

    offload_cloudsc_to_gpu(sdfg)

    (read,) = [edge.src for edge in state.in_edges(entry)]
    assert sdfg.arrays[read.data].storage == dace.StorageType.GPU_Global
    assert [edge.src for edge in state.in_edges(read)] == [phase]


def test_store_takes_numpy_scalars_as_the_run_does() -> None:
    """Reproducer (never remove): a NumPy integer symbol failed in the store, after the run was measured."""
    db = ResultStore(":memory:")
    result = ErrorResult(precision={}, errors={"c": _stats()}, n_samples=1)
    numpy_symbols: dict[str, Any] = {"N": np.int64(4)}
    numpy_scalars: dict[str, Any] = {"alpha": np.float32(0.5), "flag": np.bool_(True)}
    db.add("x", result, symbols=numpy_symbols, scalars=numpy_scalars)
    (row,) = db.query(experiment="x")
    assert row.symbols == {"N": 4} and type(row.symbols["N"]) is int
    assert row.scalars == {"alpha": 0.5, "flag": True} and row.scalars["flag"] is True


def copy_experiment(strides: tuple[int, ...], **kw: Any) -> ExperimentConfig:
    """B = A over 3 x 4 x 5 elements, both laid out by ``strides``."""
    sdfg = dace.SDFG("copy")
    for name in ("A", "B"):
        sdfg.add_array(name, [3, 4, 5], dace.float64, strides=strides)
    sdfg.add_state().add_mapped_tasklet(
        "copy",
        {"i": "0:3", "j": "0:4", "k": "0:5"},
        {"a": dace.Memlet("A[i, j, k]")},
        "b = a",
        {"b": dace.Memlet("B[i, j, k]")},
        external_edges=True,
    )
    return ExperimentConfig(name="copy", program=sdfg, inputs={"A": stats.uniform(0.5, 1.0)}, **kw)


def test_noise_keeps_the_memory_layout_of_its_array() -> None:
    """Reproducer (never remove): the perturbed copy came back in C order, so the program read scrambled data."""
    noise = Noise(relative=1e-9, relative_dist=stats.uniform(-1.0, 2.0))
    (result,) = run_perturbation(PerturbationAnalysisConfig(copy_experiment((4, 1, 12)), noise={"A": noise}))
    assert 0 < result.errors["B"].rel_max < 1.1e-9


def test_an_input_generator_may_return_any_memory_order() -> None:
    """Reproducer (never remove): a transposed input was refused as Fortran-ordered."""
    experiment = copy_experiment((20, 5, 1))
    experiment.inputs = {"A": lambda shape, rng: rng.random(shape[::-1]).T}
    (result,) = run_error(ErrorAnalysisConfig(experiment, precisions=[{}], reference="fp64"))
    assert result.errors["B"].linf == 0


def test_every_run_refuses_noise_on_an_array_it_does_not_read() -> None:
    """Reproducer (never remove): run_error and run_performance ignored a misspelled name."""
    noise = {"tpyo": Noise(absolute=1.0, absolute_dist=stats.norm(0.0, 1.0))}
    with pytest.raises(ValueError, match="'tpyo' is not a read input"):
        run_error(ErrorAnalysisConfig(_exp(), precisions=[{}], reference="fp64", noise=noise))
    with pytest.raises(ValueError, match="'tpyo' is not a read input"):
        make_call_args(_AXPY_SDFG, _exp(), np.random.default_rng(0), noise)


def test_screen_refuses_a_budget_for_an_unknown_output() -> None:
    """Reproducer (never remove): with from_perturbation only, a misspelled output left no limit at all."""
    noise = {"a": Noise(relative=1e-3, relative_dist=stats.norm(0.0, 1.0))}
    budget = ErrorBudget(from_perturbation={"l2_norm": 1.0}, arrays=["cx"])
    with pytest.raises(ValueError, match="cx"):
        screen(_exp(), budget, noise, [], n_samples=1)


def test_a_complex_output_is_refused() -> None:
    """Reproducer (never remove): only the real part was compared, so an imaginary error counted as zero."""
    sdfg = dace.SDFG("complex_output")
    sdfg.add_array("A", [4], dace.complex128)
    sdfg.add_array("B", [4], dace.complex128)
    state = sdfg.add_state()
    state.add_nedge(state.add_read("A"), state.add_write("B"), dace.Memlet("A[0:4]"))
    with pytest.raises(TypeError, match="'B' is complex"):
        run_error(ErrorAnalysisConfig(ExperimentConfig(name="z", program=sdfg), precisions=[{}], reference="fp64"))


@dace.program
def _scaled(a: dace.float64[N], c: dace.float64[N], s: dace.float64) -> None:
    for i in dace.map[0:N]:
        c[i] = a[i] * s


def test_noise_on_a_scalar_argument_reaches_the_program() -> None:
    """Reproducer (never remove): the search probes every input, and it stopped at a scalar one."""
    noise = {"s": Noise(relative=1e-3, relative_dist=stats.uniform(1.0, 1e-9))}
    experiment = ExperimentConfig(
        name="scaled", program=_scaled.to_sdfg(), symbols={"N": 8}, scalar_args={"s": 2.0}, inputs={}
    )
    (result,) = run_perturbation(PerturbationAnalysisConfig(experiment, noise=noise, n_samples=1))
    args = make_call_args(experiment.program, experiment, np.random.default_rng(0), noise)

    assert result.errors["c"].rel_max == pytest.approx(1e-3)
    assert args["s"] == pytest.approx(2.002) and np.isscalar(args["s"])


# Reproducer (never remove): on spcl's dace, importing the CloudSC builder failed on a dace-extended module, and the
# storage-format example then ran no problem at all.
def test_cloudsc_builder_on_spcl_dace_names_the_extended_extra(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "dace.transformation.passes.canonicalize.pipeline", None)
    monkeypatch.setitem(sys.modules, "h5py", None)
    monkeypatch.delitem(sys.modules, "fp_arena.corpus.build_cloudsc", raising=False)
    monkeypatch.delitem(sys.modules, "fp_arena.corpus.cloudsc.cloudsc_reference_data", raising=False)
    monkeypatch.setattr(flavour, "EXTENDED", False)
    builder = importlib.import_module("fp_arena.corpus.build_cloudsc")

    with pytest.raises(flavour.ExtendedOnlyError, match="dace-extended"):
        builder.build_cloudsc_sdfg()


def test_an_experiment_takes_its_target_as_a_string_and_refuses_an_unknown_one() -> None:
    assert _exp(target="gpu").target is Target.GPU
    with pytest.raises(ValueError, match="tpu"):
        _exp(target="tpu")


def test_an_input_that_names_no_array_is_refused() -> None:
    experiment = _exp(inputs={"A": stats.uniform(0, 1)})

    with pytest.raises(ValueError, match="name no array argument"):
        make_call_args(_AXPY_SDFG, experiment, np.random.default_rng(0))
