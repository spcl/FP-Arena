# Copyright 2019-2026 ETH Zurich and the FP-Arena authors. All rights reserved.
# DaCe annotations name symbols (dace.float64[N]): valid DaCe, not type expressions.
# pyright: reportInvalidTypeForm=false
"""Tests for the selection search (knobs, canonical typing, run_search)."""

import concurrent.futures as cf
import os
import subprocess
import sys
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any, NoReturn

import dace
import pytest
from dace.codegen.exceptions import CompilationError
from scipy import stats

import fp_arena  # noqa: F401
from fp_arena import flavour
from fp_arena.search import (
    CONSTANTS_KEY,
    METRICS,
    SCALARS_KEY,
    ErrorBudget,
    ErrorStats,
    ExperimentConfig,
    KnobSelection,
    Objective,
    PerfResult,
    PrecisionMap,
    ResultStore,
    SearchResult,
    SelectionSearchConfig,
    find_knobs,
    retarget,
    run_search,
    search,
)
from fp_arena.search.inputs import DistributionLike
from fp_arena.search.knobs import CanonicalKey, canonical_typing
from fp_arena.search.search import format_search

N = dace.symbol("N")


@dace.program
def _axpy(a: dace.float64[N], b: dace.float64[N], c: dace.float64[N]) -> None:
    for i in dace.map[0:N]:
        c[i] = a[i] * b[i] + c[i]


@dace.program
def _scaled(a: dace.float64[N], c: dace.float64[N]) -> None:
    for i in dace.map[0:N]:
        c[i] = a[i] * 2.5


@dace.program
def _pingpong(a: dace.float64[N], b: dace.float64[N]) -> None:
    for t in range(2):
        b[1:-1] = 0.5 * (a[2:] + a[:-2])
        a[1:-1] = 0.5 * (b[2:] + b[:-2])


_AXPY = _axpy.to_sdfg(simplify=True)
_SCALED = _scaled.to_sdfg(simplify=True)
_PINGPONG = _pingpong.to_sdfg(simplify=True)


def _experiment(
    sdfg: dace.SDFG, name: str = "prog", n: int = 64, **inputs: DistributionLike
) -> ExperimentConfig:
    defaults: dict[str, DistributionLike] = {
        name: stats.uniform(0.0, 1.0)
        for name, desc in sdfg.arrays.items()
        if not desc.transient
    }
    return ExperimentConfig(name=name, program=sdfg, symbols={"N": n}, inputs=defaults | inputs)


@pytest.fixture(autouse=True)
def _small_compile_pool(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep real-process tests from spawning one compile worker per CPU core."""
    monkeypatch.setattr(os, "cpu_count", lambda: 2)


# --------------------------------------------------------------------------- knobs


def test_find_knobs_classifies_inputs_as_sources() -> None:
    knobs = {k.name: k for k in find_knobs(_AXPY)}
    # a, b, c are all read inputs (c is read-and-written): sources.
    for name in ("a", "b", "c"):
        assert knobs[name].kind == "source"
        assert knobs[name].original == "fp64"
        assert knobs[name].domain == ("fp16", "fp32", "fp64")
    # No float literals -> no constants knob.
    assert CONSTANTS_KEY not in knobs


def test_find_knobs_detects_constants() -> None:
    names = {k.name: k for k in find_knobs(_SCALED)}
    assert CONSTANTS_KEY in names
    assert names[CONSTANTS_KEY].kind == "constants"


def _literal_symbol_sdfg(declare: bool) -> dace.SDFG:
    """``b = a * x`` with ``x = 0.1`` assigned on an interstate edge; no tasklet literal."""
    sdfg = dace.SDFG("literal_symbol")
    sdfg.add_array("a", [N], dace.float64)
    sdfg.add_array("b", [N], dace.float64)
    if declare:
        sdfg.add_symbol("x", dace.float64)
    s0 = sdfg.add_state(is_start_block=True)
    s1 = sdfg.add_state()
    sdfg.add_edge(s0, s1, dace.InterstateEdge(assignments={"x": "0.1"}))
    s1.add_mapped_tasklet(
        "t",
        {"i": "0:N"},
        {"__a": dace.Memlet("a[i]")},
        "__b = __a * x",
        {"__b": dace.Memlet("b[i]")},
        external_edges=True,
    )
    return sdfg


@pytest.mark.parametrize("declare", [True, False], ids=["declared", "undeclared"])
def test_find_knobs_detects_literal_symbols(declare: bool) -> None:
    """The constants knob also lowers float symbols defined from literals, so they
    alone make it a knob."""
    assert CONSTANTS_KEY in {k.name for k in find_knobs(_literal_symbol_sdfg(declare))}


def test_knob_selection_toggles_and_overrides() -> None:
    default = {k.name for k in find_knobs(_SCALED, KnobSelection())}
    assert CONSTANTS_KEY not in default  # constants off by default
    with_consts = {k.name for k in find_knobs(_SCALED, KnobSelection(constants=True))}
    assert CONSTANTS_KEY in with_consts
    excluded = {
        k.name for k in find_knobs(_SCALED, KnobSelection(exclude=frozenset({"a"})))
    }
    assert "a" not in excluded


@pytest.mark.parametrize("field", ["include", "exclude"])
def test_knob_selection_refuses_a_name_that_is_no_knob(field: str) -> None:
    """Reproducer (never remove): a misspelled name selected nothing, silently."""
    with pytest.raises(ValueError, match="typo"):
        find_knobs(_SCALED, KnobSelection.model_validate({field: ["a", "typo"]}))


@dace.program
def _scalar_scaled(a: dace.float64[N], c: dace.float64[N], s: dace.float64) -> None:
    for i in dace.map[0:N]:
        c[i] = a[i] * s


_SCALAR_SCALED = _scalar_scaled.to_sdfg(simplify=True)


def test_constants_knob_covers_scalar_inputs() -> None:
    """A read-only float scalar input is a constant: the constants knob exists
    without any float literal, and the scalar is no knob of its own."""
    knobs = {k.name for k in find_knobs(_SCALAR_SCALED)}
    assert CONSTANTS_KEY in knobs
    assert "s" not in knobs


def test_scalar_input_is_a_knob_without_the_constants_knob() -> None:
    knobs = {k.name for k in find_knobs(_SCALAR_SCALED, KnobSelection())}
    assert CONSTANTS_KEY not in knobs
    assert "s" in knobs


def test_canonical_typing_tells_scalar_pins_apart() -> None:
    """Lowering a scalar knob is a different program, so a different key."""
    exp = _experiment(_SCALAR_SCALED)
    root = canonical_typing(exp, {})
    assert canonical_typing(exp, {"s": "fp32"}) != root
    assert canonical_typing(exp, {"s": "fp16"}) != canonical_typing(exp, {"s": "fp32"})


def test_domain_capped_at_original() -> None:
    @dace.program
    def half(a: dace.float32[N], c: dace.float32[N]) -> None:
        for i in dace.map[0:N]:
            c[i] = a[i]

    knobs = {k.name: k for k in find_knobs(half.to_sdfg(simplify=True))}
    assert knobs["a"].domain == ("fp16", "fp32")  # no fp64 rung above fp32


# ------------------------------------------------------------------- canonical key


def test_canonical_typing_dedups_redundant_pins() -> None:
    exp = _experiment(_AXPY)
    root = canonical_typing(exp, {})
    # Pinning to the type propagation already gives is redundant -> same key.
    assert canonical_typing(exp, {"a": "fp64"}) == root
    # A genuine lowering is a different key.
    assert canonical_typing(exp, {"a": "fp16"}) != root
    # Constants are part of the key.
    assert canonical_typing(exp, {CONSTANTS_KEY: "fp32"}) != root


def test_unpinned_in_place_input_follows_a_lowered_one() -> None:
    """In an in-place stencil, a's interior is computed from b: left unpinned, a
    follows b down to fp32. Only a pin keeps it at fp64, which is why the
    search pins every knob, also those at their highest rung."""
    exp = _experiment(_PINGPONG)
    both = canonical_typing(exp, {"a": "fp32", "b": "fp32"})
    assert canonical_typing(exp, {"b": "fp32"}) == both
    assert canonical_typing(exp, {"a": "fp64", "b": "fp32"}) != both
    # Every knob pinned at its highest rung is still the unmodified program.
    assert canonical_typing(exp, {"a": "fp64", "b": "fp64"}) == canonical_typing(
        exp, {}
    )


# --------------------------------------------------------------------- run_search


def test_search_tight_budget_keeps_root() -> None:
    """A budget only fp64 can meet -> the search returns the all-highest root."""
    exp = _experiment(_AXPY)
    # rel_max well below fp32's rounding but above fp64-vs-fp64 (which is exact).
    budget = ErrorBudget(limits={"rel_max": 1e-10})
    result = run_search(
        SelectionSearchConfig(
            experiment=exp,
            budget=budget,
            reference="fp64",
            n_samples=2,
            n_warmup=1,
            n_reps=3,
            objective=Objective.TOTAL,
        )
    )
    assert not result.unsatisfiable
    # Nothing lowered: every knob at its highest rung.
    highest = {k.name: k.highest for k in result.knobs}
    assert result.best == highest
    assert result.site_limits == {"rel_max": {"c": pytest.approx(1e-10 / 3.0)}}


def test_search_reports_unsatisfiable_when_root_fails() -> None:
    """A predicate no config can satisfy -> even the root fails -> unsatisfiable."""
    exp = _experiment(_AXPY)
    budget = ErrorBudget(limits={"rel_max": 1.0}, predicate=lambda errs: False)
    result = run_search(
        SelectionSearchConfig(
            experiment=exp,
            budget=budget,
            reference="fp64",
            n_samples=1,
            n_warmup=1,
            n_reps=2,
        )
    )
    assert result.unsatisfiable
    assert result.best is None


def test_search_worker_count_does_not_change_result() -> None:
    """The result is independent of measure_workers (1 pool worker vs several)."""
    exp = _experiment(_AXPY)
    budget = ErrorBudget(limits={"rel_max": 1e-10})  # only fp64 passes
    base = SelectionSearchConfig(
        experiment=exp,
        budget=budget,
        reference="fp64",
        n_samples=1,
        n_warmup=1,
        n_reps=2,
        objective=Objective.TOTAL,
    )
    one = run_search(replace(base, measure_workers=1))
    many = run_search(replace(base, measure_workers=4))
    # One config between the heap and the slot at a time: fully sequential.
    serial = run_search(replace(base, compile_ahead=1))
    assert not many.unsatisfiable
    assert many.best == one.best == serial.best  # nothing lowered, all three
    assert many.n_pruned == one.n_pruned


def test_search_records_candidates_and_persists(tmp_path: Path) -> None:
    """Feasible configs are recorded (root included) and the result is stored."""
    exp = _experiment(_AXPY)
    budget = ErrorBudget(limits={"rel_max": 1e-10})  # only the root passes
    store = ResultStore(str(tmp_path / "r.db"))
    try:
        result = run_search(
            SelectionSearchConfig(
                experiment=exp,
                budget=budget,
                reference="fp64",
                n_samples=1,
                n_warmup=1,
                n_reps=2,
            ),
            store=store,
        )
        # root is feasible -> at least one candidate, the root (nothing lowered, 1x).
        assert result.candidates
        assert result.candidates[0].precision == {}
        assert result.candidates[0].speedup == 1.0
        rows = store.query(kind="search")
        assert len(rows) == 1
        payload = rows[0].payload
        assert isinstance(payload, SearchResult)
        assert payload.objective == "total"
        assert len(payload.candidates) == len(result.candidates)
    finally:
        store.close()


class _InlinePool:
    """A drop-in ``ProcessPoolExecutor`` that runs every task in this process."""

    def __init__(
        self,
        max_workers: int | None,
        mp_context: object = None,
        initializer: Callable[..., object] | None = None,
        initargs: tuple[Any, ...] = (),
    ) -> None:
        if initializer is not None:
            initializer(*initargs)

    def submit(
        self, fn: Callable[..., Any], *args: Any, **kwargs: Any
    ) -> cf.Future[Any]:
        fut: cf.Future[Any] = cf.Future()
        try:
            fut.set_result(fn(*args, **kwargs))
        except BaseException as exc:  # noqa: BLE001
            fut.set_exception(exc)
        return fut

    #: The ``cancel_futures`` of every shutdown, in order.
    shutdown_calls: list[bool] = []

    def shutdown(self, wait: bool = True, *, cancel_futures: bool = False) -> None:
        _InlinePool.shutdown_calls.append(cancel_futures)


def test_search_skips_configs_that_fail_to_build(monkeypatch: pytest.MonkeyPatch) -> None:
    """A config DaCe cannot compile is recorded and skipped, not fatal."""
    log = 'Compiler failure:\nerror: no instance of function template "ITE"'
    original = search._compile_task

    def _compile(pin_map: PrecisionMap) -> tuple[str, dict[str, int] | None]:
        if pin_map.get("a") == "fp32":
            raise CompilationError(log)
        return original(pin_map)

    monkeypatch.setattr(search, "_compile_task", _compile)
    monkeypatch.setattr(cf, "ProcessPoolExecutor", _InlinePool)

    with pytest.warns(UserWarning, match="Skipping config"):
        result = run_search(
            SelectionSearchConfig(
                experiment=_experiment(_AXPY),
                budget=ErrorBudget(limits={"rel_max": 1e-10}),  # only the root passes
                reference="fp64",
                n_samples=1,
                n_warmup=1,
                n_reps=2,
            )
        )

    # The search survived and still returned the root as the best config.
    highest = {k.name: k.highest for k in result.knobs}
    assert result.best == highest
    # Both failing configs are recorded (the all-fp32 seed, then the a=fp32
    # neighbour), with the whole compiler log kept verbatim.
    assert [f.precision for f in result.failures] == [
        {"a": "fp32", "b": "fp32", "c": "fp32"},
        {"a": "fp32", "c": "fp64"},
    ]
    assert all(f.error == f"CompilationError: {log}" for f in result.failures)
    printed = format_search(result)  # indented, but every line is there
    assert all(line in printed for line in log.splitlines())
    assert "failed=2" in printed


def test_search_cancels_queued_work_when_it_ends(monkeypatch: pytest.MonkeyPatch) -> None:
    # Reproducer (never remove): the pools shut down with wait=True only, so an interrupted search still ran every
    # compile and grade already queued before it returned.
    monkeypatch.setattr(cf, "ProcessPoolExecutor", _InlinePool)
    monkeypatch.setattr(_InlinePool, "shutdown_calls", [])

    run_search(
        SelectionSearchConfig(
            experiment=_experiment(_AXPY),
            budget=ErrorBudget(limits={"rel_max": 1e-10}),
            reference="fp64",
            n_samples=1,
            n_warmup=1,
            n_reps=2,
        )
    )

    assert _InlinePool.shutdown_calls == [True, True]


@pytest.mark.parametrize("keep", [False, True])
def test_search_deletes_graded_build_folders(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, keep: bool
) -> None:
    """Every graded candidate's build folder is deleted unless keep_builds is set."""
    built: list[str] = []
    original = search._compile_task

    def _compile(pin_map: PrecisionMap) -> tuple[str, dict[str, int] | None]:
        folder, mix = original(pin_map)
        built.append(folder)
        return folder, mix

    monkeypatch.setattr(search, "_compile_task", _compile)
    monkeypatch.setattr(cf, "ProcessPoolExecutor", _InlinePool)

    with dace.config.set_temporary("default_build_folder", value=str(tmp_path)):
        run_search(
            SelectionSearchConfig(
                experiment=_experiment(_AXPY),
                budget=ErrorBudget(
                    limits={"rel_max": 1e-3}
                ),  # fp32 passes: several builds
                reference="fp64",
                n_samples=1,
                n_warmup=1,
                n_reps=2,
                keep_builds=keep,
            )
        )

    assert len(built) > 1
    assert all(f.startswith(str(tmp_path)) for f in built)
    assert [os.path.isdir(f) for f in built] == [keep] * len(built)


# Reproducer (never remove): on NFS a graded folder could not be removed while its grade worker still mapped the
# library, and the error was ignored, so folders leaked; the grade pool now restarts before its folders are removed.
def test_search_recycles_the_grade_pool_before_removing_graded_folders(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    built: list[str] = []
    original = search._compile_task

    def _compile(pin_map: PrecisionMap) -> tuple[str, dict[str, int] | None]:
        folder, mix = original(pin_map)
        built.append(folder)
        return folder, mix

    monkeypatch.setattr(search, "_compile_task", _compile)
    monkeypatch.setattr(search, "GRADES_PER_WORKER", 1)
    monkeypatch.setattr(cf, "ProcessPoolExecutor", _InlinePool)
    _InlinePool.shutdown_calls = []

    with dace.config.set_temporary("default_build_folder", value=str(tmp_path)):
        run_search(
            SelectionSearchConfig(
                experiment=_experiment(_AXPY),
                budget=ErrorBudget(limits={"rel_max": 1e-3}),
                reference="fp64",
                n_samples=1,
                n_warmup=1,
                n_reps=2,
            )
        )

    recycles = _InlinePool.shutdown_calls.count(False)
    assert recycles >= 1, _InlinePool.shutdown_calls
    assert len(built) > 1 and not [f for f in built if os.path.isdir(f)]


def test_search_build_failure_of_the_root_is_fatal(monkeypatch: pytest.MonkeyPatch) -> None:
    """Without the root there is no baseline, so its build failure propagates."""

    def _compile(pin_map: PrecisionMap) -> NoReturn:
        raise CompilationError("boom")

    monkeypatch.setattr(search, "_compile_task", _compile)
    monkeypatch.setattr(cf, "ProcessPoolExecutor", _InlinePool)

    with pytest.raises(CompilationError, match="boom"):
        run_search(
            SelectionSearchConfig(
                experiment=_experiment(_AXPY),
                budget=ErrorBudget(limits={"rel_max": 1e-10}),
                n_samples=1,
                n_warmup=1,
                n_reps=2,
            )
        )


def test_search_no_knobs_raises() -> None:
    exp = _experiment(_AXPY)
    with pytest.raises(ValueError, match="No knobs in scope"):
        run_search(
            SelectionSearchConfig(
                experiment=exp,
                budget=ErrorBudget(limits={"rel_max": 1.0}),
                knobs=KnobSelection(sources=False, constants=False, overrides=False),
            )
        )


def test_search_pins_every_knob(monkeypatch: pytest.MonkeyPatch) -> None:
    """Every config is built with all knobs pinned, so lowering b alone is its
    own program, not a dedup hit on lowering a and b."""
    built: list[dict[str, str]] = []
    original = search._compile_task

    def _compile(pin_map: PrecisionMap) -> tuple[str, dict[str, int] | None]:
        built.append(dict(pin_map))
        return original(pin_map)

    monkeypatch.setattr(search, "_compile_task", _compile)
    monkeypatch.setattr(cf, "ProcessPoolExecutor", _InlinePool)
    result = run_search(
        SelectionSearchConfig(
            experiment=_experiment(_PINGPONG),
            budget=ErrorBudget(limits={"rel_max": 1.0}),  # everything passes
            n_samples=1,
            n_warmup=1,
            n_reps=2,
            exhaustive=True,
        )
    )

    names = {k.name for k in result.knobs}
    assert built and all(set(pins) == names for pins in built)
    by_pins = {tuple(sorted(e.precision.items())): e for e in result.evaluations}
    alone = by_pins[(("a", "fp64"), ("b", "fp32"))]
    both = by_pins[(("a", "fp32"), ("b", "fp32"))]
    assert not alone.cached and not both.cached
    assert alone.errors is not None and both.errors is not None
    assert alone.errors["a"] != both.errors["a"]


def test_search_ranks_a_storage_float_by_its_width(monkeypatch: pytest.MonkeyPatch) -> None:
    """Reproducer (never remove): a storage float counted as no bit saved, so it was built last."""
    built: list[str] = []
    original = search._compile_task

    def _compile(pin_map: PrecisionMap) -> tuple[str, dict[str, int] | None]:
        built.append(pin_map["a"])
        return original(pin_map)

    monkeypatch.setattr(search, "_compile_task", _compile)
    monkeypatch.setattr(cf, "ProcessPoolExecutor", _InlinePool)
    run_search(
        SelectionSearchConfig(
            experiment=replace(_experiment(_SCALED), storage_only=True),
            budget=ErrorBudget(limits={"rel_max": 1.0}),
            ladder=("e5m10", "fp32", "fp64"),
            n_samples=1,
            n_warmup=1,
            n_reps=2,
            exhaustive=True,
        )
    )
    assert built == ["fp64", "e5m10", "fp32"]


# Reproducer (never remove): on spcl's dace, gpu_vectorize was ignored with a warning and the run went on unvectorized.
def test_gpu_vectorize_on_spcl_dace_names_the_extended_extra(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(flavour, "EXTENDED", False)
    with pytest.raises(flavour.ExtendedOnlyError, match=r"fp-arena\[dace-extended\]"):
        retarget.resolve_vectorize_config("gpu", True)


def scalar_temporaries_sdfg() -> dace.SDFG:
    """``b = (a + c) * (a - c)`` through the scalar temporaries ``tmp`` and ``other``."""
    sdfg = dace.SDFG("scalar_temporaries")
    for name in ("a", "b", "c"):
        sdfg.add_array(name, [1], dace.float64)
    state = sdfg.add_state()
    a, c = state.add_read("a"), state.add_read("c")
    product = state.add_tasklet("product", {"x", "y"}, {"z"}, "z = x * y")
    for name, op, conn in (("tmp", "+", "x"), ("other", "-", "y")):
        sdfg.add_scalar(name, dace.float64, transient=True)
        tasklet = state.add_tasklet(name, {"p", "q"}, {"r"}, f"r = p {op} q")
        access = state.add_access(name)
        state.add_edge(a, None, tasklet, "p", dace.Memlet("a[0]"))
        state.add_edge(c, None, tasklet, "q", dace.Memlet("c[0]"))
        state.add_edge(tasklet, "r", access, None, dace.Memlet(f"{name}[0]"))
        state.add_edge(access, None, product, conn, dace.Memlet(f"{name}[0]"))
    state.add_edge(product, "z", state.add_write("b"), None, dace.Memlet("b[0]"))
    return sdfg


def test_selection_applies_to_scalar_temporaries_before_merging() -> None:
    """Reproducer (never remove): scalar temporaries were merged before include and exclude saw their names, so an
    included one got no knob and an excluded one was lowered with the others."""
    sdfg = scalar_temporaries_sdfg()

    def names(selection: KnobSelection) -> set[str]:
        return {k.name for k in find_knobs(sdfg, selection)}

    assert names(KnobSelection(sources=False, include=frozenset({"tmp"}))) == {"tmp"}
    assert names(KnobSelection(sources=False, overrides=True)) == {"b", SCALARS_KEY}
    assert names(KnobSelection(sources=False, overrides=True, include=frozenset({"tmp"}))) == {"b", "tmp", SCALARS_KEY}
    assert names(KnobSelection(sources=False, overrides=True, exclude=frozenset({"tmp"}))) == {"b", "other"}


def no_mixed_rules(monkeypatch: pytest.MonkeyPatch) -> SelectionSearchConfig:
    """An exhaustive search of ``c = a * b`` whose promotion rules do not cover fp16 with fp64."""
    monkeypatch.setattr(cf, "ProcessPoolExecutor", _InlinePool)
    sdfg = dace.SDFG("direct_product")
    sdfg.add_symbol("N", dace.int64)
    for name in ("a", "b", "c"):
        sdfg.add_array(name, [N], dace.float64)
    sdfg.add_state().add_mapped_tasklet(
        "product",
        {"i": "0:N"},
        {"x": dace.Memlet("a[i]"), "y": dace.Memlet("b[i]")},
        "z = x * y",
        {"z": dace.Memlet("c[i]")},
        external_edges=True,
    )
    rules = {
        frozenset({dace.float16, dace.float32}): dace.float32,
        frozenset({dace.float32, dace.float64}): dace.float64,
    }
    return SelectionSearchConfig(
        experiment=replace(_experiment(sdfg), promotion_rules=rules),
        budget=ErrorBudget(limits={"rel_max": 1.0}),
        ladder=("fp16", "fp64"),
        n_reps=1,
        exhaustive=True,
    )


def test_search_skips_configs_the_precision_pass_refuses(monkeypatch: pytest.MonkeyPatch) -> None:
    """Reproducer (never remove): a config the precision pass refused aborted the search from its key task."""
    with pytest.warns(UserWarning, match="Skipping config"):
        result = run_search(no_mixed_rules(monkeypatch))

    refused = [e.precision for e in result.evaluations if e.outcome == "failed"]
    assert sorted(refused, key=str) == [{"a": "fp16"}, {"b": "fp16"}]
    assert [f.precision for f in result.failures] == refused
    assert all("No promotion rule" in f.error for f in result.failures)
    assert result.best is not None


def test_search_aborts_on_a_bug_in_the_key_task(monkeypatch: pytest.MonkeyPatch) -> None:
    """Only a refusal of the pass condemns a config: any other error ends the search."""

    def broken(pin_map: PrecisionMap) -> NoReturn:
        raise ValueError("a bug")

    cfg = no_mixed_rules(monkeypatch)
    monkeypatch.setattr(search, "_key_task", broken)
    with pytest.raises(ValueError, match="a bug"):
        run_search(cfg)


@dace.program
def through_array(a: dace.float64[N], c: dace.float64[N]) -> None:
    t = a * 2.5
    c[:] = t + a


@pytest.mark.parametrize(
    ("sdfg", "knobs"),
    [
        (through_array.to_sdfg(simplify=False), KnobSelection(overrides=True, constants=True, exclude=frozenset({"c"}))),
        (_PINGPONG, KnobSelection()),
    ],
    ids=["override", "in-place"],
)
def test_reported_precision_rebuilds_the_measured_program(
    monkeypatch: pytest.MonkeyPatch, sdfg: dace.SDFG, knobs: KnobSelection
) -> None:
    """Reproducer (never remove): pins at their highest rung were left out of the reported precision, although an array
    the program writes follows its inputs down without its pin."""
    exp = _experiment(sdfg)
    measured: list[CanonicalKey] = []

    def compiled(pin_map: PrecisionMap) -> tuple[str, None]:
        measured.append(canonical_typing(exp, pin_map))
        return "unused", None

    def graded(build_folder: str, pin_map: PrecisionMap) -> tuple[dict[str, ErrorStats], PerfResult]:
        exact = ErrorStats(**dict.fromkeys(METRICS, 0.0))
        return {name: exact for name in ("a", "b", "c")}, PerfResult(precision=pin_map, total_times=[1.0])

    monkeypatch.setattr(search, "_compile_task", compiled)
    monkeypatch.setattr(search, "_grade_task", graded)
    monkeypatch.setattr(cf, "ProcessPoolExecutor", _InlinePool)
    result = run_search(
        SelectionSearchConfig(
            experiment=exp,
            budget=ErrorBudget(limits={"rel_max": 1.0}),
            knobs=knobs,
            ladder=("fp32", "fp64"),
            n_reps=1,
            keep_builds=True,
            exhaustive=True,
        )
    )

    reported = [canonical_typing(exp, e.precision) for e in result.evaluations if not e.cached]
    assert len(measured) > 2
    assert sorted(key[0] for key in reported) == sorted(key[0] for key in measured)
