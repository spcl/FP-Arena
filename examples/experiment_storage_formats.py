# Copyright 2026 ETH Zurich and the FP-Arena authors. All rights reserved.
"""
Overhead and accuracy of storage floats against native types, on the corpus kernels.

Every precision point stores the kernel's input arrays in one format and keeps
all computation in fp64 (``storage_only=True``):

* ``fp64``                    -- the unmodified program (baseline);
* ``fp32``, ``fp16``          -- native storage, hardware conversion;
* ``e8m23``, ``e5m10``        -- storage floats with the fp32 / fp16 bit layout
                                 (same precision as the native rows: the
                                 difference is the cost of the software codec);
* ``e8m7``, ``e5m2``, ``e4m3`` -- bf16 and fp8 layouts, no native counterpart here;
* any other ``e<E>m<M>`` key given to ``--formats``.

For each point it measures the runtime (``run_performance``: total, kernel,
and the input cast/encode phase) and the error of every output against the
fp64 program (``run_error``). The problems and their sizes, inputs and GPU
settings are those of ``experiment_search_<problem>.py``.

Results go to ``storage_formats-<job id>/``: a ``ResultStore`` database per
problem, ``performance.csv`` and ``accuracy.csv``. See ``README.md``.

Usage::

    python examples/experiment_storage_formats.py --problems heat3d hdiff vadv
"""

from __future__ import annotations

import argparse
import csv
import os
import statistics
import sys
import traceback
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

import dace  # noqa: E402
import experiment_search_cloudsc  # noqa: E402
import experiment_search_hdiff  # noqa: E402
import experiment_search_heat3d  # noqa: E402
import experiment_search_vadv  # noqa: E402

from fp_arena.corpus.cloudsc.cloudsc_noise_floor import timestep_snr_floor  # noqa: E402
from fp_arena.search import (  # noqa: E402
    ErrorAnalysisConfig,
    ErrorResult,
    ExperimentConfig,
    PerformanceAnalysisConfig,
    PrecisionMap,
    ResultStore,
    run_error,
    run_performance,
)
from fp_arena.storage import StorageFormat  # noqa: E402

#: One CSV row: column name to value.
Row = dict[str, Any]

PROBLEMS = {
    "cloudsc": experiment_search_cloudsc,
    "heat3d": experiment_search_heat3d,
    "hdiff": experiment_search_hdiff,
    "vadv": experiment_search_vadv,
}

#: (label, precision key, native counterpart of the same layout or None)
FORMATS = [
    ("fp32", "fp32", None),
    ("e8m23", "e8m23", "fp32"),
    ("fp16", "fp16", None),
    ("e5m10", "e5m10", "fp16"),
    ("e8m7", "e8m7", None),
    ("e5m2", "e5m2", None),
    ("e4m3", "e4m3", None),
]


def _format_arg(value: str) -> str:
    """A label from ``FORMATS`` or a storage float key (checked by parsing it)."""
    if value in {lbl for lbl, _, _ in FORMATS}:
        return value
    try:
        StorageFormat.parse(value)
    except ValueError as err:
        raise argparse.ArgumentTypeError(str(err)) from None
    return value


def _label(pin_map: dict[str, str]) -> str:
    keys = set(pin_map.values())
    return keys.pop() if len(keys) == 1 else ("fp64" if not keys else "mixed")


def _median(xs: list[float]) -> float:
    return statistics.median(xs) if xs else float("nan")


def _perf_rows(
    problem: str,
    experiment: ExperimentConfig,
    points: list[PrecisionMap],
    args: argparse.Namespace,
) -> list[Row]:
    rows: list[Row] = []
    for pin_map in points:
        label = _label(pin_map)
        try:
            [perf] = run_performance(
                PerformanceAnalysisConfig(
                    experiment, precisions=[pin_map], n_warmup=args.n_warmup, n_reps=args.n_reps
                ),
                store=args.store,
            )
        except Exception as err:  # keep going: report the point as failed
            traceback.print_exc()
            rows.append({"problem": problem, "format": label, "status": f"failed: {type(err).__name__}: {err}"[:300]})
            continue
        rows.append(
            {
                "problem": problem,
                "format": label,
                "status": "ok",
                "total_ms": _median(perf.total_times),
                "kernel_ms": _median(perf.kernel_times),
                "cast_in_ms": _median(perf.cast_in_times),
                "cast_out_ms": _median(perf.cast_out_times),
                "n_reps": len(perf.kernel_times),
            }
        )
    base = next((r for r in rows if r["format"] == "fp64" and r["status"] == "ok"), None)
    by_label = {r["format"]: r for r in rows if r["status"] == "ok"}
    for r in rows:
        if r["status"] != "ok":
            continue
        if base:
            r["kernel_vs_fp64"] = r["kernel_ms"] / base["kernel_ms"]
            r["total_vs_fp64"] = r["total_ms"] / base["total_ms"]
        native = next((n for lbl, _, n in FORMATS if lbl == r["format"]), None)
        if native in by_label:
            r["native"] = native
            r["kernel_vs_native"] = r["kernel_ms"] / by_label[native]["kernel_ms"]
            r["cast_in_vs_native"] = r["cast_in_ms"] / by_label[native]["cast_in_ms"]
    return rows


def _error_results(
    experiment: ExperimentConfig,
    points: list[PrecisionMap],
    args: argparse.Namespace,
) -> tuple[list[ErrorResult], dict[str, str]]:
    """
    One ``run_error`` per point (and so one reference build each): ``run_error`` loads
    every point of a batch up front, each with its own device state, and at these sizes
    seven of them do not fit on the GPU together.
    """
    results: list[ErrorResult] = []
    failures: dict[str, str] = {}
    for pin_map in points:
        try:
            results += run_error(ErrorAnalysisConfig(
                    experiment,
                    precisions=[pin_map],
                    reference="fp64",
                    n_samples=args.n_samples,
                ), store=args.store)
        except Exception as err:
            traceback.print_exc()
            failures[_label(pin_map)] = f"failed: {type(err).__name__}: {err}"[:300]
    return results, failures


def _noise_floor(problem: str, experiment: ExperimentConfig) -> dict[str, float]:
    """CloudSC: ``{array: snr_var dB}`` between one time step and two half steps (fp64, CPU, klon=100)."""
    if problem != "cloudsc":
        return {}
    try:
        return timestep_snr_floor(experiment.program, nsub=2, outputs=True)
    except Exception:
        traceback.print_exc()
        return {}


def _accuracy_rows(
    problem: str,
    experiment: ExperimentConfig,
    points: list[PrecisionMap],
    args: argparse.Namespace,
) -> list[Row]:
    floor = _noise_floor(problem, experiment)
    results, failures = _error_results(experiment, points, args)
    rows: list[Row] = [
        {"problem": problem, "format": label, "status": msg}
        for label, msg in failures.items()
    ]
    for r in results:
        for array, e in sorted(r.errors.items()):
            rows.append(
                {
                    "problem": problem,
                    "format": _label(r.precision),
                    "status": "ok",
                    "array": array,
                    "rel_mean": e.rel_mean,
                    "rel_max": e.rel_max,
                    "linf": e.linf,
                    "snr_var_db": e.snr_var,
                    **({"noise_floor_db": floor[array]} if array in floor else {}),
                    "n_samples": r.n_samples,
                }
            )
    return rows


def _write_csv(path: Path, rows: list[Row]) -> None:
    fields: list[str] = []
    for r in rows:
        fields += [k for k in r if k not in fields]
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _print_perf(rows: list[Row]) -> None:
    print(f"\n{'problem':8} {'format':7} {'kernel ms':>10} {'cast_in ms':>10} {'total ms':>10} "
          f"{'kern/fp64':>9} {'kern/native':>11} {'cast/native':>11}")
    for r in rows:
        if r["status"] != "ok":
            print(f"{r['problem']:8} {r['format']:7} {r['status']}")
            continue
        def f(key: str, fmt: str = "{:9.2f}") -> str:
            return fmt.format(r[key]) if key in r else " " * len(fmt.format(0.0))
        print(f"{r['problem']:8} {r['format']:7} {r['kernel_ms']:10.3f} {r['cast_in_ms']:10.3f} "
              f"{r['total_ms']:10.3f} {f('kernel_vs_fp64')} {f('kernel_vs_native', '{:11.2f}')} "
              f"{f('cast_in_vs_native', '{:11.2f}')}")


def _print_accuracy(rows: list[Row]) -> None:
    print(f"\n{'problem':8} {'format':7} {'array':18} {'rel_mean':>10} {'rel_max':>10} {'snr_var dB':>10} "
          f"{'floor dB':>9}")
    for r in rows:
        if r["status"] != "ok":
            print(f"{r['problem']:8} {r['format']:7} {r['status']}")
            continue
        floor = f"{r['noise_floor_db']:9.2f}" if "noise_floor_db" in r else ""
        print(f"{r['problem']:8} {r['format']:7} {r['array']:18} {r['rel_mean']:10.3e} "
              f"{r['rel_max']:10.3e} {r['snr_var_db']:10.2f} {floor}")


def main() -> None:
    assert __doc__ is not None
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[1])
    parser.add_argument("--problems", nargs="+", choices=sorted(PROBLEMS), default=sorted(PROBLEMS))
    parser.add_argument("--analyses", nargs="+", choices=("performance", "accuracy"),
                        default=["performance", "accuracy"])
    parser.add_argument("--formats", nargs="+", type=_format_arg, default=[lbl for lbl, _, _ in FORMATS],
                        help="labels from the table, or any storage float key such as e6m9 or e9m22")
    parser.add_argument("--n-warmup", type=int, default=3)
    parser.add_argument("--n-reps", type=int, default=10)
    parser.add_argument("--n-samples", type=int, default=3, help="input realisations for the error")
    parser.add_argument("--vectorize", action="store_true",
                        help="keep each problem's gpu_vectorize setting (default: no vectorization)")
    parser.add_argument("--out", type=Path, default=None,
                        help="output directory (default storage_formats-<job id>)")
    args = parser.parse_args()

    out = args.out or Path(f"storage_formats-{os.environ.get('SLURM_JOB_ID', 'local')}")
    out.mkdir(parents=True, exist_ok=True)
    keys = {lbl: key for lbl, key, _ in FORMATS} | {f: f for f in args.formats if StorageFormat.is_key(f)}

    perf_rows: list[Row] = []
    acc_rows: list[Row] = []
    for problem in args.problems:
        experiment = PROBLEMS[problem].build_experiment(f"{problem}_storage_formats")
        experiment.storage_only = True
        if not args.vectorize:
            experiment.gpu_vectorize = False
        # The floating-point arguments only (CloudSC also has integer/flag arrays).
        arrays = experiment.program.arrays
        sources = sorted(n for n in experiment.inputs if arrays[n].dtype in (dace.float64, dace.float32))
        points = [{name: keys[lbl] for name in sources} for lbl in args.formats]
        print(f"== {problem}: storing {len(sources)} arrays {sources}; formats {args.formats}; "
              f"vectorize {experiment.gpu_vectorize}", flush=True)
        args.store = ResultStore(str(out / f"{problem}.db"))
        try:
            if "performance" in args.analyses:
                perf_rows += _perf_rows(problem, experiment, [{}] + points, args)
                _write_csv(out / "performance.csv", perf_rows)
            if "accuracy" in args.analyses:
                acc_rows += _accuracy_rows(problem, experiment, points, args)
                _write_csv(out / "accuracy.csv", acc_rows)
        finally:
            args.store.close()

    if perf_rows:
        _print_perf(perf_rows)
    if acc_rows:
        _print_accuracy(acc_rows)
    print(f"\nresults in {out}/")


if __name__ == "__main__":
    main()
