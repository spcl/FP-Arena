# Copyright 2026 ETH Zurich and the FP-Arena authors. All rights reserved.
"""What the ``experiment_search_*.py`` examples share: options, the stencils' map fusion and the search run."""

import argparse
import os
import zlib
from collections.abc import Callable

import dace
import numpy as np
from dace.transformation.dataflow import (
    MapCollapse,
    MapFusion,
    OTFMapFusion,
    PruneConnectors,
    RedundantArray,
    RedundantSecondArray,
    TrivialMapElimination,
)
from dace.transformation.interstate import LoopToMap

from fp_arena.search import (
    ErrorBudget,
    ExperimentConfig,
    KnobSelection,
    Objective,
    ResultStore,
    SelectionSearchConfig,
    run_search,
)


def shared_rng(rng: np.random.Generator, name: str) -> np.random.Generator:
    """A generator for values that several inputs of one sample share."""
    seed = rng.bit_generator.seed_seq
    if not isinstance(seed, np.random.SeedSequence):
        raise TypeError("expected a SeedSequence-seeded generator")
    key = (*seed.spawn_key, zlib.crc32(name.encode()))
    return np.random.default_rng(np.random.SeedSequence(seed.entropy, spawn_key=key))


def fuse_stencil_maps(sdfg: dace.SDFG) -> None:
    """Parallelize the loops of a stencil program and fuse its maps."""
    sdfg.simplify()
    sdfg.apply_transformations_repeated(LoopToMap)
    sdfg.simplify()
    for transformation in (
        MapCollapse,
        LoopToMap,
        TrivialMapElimination,
        OTFMapFusion,
        MapFusion,
        PruneConnectors,
    ):
        sdfg.apply_transformations_repeated(transformation)
    sdfg.simplify()
    sdfg.apply_transformations_repeated(RedundantArray)
    sdfg.apply_transformations_repeated(RedundantSecondArray)


def search_parser(program: str) -> argparse.ArgumentParser:
    """The options every search example has."""
    parser = argparse.ArgumentParser(description=f"{program} precision selection search")
    parser.add_argument(
        "--knobs",
        nargs="+",
        choices=("sources", "overrides", "constants"),
        default=["sources"],
        metavar="SCOPE",
        help="knob scopes to search (space-separated): sources (read inputs, always included), overrides "
        "(intermediates and outputs, many more knobs), constants (float literals)",
    )
    parser.add_argument(
        "--max-configs",
        type=int,
        default=None,
        help="cap on distinct programs compiled (default: run to exhaustion)",
    )
    parser.add_argument(
        "--prune-above-feasible",
        action="store_true",
        help="skip configs a feasible config lowers at least as far (assumes more lowering is never slower)",
    )
    return parser


def knob_scopes(scopes: list[str]) -> tuple[KnobSelection, str]:
    """The knobs ``--knobs`` selects and the tag that names them in results."""
    selection = KnobSelection(overrides="overrides" in scopes, constants="constants" in scopes)
    return selection, "_".join(s for s in ("overrides", "constants") if s in scopes) or "sources"


def run_stored(cfg: SelectionSearchConfig, database: str) -> None:
    """Run the search, one database ``<database>-<job id>.db`` per run."""
    store = ResultStore(f"{database}-{os.environ.get('SLURM_JOB_ID', 'local')}.db")
    try:
        run_search(cfg, store=store)
    finally:
        store.close()


def run_stencil_search(program: str, build_experiment: Callable[[str], ExperimentConfig]) -> None:
    """The command line of a stencil's search example."""
    parser = search_parser(program)
    parser.add_argument(
        "--exhaustive",
        action="store_true",
        help="evaluate and time every config of the lattice instead of searching",
    )
    parser.add_argument(
        "--snr-db",
        type=float,
        default=60.0,
        help="error budget: the variance SNR in dB every output must keep against fp64 (default 60)",
    )
    args = parser.parse_args()
    knobs, tag = knob_scopes(args.knobs)
    experiment = build_experiment(f"{program}_{tag}")
    run_name = f"{experiment.name}_exhaustive" if args.exhaustive else f"{experiment.name}_{args.snr_db:g}dB"
    run_stored(
        SelectionSearchConfig(
            experiment=experiment,
            budget=ErrorBudget(limits={"snr_var": args.snr_db}),
            knobs=knobs,
            n_samples=7,
            n_warmup=3,
            objective=Objective.KERNEL,
            compute_budget=args.max_configs,
            devices=[0, 1, 2, 3],
            exhaustive=args.exhaustive,
            prune_above_feasible=args.prune_above_feasible,
            name=run_name,
        ),
        run_name,
    )
