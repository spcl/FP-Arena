# Copyright 2019-2026 ETH Zurich and the FP-Arena authors. All rights reserved.
"""
Search for the fastest per-array precision assignment for the ECMWF CloudSC
cloud-microphysics dwarf within its time-step noise floor (``run_search``). ``--help`` lists the options.
"""

from __future__ import annotations

import dace
from search_common import knob_scopes, run_stored, search_parser

from fp_arena.corpus.build_cloudsc import build_cloudsc_sdfg
from fp_arena.corpus.cloudsc.cloudsc_noise_floor import (
    CLOUDSC_STATES,
    timestep_snr_floor,
)
from fp_arena.corpus.cloudsc.cloudsc_reference_data import (
    REFERENCE_KLEV,
    reference_free_symbols,
    reference_input_distributions,
    reference_scalar_args,
)
from fp_arena.corpus.cloudsc.offload_cloudsc_to_gpu import offload_cloudsc_to_gpu
from fp_arena.search import (
    ErrorBudget,
    ExperimentConfig,
    Objective,
    SelectionSearchConfig,
    Target,
)

KLON = 262144
KLEV = REFERENCE_KLEV

# Physics step in seconds; None keeps input.h5's ptsphy (3600 s).
PTSPHY: float | None = None


def build_experiment(name: str, sdfg: dace.SDFG | None = None) -> ExperimentConfig:
    """The canonicalized CloudSC program, its sizes, reference inputs and GPU settings, as an experiment."""
    sdfg = build_cloudsc_sdfg() if sdfg is None else sdfg
    scalar_args = reference_scalar_args(sdfg)
    if PTSPHY is not None:
        scalar_args["ptsphy"] = PTSPHY
    return ExperimentConfig(
        name=name,
        program=sdfg,
        symbols=reference_free_symbols(sdfg, klon=KLON, klev=KLEV),
        scalar_args=scalar_args,
        inputs=reference_input_distributions(sdfg, klon=KLON),
        target=Target.GPU,
        gpu_offload=offload_cloudsc_to_gpu,
        gpu_vectorize=False,
        gpu_block_size=(256, 1, 1),
        derived_outputs=CLOUDSC_STATES,
    )


def main() -> None:
    parser = search_parser("cloudsc")
    parser.add_argument(
        "--all-outputs",
        action="store_true",
        help="check every array the kernel writes (tendencies, fluxes, ...) against "
        "its own time-step noise floor, not only the end-of-step state.",
    )
    args = parser.parse_args()
    knobs, tag = knob_scopes(args.knobs)
    if args.all_outputs:
        tag += "_all_outputs"

    experiment = build_experiment(f"cloudsc_{tag}")
    sdfg = experiment.program

    # A point is feasible when its end-of-step state (and with --all-outputs
    # every written array) stays at least as close to fp64 as one step and two
    # half steps are to each other (variance SNR).
    floor = timestep_snr_floor(sdfg, nsub=2, dt=PTSPHY, outputs=args.all_outputs)
    for state, db in floor.items():
        print(f"  noise floor {state:10s} {db:7.2f} dB")
    budget = ErrorBudget(limits={"snr_var": floor}, arrays=list(floor))

    cfg = SelectionSearchConfig(
        experiment=experiment,
        budget=budget,
        knobs=knobs,
        n_warmup=3,
        objective=Objective.KERNEL,
        compute_budget=args.max_configs,
        prune_above_feasible=args.prune_above_feasible,
        devices=[0, 1, 2, 3],
        compile_workers=128,
    )

    run_stored(cfg, f"cloudsc_search_{tag}")


if __name__ == "__main__":
    main()
