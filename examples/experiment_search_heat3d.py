# Copyright 2019-2026 ETH Zurich and the FP-Arena authors. All rights reserved.
"""
Search for the fastest per-array precision assignment for heat3d within an error budget
(``run_search``). ``--help`` lists the options.
"""

from collections.abc import Sequence

import numpy as np
from search_common import fuse_stencil_maps, run_stencil_search, shared_rng

from fp_arena.corpus.heat3d import heat3d_kernel
from fp_arena.search import ExperimentConfig, Target

GRID_N = 1024
TSTEPS = 40


def _field(shape: Sequence[int], rng: np.random.Generator) -> np.ndarray:
    return shared_rng(rng, "heat3d").normal(50.0, 10.0, shape)


INPUTS = {"A": _field, "B": _field}


def build_experiment(name: str) -> ExperimentConfig:
    """The heat3d program (optimized), its sizes, inputs and GPU settings, as an experiment."""
    sdfg = heat3d_kernel.to_sdfg(simplify=True)
    fuse_stencil_maps(sdfg)

    return ExperimentConfig(
        name=name,
        program=sdfg,
        symbols={"N": GRID_N},
        scalar_args={"TSTEPS": TSTEPS},
        inputs=INPUTS,
        target=Target.GPU,
        gpu_vectorize=True,
        gpu_block_size=(256, 1, 1),
    )


if __name__ == "__main__":
    run_stencil_search("heat3d", build_experiment)
