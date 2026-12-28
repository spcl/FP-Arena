# Copyright 2019-2026 ETH Zurich and the FP-Arena authors. All rights reserved.
"""
Search for the fastest per-array precision assignment for the horizontal diffusion (hdiff) stencil within an error budget
(``run_search``). ``--help`` lists the options.
"""

from scipy import stats
from search_common import fuse_stencil_maps, run_stencil_search

from fp_arena.corpus.hdiff import hdiff
from fp_arena.search import ExperimentConfig, Target

I, J, K = 2048, 1024, 512

INPUTS = {
    "in_field": stats.norm(7.0, 1.0),
    "coeff": stats.uniform(0.02, 0.01),
}


def build_experiment(name: str) -> ExperimentConfig:
    """The hdiff program (optimized), its sizes, inputs and GPU settings, as an experiment."""
    sdfg = hdiff.to_sdfg(simplify=True)
    fuse_stencil_maps(sdfg)

    return ExperimentConfig(
        name=name,
        program=sdfg,
        symbols={"I": I, "J": J, "K": K},
        inputs=INPUTS,
        target=Target.GPU,
        gpu_vectorize=True,
        gpu_block_size=(256, 1, 1),
    )


if __name__ == "__main__":
    run_stencil_search("hdiff", build_experiment)
