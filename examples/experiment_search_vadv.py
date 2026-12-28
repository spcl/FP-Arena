# Copyright 2019-2026 ETH Zurich and the FP-Arena authors. All rights reserved.
"""
Search for the fastest per-array precision assignment for the vertical advection (vadv) kernel within an error budget
(``run_search``). ``--help`` lists the options.
"""

from collections.abc import Sequence

import dace as dc
import numpy as np
from dace.transformation.auto import auto_optimize as aopt
from dace.transformation.dataflow import (
    MapFusion,
    PruneConnectors,
    TrivialMapElimination,
)
from dace.transformation.interstate import LoopToMap, MoveLoopIntoMap
from dace.transformation.passes.insert_explicit_copies import InsertExplicitCopies
from scipy import stats
from search_common import run_stencil_search, shared_rng

from fp_arena.corpus.vdav import dtr_stage, vadv
from fp_arena.search import ExperimentConfig, Target
from fp_arena.search.inputs import DistributionLike

I, J, K = 1024, 1024, 512


def _wind(shape: Sequence[int], rng: np.random.Generator) -> np.ndarray:
    profile = np.linspace(20.0, 5.0, shape[2])
    return profile + shared_rng(rng, "vadv wind").normal(0.0, 1.0, shape)


INPUTS: dict[str, DistributionLike] = {
    "u_pos": _wind,
    "u_stage": _wind,
    "wcon": stats.norm(0.0, 0.05 * dtr_stage),
    "utens": stats.norm(0.0, 1e-4),
    "utens_stage": stats.norm(0.0, 1e-4),
}


def build_experiment(name: str) -> ExperimentConfig:
    """The vadv program (optimized), its sizes, inputs and GPU settings, as an experiment."""
    sdfg = vadv.to_sdfg(simplify=True)
    for desc in sdfg.arrays.values():
        if isinstance(desc, dc.data.Array) and len(desc.shape) == 3:
            n0, n1, _ = desc.shape
            desc.strides = (n1, 1, n0 * n1)
    sdfg = aopt.auto_optimize(sdfg, dc.DeviceType.CPU)
    sdfg.apply_transformations_repeated(LoopToMap)
    sdfg.apply_transformations_repeated(TrivialMapElimination)
    sdfg.apply_transformations_repeated(MapFusion)
    sdfg.apply_transformations_repeated(PruneConnectors)
    sdfg.simplify()
    InsertExplicitCopies().apply_pass(sdfg, {})
    sdfg.apply_transformations_repeated(MoveLoopIntoMap, options={"cfg_body": True})
    sdfg.apply_transformations_repeated(MapFusion)
    sdfg.simplify()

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
    run_stencil_search("vadv", build_experiment)
