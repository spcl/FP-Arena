# Copyright 2019-2026 ETH Zurich and the FP-Arena authors. All rights reserved.
"""Experiment configs."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from typing import TYPE_CHECKING, Any

import dace

from fp_arena.search.inputs import DistributionLike, Noise

if TYPE_CHECKING:
    from dace.transformation.passes.vectorization.config import VectorizeConfig

    from fp_arena.search.results import ErrorStats

#: ``{array_name: precision_key}`` for the pinned arrays.
PrecisionMap = dict[str, str]
PromotionRules = dict[frozenset[dace.dtypes.typeclass], dace.dtypes.typeclass]

#: :data:`PrecisionMap` key for float literals, constant fills and read-only float scalars and symbols.
CONSTANTS_KEY = "__constants__"

#: :data:`PrecisionMap` key for every single-element float temporary.
SCALARS_KEY = "__scalars__"


class Target(StrEnum):
    """Where an experiment runs."""

    CPU = "cpu"
    GPU = "gpu"


class Objective(StrEnum):
    """The ``PerfResult`` timing phase a search minimises."""

    TOTAL = "total"
    KERNEL = "kernel"
    H2D = "h2d"
    D2H = "d2h"
    CAST_IN = "cast_in"
    CAST_OUT = "cast_out"


@dataclass
class ExperimentConfig:
    """
    The program under test and what a run of it needs.

    :param name: groups results in the database.
    :param program: the SDFG under test.
    :param inputs: a distribution per *read* array.
    :param promotion_rules: resolves precision conflicts. ``None`` uses ``DEFAULT_PROMOTION_RULES``.
    :param symbols: values of the free symbols, for example ``{"N": 100}``.
    :param scalar_args: values of the scalar arguments.
    :param target: CPU or GPU.
    :param seed: base seed for inputs and noise.
    :param gpu_block_size: thread block ``[x, y, z]`` of every GPU map, x contiguous. ``None`` keeps DaCe's.
    :param gpu_vectorize: run the GPU vectorization. Needs dace-extended.
    :param gpu_vectorize_config: its config. ``None`` uses
        :func:`~fp_arena.search.retarget.default_gpu_vectorize_config`.
    :param gpu_offload: replaces the generic GPU offload. Must be a module-level function, because the search
        pickles the config to its workers.
    :param derived_outputs: extra outputs computed after a call, ``{name: fn(args) -> ndarray}``.
    :param storage_only: a precision point changes only the storage type of the pinned arrays.
    """

    name: str
    program: dace.SDFG
    inputs: Mapping[str, DistributionLike] = field(default_factory=dict)
    promotion_rules: PromotionRules | None = None
    symbols: Mapping[str, float] = field(default_factory=dict)
    scalar_args: dict[str, Any] = field(default_factory=dict)
    target: Target = Target.CPU
    seed: int = 0
    gpu_block_size: Sequence[int] | None = None
    gpu_vectorize: bool = False
    gpu_vectorize_config: VectorizeConfig | None = None
    gpu_offload: Callable[[dace.SDFG], None] | None = None
    derived_outputs: Mapping[str, Callable[[dict[str, Any]], Any]] = field(
        default_factory=dict
    )
    storage_only: bool = False

    def __post_init__(self) -> None:
        self.target = Target(self.target)


@dataclass
class PerformanceAnalysisConfig:
    """Measure the runtime of each precision point."""

    experiment: ExperimentConfig
    precisions: list[PrecisionMap] = field(default_factory=lambda: [{}])
    noise: dict[str, Noise] = field(default_factory=dict)
    n_warmup: int = 1
    n_reps: int = 10


@dataclass
class ErrorAnalysisConfig:
    """
    Measure the per-array error of each precision point against a high-precision reference, over ``n_samples``
    input samples. ``reference`` is one key for all arrays or a ``{name: key}`` map.
    """

    experiment: ExperimentConfig
    precisions: list[PrecisionMap] = field(default_factory=lambda: [{}])
    noise: dict[str, Noise] = field(default_factory=dict)
    reference: str | dict[str, str] = "fp64"
    n_samples: int = 1


@dataclass
class PerturbationAnalysisConfig:
    """
    Measure input sensitivity. Each input in ``noise`` is perturbed alone. Every written array is compared with
    the clean run at the same precision point, over ``n_samples`` samples.
    """

    experiment: ExperimentConfig
    noise: dict[str, Noise]
    precisions: list[PrecisionMap] = field(default_factory=lambda: [{}])
    n_samples: int = 1


@dataclass
class ErrorBudget:
    """
    What makes a precision point feasible. Every constraint must hold on every checked output.

    ``limits`` are absolute. ``from_perturbation`` scales the noise floor, which is the error that input noise
    alone causes. The tighter of the two wins::

        ErrorBudget(limits={"rel_max": 1e-5}, from_perturbation={"l2_norm": 1.0})

    :param limits: ``{metric: limit}`` or ``{metric: {array: limit}}``. Metrics are the
        :class:`~fp_arena.search.results.ErrorStats` fields.
    :param from_perturbation: ``{metric: factor}`` on the noise floor.
    :param arrays: the checked outputs. ``None`` checks all.
    :param predicate: an extra test, run after the limits pass.
    """

    limits: dict[str, float | dict[str, float]] = field(default_factory=dict)
    from_perturbation: dict[str, float] | None = None
    arrays: list[str] | None = None
    predicate: Callable[[dict[str, ErrorStats]], bool] | None = None

    def __post_init__(self) -> None:
        if not self.limits and not self.from_perturbation and self.predicate is None:
            raise ValueError(
                "ErrorBudget constrains nothing: set limits, from_perturbation, "
                "and/or a predicate (otherwise every point is trivially feasible)"
            )
        # Local import: results imports PrecisionMap from this module.
        from fp_arena.search.results import METRICS

        for metric in (*self.limits, *(self.from_perturbation or {})):
            if metric not in METRICS:
                raise ValueError(
                    f"Unknown error metric {metric!r}; known: {sorted(METRICS)}"
                )
        for metric, factor in (self.from_perturbation or {}).items():
            if factor <= 0.0:
                raise ValueError(
                    f"from_perturbation[{metric!r}] must be a positive factor, "
                    f"got {factor}"
                )


#: Every objective.
OBJECTIVES = tuple(Objective)
