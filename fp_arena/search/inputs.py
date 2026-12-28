# Copyright 2019-2026 ETH Zurich and the FP-Arena authors. All rights reserved.
"""
The argument values of a run: input distributions, additive noise and memory layout.

An input is a SciPy distribution or a function ``(shape, rng) -> ndarray``. A read array without one is uniform
on [0, 1].
"""

from __future__ import annotations

import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    Protocol,
    Union,
    runtime_checkable,
)

import dace
import numpy as np
from scipy import stats as _stats

if TYPE_CHECKING:
    from fp_arena.search.config import ExperimentConfig

#: For read arrays without a distribution
_DEFAULT_INPUT = _stats.uniform(0.0, 1.0)


@runtime_checkable
class SupportsRVS(Protocol):
    """A SciPy distribution."""

    def rvs(self, *args: Any, **kwargs: Any) -> Any: ...


class InputDistribution:
    """Draws one array of a shape and dtype."""

    def sample(
        self, shape: Sequence[int], dtype: np.dtype, rng: np.random.Generator
    ) -> np.ndarray:
        raise NotImplementedError


@dataclass
class _ScipyDistribution(InputDistribution):
    dist: SupportsRVS

    def sample(
        self, shape: Sequence[int], dtype: np.dtype, rng: np.random.Generator
    ) -> np.ndarray:
        return np.asarray(self.dist.rvs(size=tuple(shape), random_state=rng)).astype(
            dtype
        )


@dataclass
class _CallableDistribution(InputDistribution):
    fn: Callable[[Sequence[int], np.random.Generator], np.ndarray]

    def sample(
        self, shape: Sequence[int], dtype: np.dtype, rng: np.random.Generator
    ) -> np.ndarray:
        return np.asarray(self.fn(tuple(shape), rng)).astype(dtype)


DistributionLike = Union[
    SupportsRVS, Callable[[Sequence[int], np.random.Generator], np.ndarray]
]


def as_distribution(spec: DistributionLike) -> InputDistribution:
    """Accept a SciPy distribution or a ``(shape, rng)`` function."""
    if isinstance(spec, InputDistribution):
        return spec
    if isinstance(spec, SupportsRVS):
        return _ScipyDistribution(spec)
    if callable(spec):
        return _CallableDistribution(spec)
    raise TypeError(
        f"Cannot interpret {spec!r} as an input generator; pass a scipy.stats "
        f"distribution or a (shape, rng)->ndarray initialisation function"
    )


@dataclass
class Noise:
    """
    Additive noise on an input: ``x + relative*|x|*R + absolute*A``. ``R`` and ``A`` are draws from
    ``relative_dist`` and ``absolute_dist``. Each term needs both its magnitude and its distribution.
    """

    relative: float = 0.0
    absolute: float = 0.0
    relative_dist: DistributionLike | None = None
    absolute_dist: DistributionLike | None = None

    def __post_init__(self) -> None:
        for term, mag, dist in (
            ("relative", self.relative, self.relative_dist),
            ("absolute", self.absolute, self.absolute_dist),
        ):
            if (mag != 0.0) != (dist is not None):
                raise ValueError(
                    f"Noise.{term} is half-specified: set both a nonzero "
                    f"{term} and {term}_dist, or neither"
                )
        if self.relative == 0.0 and self.absolute == 0.0:
            raise ValueError(
                "Noise perturbs nothing: set a relative and/or absolute term"
            )

    def apply(self, arr: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        # In place, so that the result keeps the memory layout of ``arr``
        out = np.array(arr, copy=True)
        if self.relative and self.relative_dist is not None:
            draw = as_distribution(self.relative_dist).sample(out.shape, out.dtype, rng)
            out += self.relative * np.abs(out) * draw
        if self.absolute and self.absolute_dist is not None:
            draw = as_distribution(self.absolute_dist).sample(out.shape, out.dtype, rng)
            out += self.absolute * draw
        return out if out.ndim else out[()]  # a scalar argument stays a scalar


def materialize_shape(
    shape: Sequence[Any], symbols: Mapping[str, float]
) -> tuple[int, ...]:
    """The integer shape under ``symbols``."""
    out: list[int] = []
    for dim in shape:
        if isinstance(dim, (int, np.integer)):
            out.append(int(dim))
            continue
        try:
            out.append(int(dace.symbolic.evaluate(dim, symbols)))
        except Exception as exc:
            raise ValueError(
                f"Cannot resolve dimension {dim!r} from symbols {symbols}; "
                f"provide it in ExperimentConfig.symbols"
            ) from exc
    return tuple(out)


def _in_layout(
    arr: np.ndarray, desc: dace.data.Array, symbols: Mapping[str, float]
) -> np.ndarray:
    """``arr`` laid out by ``desc.strides``, which the SDFG indexes by."""
    if arr.ndim < 2:
        return np.ascontiguousarray(arr)
    strides = materialize_shape(desc.strides, symbols)
    order = sorted(range(arr.ndim), key=lambda d: strides[d], reverse=True)
    if order == list(range(arr.ndim)):
        return np.ascontiguousarray(arr)

    view = np.empty([arr.shape[d] for d in order], arr.dtype).transpose(
        tuple(np.argsort(order).tolist())
    )
    out = np.empty_like(view, order="K")
    if tuple(s // arr.itemsize for s in out.strides) != strides:
        raise ValueError(
            f"Strides {strides} of an array of shape {arr.shape} are not a "
            f"permutation of a dense layout"
        )
    out[...] = arr
    return out


def check_noise(sdfg: dace.SDFG, noise: Mapping[str, Noise], reads: set[str]) -> None:
    """Refuse noise on anything but an array or scalar argument that ``sdfg`` reads."""
    for name in noise:
        desc = sdfg.arrays.get(name)
        if name not in reads or not isinstance(desc, (dace.data.Array, dace.data.Scalar)) or desc.transient:
            raise ValueError(f"Perturbed array {name!r} is not a read input of SDFG {sdfg.name!r}")


def check_inputs(sdfg: dace.SDFG, inputs: Mapping[str, DistributionLike]) -> None:
    """Refuse an input distribution that names no array argument of ``sdfg``."""
    arguments = {n for n, d in sdfg.arrays.items() if isinstance(d, dace.data.Array) and not d.transient}
    unknown = sorted(set(inputs) - arguments)
    if unknown:
        raise ValueError(f"ExperimentConfig.inputs {unknown} name no array argument of SDFG {sdfg.name!r}")


def make_call_args(
    sdfg: dace.SDFG,
    experiment: ExperimentConfig,
    rng: np.random.Generator,
    noise: dict[str, Noise] | None = None,
    reads: set[str] | None = None,
) -> dict[str, Any]:
    """
    The keyword arguments of one run: arrays, symbols and scalars. Read arrays are sampled and then perturbed by
    ``noise``. Written arrays are zero.
    """
    noise = noise or {}
    read = sdfg.read_and_write_sets()[0] if reads is None else reads
    check_noise(sdfg, noise, read)
    check_inputs(sdfg, experiment.inputs)
    args: dict[str, Any] = {}
    defaulted: list[str] = []
    for name, desc in sdfg.arrays.items():
        if desc.transient or not isinstance(desc, dace.data.Array):
            continue
        shape = materialize_shape(desc.shape, experiment.symbols)
        np_dtype = desc.dtype.as_numpy_dtype()
        if name in read:
            spec = experiment.inputs.get(name)
            if spec is None:
                defaulted.append(name)
                spec = _DEFAULT_INPUT
            dist = as_distribution(spec)
            arr = dist.sample(shape, np_dtype, rng)
            n = noise.get(name)
            if n is not None:
                arr = n.apply(arr, rng)
            args[name] = _in_layout(arr, desc, experiment.symbols)
        else:
            args[name] = _in_layout(np.zeros(shape, np_dtype), desc, experiment.symbols)
    if defaulted:
        warnings.warn(
            f"No input distribution for arrays: {sorted(defaulted)}. "
            f"Using default uniform[0, 1]."
        )
    args.update(experiment.symbols)
    args.update(experiment.scalar_args)
    for name in noise:
        if name in experiment.scalar_args:
            args[name] = noise[name].apply(args[name], rng)
    return args


def zero_call_args(sdfg: dace.SDFG, experiment: ExperimentConfig) -> dict[str, Any]:
    """Call arguments with all arrays zero."""
    args: dict[str, Any] = {}
    for name, desc in sdfg.arrays.items():
        if desc.transient or not isinstance(desc, dace.data.Array):
            continue
        shape = materialize_shape(desc.shape, experiment.symbols)
        zeros = np.zeros(shape, desc.dtype.as_numpy_dtype())
        args[name] = _in_layout(zeros, desc, experiment.symbols)
    args.update(experiment.symbols)
    args.update(experiment.scalar_args)
    return args
