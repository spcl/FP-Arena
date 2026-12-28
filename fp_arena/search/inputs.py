# Copyright 2019-2026 ETH Zurich and the FP-Arena authors. All rights reserved.
"""
What values go into a run: per-array input generators, optional additive noise,
and the materialisation of a run's call arguments.

An input is specified in one of two ways:

* **any SciPy distribution** (anything exposing ``rvs(size=, random_state=)``,
  which covers the whole ``scipy.stats`` catalogue.)
* **an initialisation function** ``(shape, rng) -> ndarray``.

As a default, any read array is sampled from a uniform distribution on [0, 1] without noise.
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

#: Default generator for unspecified read arrays (uniform on [0, 1]).
_DEFAULT_INPUT = _stats.uniform(0.0, 1.0)


@runtime_checkable
class SupportsRVS(Protocol):
    """Structural type for SciPy distributions: a ``rvs`` sampling method."""

    def rvs(self, *args: Any, **kwargs: Any) -> Any: ...


class InputDistribution:
    """Internal base: produce one array realisation of a given shape/dtype."""

    def sample(
        self, shape: Sequence[int], dtype: np.dtype, rng: np.random.Generator
    ) -> np.ndarray:
        """Return an array of ``shape``/``dtype`` drawn from ``rng``."""
        raise NotImplementedError


@dataclass
class _ScipyDistribution(InputDistribution):
    """Adapter around a SciPy distribution (frozen or unfrozen)."""

    dist: SupportsRVS

    def sample(
        self, shape: Sequence[int], dtype: np.dtype, rng: np.random.Generator
    ) -> np.ndarray:
        return np.asarray(self.dist.rvs(size=tuple(shape), random_state=rng)).astype(
            dtype
        )


@dataclass
class _CallableDistribution(InputDistribution):
    """Adapter around a user ``(shape, rng) -> ndarray`` initialisation function."""

    fn: Callable[[Sequence[int], np.random.Generator], np.ndarray]

    def sample(
        self, shape: Sequence[int], dtype: np.dtype, rng: np.random.Generator
    ) -> np.ndarray:
        return np.asarray(self.fn(tuple(shape), rng)).astype(dtype)


DistributionLike = Union[
    SupportsRVS, Callable[[Sequence[int], np.random.Generator], np.ndarray]
]


def as_distribution(spec: DistributionLike) -> InputDistribution:
    """Coerce a SciPy distribution or ``(shape, rng) -> ndarray`` fn into one."""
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
    Additive perturbation on an input array: ``x + relative*|x|*R + absolute*A``,
    where ``R``/``A`` are draws from ``relative_dist``/``absolute_dist``. Attach
    per array via an analysis config's ``noise`` field.

    Each term needs both its magnitude and its distribution; a half-specified
    term (or a ``Noise`` that perturbs nothing) raises at construction.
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
    """Resolve a (possibly symbolic) shape to a tuple of ints using ``symbols``."""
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
    """
    ``arr``'s values in the memory layout of ``desc.strides``: the SDFG indexes
    the buffer it receives by those strides, so a C-ordered array passed for a
    reordered descriptor would be read in the wrong order.
    """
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
    Build the kwargs for one run: every non-transient array (read arrays sampled
    from their distribution then optionally perturbed by ``noise``) plus the symbol and scalar values.
    Each array is laid out in memory as its descriptor's strides say.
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
    """Call arguments for ``sdfg`` with every array filled with zeros."""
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
