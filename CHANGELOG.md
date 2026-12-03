<!-- Copyright 2026 ETH Zurich and the FP-Arena authors. All rights reserved. -->

# Changelog

## 0.1.2 (2026-12-03)

- spcl's dace (`fp-arena[dace]`, dace>=2.0.0b2, and dace main) is the primary target; CI tests it, dace main and
  DaCe extended.
- GPU vectorization is optional: without DaCe extended's passes `gpu_vectorize` is a no-op with a warning, and
  `fp_arena.search` imports on spcl's dace.
- `ExperimentConfig(storage_only=True)`: precision points change only the storage type of the pinned arrays;
  computation and scalars keep the program's precision (e.g. inputs stored at fp16/fp32/fp64, all arithmetic in fp64).
- `change_and_propagate_fp_types` on spcl's dace: interstate float casts are written `float32(x)` (not
  `dace.float32(x)`, which spcl's dace read as a free symbol `dace`); the interface rename drops the stale descriptor
  spcl's dace `replace_dict` keeps for a renamed scalar argument.
- Tests: GPU tests carry a `gpu` mark instead of runtime skips; conftest disables mpi4py's auto-init, which could
  hang test runs.
- Shorter documentation (README, extensions, dtypes); one base class for the SR typeclasses.

## 0.1.1 (2026-12-02)

- `float16sr`: a stochastically-rounded IEEE binary16 type (`fp_arena.float16sr`, search key `fp16sr`), with
  promotion rules against the native and SR floats.
- `change_and_propagate_fp_types(..., storage_only=True)`: lower only the storage precision of the pinned
  containers and keep every computation at its original precision.
- The `extended` extra requires dace-extended>=1.0.7; the `dace` extra stays at dace>=2.0.0b2.
- `helpers/release_patch.sh --without-green-ci` releases without the CI check.

## 0.1.0 (2026-11-23)

The first release, published on PyPI as `fp-arena`.

- Custom floating-point types for DaCe (reduced precision, stochastic rounding), registered as a plugin at import
  time: no DaCe fork and no DaCe source changes.
- `change_and_propagate_fp_types` retypes an SDFG's data and symbols to a chosen format and propagates it.
- Experiments for error, performance, and perturbation, and precision searches on heat3d, hdiff, vadv, and CLOUDSC.
- The benchmark kernels moved from a top-level `corpus` package to `fp_arena.corpus`.
- DaCe comes through an extra: `fp-arena[extended]` (dace-extended>=1.0.0, all of FP-Arena) or `fp-arena[dace]`
  (dace>=2.0.0b2: the types and `change_and_propagate_fp_types`; `fp_arena.search` needs DaCe extended). FP-Arena
  requires Python 3.12 or newer.
