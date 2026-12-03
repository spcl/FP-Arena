<!-- Copyright 2026 ETH Zurich and the FP-Arena authors. All rights reserved. -->

# Changelog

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
