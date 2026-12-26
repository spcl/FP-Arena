<!-- Copyright 2026 ETH Zurich and the FP-Arena authors. All rights reserved. -->

# FP-Arena

Prototype custom floating-point formats in [DaCe](https://github.com/spcl/dace). FP-Arena registers new float types
(stochastic rounding, MPFR) into DaCe at import time, retypes existing programs to them, and measures the error and
runtime of each precision choice. DaCe itself is not changed.

## Install

```bash
pip install "fp-arena[dace]"            # spcl's dace >= 2.0.0b2
pip install "fp-arena[dace-extended]"   # DaCe extended (dace-extended), adds GPU vectorization
```

Pick one: both extras install the `dace` package, and FP-Arena installs no DaCe by itself, so a bare
`pip install fp-arena` without a DaCe of your own (a checkout installed as `dace` or `dace-extended`) fails
at import with an error naming both extras. On spcl's dace, a feature that needs
dace-extended (`gpu_vectorize`) raises `fp_arena.flavour.ExtendedOnlyError`.

## Ideas

- **Types.** `float16sr`, `float32sr`, `float64sr` store like IEEE fp16/32/64 but round every operation
  stochastically: the result is computed exactly (in `double`, or with error-free transforms for fp64) and rounded
  up with probability equal to its distance from the lower neighbour. `dace.mpfr(bits)` gives arbitrary precision.
- **Storage floats.** `fp_arena.storage_float(e, m)` (presets such as `fp_arena.sfloat_e5m2`) is a storage-only
  format with `e` exponent and `m` mantissa bits, held in the smallest unsigned integer that fits. It rounds to
  nearest-even on store and decodes exactly on load; it has no subnormals, infinities or NaNs (out-of-range values
  saturate). It never computes, so it can only be pinned with `storage_only=True` (search keys `"e5m2"`, `"e4m3u"`
  without a sign bit). `fp_arena.storage.encode` / `decode` convert numpy arrays to and from its bits.
- **Blocked storage.** `fp_arena.blocked_float(tile=(4, 4, 4))` stores an int8 payload per element and one scale per
  tile (values and scales arrays). It supports only decode, encode and rescale, checked with a status per element:
  whole-array library nodes (`BlockedDecode`, `BlockedEncode`, `BlockedRescale`), tile-scoped stores in fused
  kernels that refit every stored tile (`lower_blocked_storage`), and codec calls for tasklets (`blocked_decode(p, s)`). See
  [docs/blocked.md](docs/blocked.md) and `examples/blocked_heat3d.py`.
- **Retyping.** `change_and_propagate_fp_types(sdfg, {"A": dace.float16})` pins arrays to a type and propagates it
  through the dataflow with promotion rules, inserting explicit casts. With `storage_only=True` only the pinned
  arrays change: computation and every other array keep the program's precision, values are rounded on store and
  widened on load.
- **Storage-only types.** `fp_arena.storage_only(dace.float16)` marks a pinned array as storage only: the array is
  stored as fp16, but it never sets the precision of arithmetic. Each operation that reads it computes at the join of
  its other inputs (or at the operation's original type when it has no other input), the value is widened on load and
  rounded on store. Pin with `storage_only=True`:
  `change_and_propagate_fp_types(sdfg, {"A": fp_arena.storage_only(dace.float16)}, storage_only=True)` keeps all
  arithmetic in fp64 and only rounds what `A` holds. Unlike a storage float, the base is a type that can compute.
- **Weak literals.** `constant_type` sets the type of the float literals in tasklets. A plain type is strong:
  `constant_type=dace.float64` makes `0.5 * a` compute in fp64 even when `a` is fp16. `fp_arena.weak(dace.float64)`
  makes the literals weak, as Python scalars are in JAX: a literal takes the type of the operation it appears in
  (`0.5 * a` is fp16 for fp16 `a` and fp64 for fp64 `a`) and never widens it. A literal with no float operand
  (`b = 0.5`) takes the base type. `weak` applies to literals only, never to arrays.
- **Experiments.** `fp_arena.search` measures error against a reference, runtime, and input sensitivity per
  precision point, and searches for the cheapest point within an error budget. Screening probes one input site at a
  time and `resolve_site_limits` gives every searched site an equal error-amplitude share of the output budget. The
  shares compose conservatively for additive one-site responses; every combined candidate is still checked against
  the original whole-output budget. Screening does not provide per-tasklet perturbation or math/FMA/compiler knobs.

## Quick start

```python
import numpy as np
import dace
import fp_arena  # registers the types; SDFGs using them get headers and precise math

@dace.program
def axpy(a: fp_arena.float32sr[1024], b: fp_arena.float32sr[1024], c: fp_arena.float32sr[1024]):
    for i in dace.map[0:1024]:
        c[i] = a[i] * b[i] + c[i]

a = np.ones(1024, np.float32)
b = np.ones(1024, np.float32)
c = np.ones(1024, np.float32)
axpy(a=a, b=b, c=c)
```

Stochastic rounding needs exact IEEE rounding, so SDFGs that use an FP-Arena type compile without fast-math.
`gpu_vectorize` needs DaCe extended; on spcl's dace it is a no-op with a warning.
