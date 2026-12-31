<!-- Copyright 2026 ETH Zurich and the FP-Arena authors. All rights reserved. -->

# Changelog

## Unreleased

- On AArch64, a double rounds to float16 with one instruction. A store on Grace takes 0.9 ns, before 2.3 ns or more. The
  results are the same. Other machines keep the integer code.

## 0.8.0 (2026-12-28)

- `apply_blocked_storage` stores named arrays of an ordinary program in blocked storage. It cuts the tiles itself. It
  fuses and reorders no loop.
- `RescaleMode` decides when a scale changes. `ON_WRITE` refits a tile at every write, as before. `EXPLICIT` keeps every
  scale until a rescale step that you place. A value too large for its scale is an `out_of_range` status.
- `rescale_blocked_array` takes `before`, the label of a state, loop or conditional to rescale ahead of.
- Blocked storage refuses a map range that reads a blocked array.
- *Breaking*: `BlockedBinding` takes one `dtype`, a `BlockedFloat`, instead of a tile, three dtype names and a policy. A
  lowered array has typed fields instead of the `metadata` dict, and `validate_metadata_record` is gone.
- `ScalePolicy` and `BlockedStatus` are enums.
- A blocked codec call in control flow, a memlet subset or a map range gets its header.
- On spcl's dace the CloudSC builder raises `ExtendedOnlyError`. The storage-format example then runs its other problems.
- The enums `KnobKind`, `Outcome`, `Target` and `Objective` replace strings of the search. Plain strings still work for
  the target and the objective. An unknown target raises when you build the `ExperimentConfig`.
- The search refuses an `inputs` key that names no array argument.
- The README covers every feature.

## 0.7.0 (2026-12-27)

- MPI exchanges carry `float16` data, as two bytes per element. DaCe refused the type. A `float16` reduction over MPI is
  refused by name. DaCe extended 1.2.1 brings both, and FP-Arena then drops its own version.
- MPFR with an exponent width (`set_mpfr_exponent_bits`) follows IEEE: the largest exponent was one too small,
  subnormals were lost, math functions skipped them, and only the thread that set the width applied it.
- The precision pass keeps a sum that a map writes through an access node (it became an overwrite), a conditional
  write of a sum, and a row copied inside a map. A chosen precision now also passes through copies inside maps, so more
  of a program is lowered than before.
- Values and literals are rounded to `float16` once. They went through `float32` before and could be one step off. A cast
  from `float64` to `bfloat16` or an 8-bit float is refused, since DaCe rounds it twice.
- The precision search applies `include` and `exclude` before it merges scalars, records a configuration that the
  precision pass refuses and goes on, and reports every pin that is needed to rebuild a candidate.
- The CloudSC GPU offload mirrors a temporary that the host writes and a kernel reads. The kernel read host memory.
- Programs that end with a `return`, or whose first state is a loop, keep their results: the outputs are written back at
  every exit, and the inputs are read once. This holds for the precision pass and for blocked storage.
- Blocked storage follows the strides of its source and compiles for extents such as `N*N`. A copy between a blocked and
  another array is refused where the memlet names the other one, and tiles that are not contiguous are refused.
- The stochastic types add, subtract, multiply, divide and compare with every number type. They have `min` and `max`
  with literals, `floor` and `fabs`, conditionals with a literal, and OpenMP reductions. `float32sr` is stochastic below 2^-126 too.
- MPFR compares NaN as C does, converts to integers by truncation, converts between precisions, and has more math
  functions. SDFGs with MPFR or `storage_only` arrays keep their types in JSON.
- Precise math also removes `-Ofast` and `-funsafe-math-optimizations`. A type that only a Python tasklet names gets its
  header.
- The search refuses names in a budget, a noise list or a knob selection that match nothing, and complex outputs. Noise
  keeps the memory layout of an array. The storage-format examples store outputs in the requested format too.
- On spcl's dace, importing `fp_arena` registers the cast name `float16`.

Removed, since nothing used them: `lower_storage_only` (use `change_and_propagate_fp_types(..., storage_only=True)`), the
C++ classes `blocked::block` and `blocked::array_view`, `detail::seed`, `storage_float::to_compute`,
`float16sr::to_double`, `float64sr::from_raw`, and the parameter `target` of `timestep_snr_floor`.

## 0.6.0 (2026-12-26)

Fused blocked storage now compresses with a fresh scale for every stored tile.

- A map that writes a blocked array stores whole tiles. Each output tile is decoded, updated, refitted to its largest
  value and encoded inside the map. A store no longer reports `out_of_range` for a value that outgrew the first scale.
- New: `lower_blocked_storage(..., gpu=True)` runs a thread block per tile and a thread per element. It needs
  `fp-arena[dace-extended]`.
- Removed: `rescale_blocked_map_outputs`. Call `lower_blocked_storage` instead, every store refits. Write the map over
  the logical cells (`V[int_floor(i, 4), i % 4]` for `i` in `0:N`), not over blocks with constant lanes. Output-only
  arguments are now read once at the start: pass finite values, for example zeros.
- `lower_blocked_storage` now refuses a store outside a map, a store that is not at the map's own parameters plus
  constant offsets, a map that reads the array it stores at another cell, a storing map that reads and writes a native
  array, and, with `gpu=True`, a tile of more than 1024 elements.
- `BlockedEncode` and `BlockedRescale` read and encode each element once. A refused tile now gives every element the
  failure code. A non-finite value fails only its own element.
- `BlockedEncode` has two new inputs, `_values` and `_scales`, so that a refused tile keeps them on a GPU too.
  `add_blocked_encode` wires them. If you build the node yourself, connect both arrays as inputs. A transient payload or
  scale array that nothing wrote before now starts as zeros.
- A tile of `(1, 1, 1)` now compiles in the fused store.
- `examples/blocked_heat3d.py` has no `fused+rescale` program any more, since `fused` refits.

## 0.5.0 (2026-12-26)

- The extra `extended` is renamed: install `fp-arena[dace-extended]`. It requires dace-extended 1.2.0. The extra `dace`
  keeps its name. Never install both, each brings a package `dace`.
- `storage_only` retyping accepts MPI exchanges that only move elements of one type, and adds up write conflicts at the
  compute type before it rounds the result to the storage type.
- Lowering gives the send and receive buffers of one message one type. A receive buffer kept its original type.
- A half-precision cast that fails, or a build folder that cannot be removed, raises. Both were ignored.
- A search no longer leaves build folders behind on NFS.
- Blocked codec calls print as their C++ names with dace-extended 1.2.0, which has a new class of printers.
- Packed grids are matched in the `py_floor` spelling of dace-extended 1.2.0 too.
- `sympy` is a declared dependency.

## 0.4.0 (2026-12-15)

- Require dace-extended 1.1.7 (2cf2af6)
- CI: skip docs-only changes (4cfe86c)
- Write the encode scale on every path and name the storage decode output (313bc13)
- Give blocked tasklets their own connector names and pointer scale outputs (7abda68)
- Raise the pydantic floor to 2.14 (4375642)
- Register blocked calls in renamed_calls, the one name both DaCe lines use (b5ef7c2)
- Find the unparser's renamed-call table on both DaCe lines (b5a323c)
- Count refused stores in the heat3d example instead of stopping (f6fc4f3)
- Document blocked floating-point storage (da9562d)
- Add a blocked-storage heat3d example (0ae2d8c)
- Add the blocked_float type, blocked library nodes and codec calls (071949e)
- Cancel queued compiles and grades when a search ends (021f7ba)
- Use networkx UnionFind, drop unused ordered-set and pytest-xdist, declare networkx (e72d14f)
- Name the store's JSON adapters without a leading underscore (53749db)
- Port the results records and the results database to pydantic (51a5c03)
- Follow dace-extended 1.1.4 API (c14ccd9)
- Fix runtime and budget correctness: per-site shares and SNR saturation (f357c85)

## 0.3.0 (2026-12-12)

- Blocked storage: an uncommitted map-output tile writes its old payload and scale back (aa7964b)
- Blocked codec: refuse an index past the block and a scale that underflows the compute type (bb534cc)
- Blocked storage: rescale takes the lowered binding record, no SDFG metadata (4f2f6de)
- Add checked blocked floating-point storage (a8a9466)
- release_patch.sh: a capped pin is left alone; hpcagent-bench moves by hand (same script as dace-alloy) (c30c5c8)

### Added

- Blocked floating-point storage: a checked int8/scale codec with a NumPy reference, C++ runtime, and DaCe SoA
  lowering for explicit decode/encode and whole-block rescaling.
- Blocked storage type and library nodes: `fp_arena.blocked_float(...)` (the `BlockedFloat` typeclass, cached, JSON
  and pickle round-trip, no arithmetic) and the whole-array DaCe library nodes `BlockedDecode`, `BlockedEncode` and
  `BlockedRescale` (library `fp_arena_blocked`, `pure` expansion calling the `fp_arena::blocked::` codec). The
  lowering's input encode, output decode and whole-array rescale now insert these nodes and expand them in place.
- Blocked codec calls `blocked_decode`, `blocked_encode`, `blocked_encode_status`, `blocked_fit_scale` and
  `blocked_fit_scale_power_of_two` for Python tasklets and symbolic expressions, printed as `fp_arena::blocked::` calls.
- `docs/blocked.md` and `examples/blocked_heat3d.py` (heat3d stored blocked against fp64, error and time).

### Changed

- **Pick one DaCe**: the extras are `main` (spcl's dace) and `extended` (dace-extended), mutually exclusive; the `dace`
  extra is gone. Without a DaCe, `import fp_arena` raises one error naming both. `gpu_vectorize` on spcl's dace
  raises `fp_arena.flavour.ExtendedOnlyError` instead of being ignored with a warning.
- Precision retargeting no longer skips a half-precision cast when type inference fails: the inference error
  propagates.

### Fixed

- Include the CloudSC `.h5` data files in source distributions and wheels.
- Blocked encode always assigns the tile's scale output: a refused tile keeps its old scale, read back in, so spcl's
  dace no longer drops a scale written on one branch only.
- The blocked calls print their Python names under a plain `str()` (a `StrPrinter` has no `cpp_mode`).

## 0.2.0 (2026-12-11)

### Added

- Storage floats: `fp_arena.storage_float(e, m)` is a storage-only float with `e` exponent and `m` mantissa bits
  (C++ `fp_arena::storage_float<E, M, Signed>`, held in the smallest unsigned integer that fits). Values round to
  nearest-even on store and decode exactly on load; there are no subnormals, infinities or NaNs, and out-of-range
  values saturate. Presets: `sfloat_e5m2`, `sfloat_e4m3`, `sfloat_e3m4`, `sfloat_e5m10`, `sfloat_e8m7`,
  `sfloat_e8m10`, `sfloat_e8m23`. They are separate from DaCe's own `bfloat16`/`float8_*` types, so both can be
  compared.
- `fp_arena.storage`: `StorageFormat`, and numpy `encode` / `decode` / `quantize` for storage float bits.
- Search keys `e<E>m<M>` (and `e<E>m<M>u` without a sign bit) for storage-only experiments.
- Storage-only types: `fp_arena.storage_only(<type>)` (class `StorageOnly`) marks a pinned array as storage only.
  With `change_and_propagate_fp_types(..., storage_only=True)` the array is stored as the base type and every use
  computes at the join of the other inputs (or at the site's original type), so a value can be kept narrow while
  all arithmetic runs wide. A storage-only pin without `storage_only=True` is rejected.
- `fp_arena.transformations.lower_storage_only(sdfg)` lowers storage-only containers to their storage type with an
  explicit scalar cast at the innermost memlet scope of each read and store (stores to binary16 round once).
- Weak literals: `constant_type=fp_arena.weak(<type>)` (class `Weak`) makes every float literal take the type of
  the operation it appears in, as JAX's weak types do: `0.5 * a` is fp16 for fp16 `a` and fp64 for fp64 `a`. A
  literal with no float operand takes the base type. A strong `constant_type` still widens the operation.

### Changed

- Pinning a storage float requires `storage_only=True`; so does a storage key in an experiment. A storage float
  cannot be the constants type.
- Storage-only retyping also decodes retyped data read on interstate edges, loop statements and branch conditions,
  and rejects write-conflict resolution into retyped data and nested symbol mappings that read it. A tasklet whose
  compute type cannot be determined now raises instead of being left uncast.
- Only the stochastic-rounding and MPFR types disable fast-math; SDFGs that use only storage floats (or only the
  timers) keep DaCe's default compiler flags.
- The package, tests and examples are typed: mypy (strict) and pyright (standard) run in pre-commit and CI.

### Fixed

- `change_and_propagate_fp_types` visits the branches of a `ConditionalBlock`.
- Screening respects its evaluation budget, and stochastic rounding keeps special values (NaN, infinities).
- `run_error` reports `snr_var = -inf` when the error variance overflows.
- The CloudSC corpus imports work again.

## 0.1.2 (2026-12-03)

FP-Arena now targets spcl's DaCe. `pip install "fp-arena[dace]"` (dace >= 2.0.0b2) runs everything, including
`fp_arena.search` and the examples; DaCe extended (`fp-arena[extended]`) stays supported.

### Added

- Storage-only experiments: `ExperimentConfig(storage_only=True)` changes only the storage type of the pinned
  arrays. Computation, scalars and every unpinned array keep the program's precision, so inputs can be stored at
  fp16, fp32 and fp64 side by side while all arithmetic runs in fp64.

### Changed

- GPU vectorization is optional. With DaCe extended, `gpu_vectorize` runs its vectorization passes; without them it
  does nothing and warns.
- CI tests three DaCe builds: PyPI `dace` (the `[dace]` extra), spcl's `dace` main, and DaCe extended (reported,
  not blocking).
- The README is shorter and names the three ideas: types, retyping, experiments.

### Fixed

- `fp_arena.search` failed to import on spcl's DaCe (`No module named 'dace.transformation.passes.vectorization'`).
- `change_and_propagate_fp_types` on spcl's DaCe: float casts on interstate edges are written `float32(x)`
  (spcl's DaCe read `dace.float32(x)` as a use of a symbol `dace`), and lowering a scalar argument no longer fails
  with `Data descriptor "s" already exists`.
- Test runs no longer hang on hosts where mpi4py's automatic MPI initialization blocks.

### Tests

- GPU tests carry a `gpu` mark (`pytest -m "not gpu"` deselects them) instead of skipping at runtime.
- New tests cover mixed-storage experiments and importing `fp_arena.search` without the vectorization passes.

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
