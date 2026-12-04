# Plan: compile-time custom (E, M) storage floats (v1)

Floats with a custom exponent width `E` and mantissa width `M`, chosen at compile time (C++ template). They are
**storage only**: a value is always converted to a native type (`float`/`double`) before any computation.

## Decisions (from review)

- No subnormals, no inf, no NaN, no overflow handling in v1 (details of what happens instead in §2.2).
- The storage size is the smallest unsigned integer that fits the bits (`uint8/16/32/64_t`). No packed or custom widths.
- A sign bit is present by default. It stays a C++ template parameter (`bool Signed = true`) so it can be removed later.
- Pinning a storage float **without `storage_only=True` is an error**.
- Names follow `sfloat_e5m2`. They are separate types and **never alias DaCe's own** `dace.bfloat16` /
  `dace.float8_*`, so the two implementations of the same precision can be compared for performance.

## 1. Repo facts the design relies on

- FP-Arena compiles nothing at install time. All C++ is header-only (`fp_arena/runtime/include/fp_arena/`), and DaCe
  compiles it as part of the generated SDFG code. So DaCe acts as the JIT for the template.
- `fp_arena/dtypes.py::mpfr(precision)` is already a parametric typeclass that emits `dace::mpfr<P>` and registers
  itself as `dace.mpfr<P>`. The new type copies this pattern.
- A Python tasklet's `dace.<name>(x)` is rewritten to `<ctype>(x)` (`dace/codegen/targets/cpp.py`, `visit_Attribute`),
  so `to_string()` must be an identifier set on `dace`. The storage-only pass emits exactly these casts
  (`_cast_tasklet`, `_out = dace.<T>(_in)`).
- Typeclass `__eq__`/`__hash__` are keyed on `ctype` (and `type`), so each (E, M, Signed) needs a distinct ctype. It
  already has one.
- `typeclass.__call__` is `self.type(*args)`; with a uint backing, `np.uint8(1.5)` would silently be wrong, so it must
  be overridden.
- Fill: the expansions import `cpp_literal` / `python_literal` / `byte_pattern` **by name**. Only
  `fill.common.numpy_scalar` can be patched effectively (as `_teach_dace_mpfr` does).
- `extensions.py` attaches environments by substring match (`"fp_arena::"` → `FPArenaSR`). Any match also strips
  fast-math at compile time.
- With `preserve_interface=True` (default), the caller keeps passing float64 arrays. Only internal transients
  `fp_casted_<name>_<to_string()>` take the storage type, so the main experiment flow needs no numpy-side encoding.
- Local toolchain note: system g++ is 7.5; tests run with spack clang 22 (`CXX`/`CC`, plus `LD_LIBRARY_PATH` for
  `libomp.so`). The baseline storage-only tests pass this way. (`pytest` was installed into
  `../.venv` while checking the baseline.)

## 2. C++: `fp_arena/runtime/include/fp_arena/storage_float.h`

### 2.1 Interface

```cpp
namespace fp_arena {
template <int E, int M, bool Signed = true>
struct storage_float {
    static constexpr int exponent_bits = E, mantissa_bits = M, total_bits = E + M + (Signed ? 1 : 0);
    static constexpr int bias = (1 << (E - 1)) - 1;
    using storage_type = detail::uint_for_bits<total_bits>;     // smallest uint8/16/32/64_t
    using compute_type = detail::compute_type_for<E, M>;        // float if every value is a normal float, else double

    storage_type bits;

    storage_float() = default;                                  // trivial
    FP_ARENA_HD storage_float(double v);                        // one correct RNE rounding
    FP_ARENA_HD storage_float(float v);                         // float path if compute_type is float, else via double (exact)
    template <class I, std::enable_if_t<std::is_integral_v<I>, int> = 0>
    FP_ARENA_HD storage_float(I v);                             // any integer type, via double (no int/long/size_t ambiguity)

    FP_ARENA_HD explicit operator float() const;                // exact if compute_type is float, else (float)to_double()
    FP_ARENA_HD explicit operator double() const;               // always exact
    FP_ARENA_HD double to_double() const;
    static FP_ARENA_HD storage_float from_bits(storage_type b);
};
}
```

- **No arithmetic or comparison operators, and only `explicit` conversions out.** `a + b`, or using a storage float
  where a `double` is expected, then fails to compile. This enforces "convert before computing" in C++ too.
  `double(x)` / `static_cast<float>(x)`, which the cast tasklets generate, still work. Fallback if DaCe codegen turns
  out to need an implicit conversion somewhere: make `operator compute_type()` implicit and keep the other one
  explicit (never both implicit: `__half(x)` and ternaries would become ambiguous).
- Explicit-only conversions cover the pass's casts **only for `float`/`double` targets**. The casts lower to C++
  functional casts (`dace.float64(_in)` → `double(_in)`), which consider explicit operators. Non-builtin types such
  as `dace::half` / `__half` / `fp_arena::float16sr` take `float`/`double` *constructor parameters*; those are
  copy-initialised and ignore explicit operators. For them the pass emits a two-step cast through the compute type
  (§4). Decoding to the compute type is exact, so there is still only one rounding.
- A missed cast anywhere is therefore a compile error, not silent computation in the storage type.
- `static_assert`s:
  - `1 <= E <= 10` (E = 11 without inf/NaN has a top binade beyond `DBL_MAX`);
  - `0 <= M <= 52`;
  - `total_bits <= 64`;
  - `sizeof == sizeof(storage_type)`, trivially copyable, standard layout.
- Known-value `static_assert`s on constants (e.g. bias, max bits) in the header, and a `std::numeric_limits`
  specialisation (`max`, `lowest`, `min`, `epsilon`), because DaCe seeds reductions from limits.

### 2.2 Format semantics (v1)

- Value of a pattern with exponent field `f` and mantissa `m`:
  - `f == 0` → ±0;
  - otherwise `±(1 + m / 2^M) * 2^(f - bias)`. The all-ones exponent is an ordinary binade.
- `min_normal = 2^(1 - bias)`, `max = (2 - 2^-M) * 2^((2^E - 1) - bias)`.
- Encoding rounds to the nearest representable value, ties to even:
  - `|x| > max` (including inf/NaN inputs, which are not representable) → ±max. Saturation is the cheapest well-defined
    behaviour: one compare. This is not "overflow handling", just a clamp so the exponent never spills into the sign.
  - `|x| < min_normal`: nearest of {0, min_normal}. Above `min_normal / 2` → min_normal, otherwise (tie included) → 0.
    This handles double-subnormal inputs too.
  - Unsigned (`Signed == false`): negative inputs → 0.
  - -0.0 encodes to the sign bit set (decodes to -0.0).

### 2.3 Algorithm (integer only; correct under fast-math)

There is one core, templated on the source IEEE type (`float` or `double`: bits type, mantissa bits, bias):

1. `a = |bits(x)|`. Positive IEEE floats are ordered like their bit patterns, so range checks are integer compares
   against precomputed constants `max_bits`, `min_normal_bits` and `half_min_bits` (all exact in the source type).
2. If `a > max_bits` → max pattern. If `a < min_normal_bits` → `a > half_min_bits ? min_normal pattern : 0`.
3. Otherwise `r = a - ((src_bias - bias) << src_M)` (re-biased), `shift = src_M - M`, `q = r >> shift`.
   Round to nearest even on the dropped bits; the carry propagates into the exponent naturally. No overflow is
   possible, since `x <= max`. `shift == 0` (M = 52) skips the rounding step.
4. OR in the sign bit if `Signed`.

Decode builds the target IEEE bits directly: `f == 0` → ±0, otherwise
`((f - bias + dst_bias) << dst_M) | (m << (dst_M - M))`. Always normal in the compute type; for `operator float` on a
double-compute format: `(float)to_double()`.

There are no NaN checks via `x != x` and no float compares, so the encoder stays exact under DaCe's default flags and
`-ffast-math`. Bit reinterpretation uses `memcpy` (the same helpers as `stochastic_rounding.h`), so it works on host and
device.

### 2.4 Compute type rule

`float` iff `M <= 23` and `max exponent <= 127` and `1 - bias >= -126`, else `double`. The same rule gives
`StorageFloat.compute_typeclass` on the Python side (§3.2), so C++ and DaCe agree. Note: without inf/NaN, `E = 8`
reaches `2^128`, so e.g. `sfloat_e8m7` decodes through `double`. This matters little for storage-only, because the
cast goes straight to the original compute type (`double(x)` / `static_cast<float>(x)`).

## 3. Python bindings

### 3.1 Options considered

| Option | Verdict |
|---|---|
| Pre-instantiated named formats as a pybind11/nanobind extension | No (v1): first compiled extension of the project (per-platform wheels, CI, release script); its only gain is host speed. Named presets are provided at the typeclass level instead. |
| Full (E, M) grid + factory | No: hundreds of instantiations for nothing DaCe does not already give. |
| Runtime JIT (cppyy / build-on-demand) | Use DaCe as the JIT: the typeclass factory makes any (E, M) a DaCe type, and DaCe compiles and caches it. Tests run the real C++ through a small cast SDFG. |
| C++ variant with runtime E/M | Not exposed. The C++ core takes its parameters as compile-time constants; a runtime variant would only matter for a compiled extension. |
| Pure numpy encode/decode on uint arrays | **Yes**, the host-side API and the reference the C++ is tested against. |
| numpy custom dtype (legacy / NEP 42) | No (v1): needs a C extension and would not plug into DaCe's typeclass system. Use uint arrays plus a format object. |

### 3.2 What gets built

1. **`fp_arena/storage.py`** (numpy only):
   - A frozen `StorageFormat(e, m, signed=True)` with derived `total_bits`, `bias`, `storage_dtype`, `compute_dtype`,
     `max`, `min_normal`, `eps`, `ctype`, `name` (`sfloat_e5m2`, unsigned `sfloat_e5m2u`) and `key` (`e5m2` / `e5m2u`).
     Includes `StorageFormat.parse(key)`.
   - `encode(x, fmt) -> uint ndarray`, `decode(bits, fmt, dtype=None) -> ndarray`, `quantize(x, fmt)`.
   - Vectorised with the same integer algorithm as §2.3, but written independently.
2. **`StorageFloat(typeclass)` in `fp_arena/dtypes.py`**, modelled on `mpfr`:
   - `type` = numpy uint, `bytes`;
   - `ctype` = `fp_arena::storage_float<E, M>` (`, false` appended only when unsigned);
   - `to_string()` = `sfloat_e5m2`, set on `dace` and `dace.dtypes`;
   - `as_ctypes()` → c_uintN, `as_numpy_dtype()` → uint dtype;
   - `to_json` → `{"type": "StorageFloat", "e", "m", "signed"}` plus `from_json`, registered in
     `dace.serialize._DACE_SERIALIZE_TYPES`;
   - `__reduce__` → factory (pickling to search workers);
   - `__call__` → encoded numpy uint scalar;
   - `format` (the `StorageFormat`) and `compute_typeclass` properties. `compute_typeclass` is **derived** from
     (E, M) by the rule in §2.4, not set by the user. A user-set compute dtype would have to become part of the type's
     identity: equality, hashing, the `dace.<name>` attribute, JSON and the factory cache are all keyed on the ctype
     and name, so it would need an extra template parameter and a name suffix (e.g. `sfloat_e5m2_f64`).
     `compute_typeclass` is the single answer to "what does this become when used"; it serves `result_type_of`, the
     general rule in `_promote`, and the intermediate type of the two-step casts. It does **not** override
     storage-only semantics: a float32 program still computes in float32 (`float(x)`), as the pass docstring and
     `test_storage_only_computes_at_the_original_type` require;
   - a cached factory `fp_arena.storage_float(e, m, signed=True)`, so equal formats are the same object;
   - presets exported from `fp_arena`: `sfloat_e5m2`, `sfloat_e4m3`, `sfloat_e3m4`, `sfloat_e5m10`, `sfloat_e8m7`,
     `sfloat_e8m10`, `sfloat_e8m23`. Any other format comes from the factory.
3. **`_teach_dace_storage()`** next to `_teach_dace_mpfr`:
   - `result_type_of` treats a `StorageFloat` as its compute typeclass. **Required, not optional**: unpatched, the uint
     backing makes DaCe infer integer arithmetic (`sfloat_e5m2` with int32 → int32), which feeds interstate symbol
     inference and tasklet type inference. It must compose with the existing mpfr wrapper;
   - `fill.common.numpy_scalar` returns the **quantized value as float64**, so `cpp_literal` / `python_literal` emit a
     double literal (the constructor encodes it) and a zero fill stays a `memset(0)`. Known edge case:
     `byte_pattern` sees the double's bytes, so a non-zero quantized value whose 8 bytes are all equal would be
     memset wrongly. This needs `M >= ~50`; document it. The pass rejects library nodes on retyped data
     (`_check_storage_only`), so this path is only reached on SDFGs whose Fill nodes are expanded first.

## 4. Integration

- **`environments.py`**: a new `FPArenaStorage` environment with `fp_arena/storage_float.h` for `frame` and `cuda`.
- **`extensions.py`**:
  - add `(FPArenaStorage, ("fp_arena::storage_float",))`;
  - make the `FPArenaSR` markers SR-specific (`fp_arena::float16sr`, `float32sr`, `float64sr`) so storage-float SDFGs
    do not pull in the SR headers;
  - only SR/mpfr trigger `precise_math()`. The encoder does not need precise math, so storage-only performance runs
    keep the default flags and stay comparable with the baseline.
- **`transformations/change_and_propagate_fp_types.py`**:
  - `_is_fp` accepts `StorageFloat`;
  - in the pin validation, a `StorageFloat` pin with `storage_only=False` raises
    `ValueError("... is a storage-only type; pass storage_only=True")`;
  - `_promote`: a **general rule before the table lookup**: a `StorageFloat` operand is replaced by its
    `compute_typeclass` (both operands). It lives in code, not in `DEFAULT_PROMOTION_RULES` (a table cannot hold a
    parametric type), so it also works with a user-supplied `promotion_rules` dict. In the normal storage-only flow
    `_promote` never sees a storage float (joins use the original types, `_infer_types` is skipped); the rule covers
    the side doors below;
  - `_input_join` / `_homogenize_tasklet_dtypes`: today a failed join is swallowed and the tasklet is skipped with no
    casts. In storage-only mode, if the tasklet touches a retyped container, **raise** instead (e.g. a user rules
    dict missing a pair);
  - `_cast_tasklet`: when one side is a `StorageFloat` and the other is not `float`/`double` (fp16, SR types), emit a
    two-step cast through the compute type: `dace.float16(dace.float64(_in))`, `dace.sfloat_e5m2(dace.float64(_in))`;
  - `_cast_symbol_definitions`: it runs before the arrays are retyped, so `s = A[i]` on an interstate edge gets no
    cast. Run it after the retype, or always wrap definitions that read a `StorageFloat` array in the declared type;
  - `_check_storage_only` also rejects, when they read or write a retyped container: interstate conditions (incl.
    loop conditions), NestedSDFG symbol mappings, and WCR memlets (a WCR would compute in the storage type). Fill and
    other library nodes are already rejected;
  - reject a `StorageFloat` as `constant_type` with a clear message (constants and symbols would otherwise become
    storage floats used in arithmetic).
- **`search/knobs.py`**: `_BITS` only knows `fp16/fp32/fp64` and raises `KeyError` for other ladder rungs. Give
  storage keys an ordering (by total bits), and keep storage keys out of the constants-knob domain. The `__scalars__`
  knob may still use them (pinned scalar temporaries are valid storage-only pins).
- **`search/registry.py`**: keys `e<E>m<M>[u]` via `StorageFormat.parse`, and the inverse in `key_of`. An experiment
  using such a key without `storage_only=True` fails early with the same message (checked in `retarget` /
  `ExperimentConfig` validation).
- **`fp_arena/__init__.py`**: exports (`StorageFloat`, `StorageFormat`, `storage_float`, presets, `FPArenaStorage`).
- **`pyproject.toml`**: `ml_dtypes` in the `testing` extra (comparison only, never needed at run time).

## 5. Tests

1. **`tests/test_storage_format.py`** (pure numpy, fast):
   - decode of every pattern for all formats with ≤ 16 bits, checked against first principles;
   - `encode(decode(b)) == b` for all patterns (with -0 kept);
   - monotonicity of decode over non-negative patterns;
   - encode test set per format: every representable value, exact midpoints (tie-to-even parity), midpoints ± 1
     double ulp, the saturation and min-normal/2 boundaries, ±0, ±inf, NaN, double subnormals, and 10^5 random
     doubles;
   - in-range values compared with `ml_dtypes` (`float8_e5m2`, `float8_e4m3`, `float8_e3m4`, `bfloat16` from float32
     inputs) and `numpy.float16`. Only where the semantics agree: normal range, away from their inf/NaN/subnormal
     patterns;
   - a property grid over E 1..10, M 0..52 (sampled): `max`, `eps`, the compute-type rule, storage dtype size;
   - invalid formats rejected.
2. **`tests/test_storage_float_dace.py`** (the real C++ through DaCe):
   - a cast SDFG (pattern of `_cast_sdfg`) double → sfloat (raw uint output) and sfloat → double, compared bit for
     bit with `fp_arena.storage` on all patterns plus the encode set. Formats: e5m2, e4m3, e5m10, e8m7, e8m23, e3m4u,
     a 64-bit-storage one (e10m40), one with M = 52, and E = 1. The float-input path is checked too;
   - a spike-level check that the comma ctype (`storage_float<5, 2>`) survives codegen; if not, switch to a
     comma-free alias;
   - storage-only end to end (copy of `test_storage_only_computes_at_the_original_type` with `sfloat_e5m2`):
     `C == decode(encode(A)) * decode(encode(B))` exactly, computed in fp64;
   - more storage-only cases: a tasklet mixing a storage float with fp64 scalars, symbols and literals (copy of
     `test_mixed_storage_inputs_compute_in_fp64`); an fp16 original pinned to a storage float (two-step cast); a
     nested SDFG plus a view; an interstate `s = A[i]`; an interstate condition reading a retyped array (rejected); a
     custom `promotion_rules` dict missing pairs (raises, not a compile error); `constant_type=sfloat` (rejected); an
     integer → storage tasklet `out = i` with an int64 source;
   - `storage_only=False` raises; SDFG JSON round-trip; pickling; registry key round-trip; `ExperimentConfig` with
     `"e4m3"` keys; Fill with a non-zero value (library nodes expanded first); fast-math not stripped for storage-only SDFGs;
   - a tiny C++ check that `a + b` on two storage floats does not compile (via a `requires`/SFINAE `static_assert` in
     the header test, not a failing build).
3. **GPU** (`gpu` marker): the cast SDFG on `GPU_Global`, matching the host.

## 6. Order of work

1. Spike: a minimal header (RNE only) and typeclass through `_cast_sdfg` and storage-only retyping. Confirms comma
   ctypes, the `dace.<name>(x)` lowering, and explicit-only conversions with DaCe codegen.
2. `fp_arena/storage.py` and its tests (the reference).
3. `storage_float.h` in full.
4. `dtypes.py` (typeclass, factory, presets, registration, DaCe patches), `environments.py`, `extensions.py`.
5. `change_and_propagate_fp_types.py` (storage-only requirement, `_promote` rule, raise on failed joins, two-step
   casts, symbol definitions, extra rejections), `search/registry.py`, `search/knobs.py`, experiment validation.
6. DaCe tests, GPU test, `pyproject.toml`.
7. README "Types" entry, CHANGELOG "Added", `examples/storage_formats.py` (an (E, M) sweep with
   `storage_only=True`).

## 7. Still open (defaults in brackets)

1. Out-of-range inputs saturate to ±max, inf/NaN inputs map to ±max [yes].
2. Underflow rounds to the nearest of {0, min_normal} rather than truncating to 0 [nearest].
3. Explicit-only conversions out (arithmetic on storage floats is a compile error) [yes, unless DaCe codegen needs an
   implicit one].
4. Storage-only SDFGs keep DaCe's default (fast-math) flags [yes].
5. Unsigned suffix: `sfloat_e5m2u` / key `e5m2u` [yes].
6. Preset list (§3.2) [as listed].
7. Promotion target of a storage-float operand: its derived compute dtype [yes], or always fp64 (reviewer's
   wording). In storage-only mode the original types decide the compute type anyway, so this mainly affects DaCe type
   inference and the intermediate type of the two-step casts.
