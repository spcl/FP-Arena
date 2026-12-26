<!-- Copyright 2026 ETH Zurich and the FP-Arena authors. All rights reserved. -->

# Blocked floating-point storage

Blocked storage keeps a float array as a signed integer payload per element and one native scale per tile. A tile
is an `(X, Y, Z)` box of the array, X contiguous. The value of an element is `payload * scale`. With an int8 payload
and an fp64 scale per 4x4x4 tile, an fp64 array shrinks to 1.125 bytes per element (1 byte of payload plus 8 bytes of scale
per 64 elements), 14% of its fp64 size.

FP-Arena stores a blocked array as two arrays (the SoA layout):

| Array | dtype | Shape (rank 3, logical shape `N0 x N1 x N2`, tile `(X, Y, Z)`) |
|---|---|---|
| values (payload) | int8 | `[ceil(N0/Z), ceil(N1/Y), ceil(N2/X), Z, Y, X]` |
| scales | float32 or float64 | `[ceil(N0/Z), ceil(N1/Y), ceil(N2/X)]` |

A tile that sticks out of the array (a ragged edge) stores 0 in its padding lanes, and no operation reads them. Rank 1
needs `Y = Z = 1` and rank 2 needs `Z = 1`.

## The type

`fp_arena.blocked_float(data_dtype="int8", scale_dtype="float64", tile=(64, 1, 1), policy="linear",
compute_dtype="float64")` returns the `BlockedFloat` typeclass of one format. Equal formats give the same object, and it
round-trips through DaCe JSON and pickle. As a typeclass it is the payload integer (`std::int8_t`, one byte), and it
carries the format: `dtype.format` (a `BlockedFormat`: payload and scale dtypes, tile, policy), `dtype.compute_dtype`,
`dtype.scale_typeclass` and `dtype.compute_typeclass`. A values array may be declared as `dace.int8` or as the
`BlockedFloat` itself.

The payload supports only three operations: decode, encode and rescale. It has no arithmetic. DaCe refuses to infer
the result type of an operation on a `BlockedFloat` operand (`TypeError`). Decode to the compute type first.

## The three operations

- **Decode**: `value = payload * scale`, computed in the compute dtype. Decoding never fails.
- **Encode**: fit one scale per tile from the largest magnitude in the tile, then round every value to the nearest
  payload (ties to even). `linear` fits `scale = max / 127`. `power_of_two` fits the smallest power of two with
  `max / scale <= 127`, so decoding is exact scaling. A tile of zeros gets scale 1.
- **Rescale**: decode a tile with its old scale, refit the scale to the decoded values (or take a proposed scale), and
  encode again. Use it after a computation changed the magnitudes of a tile that kept its old scale.

Encode and rescale are checked. Every element gets an int32 status (0 is ok, 1 `out_of_range`, 2 `non_finite`,
3 `invalid_scale`). Each operation reads every element of a tile once, takes the tile's largest magnitude, fits
once, and encodes every element once. A tile commits its payload and scale only when its largest magnitude encodes
with the scale, so then every element does. A failing tile keeps its old payload and scale. A non-finite value
fails only its own element with `non_finite`; any other failure (a proposed scale too small, an invalid old scale)
gives every element of the tile its code. Nothing wraps or saturates. `fp_arena.check_blocked_status({name: status_array})` raises
`BlockedStoreError` with the array, the flat index and the code of the first failure. Check the status before using
the result. A status array reports the last operation that wrote it, so check it after every operation that reuses it.

## Two access models

**Whole arrays: library nodes.** Three DaCe library nodes (library `fp_arena_blocked`) convert whole arrays:

| Node | Inputs | Outputs |
|---|---|---|
| `BlockedDecode(name, dtype)` | `_values`, `_scales` | `_out` (compute dtype, logical shape) |
| `BlockedEncode(name, dtype)` | `_in` (compute dtype), `_values`, `_scales` | `_values`, `_scales`, `_status` |
| `BlockedRescale(name, dtype, logical_shape, proposed=False)` | `_values`, `_scales` (and `_proposed`) | `_values`, `_scales`, `_status` |

Every memlet covers its whole array. `fp_arena.add_blocked_decode`, `add_blocked_encode` and `add_blocked_rescale` add
a node with its access nodes and memlets to a state. The `pure` expansion (the default) is a map over tiles (decode:
over elements) whose C++ tasklets call the `fp_arena::blocked::` codec. Validation checks the dtypes and shapes of all
arrays against the format.
A tile that does not encode keeps its old payload and scale, so encode and rescale take both as inputs too.
`add_blocked_encode` zeroes a transient payload or scale array that nothing wrote before.

```python
import dace
import fp_arena

dtype = fp_arena.blocked_float(tile=(4, 4, 4))
sdfg = dace.SDFG("roundtrip")
sdfg.add_array("A", [8, 8, 8], dace.float64)
sdfg.add_array("V", [2, 2, 2, 4, 4, 4], dace.int8)
sdfg.add_array("S", [2, 2, 2], dace.float64)
sdfg.add_array("St", [2, 2, 2, 4, 4, 4], dace.int32)
fp_arena.add_blocked_encode(sdfg.add_state(), dtype, "A", "V", "S", "St")
```

**Fused kernels: tile-scoped stores.** `fp_arena.lower_blocked_storage(sdfg, bindings)` takes an SDFG whose maps
already index packed arrays (`V[int_floor(i, X), i % X]`). Every read in a map becomes a decode tasklet. Every map
that writes a blocked array becomes a store that owns whole output tiles: an outer map over the tiles the map touches
holds maps over the lanes of one tile. Per tile:

1. one sweep decodes the old tile into a local buffer,
2. one sweep runs the map body into the buffer,
3. one fit gives a fresh scale for the largest magnitude of the tile, and writes it,
4. one sweep encodes every lane and writes payload and status.

A lane the map does not cover keeps its value. Only lanes inside the array count for the maximum. Every store refits,
so it never reports `out_of_range` under the fitted scale. It reports `non_finite` (on the lane with the non-finite
value) or the code of a failed fit (on every lane). A refused tile keeps its old payload and scale, and a status
stays set over later stores.

The lowering encodes every native argument before the program and decodes the written ones after it. That includes
output-only arguments: they must hold finite values (zeros will do), or the status reports `non_finite`.
`rescale_blocked_array` refits a lowered array before its output decode, for example to proposed scales.

The lowering refuses these with a `BlockedLoweringError` and leaves the SDFG unchanged:

- a store outside a map,
- a copy of a whole blocked array or of its elements to another array (use a tasklet),
- a values array whose tile dimensions are not C-contiguous. The native source may have any strides,
- a map that does not store at its own parameters plus constant offsets (`V[int_floor(p + c, T), (p + c) % T]`,
  one parameter per dimension, unit steps),
- two writers of one blocked array, in one map or in two maps of a state,
- a map that reads the array it stores at another cell (another tile may already be encoded again). heat3d
  alternates A and B, so it reads one array and stores the other. A read of the stored cell is allowed,
- a storing map with a write-conflict (WCR) output, or one that reads and writes a native array (lanes outside the
  map's range repeat cells of it),
- one map storing blocked arrays with different tiles or offsets,
- with `gpu=True`, a tile of more than 1024 lanes.

On the CPU the tile map takes the schedule of the original map and the lane maps run in sequence.
`lower_blocked_storage(..., gpu=True)` makes the tile map a kernel with one thread block per tile and one thread per
lane (a 4x4x4 tile is 64 threads). The tile buffer is in shared memory and the block reduces the maximum.
`apply_gpu_transformations` then offloads the rest. `gpu=True` needs dace-extended and raises
`ExtendedOnlyError` on spcl's dace, whose offload makes the lane maps sequential.

## Codec calls in tasklets and expressions

`fp_arena` defines the scalar codec as sympy Functions, as DaCe defines `int_floor`. A Python tasklet or a symbolic
expression (memlet, interstate edge) can use them, and the generated C++ calls the runtime:

| Call | C++ | Result |
|---|---|---|
| `blocked_decode(p, s)` | `fp_arena::blocked::decode(p, s)` | `p * s` in double |
| `blocked_encode(x, s)` | `fp_arena::blocked::encode_value(x, s)` | the int8 payload (0 where the status is nonzero) |
| `blocked_encode_status(x, s)` | `fp_arena::blocked::encode_status(x, s)` | the int32 status of that encode |
| `blocked_fit_scale(m)` | `fp_arena::blocked::fit_scale_linear(m)` | the linear scale for tile maximum `m` |
| `blocked_fit_scale_power_of_two(m)` | `fp_arena::blocked::fit_scale_power_of_two(m)` | the power-of-two scale |

Encode computes in the type of `x`, and the fit returns the type of `m`. A failed fit returns NaN, so every later
encode with that scale reports `invalid_scale`. Pair every `blocked_encode` with `blocked_encode_status`:

```python
state.add_mapped_tasklet(
    "store", {"i": "0:N"}, {"_x": dace.Memlet("X[i]"), "_s": dace.Memlet("S[i // 64]")},
    "_p = blocked_encode(_x, _s)\n_st = blocked_encode_status(_x, _s)",
    {"_p": dace.Memlet("P[i]"), "_st": dace.Memlet("St[i]")}, external_edges=True,
)
```

## Limits

- Only int8 payloads, float32/float64 scales and compute types, ranks 1 to 3, and `X >= Y >= Z` tiles.
- No arithmetic on the payload, and no payload in WCR, views or nested SDFGs of the fused lowering.
- A tile commits atomically, the array does not: after a failure other tiles hold new data. The status says which.
- `blocked_decode` computes in double. For float32 compute with a float64 scale this rounds once where the generated
  float32 codec rounds the scale first.
- GPU expansions and tile stores use the same tasklets as the CPU. Tests marked `gpu` compare them bit for bit.

## Worked example: heat3d

`examples/blocked_heat3d.py` advances the heat3d stencil (`fp_arena.corpus.heat3d`, same arithmetic) from zero-mean
normal fields, stores A and B blocked (int8 payload, fp64 scale per 4x4x4 tile), and compares three programs:

- `fp64`: the native program, the reference,
- `whole`: `BlockedDecode` -> native steps -> `BlockedEncode`, the storage holds the state between runs,
- `fused`: every stencil read decodes in the map, and every half step stores whole tiles.

```
python examples/blocked_heat3d.py --n 24 --steps 4 --reps 5
```

It prints the maximum and RMS error of the final A relative to max|A|, the number of refused stores, and the
median wall time of each program.
With `--gpu` every program is transformed to run on an NVIDIA GPU, `fused` with a thread block per tile, and the
same table is printed (times include the host-device copies).
Every store fits each tile to its current maximum, so the error is about 1/254 of a tile's largest value per half
step, and no store is refused: a value larger than the old maximum of its tile gets a larger scale.
