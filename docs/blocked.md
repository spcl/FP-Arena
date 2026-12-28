<!-- Copyright 2026 ETH Zurich and the FP-Arena authors. All rights reserved. -->

# Blocked floating-point storage

Blocked storage compresses a float array. It keeps one int8 payload per element and one float scale per tile. The value
of an element is `payload * scale`. The program still computes in float32 or float64.

A tile is an `(X, Y, Z)` box of the array. X is the contiguous dimension.

## Quick start

`apply_blocked_storage` stores named arrays of a program in blocked storage. The caller still passes float arrays.

```python
import dace
import numpy as np
import fp_arena
from fp_arena.corpus.heat3d import heat3d_kernel

dtype = fp_arena.blocked_float(tile=(4, 4, 4))
sdfg = heat3d_kernel.to_sdfg(simplify=True)
result = fp_arena.apply_blocked_storage(sdfg, {"A": dtype, "B": dtype})

A = np.random.default_rng(0).normal(size=(8, 8, 8))
B = A.copy()
status = {name: np.zeros((2, 2, 2, 4, 4, 4), np.int32) for name in "AB"}
result.sdfg(A=A, B=B, N=8, TSTEPS=3, **{result.arrays[name].status: status[name] for name in "AB"})
fp_arena.check_blocked_status(status)
```

The pass changes the storage only. It fuses no loops and reorders none. Three things happen:

1. The program encodes each named array when it starts.
2. Every read decodes one element. Every write encodes.
3. The program decodes the written arrays when it ends.

The program encodes output arrays too. Pass finite values in them, for example zeros.

## Rescale modes

The scale of a tile limits what the tile can hold. The largest value is `127 * scale`. The smallest step is `scale`. The
rescale mode decides when a scale changes.

| Mode | A write | Use it when |
|---|---|---|
| `RescaleMode.ON_WRITE` (default) | refits the scale of its tile | values change their magnitude |
| `RescaleMode.EXPLICIT` | keeps the scale of its tile | you know where the magnitude changes |

### `ON_WRITE`

Every map that writes a blocked array becomes a map over tiles. For each tile, the program:

1. decodes the old tile into a local buffer,
2. runs the map body into that buffer,
3. fits a new scale to the largest value,
4. encodes the whole tile.

Cells that the map does not write keep their value. They still go through a new encode.

### `EXPLICIT`

A write encodes its element with the scale that the tile already has. The loops stay as they are. You place the rescale
steps with `rescale_blocked_array`:

```python
sdfg.add_array("first_scales", ["int_ceil(N, 4)"] * 3, dace.float64)
result = fp_arena.apply_blocked_storage(
    sdfg, {"A": dtype, "B": dtype}, rescale=fp_arena.RescaleMode.EXPLICIT
)
rescaled = fp_arena.rescale_blocked_array(
    result.sdfg, result.arrays["B"], before=sdfg.start_block.label, new_scales="first_scales"
)
```

- `before` names a state, a loop or a conditional. The rescale runs ahead of that block, each time the block runs.
- Without `before`, the rescale runs once, ahead of the final decode.
- `new_scales` names an array with one scale per tile. Without it, the rescale fits the values that the tile holds.
- Each rescale has its own status array, `rescaled.status`.

Two things need care:

- **Growing values.** A refit looks at stored values. It cannot make room for larger values that come later. Give
  `new_scales` for that.
- **Tiles of zeros.** A tile of zeros gets the scale 1. A later write of 0.1 then rounds to 0, and no status reports it.
  Give `new_scales` for arrays that start with zeros.

## Status

Every encode writes an int32 status per element. Nothing wraps and nothing clips.

| Status | Meaning |
|---|---|
| 0 | The element is stored. |
| 1 `out_of_range` | The value is too large for the scale. |
| 2 `non_finite` | The value is NaN or infinite. |
| 3 `invalid_scale` | The scale is zero, negative or not finite. |

`check_blocked_status` raises `BlockedStoreError` at the first failure. Call it before you use the outputs.

- A refused value never replaces the old one. `EXPLICIT` keeps the old element. `ON_WRITE` and the rescale keep the whole
  old tile.
- The first failure of an element stays in the status over later stores.
- A rescale inside a loop reports its last run.

## The format

`fp_arena.blocked_float` returns the type of one format:

| Parameter | Values | Default |
|---|---|---|
| `tile` | `(X, Y, Z)` with `X >= Y >= Z` | `(64, 1, 1)` |
| `scale_dtype` | `float32`, `float64` | `float64` |
| `compute_dtype` | `float32`, `float64` | `float64` |
| `policy` | `linear`, `power_of_two` | `linear` |

`linear` fits `max / 127`. `power_of_two` fits the smallest power of two that holds the maximum. Its decode only shifts
the exponent. A rank-1 array needs `Y = Z = 1`. A rank-2 array needs `Z = 1`.

FP-Arena stores a blocked array as two arrays:

| Array | dtype | Shape for a `N0 x N1 x N2` array |
|---|---|---|
| values | int8 | `[ceil(N0/Z), ceil(N1/Y), ceil(N2/X), Z, Y, X]` |
| scales | float32 or float64 | `[ceil(N0/Z), ceil(N1/Y), ceil(N2/X)]` |

A tile at the edge can reach past the array. Its padding holds zeros. No operation reads the padding.

The type supports decode, encode and rescale. It has no arithmetic. DaCe raises a `TypeError` when an operation uses it.

## GPU

Pass `gpu=True` and then call `apply_gpu_transformations`. In `ON_WRITE` mode each tile becomes one thread block, and
each lane one thread. The tile buffer lives in shared memory. A tile can hold 1024 lanes at most. This needs dace-extended.
`EXPLICIT` mode needs no special GPU code.

## What the pass refuses

The pass raises `BlockedLoweringError` and leaves your program unchanged. Both modes refuse:

- views, reductions and nested SDFGs on a blocked array,
- a loop bound, a branch condition or a map range that reads a blocked array,
- two maps in one state that write the same blocked array.

`ON_WRITE` also refuses:

- a write outside a map,
- a map that does not write at its own indices plus constants,
- a map that writes one array twice, or reads the array it writes at another element,
- a map that also updates a float array in place, or has a reduction output,
- a map that writes arrays with different tiles.

## Building blocks

You can build blocked programs by hand from these parts.

**Library nodes** convert whole arrays. `add_blocked_decode`, `add_blocked_encode` and `add_blocked_rescale` add one to a
state.

```python
sdfg = dace.SDFG("encode_all")
sdfg.add_array("A", [8, 8, 8], dace.float64)
sdfg.add_array("V", [2, 2, 2, 4, 4, 4], dace.int8)
sdfg.add_array("S", [2, 2, 2], dace.float64)
sdfg.add_array("St", [2, 2, 2, 4, 4, 4], dace.int32)
fp_arena.add_blocked_encode(sdfg.add_state(), dtype, "A", "V", "S", "St")
```

**`lower_blocked_storage`** takes a program that already indexes tiled arrays, `V[int_floor(i, X), i % X]`.
`apply_blocked_storage` cuts the tiles and then calls it.

**Codec calls** work in Python tasklets and in symbolic expressions:

| Call | Result |
|---|---|
| `blocked_decode(p, s)` | the value, in float64 |
| `blocked_encode(x, s)` | the payload, 0 for a refused value |
| `blocked_encode_status(x, s)` | the status of that encode |
| `blocked_fit_scale(m)` | the linear scale for the maximum `m` |
| `blocked_fit_scale_power_of_two(m)` | the power-of-two scale for `m` |

A failed fit returns NaN. Every later encode with that scale reports `invalid_scale`. Pair every `blocked_encode` with
`blocked_encode_status`.

## Example

`examples/blocked_heat3d.py` runs heat3d in float64 and in both rescale modes. It prints the error, the refused elements
and the run time.

```
python examples/blocked_heat3d.py --n 24 --steps 4
```
