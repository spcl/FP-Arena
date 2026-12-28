<!-- Copyright 2026 ETH Zurich and the FP-Arena authors. All rights reserved. -->

# FP-Arena

FP-Arena prototypes custom floating-point formats in [DaCe](https://github.com/spcl/dace).

- It adds new number types to DaCe.
- It retypes an existing DaCe program to those types.
- It measures the error and the runtime of each precision choice.
- It searches for the fastest choice within an error budget.

Importing `fp_arena` registers the types. DaCe itself stays unchanged.

## Install

FP-Arena needs Python 3.12 or newer and a C++ compiler. MPFR types also need the MPFR and GMP libraries. GPU runs
need a CUDA toolchain.

Pick exactly one DaCe.

```bash
pip install "fp-arena[dace]"            # spcl's DaCe
pip install "fp-arena[dace-extended]"   # dace-extended
```

Both extras install the `dace` package. Never install both. To use your own DaCe checkout, install `fp-arena`
without an extra.

Some features need dace-extended. On spcl's DaCe they raise `fp_arena.flavour.ExtendedOnlyError`:

- GPU vectorization (`gpu_vectorize`).
- The GPU tile store of blocked storage (`apply_blocked_storage(..., gpu=True)`).
- The CloudSC SDFG builder (`fp_arena.corpus.build_cloudsc`).

## Quick start

```python
import numpy as np
import dace
import fp_arena  # registers the types


@dace.program
def axpy(a: dace.float32sr[1024], b: dace.float32sr[1024], c: dace.float32sr[1024]):
    for i in dace.map[0:1024]:
        c[i] = a[i] * b[i] + c[i]


a = np.ones(1024, np.float32)
b = np.ones(1024, np.float32)
c = np.ones(1024, np.float32)
axpy(a=a, b=b, c=c)
```

This computes `a * b + c` with stochastic rounding.

## Types

| Type | What it is |
|---|---|
| `dace.float16sr`, `dace.float32sr`, `dace.float64sr` | IEEE layout with stochastic rounding. |
| `dace.mpfr(bits)` | MPFR number with `bits` of precision. CPU only. |
| `fp_arena.storage_float(e, m)` | Storage format with `e` exponent bits and `m` mantissa bits. |
| `fp_arena.blocked_float(tile=(4, 4, 4))` | One int8 per element and one scale per tile. |

**Stochastic rounding** rounds up or down at random. The probability follows the distance to each neighbor. On
average the result is exact.

**MPFR exponent width.** The exponent is unlimited by default. A C++ tasklet can set an IEEE exponent width with
`dace::set_mpfr_exponent_bits(bits)`, declared in `fp_arena/mpfr.h`. Call it in a state before the computation. The
width holds for the whole process until you set it again. `0` removes the limit.

**Storage floats** only hold data. All arithmetic uses a native float.

- Stores round to nearest even. Loads are exact.
- Presets exist, for example `fp_arena.sfloat_e5m2`.
- They have no subnormals, infinities or NaNs. Large values saturate.
- `fp_arena.storage.encode` and `decode` convert NumPy arrays to and from the bits.

**Blocked storage** compresses an array. `fp_arena.apply_blocked_storage(sdfg, {"A": dtype})` stores `A` in it. The
program still computes in its own type. [docs/blocked.md](docs/blocked.md) explains the formats and the rescale modes.

## Retype a program

`change_and_propagate_fp_types` pins arrays to a type. It propagates that type through the dataflow and inserts the
casts.

```python
import dace
import fp_arena


@dace.program
def scale(A: dace.float64[8], B: dace.float64[8]):
    for i in dace.map[0:8]:
        B[i] = 0.5 * A[i]


sdfg = scale.to_sdfg()
fp_arena.change_and_propagate_fp_types(sdfg, {"A": dace.float32, "B": dace.float32})
```

The caller still passes fp64 arrays. The program converts them at its start and end. Pass
`preserve_interface=False` to make the arguments take the new type.

Options:

- `promotion_rules` decides the type when two types meet. The default widens.
- `constant_type` sets the type of float literals. A plain type also widens each operation that uses a literal.
- `fp_arena.weak(dace.float64)` as `constant_type` makes literals follow their operation.
- `report=True` prints what changed.

### Change only the storage

`storage_only=True` retypes the pinned arrays and nothing else. All arithmetic keeps its precision. Storage floats
need this option.

```python
sdfg = scale.to_sdfg()
fp_arena.change_and_propagate_fp_types(sdfg, {"A": fp_arena.storage_float(5, 2)}, storage_only=True)
```

`fp_arena.storage_only(dace.float16)` marks a native type the same way. Arithmetic then ignores that array's type.

## Experiments and search

`fp_arena.search` works on precision points. A point maps array names to format keys: `fp16`, `fp32`, `fp64`,
`fp16sr`, `fp32sr`, `fp64sr`, `mpfr128`, `e5m2`, or `e4m3u` without a sign bit.

| Function | What it measures |
|---|---|
| `run_performance` | Runtime of each point, split into phases. |
| `run_error` | Error of each point against a high-precision reference. |
| `run_perturbation` | Effect of input noise on each output. |
| `run_search` | The fastest point within an `ErrorBudget`. |

```python
import dace
from scipy import stats

from fp_arena.search import ErrorBudget, ExperimentConfig, SelectionSearchConfig, run_search


@dace.program
def axpy(a: dace.float64[1024], b: dace.float64[1024], c: dace.float64[1024]):
    for i in dace.map[0:1024]:
        c[i] = a[i] * b[i] + c[i]


if __name__ == "__main__":
    experiment = ExperimentConfig(
        name="axpy",
        program=axpy.to_sdfg(),
        inputs={name: stats.uniform(0, 1) for name in ("a", "b", "c")},
    )
    result = run_search(SelectionSearchConfig(experiment, ErrorBudget(limits={"rel_max": 1e-3})))
    print(result.best)
```

- **Inputs.** Give a distribution for each array the program reads. `symbols` and `scalar_args` set the sizes and
  scalars.
- **Budget.** `limits` sets absolute bounds per error metric. `from_perturbation` scales the noise floor instead. It
  needs `noise`.
- **Knobs.** A knob is one choice of the search. By default every read array is a knob. `KnobSelection` adds
  outputs, constants and scalars.
- **Screening.** The search first lowers one input at a time. It splits the error budget evenly between them.
- **Results.** Pass a `ResultStore("results.db")` to keep every record. `query` reads them back.

## Examples

[examples/README.md](examples/README.md) lists the scripts. They cover retyping, the analyses, the search, storage
formats and blocked storage.

## How programs build

FP-Arena adds its headers and libraries to each SDFG that uses its types. SDFGs with a stochastic rounding, MPFR or
blocked type compile without fast-math. Those types need exact IEEE rounding.

`fp_arena.disable_auto_extensions()` turns the automatic setup off. `fp_arena.enable_fp_arena_extensions(sdfg)` then
sets up one SDFG.

## Development

Clone the repository and install the development tools.

```bash
pip install -e ".[dev]"
pytest -n auto
```

Test markers:

- `gpu` needs a CUDA device.
- `mpi` needs `mpirun` and `mpi4py`.
- `extended` needs dace-extended. These tests skip on spcl's DaCe.

CI runs the checks in [.github/workflows/fp-arena-ci.yml](.github/workflows/fp-arena-ci.yml).
