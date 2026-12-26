<!-- Copyright 2026 ETH Zurich and the FP-Arena authors. All rights reserved. -->

# Examples

| Script | What it does |
|---|---|
| `reduced_precision.py` | Retype heat3d to fp16 and run it once. |
| `experiment_performance.py` | Time heat3d at a few precision points. |
| `experiment_error.py` | Error of heat3d at fp32/fp16 against fp64. |
| `experiment_perturbation.py` | Input sensitivity (noise floor) of heat3d. |
| `experiment_search_{heat3d,hdiff,vadv,cloudsc}.py` | Search for the fastest per-array precision within an error budget. Each defines `build_experiment(name)`: the optimized program, sizes, inputs and GPU settings of its problem. `search_common.py` holds their options and the search run. |
| `experiment_storage_formats.py` | Overhead and accuracy of storage floats against native types (below). |
| `blocked_heat3d.py` | heat3d with its state stored blocked (int8 payload, one scale per tile): whole-array decode/encode, and per-access decode with whole-tile stores fused into the stencil, against fp64 (error and time). See [docs/blocked.md](../docs/blocked.md). |

## Storage formats: overhead and accuracy

`experiment_storage_formats.py` runs heat3d, hdiff, vadv and CloudSC, using each problem's `build_experiment` from its
search example (same sizes, inputs, GPU target and block size). For every problem it stores **all floating-point
argument arrays** (inputs, in-out state and outputs; CloudSC's integer flag arrays stay as they are) in one format and
keeps **all computation in fp64** (`storage_only=True`). GPU vectorization is off unless `--vectorize` is given:

| Format | Storage | Purpose |
|---|---|---|
| `fp64` | native | baseline: the unmodified program |
| `fp32`, `fp16` | native | hardware conversion on load/store |
| `e8m23`, `e5m10` | storage float | fp32 / fp16 bit layout: same precision as the native rows, so the difference is the cost of the software codec |
| `e8m7`, `e5m2`, `e4m3` | storage float | bf16 and fp8 layouts |

Storage floats have no subnormals, infinities or NaNs, and they saturate out-of-range values. So `e5m10` and `fp16`
round identically only in fp16's normal range, and `e8m23` reaches 2^128 where fp32 overflows.

### Performance

`run_performance` compiles each point, then times `--n-warmup` warm-up and `--n-reps` measured runs on one input
sample. Timer tasklets split each run into phases; the medians are reported:

- `kernel_ms`: the computation, including every decode of a stored value (load) and encode (store);
- `cast_in_ms`: converting the fp64 arguments into the storage format before the kernel (encode only);
- `cast_out_ms`, `total_ms`: copying results back to fp64, and the whole run.

The ratios are what the experiment is after:

- `kernel_vs_fp64`: kernel time against the fp64 program. Below 1 means the smaller storage saves more bandwidth than
  the conversions cost.
- `kernel_vs_native`, `cast_in_vs_native`: `e8m23` against `fp32` and `e5m10` against `fp16`. This isolates the
  overhead of the software decode/encode against hardware conversion at equal storage size.

### Accuracy

`run_error` runs the fp64 program and every point on `--n-samples` input realisations (the problem's input
distributions, seeded) and compares every written array with the fp64 result:

- `rel_mean`, `rel_max`: mean and maximum element-wise relative error;
- `linf`: maximum absolute error;
- `snr_var_db`: variance signal-to-noise ratio in dB, `10 log10(var(ref) / var(err))` (higher is better; the search
  examples' default budget is 60 dB).

For CloudSC each array is also given its time-step noise floor (`noise_floor_db`): the variance SNR between one
fp64 step and two half steps (`fp_arena.corpus.cloudsc.cloudsc_noise_floor`, CPU, `klon = 100`). This is the budget the
CloudSC search uses: a format is acceptable for an array when its `snr_var_db` stays above the floor.

`e5m10` against `fp16` and `e8m23` against `fp32` should agree except where values fall outside fp16's or fp32's
normal range; the other formats show how much accuracy each layout loses.

### Running

```bash
python examples/experiment_storage_formats.py                      # all problems, all formats
python examples/experiment_storage_formats.py --problems heat3d --formats fp16 e5m10 --n-reps 20
python examples/experiment_storage_formats.py --analyses accuracy  # error only
```

The problems are GPU-sized, so run on a GPU node. On the CSCS cluster, for example:

```bash
srun --account=<account> --partition=normal -t 120 --uenv=prgenv-nvfortran/26.9 --view=nvfort \
    bash -c 'eval "$(spack env activate --sh dace)"; python examples/experiment_storage_formats.py'
```

With `prgenv-nvfortran`, processes start with SIGCHLD blocked, which hangs cmake 3.31 at the first DaCe build. Unblock
it before starting (e.g. `signal.pthread_sigmask(signal.SIG_UNBLOCK, [signal.SIGCHLD])` in a small Python wrapper), or
use `prgenv-gnu`.

Results go to `storage_formats-<job id>/` (not committed): `performance.csv`, `accuracy.csv`, and one
`ResultStore` database per problem (`<problem>.db`, queryable with `fp_arena.search.ResultStore`). A point that fails
to build is reported as `failed: ...` in the CSV, and the others still run.

CloudSC needs DaCe extended (its SDFG builder, `fp_arena/corpus/build_cloudsc.py`, uses the canonicalization pass)
and `h5py` (the `corpus` extra) for its reference inputs. Run the script with the repository on `PYTHONPATH` (or from
an editable install): `python examples/...` puts only `examples/` on the path, so an older installed `fp_arena` would
be picked up instead.
