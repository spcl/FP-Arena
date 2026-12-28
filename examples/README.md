<!-- Copyright 2026 ETH Zurich and the FP-Arena authors. All rights reserved. -->

# Examples

Run these from the repository root with an editable install (`pip install -e .`).

| Script | What it does |
|---|---|
| `reduced_precision.py` | Retypes heat3d to fp16 and runs it once. |
| `experiment_performance.py` | Times heat3d at a few precision points. |
| `experiment_error.py` | Measures the error of heat3d at fp32 and fp16. |
| `experiment_perturbation.py` | Measures how input noise changes heat3d. |
| `experiment_search_{heat3d,hdiff,vadv,cloudsc}.py` | Searches for the fastest precision within an error budget. |
| `experiment_storage_formats.py` | Compares storage floats with native types. |
| `blocked_heat3d.py` | Stores the heat3d state blocked. See [docs/blocked.md](../docs/blocked.md). |

## Search examples

The search examples run on four GPUs. They need dace-extended. Each one defines `build_experiment(name)` with the
program, sizes, inputs and GPU settings of its problem. `search_common.py` holds the shared options.

## Storage formats

`experiment_storage_formats.py` runs heat3d, hdiff, vadv and CloudSC. It stores every floating-point argument in one
format. All arithmetic stays in fp64.

| Format | What it shows |
|---|---|
| `fp64` | The unmodified program. |
| `fp32`, `fp16` | Native types with hardware conversion. |
| `e8m23`, `e5m10` | The fp32 and fp16 layouts as storage floats. They show the cost of the software codec. |
| `e8m7`, `e5m2`, `e4m3` | The bf16 and fp8 layouts. |

Storage floats have no subnormals, infinities or NaNs. So `e5m10` and `fp16` agree only in the normal range of fp16.

```bash
python examples/experiment_storage_formats.py                      # all problems, all formats
python examples/experiment_storage_formats.py --problems heat3d --formats fp16 e5m10 --n-reps 20
python examples/experiment_storage_formats.py --analyses accuracy  # error only
```

The problems are GPU sized. CloudSC also needs dace-extended and the `corpus` extra.

The script writes `storage_formats-<job id>/`:

- `performance.csv`: median time per phase and the ratios against fp64 and the native type.
- `accuracy.csv`: relative error, maximum error and variance SNR of every output. CloudSC adds its time-step noise
  floor.
- `<problem>.db`: a `ResultStore` database.

A point that fails to build shows `failed: ...` in the CSV. The other points still run.

With the CSCS uenv `prgenv-nvfortran`, processes start with SIGCHLD blocked. This hangs cmake. Unblock the signal
before the run, as `cloudsc_physical_storage/job.sh` does.
