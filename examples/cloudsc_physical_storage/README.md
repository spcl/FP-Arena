<!-- Copyright 2026 ETH Zurich and the FP-Arena authors. All rights reserved. -->

# CloudSC with storage formats from physics

Each CloudSC argument array gets its own storage float. The format follows from the physical quantity the array
holds. All arithmetic stays in fp64. The run compares the outputs with the fp64 program and with the time-step noise
floor.

| File | Role |
|---|---|
| `derive_formats.py` | Picks the format from the range and uncertainty of each array. Its docstring states the rule. |
| `formats.json` | The chosen formats. |
| `run.py` | Runs the comparison on a GPU. |
| `job.sh` | Runs `run.py` on a compute node of a cluster. |

```bash
python examples/cloudsc_physical_storage/derive_formats.py
srun --account=<account> --partition=debug -t 30 --uenv=prgenv-nvfortran/26.9 --view=nvfort \
    examples/cloudsc_physical_storage/job.sh examples/cloudsc_physical_storage/results
```

The results land in `results/`: `accuracy.csv`, `run.log` and `cloudsc.db`.
