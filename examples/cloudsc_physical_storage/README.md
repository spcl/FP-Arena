# CloudSC with physically derived storage formats

Every CloudSC argument array (51, inputs and outputs) is stored in its own storage float format, chosen
from the physical quantity it holds; all arithmetic stays in fp64 (`storage_only`). The outputs are
compared with the fp64 program and with the CloudSC time-step noise floor.

- `derive_formats.py`: per-array range and uncertainty (`SPEC`) and the rule that turns them into a format.
  - exponent bits: the fewest with `max >= hi` and `min_normal <= floor`. `floor` is the smallest
    magnitude that matters, below the code's thresholds (`RLMIN = RAMIN = 1e-8`, `RICEINIT = 1e-12`,
    rates times `PTSPHY = 3600 s`);
  - mantissa bits: the fewest with `ulp <= uncertainty` up to `hi` (`2^-m <= r` for a relative
    uncertainty `r`, `2^(floor(log2 hi) - m) <= u` for an absolute one).

  Uncertainties are observation uncertainties for measured quantities (temperature 0.2 K, humidity 5%,
  pressure 1e-4, cloud fraction 0.1, ...) and an estimated model uncertainty (50%) for model-internal
  ones (tendencies, convective inputs, diagnostic fluxes). It checks every format against the maxima
  in `input.h5` and `reference.h5`.
- `formats.json`: the result, with the spec, the format and its range for every array.
- `run.py`: runs the comparison (GPU, no vectorization, `KLON` columns as `experiment_search_cloudsc.py`).
- `job.sh`: wrapper for a compute node:

      python examples/cloudsc_physical_storage/derive_formats.py
      srun --account=g34 --partition=debug -t 30 --uenv=prgenv-nvfortran/26.9 --view=nvfort \
          examples/cloudsc_physical_storage/job.sh examples/cloudsc_physical_storage/results

Results (`results/accuracy.csv`, `run.log`, `cloudsc.db`) are not committed.
