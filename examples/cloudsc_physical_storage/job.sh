#!/bin/bash
# Copyright 2026 ETH Zurich and the FP-Arena authors. All rights reserved.
# Run run.py on a compute node. Usage (from the repository root):
#   srun --account=<account> --partition=debug -t 30 --uenv=prgenv-nvfortran/26.9 --view=nvfort \
#       examples/cloudsc_physical_storage/job.sh <out dir>
eval "$(spack env activate --sh dace)"
export LD_LIBRARY_PATH="$(dirname "$(clang++ -print-file-name=libomp.so)")${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export MPI4PY_RC_INITIALIZE=0 OPENBLAS_NUM_THREADS=1
R=$(cd "$(dirname "$0")/../.." && pwd)
cd "$R"
export PYTHONPATH=$R:$R/.pydeps
export DACE_default_build_folder=$R/.dacecache_$SLURM_JOB_ID
PY=${PYTHON:-python}
out=$1
mkdir -p "$out"
# srun with this uenv starts processes with SIGCHLD blocked, which hangs cmake: unblock it first.
"$PY" -c "import signal, runpy, sys; signal.pthread_sigmask(signal.SIG_UNBLOCK, [signal.SIGCHLD]); sys.argv = sys.argv[1:]; runpy.run_path(sys.argv[0], run_name='__main__')" \
  examples/cloudsc_physical_storage/run.py --out "$out" > "$out/run.log" 2>&1
echo "exit $?" >> "$out/run.log"
