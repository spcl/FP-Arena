# Copyright 2019-2026 ETH Zurich and the FP-Arena authors. All rights reserved.

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
# DaCe imports mpi4py; its MPI_Init can block forever on a host without an MPI launcher.
os.environ.setdefault("MPI4PY_RC_INITIALIZE", "0")
