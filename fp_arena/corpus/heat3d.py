# Copyright 2019-2026 ETH Zurich and the FP-Arena authors. All rights reserved.
# DaCe annotations name symbols (dace.float64[N]): valid DaCe, not type expressions.
# pyright: reportInvalidTypeForm=false
"""
The heat3d stencil kernel (Polybench), a 3D Jacobi-style heat-diffusion step.
Adapted from: https://github.com/spcl/npbench/tree/main
"""

import dace as dc

# Default problem size: an N x N x N grid advanced over TSTEPS time steps.
GRID_N, TSTEPS = 40, 20

N = dc.symbol("N", dtype=dc.int64)


@dc.program
def heat3d_kernel(
    TSTEPS: dc.int64, A: dc.float64[N, N, N], B: dc.float64[N, N, N]
) -> None:
    for t in range(1, TSTEPS):
        B[1:-1, 1:-1, 1:-1] = (
            0.125 * (A[2:, 1:-1, 1:-1] - 2.0 * A[1:-1, 1:-1, 1:-1] + A[:-2, 1:-1, 1:-1])
            + 0.125
            * (A[1:-1, 2:, 1:-1] - 2.0 * A[1:-1, 1:-1, 1:-1] + A[1:-1, :-2, 1:-1])
            + 0.125
            * (A[1:-1, 1:-1, 2:] - 2.0 * A[1:-1, 1:-1, 1:-1] + A[1:-1, 1:-1, :-2])
            + A[1:-1, 1:-1, 1:-1]
        )
        A[1:-1, 1:-1, 1:-1] = (
            0.125 * (B[2:, 1:-1, 1:-1] - 2.0 * B[1:-1, 1:-1, 1:-1] + B[:-2, 1:-1, 1:-1])
            + 0.125
            * (B[1:-1, 2:, 1:-1] - 2.0 * B[1:-1, 1:-1, 1:-1] + B[1:-1, :-2, 1:-1])
            + 0.125
            * (B[1:-1, 1:-1, 2:] - 2.0 * B[1:-1, 1:-1, 1:-1] + B[1:-1, 1:-1, :-2])
            + B[1:-1, 1:-1, 1:-1]
        )
