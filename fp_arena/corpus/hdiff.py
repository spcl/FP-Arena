# Copyright 2019-2026 ETH Zurich and the FP-Arena authors. All rights reserved.
# DaCe annotations name symbols (dace.float64[N]): valid DaCe, not type expressions.
# pyright: reportInvalidTypeForm=false
"""
The horizontal diffusion kernel.
Adapted from: https://github.com/spcl/npbench/tree/main
"""

import dace as dc
import numpy as np

I, J, K = (dc.symbol(s, dtype=dc.int64) for s in ("I", "J", "K"))


@dc.program
def hdiff(
    in_field: dc.float64[I + 4, J + 4, K],
    out_field: dc.float64[I, J, K],
    coeff: dc.float64[I, J, K],
) -> None:
    lap_field = 4.0 * in_field[1 : I + 3, 1 : J + 3, :] - (
        in_field[2 : I + 4, 1 : J + 3, :]
        + in_field[0 : I + 2, 1 : J + 3, :]
        + in_field[1 : I + 3, 2 : J + 4, :]
        + in_field[1 : I + 3, 0 : J + 2, :]
    )

    res1 = lap_field[1:, 1 : J + 1, :] - lap_field[: I + 1, 1 : J + 1, :]
    flx_field = np.where(
        (res1 * (in_field[2 : I + 3, 2 : J + 2, :] - in_field[1 : I + 2, 2 : J + 2, :]))
        > 0,
        0,
        res1,
    )

    res2 = lap_field[1 : I + 1, 1:, :] - lap_field[1 : I + 1, : J + 1, :]
    fly_field = np.where(
        (res2 * (in_field[2 : I + 2, 2 : J + 3, :] - in_field[2 : I + 2, 1 : J + 2, :]))
        > 0,
        0,
        res2,
    )

    out_field[:, :, :] = in_field[2 : I + 2, 2 : J + 2, :] - coeff[:, :, :] * (
        flx_field[1:, :, :]
        - flx_field[:-1, :, :]
        + fly_field[:, 1:, :]
        - fly_field[:, :-1, :]
    )
