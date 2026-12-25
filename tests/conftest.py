# Copyright 2019-2026 ETH Zurich and the FP-Arena authors. All rights reserved.

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
# DaCe imports mpi4py; its MPI_Init can block forever on a host without an MPI launcher.
os.environ.setdefault("MPI4PY_RC_INITIALIZE", "0")

import pytest  # noqa: E402 -- after the environment DaCe reads at import

from fp_arena.flavour import EXTENDED  # noqa: E402


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    """Skip the tests marked ``extended`` on spcl's dace: a feature gate, the tests run on dace-extended."""
    if EXTENDED:
        return
    skip = pytest.mark.skip(reason="needs dace-extended (extra 'dace-extended')")
    for item in items:
        if "extended" in item.keywords:
            item.add_marker(skip)
