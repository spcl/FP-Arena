# Copyright 2026 ETH Zurich and the FP-Arena authors.
"""Compile and execute the standalone C++20 blocked-codec conformance test."""

import os
from pathlib import Path
import shutil
import subprocess


def test_blocked_float_cpp_conformance(tmp_path: Path) -> None:
    compiler = shutil.which(os.environ.get("CXX", "c++"))
    assert compiler is not None, "a C++20 compiler is required"
    root = Path(__file__).resolve().parents[1]
    executable = tmp_path / "blocked_float_test"
    compiled = subprocess.run(
        [
            compiler,
            "-std=c++20",
            "-O2",
            "-Wall",
            "-Wextra",
            "-Werror",
            f"-I{root / 'fp_arena' / 'runtime' / 'include'}",
            str(root / "tests" / "blocked_float_test.cpp"),
            "-o",
            str(executable),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert compiled.returncode == 0, compiled.stderr
    executed = subprocess.run([str(executable)], capture_output=True, text=True, check=False)
    assert executed.returncode == 0, executed.stderr
