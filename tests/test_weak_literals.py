# Copyright 2026 ETH Zurich and the FP-Arena authors. All rights reserved.
"""Weak literals: with ``constant_type=weak(X)`` a float literal takes the type of
the operation it appears in instead of widening it."""

import dace
import numpy as np
import pytest

from fp_arena import storage_only, weak
from fp_arena.transformations.change_and_propagate_fp_types import (
    change_and_propagate_fp_types,
)


def scaled_sdfg(
    name: str, code: str = "y = x * 0.1", n: int = 16, reads_a: bool = True
) -> dace.SDFG:
    """B = code(A) elementwise, both fp64 and non-transient."""
    sdfg = dace.SDFG(name)
    sdfg.add_array("A", [n], dace.float64)
    sdfg.add_array("B", [n], dace.float64)
    state = sdfg.add_state("s")
    state.add_mapped_tasklet(
        "scale",
        {"i": f"0:{n}"},
        {"x": dace.Memlet("A[i]")} if reads_a else {},
        code,
        {"y": dace.Memlet("B[i]")},
        external_edges=True,
    )
    return sdfg


def tasklet_code(sdfg: dace.SDFG) -> str:
    """The body of the one ``scale`` tasklet."""
    (body,) = [
        node.code.as_string
        for node, _parent in sdfg.all_nodes_recursive()
        if isinstance(node, dace.nodes.Tasklet) and node.label == "scale"
    ]
    return str(body)


def test_weak_literal_takes_the_fp16_type_of_its_operand() -> None:
    """fp16 data times 0.1 stays fp16: the literal is cast to fp16 and B is not widened."""
    n = 16
    sdfg = scaled_sdfg("weak_literal_fp16", n=n)
    change_and_propagate_fp_types(
        sdfg, {"A": dace.float16, "B": dace.float16}, constant_type=weak(dace.float64)
    )
    sdfg.validate()

    assert "dace.float16(0.1)" in tasklet_code(sdfg)
    assert sdfg.arrays["fp_casted_B_float16"].dtype == dace.float16

    rng = np.random.default_rng(0)
    A = rng.uniform(1.0, 2.0, n)
    B = np.zeros(n)
    sdfg(A=A, B=B)
    expected = A.astype(np.float16) * np.float16(0.1)
    np.testing.assert_array_equal(B, expected.astype(np.float64))


def test_strong_fp64_literal_widens_the_same_operation() -> None:
    """The contrast to the weak case: a strong fp64 constant widens B to fp64."""
    sdfg = scaled_sdfg("strong_literal_fp16")
    change_and_propagate_fp_types(sdfg, {"A": dace.float16}, constant_type=dace.float64)

    assert "dace.float64(0.1)" in tasklet_code(sdfg)
    assert sdfg.arrays["B"].dtype == dace.float64


def test_weak_literal_with_an_fp16_pin_does_not_widen_the_output() -> None:
    """Pinning only A to fp16 propagates fp16 to B, as without any constant type."""
    sdfg = scaled_sdfg("weak_literal_propagates")
    change_and_propagate_fp_types(sdfg, {"A": dace.float16}, constant_type=weak(dace.float64))

    assert "dace.float16(0.1)" in tasklet_code(sdfg)
    assert sdfg.arrays["fp_casted_B_float16"].dtype == dace.float16


def test_weak_literal_takes_the_fp64_type_of_its_operand() -> None:
    """fp64 data: the same weak literal is fp64."""
    sdfg = scaled_sdfg("weak_literal_fp64")
    change_and_propagate_fp_types(sdfg, {}, constant_type=weak(dace.float32))

    assert "dace.float64(0.1)" in tasklet_code(sdfg)
    assert sdfg.arrays["B"].dtype == dace.float64


def test_weak_literal_without_a_float_operand_takes_the_base() -> None:
    """``y = 0.5`` has no float operand, so the literal takes the weak base type."""
    sdfg = scaled_sdfg("weak_literal_alone", code="y = 0.5", reads_a=False)
    change_and_propagate_fp_types(sdfg, {}, constant_type=weak(dace.float32))

    assert "dace.float32(0.5)" in tasklet_code(sdfg)


def test_weak_is_only_for_literals() -> None:
    """An array cannot be pinned weak, and a weak integer base is refused."""
    with pytest.raises(ValueError, match="not a floating-point type"):
        change_and_propagate_fp_types(
            scaled_sdfg("weak_array_pin"), {"A": weak(dace.float16)}
        )
    with pytest.raises(ValueError, match="not a floating-point type"):
        change_and_propagate_fp_types(
            scaled_sdfg("weak_int_base"), {}, constant_type=weak(dace.int32)
        )


def test_weak_differs_from_storage_only() -> None:
    """weak and storage_only are two types: equal bases do not make them equal."""
    assert weak(dace.float16) != storage_only(dace.float16)
    assert weak(dace.float16) is weak(dace.float16)
