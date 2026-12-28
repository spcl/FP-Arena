// Copyright 2024-2026 ETH Zurich and the FP-Arena authors. All rights reserved.
//
// ``fp_arena::float32sr`` is a ``float`` with stochastic rounding. It has the
// size and ABI of ``float`` and works on the GPU.
//
// Each operation runs in ``double`` and rounds stochastically to ``float``.
// Construction from ``float`` is exact. Construction from ``double`` rounds
// stochastically.
#pragma once

#include "stochastic_rounding.h"

namespace fp_arena {

struct float32sr : detail::sr_operators<float32sr, 4> {
    float value;

    float32sr() = default;  // trivial: leaves the type trivially copyable

    FP_ARENA_HD float32sr(float v) : value(v) {}  // exact
    FP_ARENA_HD float32sr(double v) : value(detail::stochastic_round_to_float(v)) {}
    template <class I, std::enable_if_t<std::is_integral_v<I>, int> = 0>
    FP_ARENA_HD float32sr(I v) : float32sr(static_cast<double>(v)) {}

    FP_ARENA_HD operator float() const { return value; }

    FP_ARENA_HD float32sr operator-() const { return float32sr(-value); }  // negation is exact
};

FP_ARENA_OPENMP_REDUCTIONS(float32sr)

static_assert(sizeof(float32sr) == sizeof(float), "float32sr must match float layout");

}  // namespace fp_arena
