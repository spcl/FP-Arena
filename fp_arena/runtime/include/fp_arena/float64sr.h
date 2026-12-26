// Copyright 2024-2026 ETH Zurich and the FP-Arena authors. All rights reserved.
//
// ``fp_arena::float64sr`` -- a double-precision value that uses stochastic
// rounding for every arithmetic result. It stores a plain ``double`` and is a
// trivially-copyable, standard-layout drop-in replacement for ``double``.
//
// Because there is no wider native type, each operation captures its exact
// result as an unevaluated sum (``hi + lo``) using error-free transforms
// (TwoSum for +/-, FMA-based TwoProd for *, FMA residual for /), then rounds
// stochastically (see ``stochastic_rounding.h``). Construction from ``float``,
// ``int`` or ``double`` is exact.
#pragma once

#include "stochastic_rounding.h"

namespace fp_arena {

struct float64sr : detail::sr_operators<float64sr, 8> {
    double value;

    float64sr() = default;  // trivial: leaves the type trivially copyable

    FP_ARENA_HD float64sr(double v) : value(v) {}
    FP_ARENA_HD float64sr(float v) : value(static_cast<double>(v)) {}
    template <class I, std::enable_if_t<std::is_integral_v<I>, int> = 0>
    FP_ARENA_HD float64sr(I v) : value(static_cast<double>(v)) {}

    FP_ARENA_HD operator double() const { return value; }

    FP_ARENA_HD float64sr operator-() const { return float64sr(-value); }  // negation is exact

    static FP_ARENA_HD float64sr add(double l, double r) { return float64sr(detail::add_sr(l, r)); }
    static FP_ARENA_HD float64sr sub(double l, double r) { return float64sr(detail::sub_sr(l, r)); }
    static FP_ARENA_HD float64sr mul(double l, double r) { return float64sr(detail::mul_sr(l, r)); }
    static FP_ARENA_HD float64sr div(double l, double r) { return float64sr(detail::div_sr(l, r)); }
};

FP_ARENA_OPENMP_REDUCTIONS(float64sr)

static_assert(sizeof(float64sr) == sizeof(double), "float64sr must match double layout");

}  // namespace fp_arena
