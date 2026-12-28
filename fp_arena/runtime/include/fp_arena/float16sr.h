// Copyright 2026 ETH Zurich and the FP-Arena authors. All rights reserved.
//
// ``fp_arena::float16sr`` is an IEEE half with stochastic rounding. It has the
// size and layout of ``numpy.float16`` and works on the GPU.
//
// Each operation runs in ``double`` and rounds stochastically to half.
// Construction from a wider type or an integer rounds stochastically.
#pragma once

#include "stochastic_rounding.h"

namespace fp_arena {

struct float16sr : detail::sr_operators<float16sr, 2> {
    uint16_t bits;

    float16sr() = default;  // trivial: leaves the type trivially copyable

    FP_ARENA_HD float16sr(double v) : bits(detail::stochastic_round_to_half_bits(v)) {}
    FP_ARENA_HD float16sr(float v) : float16sr(static_cast<double>(v)) {}
    template <class I, std::enable_if_t<std::is_integral_v<I>, int> = 0>
    FP_ARENA_HD float16sr(I v) : float16sr(static_cast<double>(v)) {}

    // Exact: every half is a float.
    FP_ARENA_HD operator float() const { return static_cast<float>(detail::half_bits_to_double(bits)); }

    static FP_ARENA_HD float16sr from_bits(uint16_t b) {
        float16sr r;
        r.bits = b;
        return r;
    }

    FP_ARENA_HD float16sr operator-() const { return from_bits(bits ^ 0x8000u); }  // negation is exact
};

FP_ARENA_OPENMP_REDUCTIONS(float16sr)

static_assert(sizeof(float16sr) == 2, "float16sr must match the 2-byte half layout");

}  // namespace fp_arena
