// Copyright 2026 ETH Zurich and the FP-Arena authors. All rights reserved.
//
// ``fp_arena::float16sr`` -- a half-precision (IEEE binary16) value that uses
// stochastic rounding for every arithmetic result. It stores the 16 half bits
// and is a trivially-copyable, standard-layout drop-in for a 2-byte half (same
// size and layout as ``numpy.float16``, usable on the GPU).
//
// Each binary operation is evaluated in ``double`` (exact for +, -, * on half
// operands; faithfully rounded for /), then stochastically rounded to half.
// Construction from ``float``/``double``/integers rounds stochastically.
#pragma once

#include "stochastic_rounding.h"

namespace fp_arena {

struct float16sr {
    uint16_t bits;

    float16sr() = default;  // trivial: leaves the type trivially copyable

    FP_ARENA_HD float16sr(double v) : bits(detail::stochastic_round_to_half_bits(v)) {}
    FP_ARENA_HD float16sr(float v) : bits(detail::stochastic_round_to_half_bits(static_cast<double>(v))) {}
    FP_ARENA_HD float16sr(int v) : bits(detail::stochastic_round_to_half_bits(static_cast<double>(v))) {}
    FP_ARENA_HD float16sr(long long v) : bits(detail::stochastic_round_to_half_bits(static_cast<double>(v))) {}

    // Exact: every half is a float.
    FP_ARENA_HD operator float() const { return static_cast<float>(detail::half_bits_to_double(bits)); }

    FP_ARENA_HD double to_double() const { return detail::half_bits_to_double(bits); }

    static FP_ARENA_HD float16sr from_bits(uint16_t b) {
        float16sr r;
        r.bits = b;
        return r;
    }

    FP_ARENA_HD float16sr operator-() const { return from_bits(bits ^ 0x8000u); }  // negation is exact

// op between two SR values, and mixed with float/double/int, always rounding
// the (double-precision) result stochastically to half.
#define FP_ARENA_F16_BINOP(op)                                                                                  \
    FP_ARENA_HD float16sr operator op(const float16sr& o) const { return float16sr(to_double() op o.to_double()); } \
    FP_ARENA_HD float16sr operator op(double o) const { return float16sr(to_double() op o); }                  \
    FP_ARENA_HD float16sr operator op(float o) const { return float16sr(to_double() op static_cast<double>(o)); } \
    FP_ARENA_HD float16sr operator op(int o) const { return float16sr(to_double() op static_cast<double>(o)); } \
    friend FP_ARENA_HD float16sr operator op(double l, const float16sr& r) { return float16sr(l op r.to_double()); } \
    friend FP_ARENA_HD float16sr operator op(float l, const float16sr& r) {                                   \
        return float16sr(static_cast<double>(l) op r.to_double());                                             \
    }                                                                                                          \
    friend FP_ARENA_HD float16sr operator op(int l, const float16sr& r) {                                     \
        return float16sr(static_cast<double>(l) op r.to_double());                                             \
    }

    FP_ARENA_F16_BINOP(+)
    FP_ARENA_F16_BINOP(-)
    FP_ARENA_F16_BINOP(*)
    FP_ARENA_F16_BINOP(/)
#undef FP_ARENA_F16_BINOP

#define FP_ARENA_F16_COMPOUND(op, base)                                                                        \
    FP_ARENA_HD float16sr& operator op(const float16sr& o) {                                                   \
        bits = detail::stochastic_round_to_half_bits(to_double() base o.to_double());                          \
        return *this;                                                                                          \
    }                                                                                                          \
    FP_ARENA_HD float16sr& operator op(double o) {                                                             \
        bits = detail::stochastic_round_to_half_bits(to_double() base o);                                      \
        return *this;                                                                                          \
    }

    FP_ARENA_F16_COMPOUND(+=, +)
    FP_ARENA_F16_COMPOUND(-=, -)
    FP_ARENA_F16_COMPOUND(*=, *)
    FP_ARENA_F16_COMPOUND(/=, /)
#undef FP_ARENA_F16_COMPOUND

#define FP_ARENA_F16_CMP(op)                                                                                   \
    FP_ARENA_HD bool operator op(const float16sr& o) const { return to_double() op o.to_double(); }            \
    FP_ARENA_HD bool operator op(float o) const { return to_double() op static_cast<double>(o); }              \
    FP_ARENA_HD bool operator op(double o) const { return to_double() op o; }

    FP_ARENA_F16_CMP(==)
    FP_ARENA_F16_CMP(!=)
    FP_ARENA_F16_CMP(<)
    FP_ARENA_F16_CMP(<=)
    FP_ARENA_F16_CMP(>)
    FP_ARENA_F16_CMP(>=)
#undef FP_ARENA_F16_CMP
};

static_assert(sizeof(float16sr) == 2, "float16sr must match the 2-byte half layout");

}  // namespace fp_arena
