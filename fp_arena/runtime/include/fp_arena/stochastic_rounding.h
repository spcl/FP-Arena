// Copyright 2024-2026 ETH Zurich and the FP-Arena authors. All rights reserved.
//
// Shared infrastructure for the FP-Arena stochastic-rounding (SR) types.
//
// Stochastic rounding rounds a higher-precision value ``x`` to one of the two
// adjacent representable values, with probability proportional to the distance
// to each. For example, if ``x = 7.2`` and the representable neighbours are
// ``7`` and ``8``, then ``x`` rounds to ``8`` with probability ``0.2`` and to
// ``7`` with probability ``0.8``. Over many operations this removes the
// systematic bias of round-to-nearest, which is the property of interest when
// prototyping reduced-precision pipelines.
//
// Everything here is header-only, ``__host__``/``__device__`` capable, and
// performs no heap allocation, so the SR value types stay trivially copyable
// drop-in replacements for ``float``/``double``.
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <type_traits>

#include "openmp_reductions.h"

#if defined(__CUDACC__) || defined(__HIPCC__)
#define FP_ARENA_HD __host__ __device__
#else
#define FP_ARENA_HD
#endif

// The device pass of either compiler. HIP does not define __CUDA_ARCH__.
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
#define FP_ARENA_DEVICE_CODE
#endif

// The error-free transforms below (TwoSum etc.) rely on strict IEEE-754
// rounding, which is incompatible with ``-ffast-math``. ``import fp_arena``
// builds the SDFGs that use these types without it, so the transforms are exact
// and need no ``volatile`` barriers.

namespace fp_arena {
namespace detail {

//==========================================================================
// Bit reinterpretation (defined behaviour, works on host and device).
//==========================================================================
FP_ARENA_HD inline uint64_t f64_to_bits(double x) {
    uint64_t b;
    std::memcpy(&b, &x, sizeof(b));
    return b;
}

FP_ARENA_HD inline double bits_to_f64(uint64_t b) {
    double x;
    std::memcpy(&x, &b, sizeof(x));
    return x;
}

FP_ARENA_HD inline double f64_abs(double x) {
    return bits_to_f64(f64_to_bits(x) & 0x7FFFFFFFFFFFFFFFull);
}

FP_ARENA_HD inline double fp_fma(double a, double b, double c) {
#if defined(FP_ARENA_DEVICE_CODE)
    return fma(a, b, c);
#else
    return std::fma(a, b, c);
#endif
}

//==========================================================================
// Random number generation.
//
// The RNG state lives outside the value types (thread-local on the host,
// derived from the device clock on the GPU), so the SR types themselves stay
// trivially copyable. Quality is "good enough to decorrelate roundings", not
// cryptographic.
//==========================================================================
FP_ARENA_HD inline uint64_t splitmix64(uint64_t x) {
    x += 0x9E3779B97F4A7C15ull;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    return x ^ (x >> 31);
}

#if !defined(FP_ARENA_DEVICE_CODE)
inline uint64_t& host_rng_state() {
    // Seeded once per thread from the (per-thread-unique) address of the state
    // itself, so different threads decorrelate without any shared mutable state.
    static thread_local uint64_t state = 0;
    static thread_local bool seeded = false;
    if (!seeded) {
        seeded = true;
        state = splitmix64(reinterpret_cast<uintptr_t>(&state) ^ 0xA0761D6478BD642Full);
    }
    return state;
}
#endif

FP_ARENA_HD inline uint64_t next_random_u64() {
#if defined(FP_ARENA_DEVICE_CODE)
    unsigned long long t = clock64();
    unsigned tid = (threadIdx.x + blockIdx.x * blockDim.x) +
                   (threadIdx.y + blockIdx.y * blockDim.y) * 4096u +
                   (threadIdx.z + blockIdx.z * blockDim.z) * 4096u * 4096u;
    return splitmix64(static_cast<uint64_t>(t) ^ (static_cast<uint64_t>(tid) + 1) * 0x9E3779B97F4A7C15ull);
#else
    uint64_t& state = host_rng_state();
    const uint64_t drawn = splitmix64(state);
    state += 0x9E3779B97F4A7C15ull;
    return drawn;
#endif
}

// Uniform double in [0, 1) from the top 53 random bits.
FP_ARENA_HD inline double random_unit_double() {
    return (next_random_u64() >> 11) * (1.0 / 9007199254740992.0);  // 2^-53
}

FP_ARENA_HD inline double pow2(int e) {
    return bits_to_f64(static_cast<uint64_t>(e + 1023) << 52);  // normal range only
}

// ``q`` in [0, 2^32) rounded up with the probability of its fraction, which is exact.
FP_ARENA_HD inline uint32_t stochastic_round_to_integer(double q) {
    const uint32_t m = static_cast<uint32_t>(q);
    const double frac = q - static_cast<double>(m);
    return m + (frac != 0.0 && random_unit_double() < frac ? 1u : 0u);
}

//==========================================================================
// fp32 stochastic rounding: round a double to float.
//
// A double keeps 52 mantissa bits, a float 23, so 29 low mantissa bits are
// dropped. Those 29 bits encode the exact position of ``x`` between its two
// neighbouring floats. Adding a uniform 29-bit random value and then
// truncating carries into the kept mantissa with probability equal to that
// fractional position -- i.e. exactly the SR probability. This is pure integer
// arithmetic, so it is immune to ``-ffast-math`` and runs identically on GPU.
//
// Below 2^-126 the float grid no longer shrinks with the binade: its spacing
// stays 2^-149, and the encoding of a subnormal is its multiple of 2^-149.
//==========================================================================
FP_ARENA_HD inline float stochastic_round_to_float(double x) {
    const uint64_t kExcessMask = 0x000000001FFFFFFFull;  // low 29 mantissa bits
    uint64_t bits = f64_to_bits(x);

    // Randomizing a NaN's discarded payload bits could erase its whole payload.
    const uint64_t magnitude = bits & 0x7FFFFFFFFFFFFFFFull;
    if (magnitude > 0x7FF0000000000000ull)
        return static_cast<float>(x);

    if (magnitude < 0x3810000000000000ull) {  // below 2^-126
        const uint32_t sign = static_cast<uint32_t>(bits >> 32) & 0x80000000u;
        const uint32_t encoding = sign | stochastic_round_to_integer(f64_abs(x) * pow2(149));
        float rounded;
        std::memcpy(&rounded, &encoding, sizeof(rounded));
        return rounded;
    }

    // Already representable as a float (also covers +/-inf): no rounding.
    if ((bits & kExcessMask) == 0)
        return static_cast<float>(x);

    bits += (next_random_u64() & kExcessMask);  // stochastic perturbation
    bits &= ~kExcessMask;                        // truncate to a float-representable double
    return static_cast<float>(bits_to_f64(bits));
}

//==========================================================================
// fp16 (IEEE binary16) stochastic rounding: round a double to half bits.
//
// The half grid spacing at |x| is ``ulp = 2^(e - 10)`` with ``e`` the binade
// of |x|, clamped at -14 so subnormals share the smallest normal spacing.
// ``|x| / ulp`` scales by a power of two (exact) and lies below 2^11, so its
// integer part ``m`` and fraction are exact; ``m`` rounds up with probability
// equal to the fraction. Integer and bit arithmetic only, host and device.
//==========================================================================
FP_ARENA_HD inline uint16_t stochastic_round_to_half_bits(double x) {
    uint64_t bits = f64_to_bits(x);
    uint16_t sign = static_cast<uint16_t>((bits >> 48) & 0x8000u);
    double ax = f64_abs(x);
    if (ax != ax)
        return 0x7E00;  // NaN
    if (ax >= 65536.0)
        return sign | 0x7C00u;  // beyond the largest binade: inf

    int e = static_cast<int>((f64_to_bits(ax) >> 52) & 0x7FF) - 1023;
    if (e < -14)
        e = -14;
    const uint32_t m = stochastic_round_to_integer(ax * pow2(10 - e));  // the product is exact and below 2^11
    // m in [0, 2048]: the binade's encoding plus m - 1024 covers subnormals,
    // normals and the carry into the next binade (or inf) alike.
    return sign | static_cast<uint16_t>(((e + 15) << 10) + static_cast<int>(m) - 1024);
}

// Exact binary16 -> double.
FP_ARENA_HD inline double half_bits_to_double(uint16_t h) {
    double sign = (h & 0x8000u) ? -1.0 : 1.0;
    int exp = (h >> 10) & 0x1F;
    int mant = h & 0x3FF;
    if (exp == 0)
        return sign * mant * pow2(-24);
    if (exp == 31)
        return mant ? bits_to_f64(0x7FF8000000000000ull) : sign * bits_to_f64(0x7FF0000000000000ull);
    return sign * (1024 + mant) * pow2(exp - 25);
}

//==========================================================================
// Deterministic binary16 conversion, round to nearest, ties to even.
//
// Pure integer bit manipulation on the IEEE-754 bit patterns (like the
// storage formats), so it is exact under ``-ffast-math`` and rounds a double
// to half exactly once: a native ``half(double)`` would round twice
// (double -> float -> half).
//==========================================================================
FP_ARENA_HD inline uint16_t round_to_half_bits(double x) {
    const uint64_t bits = f64_to_bits(x);
    const uint16_t sign = static_cast<uint16_t>((bits >> 48) & 0x8000u);
    const int exp = static_cast<int>((bits >> 52) & 0x7FF);
    const uint64_t mant = bits & ((uint64_t(1) << 52) - 1);
    if (exp == 0x7FF)
        return mant ? static_cast<uint16_t>(0x7E00) : static_cast<uint16_t>(sign | 0x7C00u);
    // value = significand * 2^(e - 52), e the binade of the leading bit.
    const int e = exp ? exp - 1023 : -1022;
    const uint64_t sig = exp ? (mant | (uint64_t(1) << 52)) : mant;
    if (e > 15)
        return static_cast<uint16_t>(sign | 0x7C00u);
    uint32_t mag;
    if (e >= -14) {
        // Normal half: 10 explicit mantissa bits, ulp 2^(e - 10).
        constexpr int shift = 42;
        uint64_t q = sig >> shift;
        const uint64_t rem = sig & ((uint64_t(1) << shift) - 1);
        const uint64_t halfway = uint64_t(1) << (shift - 1);
        if (rem > halfway || (rem == halfway && (q & 1u)))
            ++q;
        mag = static_cast<uint32_t>(((e + 15) << 10) + static_cast<int>(q) - 1024);
    } else {
        // Subnormal half: ulp 2^-24, so the result is round(sig * 2^(e - 28)).
        const int shift = 28 - e;
        const uint64_t q = shift >= 64 ? 0 : sig >> shift;
        const uint64_t rem = shift >= 64 ? sig : sig & ((uint64_t(1) << shift) - 1);
        const uint64_t halfway = shift >= 64 ? (uint64_t(1) << 63) : (uint64_t(1) << (shift - 1));
        const uint32_t up = rem > halfway || (rem == halfway && (q & 1u)) ? 1u : 0u;
        mag = static_cast<uint32_t>(q) + up;
    }
    return static_cast<uint16_t>(sign | mag);
}

// The value of *x* rounded to binary16 once, as a float (exact).
FP_ARENA_HD inline float round_to_half(double x) {
    return static_cast<float>(half_bits_to_double(round_to_half_bits(x)));
}

//==========================================================================
// fp64 stochastic rounding.
//
// There is no wider native type to round from, so the exact result of an
// operation is captured as an unevaluated sum ``hi + lo`` (``hi`` is the
// round-to-nearest result, ``lo`` the exact residual) via error-free
// transforms. We then round ``hi`` toward the neighbour on ``lo``'s side with
// probability ``|lo| / ulp``.
//==========================================================================

// Knuth's TwoSum: hi = fl(a + b), lo = exact rounding error.
FP_ARENA_HD inline void two_sum(double a, double b, double& hi, double& lo) {
    hi = a + b;
    double b_virtual = hi - a;
    double a_virtual = hi - b_virtual;
    double b_err = b - b_virtual;
    double a_err = a - a_virtual;
    lo = a_err + b_err;
}

// TwoProd via FMA: hi = fl(a * b), lo = exact rounding error.
FP_ARENA_HD inline void two_prod(double a, double b, double& hi, double& lo) {
    hi = a * b;
    lo = fp_fma(a, b, -hi);
}

// Next representable double from ``x`` toward +inf (toward_pos) or -inf.
FP_ARENA_HD inline double next_double(double x, bool toward_pos) {
    uint64_t b = f64_to_bits(x);
    bool negative = (b >> 63) != 0;
    if (x == 0.0)
        return toward_pos ? bits_to_f64(1ull) : bits_to_f64((1ull << 63) | 1ull);
    // Moving away from zero increases the magnitude bit pattern; toward zero decreases it.
    if (toward_pos == !negative)
        b += 1;
    else
        b -= 1;
    return bits_to_f64(b);
}

// Stochastically round the unevaluated sum ``hi + lo`` to a double. The
// transform that produced ``hi + lo`` is exact (error-free), and ``ulp`` is a
// power of two, so the probability compare below introduces no rounding either.
FP_ARENA_HD inline double stochastic_round_double(double hi, double lo) {
    if (lo == 0.0)
        return hi;  // exact

    double nxt = next_double(hi, lo > 0.0);
    double ulp = nxt - hi;  // signed gap, same sign as lo; exact (adjacent doubles)
    // Round to ``nxt`` with probability |lo| / |ulp| (in [0, 0.5]).
    if (random_unit_double() * f64_abs(ulp) < f64_abs(lo))
        return nxt;
    return hi;
}

// Convenience wrappers used by the value types.
FP_ARENA_HD inline double add_sr(double a, double b) {
    double hi, lo;
    two_sum(a, b, hi, lo);
    return stochastic_round_double(hi, lo);
}

FP_ARENA_HD inline double sub_sr(double a, double b) {
    double hi, lo;
    two_sum(a, -b, hi, lo);
    return stochastic_round_double(hi, lo);
}

FP_ARENA_HD inline double mul_sr(double a, double b) {
    double hi, lo;
    two_prod(a, b, hi, lo);
    return stochastic_round_double(hi, lo);
}

FP_ARENA_HD inline double div_sr(double a, double b) {
    double q = a / b;
    double r = fp_fma(-q, b, a);  // exact residual a - q*b
    return stochastic_round_double(q, r / b);
}

//==========================================================================
// The operators of every SR type.
//
// ``S`` converts to and from double, and hides ``add``, ``sub``, ``mul`` and
// ``div`` where double is too narrow to round from.
//==========================================================================
struct sr_type {};

template <class T>
inline constexpr bool is_sr = std::is_base_of_v<sr_type, T>;

// The other side of an operator of an SR type of ``Bytes``: any number. Of two SR types the wider one takes the
// operation.
template <std::size_t Bytes, class T>
using if_operand = std::enable_if_t<std::is_convertible_v<T, double> && !(is_sr<T> && sizeof(T) >= Bytes), int>;

template <class S, std::size_t Bytes>
struct sr_operators : sr_type {
    static FP_ARENA_HD S add(double l, double r) { return S(l + r); }
    static FP_ARENA_HD S sub(double l, double r) { return S(l - r); }
    static FP_ARENA_HD S mul(double l, double r) { return S(l * r); }
    static FP_ARENA_HD S div(double l, double r) { return S(l / r); }

#define FP_ARENA_SR_BINARY(R, op, value)                                                                              \
    friend FP_ARENA_HD R operator op(const S& l, const S& r) { return value; }                                        \
    template <class T, if_operand<Bytes, T> = 0>                                                                      \
    friend FP_ARENA_HD R operator op(const S& l, const T& r) { return value; }                                        \
    template <class T, if_operand<Bytes, T> = 0>                                                                      \
    friend FP_ARENA_HD R operator op(const T& l, const S& r) { return value; }

#define FP_ARENA_SR_ARITHMETIC(op, fn)                                                                                \
    FP_ARENA_SR_BINARY(S, op, S::fn(static_cast<double>(l), static_cast<double>(r)))                                  \
    template <class T, std::enable_if_t<std::is_convertible_v<T, double>, int> = 0>                                   \
    FP_ARENA_HD S& operator op##=(const T& r) {                                                                       \
        S& self = static_cast<S&>(*this);                                                                             \
        return self = S::fn(static_cast<double>(self), static_cast<double>(r));                                       \
    }

    FP_ARENA_SR_ARITHMETIC(+, add)
    FP_ARENA_SR_ARITHMETIC(-, sub)
    FP_ARENA_SR_ARITHMETIC(*, mul)
    FP_ARENA_SR_ARITHMETIC(/, div)
#undef FP_ARENA_SR_ARITHMETIC

#define FP_ARENA_SR_COMPARISON(op) FP_ARENA_SR_BINARY(bool, op, static_cast<double>(l) op static_cast<double>(r))
    FP_ARENA_SR_COMPARISON(==)
    FP_ARENA_SR_COMPARISON(!=)
    FP_ARENA_SR_COMPARISON(<)
    FP_ARENA_SR_COMPARISON(<=)
    FP_ARENA_SR_COMPARISON(>)
    FP_ARENA_SR_COMPARISON(>=)
#undef FP_ARENA_SR_COMPARISON
#undef FP_ARENA_SR_BINARY
};

// The widest SR type among ``Ts``, ``void`` if there is none.
template <class... Ts>
struct widest_sr {
    using type = void;
};
template <class T, class... Ts>
struct widest_sr<T, Ts...> {
    using rest = typename widest_sr<Ts...>::type;
    template <class U>
    static constexpr std::size_t width = sizeof(std::conditional_t<std::is_void_v<U>, char, U>);
    using type = std::conditional_t<is_sr<T> && (width<T> > width<rest>), T, rest>;
};

template <class... Ts>
using if_any_sr = std::enable_if_t<(is_sr<Ts> || ...), typename widest_sr<Ts...>::type>;

}  // namespace detail

// DaCe's min and max need one type for all operands. These compare the exact values and round the selected one.
// Min and Max are sympy's names.
#define FP_ARENA_SR_SELECT(name, Name, replaces)                                                                      \
    template <class A, class B, class... Ts, class R = detail::if_any_sr<A, B, Ts...>>                                \
    FP_ARENA_HD R name(const A& a, const B& b, const Ts&... rest) {                                                   \
        double selected = static_cast<double>(a);                                                                     \
        const double others[] = {static_cast<double>(b), static_cast<double>(rest)...};                               \
        for (const double other : others)                                                                             \
            if (other replaces selected)                                                                              \
                selected = other;                                                                                     \
        return R(selected);                                                                                           \
    }                                                                                                                 \
    template <class A, class B, class... Ts, class R = detail::if_any_sr<A, B, Ts...>>                                \
    FP_ARENA_HD R Name(const A& a, const B& b, const Ts&... rest) {                                                   \
        return fp_arena::name(a, b, rest...);                                                                         \
    }
FP_ARENA_SR_SELECT(min, Min, <)
FP_ARENA_SR_SELECT(max, Max, >)
#undef FP_ARENA_SR_SELECT

// DaCe has no floor and no fabs that take a class. The results of both are values of the type.
template <class S, std::enable_if_t<detail::is_sr<S>, int> = 0>
FP_ARENA_HD S floor(const S& x) { return S(std::floor(static_cast<double>(x))); }
template <class S, std::enable_if_t<detail::is_sr<S>, int> = 0>
FP_ARENA_HD S fabs(const S& x) { return S(std::fabs(static_cast<double>(x))); }

// The value of *x* rounded to binary16 once (round-to-nearest-even), as a float.
FP_ARENA_HD inline float round_to_half(double x) {
    return detail::round_to_half(x);
}

}  // namespace fp_arena

namespace dace {
namespace math {
using fp_arena::fabs;
using fp_arena::floor;
}  // namespace math
}  // namespace dace
