// Copyright 2026 ETH Zurich and the FP-Arena authors. All rights reserved.
//
// ``fp_arena::storage_float<E, M, Signed>`` -- a floating-point *storage* format
// with ``E`` exponent bits, ``M`` mantissa bits and an optional sign bit, held in
// the smallest unsigned integer that fits (``uint8/16/32/64_t``).
//
// The type is for storage only: it has no arithmetic or comparison operators,
// and converting it to ``float``/``double`` is explicit. A value is decoded to a
// native type before it takes part in any computation, and encoded again when
// stored; using a storage float as a number without the cast is a compile error.
//
// Format (v1): bias ``2^(E-1) - 1``; an exponent field of 0 encodes +-0; every
// other exponent field, the all-ones one included, is an ordinary binade
// ``+-(1 + m / 2^M) * 2^(f - bias)``. There are no subnormals, infinities or NaNs.
//
// Encoding rounds to nearest, ties to even, with one rounding from the source
// value:
//   * ``|x| > max`` (also +-inf and NaN, which are not representable) -> +-max;
//   * ``|x| < min_normal`` -> the nearer of 0 and min_normal (a tie goes to 0);
//   * without a sign bit, negative values encode as 0.
// It uses integer arithmetic on the IEEE bit pattern only (positive IEEE floats
// order like their bits), so it is exact under ``-ffast-math`` as well.
//
// Decoding is exact into ``compute_type``: ``float`` when every value of the
// format is a normal float, ``double`` otherwise.
#pragma once

#include <cstdint>
#include <cstring>
#include <limits>
#include <type_traits>

#ifndef FP_ARENA_HD
#if defined(__CUDACC__) || defined(__HIPCC__)
#define FP_ARENA_HD __host__ __device__
#else
#define FP_ARENA_HD
#endif
#endif

namespace fp_arena {
namespace detail {

// The smallest unsigned integer of at least ``Bits`` bits.
template <int Bits>
using uint_for_bits = std::conditional_t<
    (Bits <= 8), uint8_t,
    std::conditional_t<(Bits <= 16), uint16_t, std::conditional_t<(Bits <= 32), uint32_t, uint64_t>>>;

// Layout of the IEEE source/destination types.
template <class F>
struct ieee_layout;

template <>
struct ieee_layout<float> {
    using bits_type = uint32_t;
    static constexpr int mantissa_bits = 23;
    static constexpr int bias = 127;
    static constexpr int min_exponent = -126;  // of a normal number
    static constexpr int max_exponent = 127;
};

template <>
struct ieee_layout<double> {
    using bits_type = uint64_t;
    static constexpr int mantissa_bits = 52;
    static constexpr int bias = 1023;
    static constexpr int min_exponent = -1022;
    static constexpr int max_exponent = 1023;
};

template <class F>
FP_ARENA_HD inline typename ieee_layout<F>::bits_type ieee_to_bits(F x) {
    typename ieee_layout<F>::bits_type b;
    std::memcpy(&b, &x, sizeof(b));
    return b;
}

template <class F>
FP_ARENA_HD inline F ieee_from_bits(typename ieee_layout<F>::bits_type b) {
    F x;
    std::memcpy(&x, &b, sizeof(x));
    return x;
}

// Whether every value of the (E, M) format is a normal number of ``F``.
template <class F, int E, int M>
constexpr bool format_fits_in() {
    constexpr int bias = (1 << (E - 1)) - 1;
    return M <= ieee_layout<F>::mantissa_bits && 1 - bias >= ieee_layout<F>::min_exponent &&
           ((1 << E) - 1) - bias <= ieee_layout<F>::max_exponent;
}

struct from_bits_tag {};

}  // namespace detail

template <int E, int M, bool Signed = true>
struct storage_float {
    static_assert(E >= 1 && E <= 10, "storage_float: 1 <= E <= 10 (E = 11 without inf/NaN exceeds double)");
    static_assert(M >= 0 && M <= 52, "storage_float: 0 <= M <= 52");

    static constexpr int exponent_bits = E;
    static constexpr int mantissa_bits = M;
    static constexpr bool is_signed = Signed;
    static constexpr int total_bits = E + M + (Signed ? 1 : 0);
    static constexpr int bias = (1 << (E - 1)) - 1;
    static constexpr int min_exponent = 1 - bias;               // of min_normal
    static constexpr int max_exponent = ((1 << E) - 1) - bias;  // of max

    using storage_type = detail::uint_for_bits<total_bits>;
    using compute_type = std::conditional_t<detail::format_fits_in<float, E, M>(), float, double>;

    static constexpr storage_type sign_mask = Signed ? storage_type(uint64_t(1) << (E + M)) : storage_type(0);
    static constexpr storage_type mantissa_mask = storage_type((uint64_t(1) << M) - 1);
    static constexpr storage_type magnitude_mask = storage_type((uint64_t(1) << (E + M)) - 1);
    static constexpr storage_type max_bits = magnitude_mask;                  // all-ones exponent and mantissa
    static constexpr storage_type min_normal_bits = storage_type(uint64_t(1) << M);

    storage_type bits;

    storage_float() = default;  // trivial: leaves the type trivially copyable

    // Encode (implicit, so stores and literals convert).
    FP_ARENA_HD storage_float(double v) : bits(encode<double>(v)) {}
    FP_ARENA_HD storage_float(float v) : bits(encode_float(v)) {}
    template <class I, std::enable_if_t<std::is_integral<I>::value, int> = 0>
    FP_ARENA_HD storage_float(I v) : bits(encode<double>(static_cast<double>(v))) {}

    // Decode (explicit: a storage float never converts into a computation by itself).
    FP_ARENA_HD explicit operator double() const { return decode<double>(bits); }
    FP_ARENA_HD explicit operator float() const {
        if constexpr (std::is_same<compute_type, float>::value) {
            return decode<float>(bits);
        } else {
            return static_cast<float>(decode<double>(bits));
        }
    }

    FP_ARENA_HD double to_double() const { return decode<double>(bits); }
    FP_ARENA_HD compute_type to_compute() const { return decode<compute_type>(bits); }

    static FP_ARENA_HD constexpr storage_float from_bits(storage_type b) {
        return storage_float(detail::from_bits_tag{}, b);
    }

    // Round ``x`` (a float or double) to the storage bits of this format.
    template <class F>
    static FP_ARENA_HD storage_type encode(F x) {
        using L = detail::ieee_layout<F>;
        using U = typename L::bits_type;
        static_assert(detail::format_fits_in<F, E, M>(), "storage_float: format does not fit the source type");
        constexpr int width = 8 * sizeof(U);
        constexpr int shift = L::mantissa_bits - M;
        constexpr U max_src = (U(max_exponent + L::bias) << L::mantissa_bits) | (U(mantissa_mask) << shift);
        constexpr U min_normal_src = U(min_exponent + L::bias) << L::mantissa_bits;
        // 2^(min_exponent - 1): a normal of F, or its largest-binade subnormal.
        constexpr int half_field = min_exponent - 1 + L::bias;
        constexpr U half_min_src = half_field >= 1 ? (U(half_field) << L::mantissa_bits)
                                                   : (U(1) << (L::mantissa_bits - 1 + half_field));
        constexpr U rebias = U(L::bias - bias) << L::mantissa_bits;

        const U b = detail::ieee_to_bits<F>(x);
        const bool negative = (b >> (width - 1)) != 0;
        const U a = b & ~(U(1) << (width - 1));
        if (!Signed && negative) return storage_type(0);

        U magnitude;
        if (a > max_src) {
            magnitude = U(max_bits);
        } else if (a < min_normal_src) {
            magnitude = a > half_min_src ? U(min_normal_bits) : U(0);
        } else {
            const U r = a - rebias;
            if constexpr (shift > 0) {
                U q = r >> shift;
                const U rem = r & ((U(1) << shift) - 1);
                constexpr U half = U(1) << (shift - 1);
                q += (rem > half || (rem == half && (q & 1))) ? 1 : 0;  // the carry rolls into the exponent
                magnitude = q;
            } else {
                magnitude = r;
            }
        }
        return storage_type(magnitude) | (negative ? sign_mask : storage_type(0));
    }

    // The exact value of storage bits ``s`` as a float or double.
    template <class F>
    static FP_ARENA_HD F decode(storage_type s) {
        using L = detail::ieee_layout<F>;
        using U = typename L::bits_type;
        static_assert(detail::format_fits_in<F, E, M>(), "storage_float: format does not fit the target type");
        constexpr int width = 8 * sizeof(U);
        const U sign = (Signed && (s & sign_mask)) ? (U(1) << (width - 1)) : U(0);
        const int field = int((s & magnitude_mask) >> M);
        if (field == 0) return detail::ieee_from_bits<F>(sign);
        const U out = (U(field - bias + L::bias) << L::mantissa_bits) |
                      (U(s & mantissa_mask) << (L::mantissa_bits - M));
        return detail::ieee_from_bits<F>(sign | out);
    }

   private:
    FP_ARENA_HD constexpr storage_float(detail::from_bits_tag, storage_type b) : bits(b) {}

    static FP_ARENA_HD storage_type encode_float(float v) {
        if constexpr (std::is_same<compute_type, float>::value) {
            return encode<float>(v);
        } else {
            return encode<double>(static_cast<double>(v));  // exact widening, so still one rounding
        }
    }
};

}  // namespace fp_arena

namespace std {
template <int E, int M, bool Signed>
class numeric_limits<fp_arena::storage_float<E, M, Signed>> {
    using T = fp_arena::storage_float<E, M, Signed>;

   public:
    static constexpr bool is_specialized = true;
    static constexpr bool is_signed = Signed;
    static constexpr bool is_integer = false;
    static constexpr bool is_exact = false;
    static constexpr bool has_infinity = false;
    static constexpr bool has_quiet_NaN = false;
    static constexpr bool has_signaling_NaN = false;
    static constexpr int digits = M + 1;
    static constexpr int radix = 2;
    static constexpr int min_exponent = T::min_exponent + 1;  // C++ convention: 2^(min_exponent-1) is min()
    static constexpr int max_exponent = T::max_exponent + 1;
    static constexpr T min() noexcept { return T::from_bits(T::min_normal_bits); }
    static constexpr T max() noexcept { return T::from_bits(T::max_bits); }
    static constexpr T lowest() noexcept { return Signed ? T::from_bits(T::sign_mask | T::max_bits) : T::from_bits(0); }
};
}  // namespace std
