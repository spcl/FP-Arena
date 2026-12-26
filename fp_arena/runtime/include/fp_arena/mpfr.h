// Copyright 2024-2026 ETH Zurich and the FP-Arena authors. All rights reserved.
//
// ``dace::mpfr<P>``: a value with ``P`` significand bits, and its math functions, over libmpfr.
#pragma once

#include <mpfr.h>

#include <iostream>
#include <type_traits>

#include "openmp_reductions.h"

namespace dace {

// Exponent width of an IEEE format (0 = unlimited), for all values and threads.
// Set it before any computation.
inline unsigned int mpfr_exponent_bits = 0;

inline void set_mpfr_exponent_bits(unsigned int bits) {
  mpfr_exponent_bits = bits;
}

template <unsigned int Precision> class mpfr {
private:
  mpfr_t val;

  // Every type with a value in double. A wider mpfr has none: its conversion is explicit.
  template <class T>
  using if_number = std::enable_if_t<std::is_convertible_v<T, double>, int>;

public:
  // Rounds the result of an operation, whose ternary value is t, into the IEEE
  // range with subnormals. MPFR significands lie in [1/2, 1), so its exponents
  // are one above IEEE's. MPFR keeps the range per thread, and its lower end
  // depends on the precision, so it holds only in here.
  void clamp_exp(int t) {
    if (mpfr_exponent_bits > 0) {
      const mpfr_exp_t emin = mpfr_get_emin(), emax = mpfr_get_emax();
      const mpfr_exp_t largest = mpfr_exp_t(1) << (mpfr_exponent_bits - 1);
      mpfr_set_emax(largest);
      mpfr_set_emin(4 - largest - mpfr_exp_t(Precision));
      t = mpfr_check_range(val, t, MPFR_RNDN);
      mpfr_subnormalize(val, t, MPFR_RNDN);
      mpfr_set_emin(emin);
      mpfr_set_emax(emax);
    }
  }

  // Constructors
  mpfr() { mpfr_init2(val, Precision); }

  template <class T, if_number<T> = 0> mpfr(T v) {
    mpfr_init2(val, Precision);
    *this = v;
  }

  // From another precision: explicit, or mixed operators would be ambiguous.
  template <unsigned int Q> explicit mpfr(const mpfr<Q> &other) {
    mpfr_init2(val, Precision);
    *this = other;
  }

  // Copy Constructor
  mpfr(const mpfr &other) {
    mpfr_init2(val, Precision);
    mpfr_set(val, other.val, MPFR_RNDN);
  }

  // Move Constructor
  mpfr(mpfr &&other) noexcept {
    mpfr_init2(val, Precision);
    mpfr_swap(val, other.val);
  }

  // Destructor
  ~mpfr() { mpfr_clear(val); }

  // Copy Assignment
  mpfr &operator=(const mpfr &other) {
    if (this != &other) {
      mpfr_set(val, other.val, MPFR_RNDN);
    }
    return *this;
  }

  // Move Assignment
  mpfr &operator=(mpfr &&other) noexcept {
    if (this != &other) {
      mpfr_swap(val, other.val);
    }
    return *this;
  }

  // Assign from basic types and other precisions, rounding once
  template <class T, if_number<T> = 0> mpfr &operator=(T v) {
    if constexpr (!std::is_integral_v<T>)
      clamp_exp(mpfr_set_d(val, static_cast<double>(v), MPFR_RNDN));
    else if constexpr (std::is_signed_v<T>)
      clamp_exp(mpfr_set_si(val, v, MPFR_RNDN));
    else
      clamp_exp(mpfr_set_ui(val, v, MPFR_RNDN));
    return *this;
  }

  template <unsigned int Q> mpfr &operator=(const mpfr<Q> &other) {
    clamp_exp(mpfr_set(val, other.raw(), MPFR_RNDN));
    return *this;
  }

  // Conversions. To an integer they truncate and NaN is true, as in C.
  template <class T, std::enable_if_t<std::is_arithmetic_v<T>, int> = 0>
  explicit operator T() const {
    if constexpr (std::is_same_v<T, bool>)
      return !mpfr_zero_p(val);
    else if constexpr (std::is_same_v<T, float>)
      return mpfr_get_flt(val, MPFR_RNDN);
    else if constexpr (std::is_floating_point_v<T>)
      return mpfr_get_d(val, MPFR_RNDN);
    else if constexpr (std::is_signed_v<T>)
      return static_cast<T>(mpfr_get_si(val, MPFR_RNDZ));
    else
      return static_cast<T>(mpfr_get_ui(val, MPFR_RNDZ));
  }

  // Arithmetic Operators
  friend mpfr operator+(const mpfr &lhs, const mpfr &rhs) {
    mpfr result;
    result.clamp_exp(mpfr_add(result.val, lhs.val, rhs.val, MPFR_RNDN));
    return result;
  }

  friend mpfr operator-(const mpfr &lhs, const mpfr &rhs) {
    mpfr result;
    result.clamp_exp(mpfr_sub(result.val, lhs.val, rhs.val, MPFR_RNDN));
    return result;
  }

  friend mpfr operator*(const mpfr &lhs, const mpfr &rhs) {
    mpfr result;
    result.clamp_exp(mpfr_mul(result.val, lhs.val, rhs.val, MPFR_RNDN));
    return result;
  }

  friend mpfr operator/(const mpfr &lhs, const mpfr &rhs) {
    mpfr result;
    result.clamp_exp(mpfr_div(result.val, lhs.val, rhs.val, MPFR_RNDN));
    return result;
  }

  // Unary minus
  mpfr operator-() const {
    mpfr result;
    result.clamp_exp(mpfr_neg(result.val, this->val, MPFR_RNDN));
    return result;
  }

  // Compound assignments
  mpfr &operator+=(const mpfr &other) {
    clamp_exp(mpfr_add(val, val, other.val, MPFR_RNDN));
    return *this;
  }

  mpfr &operator-=(const mpfr &other) {
    clamp_exp(mpfr_sub(val, val, other.val, MPFR_RNDN));
    return *this;
  }

  mpfr &operator*=(const mpfr &other) {
    clamp_exp(mpfr_mul(val, val, other.val, MPFR_RNDN));
    return *this;
  }

  mpfr &operator/=(const mpfr &other) {
    clamp_exp(mpfr_div(val, val, other.val, MPFR_RNDN));
    return *this;
  }

  // Comparison Operators. NaN is unequal to everything, itself included.
#define FP_ARENA_MPFR_COMPARISON(op, holds)                                    \
  friend bool operator op(const mpfr &lhs, const mpfr &rhs) {                  \
    return holds(lhs.val, rhs.val);                                            \
  }

  FP_ARENA_MPFR_COMPARISON(==, mpfr_equal_p)
  FP_ARENA_MPFR_COMPARISON(!=, !mpfr_equal_p)
  FP_ARENA_MPFR_COMPARISON(<, mpfr_less_p)
  FP_ARENA_MPFR_COMPARISON(>, mpfr_greater_p)
  FP_ARENA_MPFR_COMPARISON(<=, mpfr_lessequal_p)
  FP_ARENA_MPFR_COMPARISON(>=, mpfr_greaterequal_p)
#undef FP_ARENA_MPFR_COMPARISON

  // Raw MPFR handle, for the math functions below.
  mpfr_ptr raw() { return val; }
  mpfr_srcptr raw() const { return val; }

  // IO Stream
  friend std::ostream &operator<<(std::ostream &os, const mpfr &m) {
    char *str = nullptr;
    mpfr_asprintf(&str, "%.*RNg", (int)(Precision * 0.30103) + 2, m.val);
    if (str) {
      os << str;
      mpfr_free_str(str);
    }
    return os;
  }
};

// Math functions, both for generated code that names dace::math and for plain ``sin(a)``, which
// argument-dependent lookup finds in this namespace.
// C's lgamma leaves the sign of gamma out.
inline int lgamma_value(mpfr_ptr r, mpfr_srcptr a, mpfr_rnd_t rounding) {
  int sign;
  return mpfr_lgamma(r, &sign, a, rounding);
}

#define FP_ARENA_MPFR_UNARY(NAME, MPFR_FN)                                     \
  template <unsigned int P> inline mpfr<P> NAME(const mpfr<P> &a) {            \
    mpfr<P> r;                                                                 \
    r.clamp_exp(MPFR_FN(r.raw(), a.raw(), MPFR_RNDN));                         \
    return r;                                                                  \
  }                                                                            \
  namespace math {                                                             \
  using dace::NAME;                                                            \
  }

FP_ARENA_MPFR_UNARY(exp, mpfr_exp)
FP_ARENA_MPFR_UNARY(exp2, mpfr_exp2)
FP_ARENA_MPFR_UNARY(expm1, mpfr_expm1)
FP_ARENA_MPFR_UNARY(log, mpfr_log)
FP_ARENA_MPFR_UNARY(log2, mpfr_log2)
FP_ARENA_MPFR_UNARY(log10, mpfr_log10)
FP_ARENA_MPFR_UNARY(log1p, mpfr_log1p)
FP_ARENA_MPFR_UNARY(sqrt, mpfr_sqrt)
FP_ARENA_MPFR_UNARY(cbrt, mpfr_cbrt)
FP_ARENA_MPFR_UNARY(sin, mpfr_sin)
FP_ARENA_MPFR_UNARY(cos, mpfr_cos)
FP_ARENA_MPFR_UNARY(tan, mpfr_tan)
FP_ARENA_MPFR_UNARY(asin, mpfr_asin)
FP_ARENA_MPFR_UNARY(acos, mpfr_acos)
FP_ARENA_MPFR_UNARY(atan, mpfr_atan)
FP_ARENA_MPFR_UNARY(sinh, mpfr_sinh)
FP_ARENA_MPFR_UNARY(cosh, mpfr_cosh)
FP_ARENA_MPFR_UNARY(tanh, mpfr_tanh)
FP_ARENA_MPFR_UNARY(asinh, mpfr_asinh)
FP_ARENA_MPFR_UNARY(acosh, mpfr_acosh)
FP_ARENA_MPFR_UNARY(atanh, mpfr_atanh)
FP_ARENA_MPFR_UNARY(erf, mpfr_erf)
FP_ARENA_MPFR_UNARY(erfc, mpfr_erfc)
FP_ARENA_MPFR_UNARY(tgamma, mpfr_gamma)
FP_ARENA_MPFR_UNARY(lgamma, lgamma_value)
FP_ARENA_MPFR_UNARY(floor, mpfr_rint_floor)
FP_ARENA_MPFR_UNARY(ceil, mpfr_rint_ceil)
FP_ARENA_MPFR_UNARY(trunc, mpfr_rint_trunc)
FP_ARENA_MPFR_UNARY(round, mpfr_rint_round)
FP_ARENA_MPFR_UNARY(nearbyint, mpfr_rint)
FP_ARENA_MPFR_UNARY(abs, mpfr_abs)
FP_ARENA_MPFR_UNARY(fabs, mpfr_abs)

#undef FP_ARENA_MPFR_UNARY

#define FP_ARENA_MPFR_BINARY(NAME, MPFR_FN)                                    \
  template <unsigned int P>                                                    \
  inline mpfr<P> NAME(const mpfr<P> &a, const mpfr<P> &b) {                    \
    mpfr<P> r;                                                                 \
    r.clamp_exp(MPFR_FN(r.raw(), a.raw(), b.raw(), MPFR_RNDN));                \
    return r;                                                                  \
  }                                                                            \
  namespace math {                                                             \
  using dace::NAME;                                                            \
  }

FP_ARENA_MPFR_BINARY(pow, mpfr_pow)
FP_ARENA_MPFR_BINARY(atan2, mpfr_atan2)
FP_ARENA_MPFR_BINARY(fmod, mpfr_fmod)
FP_ARENA_MPFR_BINARY(hypot, mpfr_hypot)

#undef FP_ARENA_MPFR_BINARY

template <unsigned int P> inline mpfr<P> pow(const mpfr<P> &a, const double &b) {
  return pow(a, mpfr<P>(b));
}

template <unsigned int P> inline mpfr<P> pow(const double &a, const mpfr<P> &b) {
  return pow(mpfr<P>(a), b);
}

template <unsigned int P> inline mpfr<P> pow(const mpfr<P> &a, const int &b) {
  mpfr<P> r;
  r.clamp_exp(mpfr_pow_si(r.raw(), a.raw(), b, MPFR_RNDN));
  return r;
}

namespace math {

using dace::pow;

template <unsigned int P>
inline mpfr<P> min(const mpfr<P> &a, const mpfr<P> &b) {
  return b < a ? b : a;
}
template <unsigned int P> inline mpfr<P> min(const mpfr<P> &a, const double &b) {
  return min(a, mpfr<P>(b));
}
template <unsigned int P> inline mpfr<P> min(const double &a, const mpfr<P> &b) {
  return min(mpfr<P>(a), b);
}
template <unsigned int P>
inline mpfr<P> max(const mpfr<P> &a, const mpfr<P> &b) {
  return a < b ? b : a;
}
template <unsigned int P> inline mpfr<P> max(const mpfr<P> &a, const double &b) {
  return max(a, mpfr<P>(b));
}
template <unsigned int P> inline mpfr<P> max(const double &a, const mpfr<P> &b) {
  return max(mpfr<P>(a), b);
}

} // namespace math

template <unsigned int P> inline bool isnan(const mpfr<P> &a) {
  return mpfr_nan_p(a.raw());
}
template <unsigned int P> inline bool isinf(const mpfr<P> &a) {
  return mpfr_inf_p(a.raw());
}
template <unsigned int P> inline bool isfinite(const mpfr<P> &a) {
  return mpfr_number_p(a.raw());
}

} // namespace dace

// A pragma cannot name a template, so extensions.py writes one line per precision an SDFG uses.
#define FP_ARENA_MPFR_REDUCTIONS(P)                                            \
  namespace dace {                                                             \
  FP_ARENA_OPENMP_REDUCTIONS(mpfr<P>)                                          \
  }

template <unsigned int P>
inline dace::mpfr<P> Min(const dace::mpfr<P> &a, const dace::mpfr<P> &b) {
  return dace::math::min(a, b);
}
template <unsigned int P>
inline dace::mpfr<P> Min(const dace::mpfr<P> &a, const double &b) {
  return dace::math::min(a, b);
}
template <unsigned int P>
inline dace::mpfr<P> Min(const double &a, const dace::mpfr<P> &b) {
  return dace::math::min(a, b);
}
template <unsigned int P>
inline dace::mpfr<P> Max(const dace::mpfr<P> &a, const dace::mpfr<P> &b) {
  return dace::math::max(a, b);
}
template <unsigned int P>
inline dace::mpfr<P> Max(const dace::mpfr<P> &a, const double &b) {
  return dace::math::max(a, b);
}
template <unsigned int P>
inline dace::mpfr<P> Max(const double &a, const dace::mpfr<P> &b) {
  return dace::math::max(a, b);
}
