// Copyright 2026 ETH Zurich and the FP-Arena authors. All rights reserved.
//
// The scalar codec of blocked floating-point storage. A tile stores signed
// integer normalized values and exactly one native FP32/FP64 scale. Encoding is
// round-to-nearest, ties-to-even and checked: it never wraps or saturates.
#ifndef FP_ARENA_BLOCKED_FLOAT_H
#define FP_ARENA_BLOCKED_FLOAT_H

#include <algorithm> // std::max in the generated tile stores
#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <type_traits>

#ifndef FP_ARENA_HD
#if defined(__CUDACC__) || defined(__HIPCC__)
#define FP_ARENA_HD __host__ __device__
#else
#define FP_ARENA_HD
#endif
#endif

namespace fp_arena::blocked {

enum class scale_policy : std::uint8_t { linear, power_of_two };

enum class status : std::uint8_t {
  ok = 0,
  out_of_range = 1,
  non_finite = 2,
  invalid_scale = 3,
};

template <class T>
concept ieee_compute = (std::same_as<std::remove_cv_t<T>, float> || std::same_as<std::remove_cv_t<T>, double>) &&
                       std::numeric_limits<std::remove_cv_t<T>>::is_iec559;

template <class D>
concept signed_storage = std::integral<std::remove_cv_t<D>> && std::signed_integral<std::remove_cv_t<D>> &&
                         !std::same_as<std::remove_cv_t<D>, bool>;

template <ieee_compute T> struct scale_result {
  T value;
  status code;
};

template <ieee_compute C, signed_storage D, ieee_compute T> struct encode_result {
  D value;
  status code;
};

namespace detail {
template <class> inline constexpr bool dependent_false = false;

// Avoid host-only numeric_limits accessors in device-callable codecs.
template <signed_storage D>
inline constexpr D integer_max = static_cast<D>(static_cast<std::make_unsigned_t<D>>(~std::make_unsigned_t<D>{0}) >> 1);
} // namespace detail

// Round without depending on the ambient floating-point rounding mode.
template <ieee_compute C> FP_ARENA_HD inline auto round_ties_even(C value) -> C {
  const C lower = std::floor(value);
  const C fraction = value - lower;
  constexpr C half = C(1) / C(2);
  if (fraction < half) {
    return lower;
  }
  if (fraction > half) {
    return lower + C(1);
  }
  return std::fmod(lower, C(2)) == C(0) ? lower : lower + C(1);
}

template <ieee_compute T, signed_storage D, scale_policy Policy, ieee_compute C = T>
FP_ARENA_HD inline auto fit_scale(C maximum) -> scale_result<T> {
  if (!std::isfinite(maximum) || maximum < C(0)) {
    return {T(1), status::invalid_scale};
  }
  if (maximum == C(0)) {
    return {T(1), status::ok};
  }

  C fitted;
  if constexpr (Policy == scale_policy::linear) {
    fitted = maximum / static_cast<C>(detail::integer_max<D>);
  } else if constexpr (Policy == scale_policy::power_of_two) {
    const C quantum = static_cast<C>(detail::integer_max<D>);
    C scaled_maximum = maximum;
    int exponent = 0;
    // Normalize into (Q/2, Q]: exponent is then exactly ceil(log2(maximum/Q)).
    while (scaled_maximum > quantum) {
      scaled_maximum /= C(2);
      ++exponent;
    }
    while (scaled_maximum <= quantum / C(2)) {
      scaled_maximum *= C(2);
      --exponent;
    }
    constexpr int denormal_exponent = std::numeric_limits<T>::min_exponent - std::numeric_limits<T>::digits;
    exponent = exponent < denormal_exponent ? denormal_exponent : exponent;
    fitted = C(1);
    while (exponent > 0) {
      fitted *= C(2);
      --exponent;
    }
    while (exponent < 0) {
      fitted /= C(2);
      ++exponent;
    }
  } else {
    static_assert(detail::dependent_false<T>, "unknown blocked scale policy");
  }
  const T narrowed = static_cast<T>(fitted);
  if (!std::isfinite(narrowed) || narrowed <= T(0)) {
    return {T(1), status::invalid_scale};
  }
  return {narrowed, status::ok};
}

template <ieee_compute C = double, signed_storage D = std::int8_t, ieee_compute T = double>
FP_ARENA_HD inline auto decode(D data, T scale) -> C {
  return static_cast<C>(data) * static_cast<C>(scale);
}

template <ieee_compute C = double, signed_storage D = std::int8_t, ieee_compute T = double>
FP_ARENA_HD inline auto encode(C value, T scale) -> encode_result<C, D, T> {
  if (!std::isfinite(scale) || scale <= T(0)) {
    return {D(0), status::invalid_scale};
  }
  if (!std::isfinite(value)) {
    return {D(0), status::non_finite};
  }
  // A scale finite in T can still underflow to zero in a narrower C
  const C compute_scale = static_cast<C>(scale);
  if (!(compute_scale > C(0))) {
    return {D(0), status::invalid_scale};
  }
  const C normalized = value / compute_scale;
  if (!std::isfinite(normalized)) {
    return {D(0), status::out_of_range};
  }
  const C rounded = round_ties_even(normalized);
  constexpr C quantum = static_cast<C>(detail::integer_max<D>);
  if (rounded < -quantum || rounded > quantum) {
    return {D(0), status::out_of_range};
  }
  return {static_cast<D>(rounded), status::ok};
}

// Scalar calls behind the Python spellings blocked_encode, blocked_encode_status and blocked_fit_scale*
// (fp_arena/blocked_symbolic.py). They only unpack the checked results above: a tasklet assigns
// one value per call, so the payload and its status are two calls, and a failed fit returns NaN,
// which every later encode with that scale reports as invalid_scale.
template <ieee_compute C, ieee_compute T> FP_ARENA_HD inline auto encode_value(C value, T scale) -> std::int8_t {
  return encode<C, std::int8_t, T>(value, scale).value;
}

template <ieee_compute C, ieee_compute T> FP_ARENA_HD inline auto encode_status(C value, T scale) -> std::int32_t {
  return static_cast<std::int32_t>(encode<C, std::int8_t, T>(value, scale).code);
}

template <scale_policy Policy, ieee_compute C> FP_ARENA_HD inline auto fit_scale_value(C maximum) -> C {
  const auto fitted = fit_scale<C, std::int8_t, Policy, C>(maximum);
  return fitted.code == status::ok ? fitted.value : std::numeric_limits<C>::quiet_NaN();
}

template <ieee_compute C> FP_ARENA_HD inline auto fit_scale_linear(C maximum) -> C {
  return fit_scale_value<scale_policy::linear>(maximum);
}

template <ieee_compute C> FP_ARENA_HD inline auto fit_scale_power_of_two(C maximum) -> C {
  return fit_scale_value<scale_policy::power_of_two>(maximum);
}

} // namespace fp_arena::blocked

#endif // FP_ARENA_BLOCKED_FLOAT_H
