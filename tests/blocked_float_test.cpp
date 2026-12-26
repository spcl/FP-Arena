// Copyright 2026 ETH Zurich and the FP-Arena authors. All rights reserved.
#include <array>
#include <cmath>
#include <cstdint>
#include <exception>
#include <iostream>
#include <limits>
#include <source_location>
#include <stdexcept>
#include <string>

#include "fp_arena/blocked_float.h"

namespace {

using fp_arena::blocked::scale_policy;
using fp_arena::blocked::status;

constexpr double half = 0.5;
constexpr double three_halves = 1.5;
constexpr double five_halves = 2.5;
constexpr double lower_even_tie = 126.5;
constexpr double upper_overflow_tie = 127.5;
constexpr double decode_quarter = 0.25;
constexpr float decode_quarter_float = 0.25F;
constexpr double cross_precision_maximum = 1.0e40;
constexpr double quantum_double = static_cast<double>(std::numeric_limits<std::int8_t>::max());
constexpr int one_power_exponent = -6;
constexpr int raw_int8_minimum = -128;
constexpr int raw_int8_maximum = 127;
constexpr int cross_precision_power_exponent = 126;
constexpr std::int8_t one_power_payload{64};
constexpr std::int8_t cross_precision_power_payload{118};
constexpr std::int8_t even_tie_payload{126};
constexpr std::int8_t quantum = std::numeric_limits<std::int8_t>::max();

static_assert(fp_arena::blocked::detail::integer_max<std::int8_t> == std::numeric_limits<std::int8_t>::max());
static_assert(fp_arena::blocked::detail::integer_max<std::int16_t> == std::numeric_limits<std::int16_t>::max());
static_assert(fp_arena::blocked::detail::integer_max<std::int32_t> == std::numeric_limits<std::int32_t>::max());
static_assert(fp_arena::blocked::detail::integer_max<std::int64_t> == std::numeric_limits<std::int64_t>::max());
static_assert(fp_arena::blocked::ieee_compute<const double>);
static_assert(!fp_arena::blocked::ieee_compute<long double>);

auto require(bool condition, const std::source_location location = std::source_location::current()) -> void {
  if (!condition) {
    throw std::runtime_error("blocked_float_test requirement failed at line " + std::to_string(location.line()));
  }
}

template <class T>
auto require_equal(T actual, T expected, const std::source_location location = std::source_location::current())
    -> void {
  if (actual != expected) {
    throw std::runtime_error("blocked_float_test values differ at line " + std::to_string(location.line()));
  }
}

auto test_scalar_rounding_and_raw_decode() -> void {
  using fp_arena::blocked::decode;
  using fp_arena::blocked::encode;
  require_equal(encode<double>(half, 1.0).value, std::int8_t{0});
  require_equal(encode<double>(three_halves, 1.0).value, std::int8_t{2});
  require_equal(encode<double>(five_halves, 1.0).value, std::int8_t{2});
  require_equal(encode<double>(-three_halves, 1.0).value, std::int8_t{-2});
  require_equal(encode<double>(-five_halves, 1.0).value, std::int8_t{-2});
  require_equal(encode<double>(lower_even_tie, 1.0).value, even_tie_payload);
  require_equal(encode<double>(-lower_even_tie, 1.0).value, std::int8_t{-even_tie_payload});
  require(encode<double>(upper_overflow_tie, 1.0).code == status::out_of_range);
  require(encode<double>(-upper_overflow_tie, 1.0).code == status::out_of_range);
  require(encode<double>(std::numeric_limits<double>::quiet_NaN(), 1.0).code == status::non_finite);
  require(encode<double>(std::numeric_limits<double>::infinity(), 1.0).code == status::non_finite);
  require(encode<double>(1.0, 0.0).code == status::invalid_scale);
  require(encode<double>(1.0, -1.0).code == status::invalid_scale);
  require(encode<double>(1.0, std::numeric_limits<double>::infinity()).code == status::invalid_scale);
  // Reproducer: a double scale below float's subnormal floor narrowed to zero and divided by it
  require(encode<float>(0.0F, 1e-50).code == status::invalid_scale);
  require(encode<float>(1.0F, 1e-50).code == status::invalid_scale);

  for (int raw = raw_int8_minimum; raw <= raw_int8_maximum; ++raw) {
    const auto data = static_cast<std::int8_t>(raw);
    require_equal(decode<double>(data, decode_quarter), static_cast<double>(raw) * decode_quarter);
    require_equal(decode<float>(data, decode_quarter_float), static_cast<float>(raw) * decode_quarter_float);
  }
  require(!std::signbit(decode<double>(std::int8_t{0}, 1.0)));
}

template <class T, scale_policy Policy> auto test_scale_family() -> void {
  const auto zero = fp_arena::blocked::fit_scale<T, std::int8_t, Policy>(T{0});
  require(zero.code == status::ok);
  require_equal(zero.value, T{1});

  const auto one = fp_arena::blocked::fit_scale<T, std::int8_t, Policy>(T{1});
  require(one.code == status::ok);
  if constexpr (Policy == scale_policy::linear) {
    require_equal(one.value, T{1} / static_cast<T>(quantum));
    require_equal(fp_arena::blocked::encode<T>(T{1}, one.value).value, quantum);
  } else {
    require_equal(one.value, std::ldexp(T{1}, one_power_exponent));
    require_equal(fp_arena::blocked::encode<T>(T{1}, one.value).value, one_power_payload);

    struct Boundary {
      T maximum;
      T expected;
    };
    const T midpoint = static_cast<T>(quantum) * static_cast<T>(half);
    const T upper_boundary = static_cast<T>(quantum) * T{8};
    const T infinity = std::numeric_limits<T>::infinity();
    const std::array boundaries{
        Boundary{T{2}, std::ldexp(T{1}, one_power_exponent + 1)},
        Boundary{midpoint, static_cast<T>(half)},
        Boundary{std::nextafter(midpoint, T{0}), static_cast<T>(half)},
        Boundary{std::nextafter(midpoint, infinity), T{1}},
        Boundary{static_cast<T>(quantum), T{1}},
        Boundary{std::nextafter(static_cast<T>(quantum), infinity), T{2}},
        Boundary{upper_boundary, T{8}},
        Boundary{std::nextafter(upper_boundary, T{0}), T{8}},
        Boundary{std::nextafter(upper_boundary, infinity), T{16}},
    };
    for (const Boundary &boundary : boundaries) {
      const auto fitted = fp_arena::blocked::fit_scale<T, std::int8_t, Policy>(boundary.maximum);
      require(fitted.code == status::ok);
      require_equal(fitted.value, boundary.expected);
    }
  }

  const auto denormal = fp_arena::blocked::fit_scale<T, std::int8_t, Policy>(std::numeric_limits<T>::denorm_min());
  if constexpr (Policy == scale_policy::linear) {
    require(denormal.code == status::invalid_scale);
  } else {
    require(denormal.code == status::ok);
    require_equal(denormal.value, std::numeric_limits<T>::denorm_min());
    require_equal(fp_arena::blocked::encode<T>(std::numeric_limits<T>::denorm_min(), denormal.value).value,
                  std::int8_t{1});
  }

  require(fp_arena::blocked::encode<T>(std::numeric_limits<T>::max(), std::numeric_limits<T>::denorm_min()).code ==
          status::out_of_range);

  const std::array magnitudes{std::numeric_limits<T>::min(), static_cast<T>(decode_quarter),
                              static_cast<T>(quantum - 1),   static_cast<T>(quantum),
                              static_cast<T>(quantum + 1),   std::numeric_limits<T>::max()};
  for (const T magnitude : magnitudes) {
    const auto fitted = fp_arena::blocked::fit_scale<T, std::int8_t, Policy>(magnitude);
    require(fitted.code == status::ok);
    require(std::isfinite(fitted.value));
    require(fitted.value > T{0});
    if constexpr (Policy == scale_policy::power_of_two) {
      int exponent = 0;
      const T mantissa = std::frexp(fitted.value, &exponent);
      require_equal(mantissa, static_cast<T>(half));
    }
  }
  require(fp_arena::blocked::fit_scale<T, std::int8_t, Policy>(std::numeric_limits<T>::infinity()).code ==
          status::invalid_scale);
}

template <scale_policy Policy> auto test_cross_precision_scale_fit() -> void {
  const float expected = Policy == scale_policy::linear
                             ? static_cast<float>(cross_precision_maximum / quantum_double)
                             : static_cast<float>(std::ldexp(1.0, cross_precision_power_exponent));
  const auto fitted = fp_arena::blocked::fit_scale<float, std::int8_t, Policy>(cross_precision_maximum);
  require(fitted.code == status::ok);
  require_equal(fitted.value, expected);

  const auto encoded = fp_arena::blocked::encode<double>(cross_precision_maximum, fitted.value);
  require(encoded.code == status::ok);
  require_equal(encoded.value, Policy == scale_policy::linear ? quantum : cross_precision_power_payload);
}

auto run_all_tests() -> void {
  test_scalar_rounding_and_raw_decode();
  test_scale_family<float, scale_policy::linear>();
  test_scale_family<float, scale_policy::power_of_two>();
  test_scale_family<double, scale_policy::linear>();
  test_scale_family<double, scale_policy::power_of_two>();
  test_cross_precision_scale_fit<scale_policy::linear>();
  test_cross_precision_scale_fit<scale_policy::power_of_two>();
}

} // namespace

auto main() -> int {
  try {
    run_all_tests();
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
  return 0;
}
