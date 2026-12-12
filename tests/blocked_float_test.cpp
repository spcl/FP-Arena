// Copyright 2026 ETH Zurich and the FP-Arena authors. All rights reserved.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <iostream>
#include <limits>
#include <source_location>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include "fp_arena/blocked_float.h"

namespace {

using fp_arena::blocked::array_view;
using fp_arena::blocked::block;
using fp_arena::blocked::scale_policy;
using fp_arena::blocked::status;

constexpr double half = 0.5;
constexpr double three_halves = 1.5;
constexpr double five_halves = 2.5;
constexpr double lower_even_tie = 126.5;
constexpr double upper_overflow_tie = 127.5;
constexpr double decode_quarter = 0.25;
constexpr float decode_quarter_float = 0.25F;
constexpr double scale_two = 2.0;
constexpr double failing_block_scale = 0.001;
constexpr double overflowing_value = 1000.0;
constexpr double cross_precision_maximum = 1.0e40;
constexpr double quantum_double = static_cast<double>(std::numeric_limits<std::int8_t>::max());
constexpr int one_power_exponent = -6;
constexpr int raw_int8_minimum = -128;
constexpr int raw_int8_maximum = 127;
constexpr int cross_precision_power_exponent = 126;
constexpr std::int8_t one_power_payload{64};
constexpr std::int8_t linear_half_payload{32};
constexpr std::int8_t cross_precision_power_payload{118};
constexpr std::int8_t even_tie_payload{126};
constexpr std::int8_t quantum = std::numeric_limits<std::int8_t>::max();
constexpr std::int8_t filled_padding{99};
constexpr std::int8_t padding_sentinel{77};
constexpr std::int8_t geometry_payload{9};
constexpr std::int8_t decoded_middle_payload{8};
constexpr std::int8_t decoded_last_payload{7};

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

  using View = array_view<1, 1, 1, std::int8_t, float, Policy>;
  const std::array<double, 1> input{cross_precision_maximum};
  std::array<std::int8_t, 1> values{};
  std::array<float, 1> scales{};
  const std::array<std::size_t, 1> shape{1};
  View view{values, scales, shape};
  require(view.template encode_from<double>(input) == status::ok);
  require_equal(scales.at(0), expected);
  require_equal(values.at(0), Policy == scale_policy::linear ? quantum : cross_precision_power_payload);
}

template <class C, class T, scale_policy Policy> auto test_cross_dtype_array() -> void {
  const std::array<C, 4> input{C{0}, C{1}, C{-2}, static_cast<C>(half)};
  block<4, 1, 1, std::int8_t, T, Policy> encoded;
  require(encoded.template encode<C>(std::span<const C, 4>{input}) == status::ok);
  const auto fitted = fp_arena::blocked::fit_scale<T, std::int8_t, Policy>(C{2});
  require(fitted.code == status::ok);
  require_equal(encoded.scale, fitted.value);
  for (std::size_t index = 0; index < input.size(); ++index) {
    require_equal(encoded.values.at(index), fp_arena::blocked::encode<C>(input.at(index), fitted.value).value);
  }
}

auto test_block_stores_and_atomic_rescale() -> void {
  block<4> value;
  require(value.store<double>(0, overflowing_value) == status::out_of_range);
  require_equal(value.values.at(0), std::int8_t{0});
  require_equal(value.store<double>(1, three_halves), status::ok);
  require_equal(value.values.at(1), std::int8_t{2});
  const auto before_values = value.values;
  const double before_scale = value.scale;
  require(value.rescale<double>(failing_block_scale) == status::out_of_range);
  require(value.values == before_values);
  require_equal(value.scale, before_scale);

  value.values.at(0) = std::numeric_limits<std::int8_t>::min();
  value.scale = scale_two;
  require_equal(value.to<double>(0), static_cast<double>(std::numeric_limits<std::int8_t>::min()) * scale_two);
  require(value.refit<double>() == status::ok);
  require(value.values.at(0) >= -quantum);
  require(value.scale > 0.0);

  const std::array<double, 4> input{0.0, 1.0, -2.0, half};
  block<4> encoded;
  require(encoded.encode<double>(std::span<const double, 4>{input}) == status::ok);
  require_equal(encoded.scale, scale_two / quantum_double);
  require(encoded.values == std::array<std::int8_t, 4>{0, one_power_payload, -quantum, linear_half_payload});
  const auto atomic_values = encoded.values;
  const auto atomic_scale = encoded.scale;
  auto failing = input;
  failing.at(2) = std::numeric_limits<double>::infinity();
  require(encoded.encode<double>(std::span<const double, 4>{failing}) == status::non_finite);
  require(encoded.values == atomic_values);
  require_equal(encoded.scale, atomic_scale);
}

auto test_block_geometry() -> void {
  block<4, 2> two;
  two(0, 0) = 1;
  two(0, 3) = 2;
  two(1, 0) = 3;
  two(1, 3) = 4;
  constexpr std::size_t geometry_volume = 8;
  require(two.values == std::array<std::int8_t, geometry_volume>{1, 0, 0, 2, 3, 0, 0, 4});
  require_equal(two.at(1, 3), std::int8_t{4});

  block<4, 2, 2> three;
  three(1, 1, 3) = geometry_payload;
  require_equal(three.values.at(block<4, 2, 2>::offset(3, 1, 1)), geometry_payload);
  require_equal(three.at(1, 1, 3), geometry_payload);
  bool threw = false;
  try {
    static_cast<void>(three.at(2, 0, 0));
  } catch (const std::out_of_range &) {
    threw = true;
  }
  require(threw);
}

auto test_array_encode_decode_and_ragged_rescale() -> void {
  constexpr std::size_t tile_x = 2;
  constexpr std::size_t tile_y = 1;
  constexpr std::size_t tile_z = 1;
  constexpr std::size_t input_size = 5;
  constexpr std::size_t physical_size = 6;
  constexpr std::size_t scale_count = 3;
  using View = array_view<tile_x, tile_y, tile_z>;
  const std::array<double, input_size> input{0.0, 1.0, -2.0, half, 0.0};
  std::array<std::int8_t, physical_size> values{};
  values.fill(filled_padding);
  std::array<double, scale_count> scales{};
  const std::array<std::size_t, 1> shape{input.size()};
  View view{values, scales, shape};
  require(view.code() == status::ok);
  require_equal(view.block_count(), scale_count);
  require(view.encode_from<double>(input) == status::ok);
  require(values == std::array<std::int8_t, physical_size>{0, quantum, -quantum, linear_half_payload, 0, 0});
  require_equal(scales.at(0), 1.0 / quantum_double);
  require_equal(scales.at(1), scale_two / quantum_double);
  require_equal(scales.at(2), 1.0);
  require_equal(view.at(4), values.at(4));
  bool padding_threw = false;
  try {
    static_cast<void>(view.at(input_size));
  } catch (const std::out_of_range &) {
    padding_threw = true;
  }
  require(padding_threw);

  std::array<double, input_size> output{};
  require(view.decode_to<double>(output) == status::ok);
  for (std::size_t block_index = 0; block_index < scale_count; ++block_index) {
    for (std::size_t lane = 0; lane < tile_x; ++lane) {
      const std::size_t logical = (block_index * tile_x) + lane;
      if (logical < input.size()) {
        require_equal(output.at(logical), static_cast<double>(values.at(logical)) * scales.at(block_index));
      }
    }
  }

  const auto before_values = values;
  const auto before_scales = scales;
  constexpr double slightly_too_small_scale = 0.0001;
  const std::array<double, scale_count> bad_scales{1.0, slightly_too_small_scale, 1.0};
  require(view.rescale<double>(bad_scales) == status::out_of_range);
  require(std::equal(values.begin(), values.end(), before_values.begin()));
  require(std::equal(scales.begin(), scales.end(), before_scales.begin()));
  values.back() = padding_sentinel; // Invalid padding is ignored and restored to zero.
  require(view.rescale<double>() == status::ok);
  require_equal(values.back(), std::int8_t{0});
  require(scales.at(0) > 0.0 && scales.at(1) > 0.0 && scales.at(2) == 1.0);

  std::array<double, input_size> decoded_again{};
  require(view.decode_to<double>(decoded_again) == status::ok);
  require(std::isfinite(decoded_again.at(3)));
}

auto test_array_ranks_and_shapes() -> void {
  constexpr std::size_t matrix_input_size = 9;
  constexpr std::size_t matrix_physical_size = 16;
  constexpr std::size_t matrix_scale_count = 4;
  constexpr std::size_t matrix_extent = 3;
  const std::array<double, matrix_input_size> input{0, 1, 2, 3, 4, 5, 6, decoded_last_payload, decoded_middle_payload};
  std::array<std::int8_t, matrix_physical_size> values{};
  std::array<double, matrix_scale_count> scales{};
  const std::array<std::size_t, 2> shape{matrix_extent, matrix_extent};
  array_view<2, 2, 1> view{values, scales, shape};
  require(view.code() == status::ok);
  require(view.encode_from<double>(input) == status::ok);
  constexpr std::size_t last_matrix_offset = 12;
  require_equal(view.at(2, 2), values.at(last_matrix_offset));
  constexpr std::array<std::size_t, 7> padding{5, 7, 10, 11, 13, 14, 15};
  const std::size_t *const nonzero_padding =
      std::ranges::find_if(padding, [&](std::size_t pad) -> bool { return values.at(pad) != std::int8_t{0}; });
  if (nonzero_padding != padding.end()) {
    const std::size_t pad = *nonzero_padding;
    throw std::runtime_error("nonzero padding at " + std::to_string(pad) + ": " +
                             std::to_string(static_cast<int>(values.at(pad))));
  }
  std::array<double, matrix_input_size> output{};
  require(view.decode_to<double>(output) == status::ok);

  constexpr std::size_t rank_three_input_size = 45;
  constexpr std::size_t rank_three_physical_size = 96;
  constexpr std::size_t rank_three_scale_count = 8;
  std::array<std::int8_t, rank_three_physical_size> three_values{};
  std::array<float, rank_three_scale_count> three_scales{};
  const std::array<std::size_t, 3> three_shape{3, 3, 5};
  array_view<3, 2, 2, std::int8_t, float, scale_policy::power_of_two> three{three_values, three_scales, three_shape};
  require(three.code() == status::ok);
  require(three.encode_from<double>(input) == status::invalid_shape);
  std::array<double, rank_three_input_size> three_input{};
  for (std::size_t index = 0; index < three_input.size(); ++index) {
    three_input.at(index) = static_cast<double>(index);
  }
  require(three.encode_from<double>(three_input) == status::ok);
  require_equal(three.block_count(), rank_three_scale_count);
  constexpr std::size_t last_rank_three_offset = 85;
  require_equal(three.at(2, 2, 4), three_values.at(last_rank_three_offset));
  require_equal(three_values.back(), std::int8_t{0});

  std::vector<std::int8_t> empty_values;
  std::vector<double> empty_scales;
  const std::array<std::size_t, 1> zero_shape{0};
  array_view<2> invalid{empty_values, empty_scales, zero_shape};
  require(invalid.code() == status::invalid_shape);
}

// Reproducer: store and to indexed past the block without a check
auto test_out_of_block_index_is_refused() -> void {
  fp_arena::blocked::block<4> tile;
  require(tile.store(4, 0.5) == status::invalid_index);
  require(tile.store(3, 0.5) == status::ok);
  require(std::isnan(tile.to<double>(4)));
}

auto run_all_tests() -> void {
  test_out_of_block_index_is_refused();
  test_scalar_rounding_and_raw_decode();
  test_scale_family<float, scale_policy::linear>();
  test_scale_family<float, scale_policy::power_of_two>();
  test_scale_family<double, scale_policy::linear>();
  test_scale_family<double, scale_policy::power_of_two>();
  test_cross_precision_scale_fit<scale_policy::linear>();
  test_cross_precision_scale_fit<scale_policy::power_of_two>();
  test_cross_dtype_array<float, float, scale_policy::linear>();
  test_cross_dtype_array<float, float, scale_policy::power_of_two>();
  test_cross_dtype_array<float, double, scale_policy::linear>();
  test_cross_dtype_array<float, double, scale_policy::power_of_two>();
  test_cross_dtype_array<double, float, scale_policy::linear>();
  test_cross_dtype_array<double, float, scale_policy::power_of_two>();
  test_cross_dtype_array<double, double, scale_policy::linear>();
  test_cross_dtype_array<double, double, scale_policy::power_of_two>();
  test_block_stores_and_atomic_rescale();
  test_block_geometry();
  test_array_encode_decode_and_ragged_rescale();
  test_array_ranks_and_shapes();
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
