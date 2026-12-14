// Copyright 2026 ETH Zurich and the FP-Arena authors. All rights reserved.
//
// Header-only blocked floating-point storage. A physical tile stores signed
// integer normalized values and exactly one native FP32/FP64 scale. Arithmetic
// is explicit in native float/double; no arithmetic operators are defined on
// the storage payload. Encoding is round-to-nearest, ties-to-even and checked:
// it never wraps or saturates. All array operations validate globally before
// committing, so a reported failure leaves both values and scales untouched.
#ifndef FP_ARENA_BLOCKED_FLOAT_H
#define FP_ARENA_BLOCKED_FLOAT_H

#include <algorithm>
#include <array>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <span>
#include <stdexcept>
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
  invalid_shape = 4,
  invalid_index = 5,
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
inline constexpr std::size_t max_size = ~std::size_t{0};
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

inline constexpr std::size_t default_tile_x = 64;

template <std::size_t X = default_tile_x, std::size_t Y = 1, std::size_t Z = 1, signed_storage D = std::int8_t,
          ieee_compute T = double, scale_policy Policy = scale_policy::linear>
class block {
  static_assert(X > 0 && Y > 0 && Z > 0, "blocked tile extents must be positive");
  static_assert(X >= Y && Y >= Z, "blocked tile extents must satisfy X >= Y >= Z");

public:
  using data_type = D;
  using scale_type = T;
  static constexpr scale_policy policy = Policy;
  static constexpr std::size_t volume = X * Y * Z;

  std::array<D, volume> values{};
  T scale{T(1)};

  static FP_ARENA_HD constexpr auto offset(std::size_t x_index, std::size_t y_index = 0, std::size_t z_index = 0)
      -> std::size_t {
    return x_index + (X * (y_index + Y * z_index));
  }

  FP_ARENA_HD auto operator()(std::size_t x_index) -> D &
    requires(Y == 1 && Z == 1)
  {
    const auto value_view = std::span{values};
    return value_view[x_index];
  }
  FP_ARENA_HD auto operator()(std::size_t x_index) const -> const D &
    requires(Y == 1 && Z == 1)
  {
    const auto value_view = std::span{values};
    return value_view[x_index];
  }
  FP_ARENA_HD auto operator()(std::size_t y_index, std::size_t x_index) -> D &
    requires(Z == 1)
  {
    const auto value_view = std::span{values};
    return value_view[offset(x_index, y_index)];
  }
  FP_ARENA_HD auto operator()(std::size_t y_index, std::size_t x_index) const -> const D &
    requires(Z == 1)
  {
    const auto value_view = std::span{values};
    return value_view[offset(x_index, y_index)];
  }
  FP_ARENA_HD auto operator()(std::size_t z_index, std::size_t y_index, std::size_t x_index) -> D & {
    const auto value_view = std::span{values};
    return value_view[offset(x_index, y_index, z_index)];
  }
  FP_ARENA_HD auto operator()(std::size_t z_index, std::size_t y_index, std::size_t x_index) const -> const D & {
    const auto value_view = std::span{values};
    return value_view[offset(x_index, y_index, z_index)];
  }

  auto at(std::size_t x_index) -> D &
    requires(Y == 1 && Z == 1)
  {
    check_index(x_index, 0, 0);
    const auto value_view = std::span{values};
    return value_view[x_index];
  }
  [[nodiscard]] auto at(std::size_t x_index) const -> const D &
    requires(Y == 1 && Z == 1)
  {
    check_index(x_index, 0, 0);
    const auto value_view = std::span{values};
    return value_view[x_index];
  }
  auto at(std::size_t y_index, std::size_t x_index) -> D &
    requires(Z == 1)
  {
    check_index(x_index, y_index, 0);
    const auto value_view = std::span{values};
    return value_view[offset(x_index, y_index)];
  }
  [[nodiscard]] auto at(std::size_t y_index, std::size_t x_index) const -> const D &
    requires(Z == 1)
  {
    check_index(x_index, y_index, 0);
    const auto value_view = std::span{values};
    return value_view[offset(x_index, y_index)];
  }
  auto at(std::size_t z_index, std::size_t y_index, std::size_t x_index) -> D & {
    check_index(x_index, y_index, z_index);
    const auto value_view = std::span{values};
    return value_view[offset(x_index, y_index, z_index)];
  }
  [[nodiscard]] auto at(std::size_t z_index, std::size_t y_index, std::size_t x_index) const -> const D & {
    check_index(x_index, y_index, z_index);
    const auto value_view = std::span{values};
    return value_view[offset(x_index, y_index, z_index)];
  }

  /// Decoded element ``index``; NaN when ``index`` is outside the block (device code cannot throw).
  template <ieee_compute C = double> [[nodiscard]] FP_ARENA_HD auto to(std::size_t index) const -> C {
    if (index >= volume) {
      return std::numeric_limits<C>::quiet_NaN();
    }
    const auto value_view = std::span{values};
    return blocked::decode<C>(value_view[index], scale);
  }

  template <ieee_compute C = double> FP_ARENA_HD auto store(std::size_t index, C value) -> status {
    if (index >= volume) {
      return status::invalid_index;
    }
    const auto result = blocked::encode<C, D, T>(value, scale);
    if (result.code != status::ok) {
      return result.code;
    }
    const auto value_view = std::span{values};
    value_view[index] = result.value;
    return status::ok;
  }

  template <ieee_compute C = double> FP_ARENA_HD auto encode(std::span<const C, volume> input) -> status {
    C maximum = C(0);
    for (const C value : input) {
      if (!std::isfinite(value)) {
        return status::non_finite;
      }
      maximum = std::max(maximum, std::abs(value));
    }
    const auto fitted = fit_scale<T, D, Policy>(maximum);
    if (fitted.code != status::ok) {
      return fitted.code;
    }
    return checked_rescale_native<C>(input, fitted.value);
  }

  template <ieee_compute C = double> FP_ARENA_HD auto rescale(T new_scale) -> status {
    return checked_rescale<C>(new_scale);
  }

  template <ieee_compute C = double> [[nodiscard]] FP_ARENA_HD auto refit() -> status {
    C maximum = C(0);
    if (!std::isfinite(scale) || scale <= T(0)) {
      return status::invalid_scale;
    }
    for (const D data : values) {
      const C value = blocked::decode<C>(data, scale);
      if (!std::isfinite(value)) {
        return status::non_finite;
      }
      maximum = std::max(maximum, std::abs(value));
    }
    const auto fitted = fit_scale<T, D, Policy>(maximum);
    if (fitted.code != status::ok) {
      return fitted.code;
    }
    return checked_rescale<C>(fitted.value);
  }

private:
  static void check_index(std::size_t x_index, std::size_t y_index, std::size_t z_index) {
    if (x_index >= X || y_index >= Y || z_index >= Z) {
      throw std::out_of_range("fp_arena::blocked::block::at");
    }
  }

  template <ieee_compute C>
  [[nodiscard]] FP_ARENA_HD auto checked_rescale_native(std::span<const C, volume> input, T new_scale) -> status {
    if (!std::isfinite(new_scale) || new_scale <= T(0)) {
      return status::invalid_scale;
    }
    for (const C value : input) {
      const auto result = blocked::encode<C, D, T>(value, new_scale);
      if (result.code != status::ok) {
        return result.code;
      }
    }
    const auto value_view = std::span{values};
    for (std::size_t index = 0; index < volume; ++index) {
      const auto result = blocked::encode<C, D, T>(input[index], new_scale);
      value_view[index] = result.value;
    }
    scale = new_scale;
    return status::ok;
  }

  template <ieee_compute C> [[nodiscard]] FP_ARENA_HD auto checked_rescale(T new_scale) -> status {
    if (!std::isfinite(scale) || scale <= T(0) || !std::isfinite(new_scale) || new_scale <= T(0)) {
      return status::invalid_scale;
    }
    const T old_scale = scale;
    for (const D data : values) {
      const C old_value = blocked::decode<C>(data, old_scale);
      const auto result = blocked::encode<C, D, T>(old_value, new_scale);
      if (result.code != status::ok) {
        return result.code;
      }
    }
    for (D &data : values) {
      const C old_value = blocked::decode<C>(data, old_scale);
      const auto result = blocked::encode<C, D, T>(old_value, new_scale);
      data = result.value;
    }
    scale = new_scale;
    return status::ok;
  }
};

namespace detail {
FP_ARENA_HD inline auto multiply_size(std::size_t lhs, std::size_t rhs, std::size_t &result) -> bool {
  if (lhs != 0 && rhs > max_size / lhs) {
    return false;
  }
  result = lhs * rhs;
  return true;
}
} // namespace detail

// Non-owning packed SoA view. Logical extents are in NumPy/DaCe order. The
// physical values shape is block_grid + reversed tile extents for the rank.
template <std::size_t X = default_tile_x, std::size_t Y = 1, std::size_t Z = 1, signed_storage D = std::int8_t,
          ieee_compute T = double, scale_policy Policy = scale_policy::linear>
class array_view {
  static_assert(X >= Y && Y >= Z && Z > 0, "blocked tile extents must satisfy X >= Y >= Z > 0");
  static constexpr std::size_t volume = X * Y * Z;

public:
  FP_ARENA_HD array_view(std::span<D> values, std::span<T> scales, std::span<const std::size_t> logical_shape)
      : values_(values), scales_(scales), rank_(logical_shape.size()) {
    if (rank_ < 1 || rank_ > 3 || (rank_ == 1 && (Y != 1 || Z != 1)) || (rank_ == 2 && Z != 1)) {
      code_ = status::invalid_shape;
      return;
    }
    logical_.fill(1);
    grid_.fill(1);
    const auto logical_view = std::span{logical_};
    const auto grid_view = std::span{grid_};
    std::size_t logical_elements = 1;
    for (std::size_t dim = 0; dim < rank_; ++dim) {
      const std::size_t extent = logical_shape[dim];
      const std::size_t tile = tile_for_rank(dim);
      if (extent == 0 || !detail::multiply_size(logical_elements, extent, logical_elements)) {
        code_ = status::invalid_shape;
        return;
      }
      logical_view[dim] = extent;
      grid_view[dim] = 1 + ((extent - 1) / tile);
    }
    logical_elements_ = logical_elements;
    if (!detail::multiply_size(grid_[0], grid_[1], block_count_) ||
        !detail::multiply_size(block_count_, grid_[2], block_count_) ||
        !detail::multiply_size(block_count_, volume, value_count_) || scales_.size() != block_count_ ||
        values_.size() != value_count_) {
      code_ = status::invalid_shape;
    }
  }

  [[nodiscard]] FP_ARENA_HD auto code() const -> status { return code_; }
  [[nodiscard]] FP_ARENA_HD auto rank() const -> std::size_t { return rank_; }
  [[nodiscard]] FP_ARENA_HD auto block_count() const -> std::size_t { return block_count_; }
  [[nodiscard]] FP_ARENA_HD auto value_count() const -> std::size_t { return value_count_; }
  [[nodiscard]] FP_ARENA_HD auto logical_size() const -> std::size_t { return logical_elements_; }
  [[nodiscard]] FP_ARENA_HD auto logical_shape() const -> std::span<const std::size_t, 3> { return logical_; }
  [[nodiscard]] FP_ARENA_HD auto block_grid() const -> std::span<const std::size_t, 3> { return grid_; }

  // Logical at() never exposes ragged physical padding.
  auto at(std::size_t x_index) -> D & { return values_[logical_offset({x_index})]; }
  [[nodiscard]] auto at(std::size_t x_index) const -> const D & { return values_[logical_offset({x_index})]; }
  auto at(std::size_t y_index, std::size_t x_index) -> D & { return values_[logical_offset({y_index, x_index})]; }
  [[nodiscard]] auto at(std::size_t y_index, std::size_t x_index) const -> const D & {
    return values_[logical_offset({y_index, x_index})];
  }
  auto at(std::size_t z_index, std::size_t y_index, std::size_t x_index) -> D & {
    return values_[logical_offset({z_index, y_index, x_index})];
  }
  [[nodiscard]] auto at(std::size_t z_index, std::size_t y_index, std::size_t x_index) const -> const D & {
    return values_[logical_offset({z_index, y_index, x_index})];
  }

  template <ieee_compute C>
  FP_ARENA_HD auto encode_from(std::span<const C> input, std::span<const T> fixed_scales = {}) -> status {
    if (code_ != status::ok) {
      return code_;
    }
    if (input.size() != logical_elements_ || (!fixed_scales.empty() && fixed_scales.size() != block_count_)) {
      return status::invalid_shape;
    }
    for (std::size_t index = 0; index < block_count_; ++index) {
      T new_scale{T(0)};
      const status result = validate_native_block<C>(index, input, fixed_scales, new_scale);
      if (result != status::ok) {
        return result;
      }
    }
    for (std::size_t index = 0; index < block_count_; ++index) {
      T new_scale{T(0)};
      const status result = validate_native_block<C>(index, input, fixed_scales, new_scale);
      if (result != status::ok) {
        return result; // Input mutation during encoding is illegal.
      }
      commit_native_block<C>(index, input, new_scale);
    }
    return status::ok;
  }

  template <ieee_compute C> [[nodiscard]] FP_ARENA_HD auto decode_to(std::span<C> output) const -> status {
    if (code_ != status::ok) {
      return code_;
    }
    if (output.size() != logical_elements_) {
      return status::invalid_shape;
    }
    for (std::size_t index = 0; index < block_count_; ++index) {
      const status result = validate_decode_block<C>(index);
      if (result != status::ok) {
        return result;
      }
    }
    for (std::size_t block_index = 0; block_index < block_count_; ++block_index) {
      const T block_scale = scales_[block_index];
      for_each_valid(block_index, [&](std::size_t logical_index, std::size_t tile_offset) -> auto {
        output[logical_index] = blocked::decode<C>(values_[(block_index * volume) + tile_offset], block_scale);
      });
    }
    return status::ok;
  }

  template <ieee_compute C> FP_ARENA_HD auto rescale(std::span<const T> proposed_scales = {}) -> status {
    if (code_ != status::ok) {
      return code_;
    }
    if (!proposed_scales.empty() && proposed_scales.size() != block_count_) {
      return status::invalid_shape;
    }
    for (std::size_t index = 0; index < block_count_; ++index) {
      T new_scale{T(0)};
      const status result = validate_rescale_block<C>(index, proposed_scales, new_scale);
      if (result != status::ok) {
        return result;
      }
    }
    for (std::size_t index = 0; index < block_count_; ++index) {
      T new_scale{T(0)};
      const status result = validate_rescale_block<C>(index, proposed_scales, new_scale);
      if (result != status::ok) {
        return result; // Concurrent mutation is illegal.
      }
      commit_rescale_block<C>(index, new_scale);
    }
    return status::ok;
  }

private:
  std::span<D> values_;
  std::span<T> scales_;
  std::size_t rank_{0};
  std::array<std::size_t, 3> logical_{1, 1, 1};
  std::array<std::size_t, 3> grid_{1, 1, 1};
  std::size_t logical_elements_{0};
  std::size_t block_count_{0};
  std::size_t value_count_{0};
  status code_{status::ok};

  [[nodiscard]] auto logical_offset(std::initializer_list<std::size_t> coordinates) const -> std::size_t {
    if (code_ != status::ok || coordinates.size() != rank_) {
      throw std::out_of_range("fp_arena::blocked::array_view::at");
    }
    std::array<std::size_t, 3> block{0, 0, 0};
    std::array<std::size_t, 3> local{0, 0, 0};
    const auto logical_view = std::span{logical_};
    const auto block_view = std::span{block};
    const auto local_view = std::span{local};
    std::size_t dim = 0;
    for (const std::size_t coordinate : coordinates) {
      if (coordinate >= logical_view[dim]) {
        throw std::out_of_range("fp_arena::blocked::array_view::at");
      }
      const std::size_t tile = tile_for_rank(dim);
      block_view[dim] = coordinate / tile;
      local_view[(dim + 3) - rank_] = coordinate % tile;
      ++dim;
    }
    const std::size_t block_index = (block[0] * grid_[1] * grid_[2]) + (block[1] * grid_[2]) + block[2];
    const std::size_t tile_offset = local[2] + (X * (local[1] + Y * local[0]));
    return (block_index * volume) + tile_offset;
  }

  [[nodiscard]] FP_ARENA_HD constexpr auto tile_for_rank(std::size_t dim) const -> std::size_t {
    if (rank_ == 1) {
      return X;
    }
    if (rank_ == 2) {
      return dim == 0 ? Y : X;
    }
    if (dim == 0) {
      return Z;
    }
    return dim == 1 ? Y : X;
  }

  template <class F> FP_ARENA_HD void for_each_valid(std::size_t block_index, const F &function) const {
    std::array<std::size_t, 3> block{block_index / (grid_[1] * grid_[2]), (block_index / grid_[2]) % grid_[1],
                                     block_index % grid_[2]};
    const auto block_view = std::span{block};
    const auto shape_view = std::span{logical_};
    for (std::size_t offset_value = 0; offset_value < volume; ++offset_value) {
      const std::size_t lane_x = offset_value % X;
      const std::size_t lane_y = (offset_value / X) % Y;
      const std::size_t lane_z = offset_value / (X * Y);
      const std::array<std::size_t, 3> local{lane_z, lane_y, lane_x};
      std::array<std::size_t, 3> logical{0, 0, 0};
      const auto local_view = std::span{local};
      const auto logical_view = std::span{logical};
      bool valid = true;
      for (std::size_t dim = 0; dim < rank_; ++dim) {
        logical_view[dim] = (block_view[dim] * tile_for_rank(dim)) + local_view[(dim + 3) - rank_];
        valid = valid && logical_view[dim] < shape_view[dim];
      }
      if (!valid) {
        continue;
      }
      const std::size_t logical_index =
          (logical[0] * logical_[1] * logical_[2]) + (logical[1] * logical_[2]) + logical[2];
      function(logical_index, offset_value);
    }
  }

  template <ieee_compute C>
  [[nodiscard]] FP_ARENA_HD auto native_block_scale(std::size_t block_index, std::span<const C> input,
                                                    std::span<const T> fixed_scales, T &new_scale) const -> status {
    C maximum = C(0);
    status result = status::ok;
    for_each_valid(block_index, [&](std::size_t logical_index, std::size_t) -> auto {
      const C value = input[logical_index];
      if (!std::isfinite(value)) {
        result = status::non_finite;
        return;
      }
      maximum = std::max(maximum, std::abs(value));
    });
    if (result != status::ok) {
      return result;
    }
    if (!fixed_scales.empty()) {
      new_scale = fixed_scales[block_index];
      return std::isfinite(new_scale) && new_scale > T(0) ? status::ok : status::invalid_scale;
    }
    const auto fitted = fit_scale<T, D, Policy>(maximum);
    new_scale = fitted.value;
    return fitted.code;
  }

  template <ieee_compute C>
  FP_ARENA_HD auto validate_native_block(std::size_t block_index, std::span<const C> input,
                                         std::span<const T> fixed_scales, T &new_scale) const -> status {
    const status scale_status = native_block_scale<C>(block_index, input, fixed_scales, new_scale);
    if (scale_status != status::ok) {
      return scale_status;
    }
    status result = status::ok;
    for_each_valid(block_index, [&](std::size_t logical_index, std::size_t) -> auto {
      if (result == status::ok) {
        result = blocked::encode<C, D, T>(input[logical_index], new_scale).code;
      }
    });
    return result;
  }

  template <ieee_compute C>
  FP_ARENA_HD void commit_native_block(std::size_t block_index, std::span<const C> input, T new_scale) {
    const std::size_t base = block_index * volume;
    for_each_valid(block_index, [&](std::size_t logical_index, std::size_t tile_offset) -> auto {
      values_[base + tile_offset] = blocked::encode<C, D, T>(input[logical_index], new_scale).value;
    });
    zero_padding(block_index);
    scales_[block_index] = new_scale;
  }

  FP_ARENA_HD void zero_padding(std::size_t block_index) {
    const std::array<std::size_t, 3> block{block_index / (grid_[1] * grid_[2]), (block_index / grid_[2]) % grid_[1],
                                           block_index % grid_[2]};
    const auto block_view = std::span{block};
    const auto shape_view = std::span{logical_};
    const std::size_t base = block_index * volume;
    for (std::size_t offset_value = 0; offset_value < volume; ++offset_value) {
      const std::array<std::size_t, 3> local{offset_value / (X * Y), (offset_value / X) % Y, offset_value % X};
      const auto local_view = std::span{local};
      bool valid = true;
      for (std::size_t dim = 0; dim < rank_; ++dim) {
        const std::size_t logical = (block_view[dim] * tile_for_rank(dim)) + local_view[(dim + 3) - rank_];
        valid = valid && logical < shape_view[dim];
      }
      if (!valid) {
        values_[base + offset_value] = D(0);
      }
    }
  }

  template <ieee_compute C>
  [[nodiscard]] FP_ARENA_HD auto validate_decode_block(std::size_t block_index) const -> status {
    if (!std::isfinite(scales_[block_index]) || scales_[block_index] <= T(0)) {
      return status::invalid_scale;
    }
    status result = status::ok;
    for_each_valid(block_index, [&](std::size_t, std::size_t tile_offset) -> auto {
      const C value = blocked::decode<C>(values_[(block_index * volume) + tile_offset], scales_[block_index]);
      if (!std::isfinite(value)) {
        result = status::non_finite;
      }
    });
    return result;
  }

  template <ieee_compute C>
  FP_ARENA_HD auto decoded_block_scale(std::size_t block_index, std::span<const T> proposed_scales, T &new_scale) const
      -> status {
    const T old_scale = scales_[block_index];
    if (!std::isfinite(old_scale) || old_scale <= T(0)) {
      return status::invalid_scale;
    }
    if (!proposed_scales.empty()) {
      new_scale = proposed_scales[block_index];
      return std::isfinite(new_scale) && new_scale > T(0) ? status::ok : status::invalid_scale;
    }
    C maximum = C(0);
    status result = status::ok;
    for_each_valid(block_index, [&](std::size_t, std::size_t tile_offset) -> auto {
      const C value = blocked::decode<C>(values_[(block_index * volume) + tile_offset], old_scale);
      if (!std::isfinite(value)) {
        result = status::non_finite;
        return;
      }
      maximum = std::max(maximum, std::abs(value));
    });
    if (result != status::ok) {
      return result;
    }
    const auto fitted = fit_scale<T, D, Policy>(maximum);
    new_scale = fitted.value;
    return fitted.code;
  }

  template <ieee_compute C>
  FP_ARENA_HD auto validate_rescale_block(std::size_t block_index, std::span<const T> proposed_scales,
                                          T &new_scale) const -> status {
    const status scale_status = decoded_block_scale<C>(block_index, proposed_scales, new_scale);
    if (scale_status != status::ok) {
      return scale_status;
    }
    const T old_scale = scales_[block_index];
    status result = status::ok;
    for_each_valid(block_index, [&](std::size_t, std::size_t tile_offset) -> auto {
      if (result != status::ok) {
        return;
      }
      const C old_value = blocked::decode<C>(values_[(block_index * volume) + tile_offset], old_scale);
      if (!std::isfinite(old_value)) {
        result = status::non_finite;
        return;
      }
      result = blocked::encode<C, D, T>(old_value, new_scale).code;
    });
    return result;
  }

  template <ieee_compute C> FP_ARENA_HD void commit_rescale_block(std::size_t block_index, T new_scale) {
    const T old_scale = scales_[block_index];
    const std::size_t base = block_index * volume;
    for_each_valid(block_index, [&](std::size_t, std::size_t tile_offset) -> auto {
      const C old_value = blocked::decode<C>(values_[base + tile_offset], old_scale);
      values_[base + tile_offset] = blocked::encode<C, D, T>(old_value, new_scale).value;
    });
    zero_padding(block_index);
    scales_[block_index] = new_scale;
  }
};

} // namespace fp_arena::blocked

#endif // FP_ARENA_BLOCKED_FLOAT_H
