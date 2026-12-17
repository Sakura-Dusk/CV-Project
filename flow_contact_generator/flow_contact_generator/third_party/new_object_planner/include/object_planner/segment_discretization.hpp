#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>

namespace object_planner {

// A defensive cap for a single discretised edge.  Besides preventing integer
// overflow, this keeps an accidentally tiny resolution from allocating an
// unbounded temporary path.
inline constexpr std::size_t kMaxSegmentIntervals = 1'000'000;

inline void validate_segment_resolution(double resolution) {
  if (!std::isfinite(resolution) || resolution <= 0.0) {
    throw std::invalid_argument(
        "segment resolution must be finite and positive");
  }
}

// Number of equal intervals used to sample a segment.  The returned value is
// at least two and ceil(length / resolution), so the nominal distance between
// adjacent samples never exceeds resolution.
inline std::size_t segment_interval_count(double length, double resolution) {
  if (!std::isfinite(length) || length < 0.0) {
    throw std::invalid_argument(
        "segment length must be finite and non-negative");
  }
  validate_segment_resolution(resolution);

  const double intervals = std::ceil(length / resolution);
  if (!std::isfinite(intervals) ||
      intervals >=
          static_cast<double>(std::numeric_limits<std::size_t>::max())) {
    throw std::length_error("segment sample count overflow");
  }

  const std::size_t count =
      std::max<std::size_t>(2, static_cast<std::size_t>(intervals));
  if (count > kMaxSegmentIntervals) {
    throw std::length_error(
        "segment sample count exceeds safety limit");
  }
  return count;
}

} // namespace object_planner
