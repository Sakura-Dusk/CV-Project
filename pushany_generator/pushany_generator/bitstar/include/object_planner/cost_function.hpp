#pragma once

#include "data_structures.hpp"
#include "segment_discretization.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

namespace object_planner {

// Global parameters shared by every failed pose and failed transition.
// Pose cost preserves the existing XY-only field. Transition cost adds a
// spatial Gaussian around the failed segment and a Gaussian over direction.
struct StateCostSettings {
  double avoid_radius_xy = 0.08;
  double xy_sigma = 0.03;
  // Deprecated compatibility field. The XY-only pose field ignores it.
  double theta_sigma = 0.5235987755982988;
  double state_cost_peak = 5.0;
  double max_state_cost = 20.0;

  double transition_radius_xy = 0.08;
  double transition_xy_sigma = 0.03;
  double direction_sigma = 0.5235987755982988;
  double transition_cost_peak = 5.0;
  double max_transition_cost = 20.0;
  // Effectively disabled by default so legacy pose-only settings retain their
  // exact cap. Callers can lower it to cap the combined density explicitly.
  double max_total_cost = std::numeric_limits<double>::max();
  double min_transition_xy_length = 1e-9;
};

// The cost model BITStarPlanner optimises.
//
// Every edge is charged its weighted-SE(2) base length plus an XY line
// integral of two non-negative densities:
//   1. failed-pose density, independent of traversal direction;
//   2. failed-transition density, largest near a recorded segment when the
//      candidate edge travels in a similar direction.
//
// With no failed poses/transitions (or zero peaks/caps), the extra cost is
// exactly zero. Pure rotation retains its base angular cost but accumulates no
// failure-aware cost because the integral is scaled by XY distance.
class CostFunction {
public:
  // `context` retains the legacy failed-pose argument. The third argument is
  // appended so all existing two-argument callers remain source compatible.
  inline explicit CostFunction(
      std::vector<Config> context = {}, StateCostSettings settings = {},
      std::vector<FailedTransition> failed_transitions = {});

  // Legacy accessor: failed poses only.
  inline const std::vector<Config> &context() const;
  inline const FailureCostContext &failure_context() const;
  inline const std::vector<FailedTransition> &failed_transitions() const;
  inline const StateCostSettings &settings() const;

  // Direction-independent failed-pose density at q.
  inline double state_cost(const Config &q) const;

  // True directed cost of the straight interpolation a -> b. Reversing the
  // endpoints can change the transition component.
  inline double edge_cost(const Config &a, const Config &b,
                          double resolution) const;

  // Admissible lower bound: all added densities are finite and non-negative.
  inline double heuristic_cost(const Config &a, const Config &b) const;

  // The weighted SE(2) metric the whole repo plans in.
  static inline double distance(const Config &a, const Config &b);

  // Translational length used only to scale failure-aware extra cost.
  static inline double xy_distance(const Config &a, const Config &b);
  static inline Config interpolate(const Config &a, const Config &b, double t);

private:
  struct PreparedTransition {
    double start_x = 0.0;
    double start_y = 0.0;
    double length = 0.0;
    double direction_x = 0.0;
    double direction_y = 0.0;
  };

  static inline bool finite_config(const Config &config);
  static inline double normalize_angle(double angle);

  inline double transition_cost(const Config &q, double direction_x,
                                double direction_y) const;
  inline double combined_cost(const Config &q, double direction_x,
                              double direction_y) const;

  FailureCostContext context_;
  StateCostSettings settings_;
  std::vector<PreparedTransition> prepared_transitions_;

  double avoid_radius_xy_squared_ = 0.0;
  double inv_xy_sigma_squared_ = 0.0;
  double transition_radius_xy_squared_ = 0.0;
  double inv_transition_xy_sigma_squared_ = 0.0;
  double inv_direction_sigma_squared_ = 0.0;
};

inline CostFunction::CostFunction(
    std::vector<Config> context, StateCostSettings settings,
    std::vector<FailedTransition> failed_transitions)
    : context_(std::move(context), std::move(failed_transitions)),
      settings_(std::move(settings)) {
  const bool finite_settings =
      std::isfinite(settings_.avoid_radius_xy) &&
      std::isfinite(settings_.xy_sigma) &&
      std::isfinite(settings_.theta_sigma) &&
      std::isfinite(settings_.state_cost_peak) &&
      std::isfinite(settings_.max_state_cost) &&
      std::isfinite(settings_.transition_radius_xy) &&
      std::isfinite(settings_.transition_xy_sigma) &&
      std::isfinite(settings_.direction_sigma) &&
      std::isfinite(settings_.transition_cost_peak) &&
      std::isfinite(settings_.max_transition_cost) &&
      std::isfinite(settings_.max_total_cost) &&
      std::isfinite(settings_.min_transition_xy_length);
  if (!finite_settings || settings_.avoid_radius_xy <= 0.0 ||
      settings_.xy_sigma <= 0.0 || settings_.theta_sigma <= 0.0 ||
      settings_.state_cost_peak < 0.0 || settings_.max_state_cost < 0.0 ||
      settings_.transition_radius_xy <= 0.0 ||
      settings_.transition_xy_sigma <= 0.0 ||
      settings_.direction_sigma <= 0.0 ||
      settings_.transition_cost_peak < 0.0 ||
      settings_.max_transition_cost < 0.0 ||
      settings_.max_total_cost < 0.0 ||
      settings_.min_transition_xy_length <= 0.0) {
    throw std::invalid_argument(
        "StateCostSettings must be finite; radii/sigmas/minimum length must "
        "be positive and costs must be non-negative");
  }

  for (const Config &config : context_.failed_poses) {
    if (!finite_config(config)) {
      throw std::invalid_argument("CostFunction failed poses must be finite");
    }
  }

  prepared_transitions_.reserve(context_.failed_transitions.size());
  for (const FailedTransition &transition : context_.failed_transitions) {
    if (!finite_config(transition.start) || !finite_config(transition.goal)) {
      throw std::invalid_argument(
          "CostFunction failed transitions must be finite");
    }
    const double dx = transition.goal.x - transition.start.x;
    const double dy = transition.goal.y - transition.start.y;
    const double length = std::hypot(dx, dy);
    if (!std::isfinite(length)) {
      throw std::invalid_argument(
          "CostFunction failed transition length must be finite");
    }
    if (length <= settings_.min_transition_xy_length) continue;
    prepared_transitions_.push_back(
        {transition.start.x, transition.start.y, length, dx / length,
         dy / length});
  }

  avoid_radius_xy_squared_ =
      settings_.avoid_radius_xy * settings_.avoid_radius_xy;
  inv_xy_sigma_squared_ = 1.0 / (settings_.xy_sigma * settings_.xy_sigma);
  transition_radius_xy_squared_ =
      settings_.transition_radius_xy * settings_.transition_radius_xy;
  inv_transition_xy_sigma_squared_ =
      1.0 /
      (settings_.transition_xy_sigma * settings_.transition_xy_sigma);
  inv_direction_sigma_squared_ =
      1.0 / (settings_.direction_sigma * settings_.direction_sigma);
  const bool finite_derived =
      std::isfinite(avoid_radius_xy_squared_) &&
      avoid_radius_xy_squared_ > 0.0 &&
      std::isfinite(inv_xy_sigma_squared_) &&
      inv_xy_sigma_squared_ > 0.0 &&
      std::isfinite(transition_radius_xy_squared_) &&
      transition_radius_xy_squared_ > 0.0 &&
      std::isfinite(inv_transition_xy_sigma_squared_) &&
      inv_transition_xy_sigma_squared_ > 0.0 &&
      std::isfinite(inv_direction_sigma_squared_) &&
      inv_direction_sigma_squared_ > 0.0;
  if (!finite_derived) {
    throw std::invalid_argument(
        "StateCostSettings radii/sigmas are outside the supported range");
  }
}

inline const std::vector<Config> &CostFunction::context() const {
  return context_.failed_poses;
}

inline const FailureCostContext &CostFunction::failure_context() const {
  return context_;
}

inline const std::vector<FailedTransition> &
CostFunction::failed_transitions() const {
  return context_.failed_transitions;
}

inline const StateCostSettings &CostFunction::settings() const {
  return settings_;
}

inline double CostFunction::state_cost(const Config &q) const {
  if (context_.failed_poses.empty() || settings_.state_cost_peak == 0.0 ||
      settings_.max_state_cost == 0.0) {
    return 0.0;
  }

  double total = 0.0;
  for (const Config &failed : context_.failed_poses) {
    const double dx = q.x - failed.x;
    const double dy = q.y - failed.y;
    const double distance_xy_squared = dx * dx + dy * dy;
    if (distance_xy_squared >= avoid_radius_xy_squared_) continue;

    total += settings_.state_cost_peak *
             std::exp(-0.5 * distance_xy_squared * inv_xy_sigma_squared_);
    if (total >= settings_.max_state_cost) {
      return settings_.max_state_cost;
    }
  }
  return total;
}

inline double CostFunction::transition_cost(const Config &q,
                                            double direction_x,
                                            double direction_y) const {
  if (prepared_transitions_.empty() ||
      settings_.transition_cost_peak == 0.0 ||
      settings_.max_transition_cost == 0.0) {
    return 0.0;
  }

  double total = 0.0;
  for (const PreparedTransition &failed : prepared_transitions_) {
    const double from_start_x = q.x - failed.start_x;
    const double from_start_y = q.y - failed.start_y;
    const double projection = std::clamp(
        from_start_x * failed.direction_x +
            from_start_y * failed.direction_y,
        0.0, failed.length);
    const double closest_x =
        failed.start_x + projection * failed.direction_x;
    const double closest_y =
        failed.start_y + projection * failed.direction_y;
    const double spatial_dx = q.x - closest_x;
    const double spatial_dy = q.y - closest_y;
    const double distance_xy_squared =
        spatial_dx * spatial_dx + spatial_dy * spatial_dy;
    if (distance_xy_squared >= transition_radius_xy_squared_) continue;

    const double cross =
        direction_x * failed.direction_y -
        direction_y * failed.direction_x;
    const double dot = direction_x * failed.direction_x +
                       direction_y * failed.direction_y;
    const double direction_difference = std::atan2(std::abs(cross), dot);
    const double normalized_squared =
        distance_xy_squared * inv_transition_xy_sigma_squared_ +
        direction_difference * direction_difference *
            inv_direction_sigma_squared_;
    total += settings_.transition_cost_peak *
             std::exp(-0.5 * normalized_squared);
    if (total >= settings_.max_transition_cost) {
      return settings_.max_transition_cost;
    }
  }
  return total;
}

inline double CostFunction::combined_cost(const Config &q,
                                          double direction_x,
                                          double direction_y) const {
  if (settings_.max_total_cost == 0.0) return 0.0;
  const double total = state_cost(q) +
                       transition_cost(q, direction_x, direction_y);
  return std::min(settings_.max_total_cost, total);
}

inline double CostFunction::edge_cost(const Config &a, const Config &b,
                                      double resolution) const {
  const double base_length = distance(a, b);
  const double extra_length = xy_distance(a, b);
  const std::size_t num_steps =
      segment_interval_count(base_length, resolution);
  if (extra_length <= settings_.min_transition_xy_length ||
      settings_.max_total_cost == 0.0) {
    return base_length;
  }

  const double direction_x = (b.x - a.x) / extra_length;
  const double direction_y = (b.y - a.y) / extra_length;
  double integral = 0.0;
  double previous = combined_cost(a, direction_x, direction_y);
  for (std::size_t i = 1; i <= num_steps; ++i) {
    const double t =
        static_cast<double>(i) / static_cast<double>(num_steps);
    const double current =
        combined_cost(interpolate(a, b, t), direction_x, direction_y);
    integral += 0.5 * (previous + current);
    previous = current;
  }
  const double extra =
      integral * (extra_length / static_cast<double>(num_steps));
  return extra > 0.0 ? base_length + extra : base_length;
}

inline double CostFunction::heuristic_cost(const Config &a,
                                           const Config &b) const {
  return distance(a, b);
}

inline double CostFunction::distance(const Config &a, const Config &b) {
  const double dx = a.x - b.x;
  const double dy = a.y - b.y;
  const double dtheta = normalize_angle(a.theta - b.theta);
  return std::sqrt(dx * dx + dy * dy + 0.1 * dtheta * dtheta);
}

inline double CostFunction::xy_distance(const Config &a, const Config &b) {
  return std::hypot(a.x - b.x, a.y - b.y);
}

inline Config CostFunction::interpolate(const Config &a, const Config &b,
                                        double t) {
  const double dtheta = normalize_angle(b.theta - a.theta);
  return {a.x + t * (b.x - a.x), a.y + t * (b.y - a.y),
          normalize_angle(a.theta + t * dtheta)};
}

inline bool CostFunction::finite_config(const Config &config) {
  return std::isfinite(config.x) && std::isfinite(config.y) &&
         std::isfinite(config.theta);
}

inline double CostFunction::normalize_angle(double angle) {
  return angle - 2.0 * M_PI * std::floor((angle + M_PI) / (2.0 * M_PI));
}

} // namespace object_planner
