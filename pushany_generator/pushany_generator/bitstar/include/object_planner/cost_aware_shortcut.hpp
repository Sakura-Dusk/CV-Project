#pragma once

#include "batched_collision_checker.hpp"
#include "cost_function.hpp"
#include "data_structures.hpp"
#include "segment_discretization.hpp"

#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

namespace object_planner {

struct CostAwareShortcutSettings {
  // Disabled by default so existing BIT* callers keep their raw-path
  // behaviour until they opt in.
  bool enabled = false;
  double max_relative_cost_increase = 0.0;
  double absolute_cost_tolerance = 1e-9;
};

enum class CostAwareSimplifyStatus {
  Disabled,
  NoSolution,
  Unchanged,
  Simplified,
  FallbackToRaw,
  InvalidInputPath,
};

struct CostAwareSimplifyStats {
  CostAwareSimplifyStatus status = CostAwareSimplifyStatus::Disabled;

  std::size_t raw_waypoints = 0;
  std::size_t returned_waypoints = 0;
  std::size_t candidate_pairs_tested = 0;
  std::size_t collision_checks = 0;
  std::size_t cost_evaluations = 0;
  std::size_t selected_shortcuts = 0;
  std::size_t removed_waypoints = 0;
  std::size_t passes_executed = 0;

  double raw_cost = std::numeric_limits<double>::infinity();
  double returned_cost = std::numeric_limits<double>::infinity();
};

struct CostAwareShortcutResult {
  std::vector<Config> path;
  CostAwareSimplifyStats stats;
};

inline void validate_cost_aware_shortcut_settings(
    const CostAwareShortcutSettings &settings) {
  if (!std::isfinite(settings.max_relative_cost_increase) ||
      settings.max_relative_cost_increase < 0.0) {
    throw std::invalid_argument(
        "shortcut relative cost increase must be finite and non-negative");
  }
  if (!std::isfinite(settings.absolute_cost_tolerance) ||
      settings.absolute_cost_tolerance < 0.0) {
    throw std::invalid_argument(
        "shortcut absolute cost tolerance must be finite and non-negative");
  }
}

namespace detail {

inline bool finite_config(const Config &config) {
  return std::isfinite(config.x) && std::isfinite(config.y) &&
         std::isfinite(config.theta);
}

inline bool segment_collision_free(
    const Config &a, const Config &b, double resolution,
    const BatchedCollisionChecker &checker) {
  const std::size_t intervals =
      segment_interval_count(CostFunction::distance(a, b), resolution);
  std::vector<Config> segment;
  segment.reserve(intervals + 1);
  for (std::size_t i = 0; i <= intervals; ++i) {
    const double t =
        static_cast<double>(i) / static_cast<double>(intervals);
    segment.push_back(CostFunction::interpolate(a, b, t));
  }
  return !checker.is_path_in_collision(segment);
}

struct CandidateDecision {
  bool accepted = false;
  double cost = std::numeric_limits<double>::infinity();
};

// Narrow test seam for the deterministic farthest-feasible policy.  The
// evaluator is called only for non-adjacent raw indices.
template <class CandidateEvaluator>
inline std::vector<std::size_t> greedy_select_indices(
    std::size_t raw_size, CandidateEvaluator &&evaluate,
    CostAwareSimplifyStats &stats) {
  std::vector<std::size_t> selected_indices;
  if (raw_size == 0) return selected_indices;

  selected_indices.reserve(raw_size);
  selected_indices.push_back(0);
  std::size_t anchor = 0;
  while (anchor + 1 < raw_size) {
    std::size_t selected = anchor + 1;
    for (std::size_t candidate = raw_size - 1;
         candidate > anchor + 1; --candidate) {
      ++stats.candidate_pairs_tested;
      const CandidateDecision decision = evaluate(anchor, candidate);
      if (!decision.accepted || !std::isfinite(decision.cost) ||
          decision.cost < 0.0) {
        continue;
      }
      selected = candidate;
      ++stats.selected_shortcuts;
      break;
    }
    selected_indices.push_back(selected);
    anchor = selected;
  }
  return selected_indices;
}

struct FinalValidation {
  bool accepted = false;
  double cost = std::numeric_limits<double>::infinity();
};

// Second narrow test seam: production supplies a validator that rechecks
// every returned edge and the global budget; tests can force fallback without
// relying on mutable collision-checker state.
template <class FinalValidator>
inline CostAwareShortcutResult finalize_or_fallback(
    const std::vector<Config> &raw_path,
    const std::vector<Config> &candidate_path, double raw_cost,
    FinalValidator &&validate, CostAwareSimplifyStats stats) {
  const FinalValidation validation = validate(candidate_path, stats);
  if (!validation.accepted || !std::isfinite(validation.cost) ||
      validation.cost < 0.0) {
    stats.status = CostAwareSimplifyStatus::FallbackToRaw;
    stats.returned_waypoints = raw_path.size();
    stats.returned_cost = raw_cost;
    stats.selected_shortcuts = 0;
    stats.removed_waypoints = 0;
    return {raw_path, stats};
  }

  stats.returned_waypoints = candidate_path.size();
  stats.removed_waypoints = raw_path.size() - candidate_path.size();
  stats.returned_cost = validation.cost;
  stats.status = stats.removed_waypoints == 0
                     ? CostAwareSimplifyStatus::Unchanged
                     : CostAwareSimplifyStatus::Simplified;
  return {candidate_path, stats};
}

inline CostAwareShortcutResult invalid_input_result(
    CostAwareSimplifyStats stats) {
  stats.status = CostAwareSimplifyStatus::InvalidInputPath;
  stats.returned_waypoints = 0;
  stats.returned_cost = std::numeric_limits<double>::infinity();
  stats.selected_shortcuts = 0;
  stats.removed_waypoints = 0;
  return {{}, stats};
}

} // namespace detail

// Recompute the cost of exactly the supplied path. Invalid path data or a
// non-finite/negative accumulated cost maps to infinity; invalid resolution
// and the per-edge resource limit retain their explicit exceptions.
inline double evaluate_path_cost(const std::vector<Config> &path,
                                 const CostFunction &cost,
                                 double resolution) {
  validate_segment_resolution(resolution);
  if (path.empty()) return std::numeric_limits<double>::infinity();
  for (const Config &config : path) {
    if (!detail::finite_config(config)) {
      return std::numeric_limits<double>::infinity();
    }
  }
  if (path.size() == 1) return 0.0;

  long double total = 0.0L;
  for (std::size_t i = 0; i + 1 < path.size(); ++i) {
    const double edge = cost.edge_cost(path[i], path[i + 1], resolution);
    if (!std::isfinite(edge) || edge < 0.0) {
      return std::numeric_limits<double>::infinity();
    }
    total += static_cast<long double>(edge);
    if (!std::isfinite(total) ||
        total > static_cast<long double>(
                    std::numeric_limits<double>::max())) {
      return std::numeric_limits<double>::infinity();
    }
  }
  return static_cast<double>(total);
}

class CostAwareShortcutSimplifier {
public:
  inline static CostAwareShortcutResult simplify(
      const std::vector<Config> &raw_path,
      const BatchedCollisionChecker &checker, const CostFunction &cost,
      const CostAwareShortcutSettings &settings, double resolution);
};

inline CostAwareShortcutResult CostAwareShortcutSimplifier::simplify(
    const std::vector<Config> &raw_path,
    const BatchedCollisionChecker &checker, const CostFunction &cost,
    const CostAwareShortcutSettings &settings, double resolution) {
  validate_cost_aware_shortcut_settings(settings);
  validate_segment_resolution(resolution);

  CostAwareSimplifyStats stats;
  stats.raw_waypoints = raw_path.size();
  if (raw_path.empty()) {
    stats.status = CostAwareSimplifyStatus::NoSolution;
    return {{}, stats};
  }

  if (!settings.enabled) {
    for (const Config &config : raw_path) {
      if (!detail::finite_config(config)) {
        return detail::invalid_input_result(stats);
      }
    }
    long double total = 0.0L;
    for (std::size_t i = 0; i + 1 < raw_path.size(); ++i) {
      ++stats.cost_evaluations;
      double edge = std::numeric_limits<double>::infinity();
      try {
        edge = cost.edge_cost(raw_path[i], raw_path[i + 1], resolution);
      } catch (const std::length_error &) {
        return detail::invalid_input_result(stats);
      } catch (const std::invalid_argument &) {
        return detail::invalid_input_result(stats);
      }
      if (!std::isfinite(edge) || edge < 0.0) {
        return detail::invalid_input_result(stats);
      }
      total += static_cast<long double>(edge);
      if (!std::isfinite(total) ||
          total > static_cast<long double>(
                      std::numeric_limits<double>::max())) {
        return detail::invalid_input_result(stats);
      }
    }
    const double raw_cost = static_cast<double>(total);
    stats.status = CostAwareSimplifyStatus::Disabled;
    stats.returned_waypoints = raw_path.size();
    stats.raw_cost = raw_cost;
    stats.returned_cost = raw_cost;
    return {raw_path, stats};
  }

  stats.passes_executed = 1;
  for (const Config &config : raw_path) {
    if (!detail::finite_config(config)) {
      return detail::invalid_input_result(stats);
    }
  }
  if (raw_path.size() == 1) {
    ++stats.collision_checks;
    if (checker.is_path_in_collision({raw_path.front()})) {
      return detail::invalid_input_result(stats);
    }
    stats.status = CostAwareSimplifyStatus::Unchanged;
    stats.returned_waypoints = 1;
    stats.raw_cost = 0.0;
    stats.returned_cost = 0.0;
    return {raw_path, stats};
  }

  const std::size_t n = raw_path.size();
  std::vector<double> raw_edge_costs(n - 1, 0.0);
  std::vector<long double> prefix(n, 0.0L);
  for (std::size_t i = 0; i + 1 < n; ++i) {
    ++stats.collision_checks;
    try {
      if (!detail::segment_collision_free(
              raw_path[i], raw_path[i + 1], resolution, checker)) {
        return detail::invalid_input_result(stats);
      }
    } catch (const std::length_error &) {
      return detail::invalid_input_result(stats);
    } catch (const std::invalid_argument &) {
      return detail::invalid_input_result(stats);
    }

    ++stats.cost_evaluations;
    double edge = std::numeric_limits<double>::infinity();
    try {
      edge = cost.edge_cost(raw_path[i], raw_path[i + 1], resolution);
    } catch (const std::length_error &) {
      return detail::invalid_input_result(stats);
    } catch (const std::invalid_argument &) {
      return detail::invalid_input_result(stats);
    }
    if (!std::isfinite(edge) || edge < 0.0) {
      return detail::invalid_input_result(stats);
    }

    raw_edge_costs[i] = edge;
    prefix[i + 1] =
        prefix[i] + static_cast<long double>(raw_edge_costs[i]);
    if (!std::isfinite(prefix[i + 1])) {
      return detail::invalid_input_result(stats);
    }
  }
  if (prefix.back() >
      static_cast<long double>(std::numeric_limits<double>::max())) {
    return detail::invalid_input_result(stats);
  }
  const double raw_cost = static_cast<double>(prefix.back());
  stats.raw_cost = raw_cost;

  const auto evaluate_candidate =
      [&](std::size_t i, std::size_t j) -> detail::CandidateDecision {
    const long double old_cost_ld = prefix[j] - prefix[i];
    if (!std::isfinite(old_cost_ld) || old_cost_ld < 0.0L ||
        old_cost_ld >
            static_cast<long double>(std::numeric_limits<double>::max())) {
      return {};
    }
    const double old_cost = static_cast<double>(old_cost_ld);
    const double span_fraction =
        static_cast<double>(j - i) / static_cast<double>(n - 1);
    const double local_absolute_budget =
        settings.absolute_cost_tolerance * span_fraction;
    if (!std::isfinite(local_absolute_budget)) {
      throw std::invalid_argument(
          "local absolute shortcut budget overflow");
    }
    const double relative_factor =
        1.0 + settings.max_relative_cost_increase;
    const double allowed_cost =
        old_cost * relative_factor + local_absolute_budget;
    if (!std::isfinite(relative_factor) || !std::isfinite(allowed_cost)) {
      throw std::invalid_argument("shortcut cost budget overflow");
    }

    const double geometric_lower_bound =
        CostFunction::distance(raw_path[i], raw_path[j]);
    if (!std::isfinite(geometric_lower_bound) ||
        geometric_lower_bound > allowed_cost) {
      return {};
    }

    ++stats.collision_checks;
    try {
      if (!detail::segment_collision_free(
              raw_path[i], raw_path[j], resolution, checker)) {
        return {};
      }
    } catch (const std::length_error &) {
      // A too-long non-adjacent candidate is unusable, but closer candidates
      // may still fit the resource budget.
      return {};
    } catch (const std::invalid_argument &) {
      return {};
    }

    ++stats.cost_evaluations;
    double shortcut_cost = std::numeric_limits<double>::infinity();
    try {
      shortcut_cost =
          cost.edge_cost(raw_path[i], raw_path[j], resolution);
    } catch (const std::length_error &) {
      return {};
    } catch (const std::invalid_argument &) {
      return {};
    }
    if (!std::isfinite(shortcut_cost) || shortcut_cost < 0.0 ||
        shortcut_cost > allowed_cost) {
      return {};
    }
    return {true, shortcut_cost};
  };

  const std::vector<std::size_t> selected_indices =
      detail::greedy_select_indices(n, evaluate_candidate, stats);
  std::vector<Config> simplified;
  simplified.reserve(selected_indices.size());
  for (const std::size_t index : selected_indices) {
    simplified.push_back(raw_path[index]);
  }

  const double relative_factor =
      1.0 + settings.max_relative_cost_increase;
  const double global_allowed_cost =
      raw_cost * relative_factor + settings.absolute_cost_tolerance;
  if (!std::isfinite(relative_factor) ||
      !std::isfinite(global_allowed_cost)) {
    throw std::invalid_argument("global shortcut budget overflow");
  }

  const auto final_validator =
      [&](const std::vector<Config> &candidate,
          CostAwareSimplifyStats &validation_stats)
      -> detail::FinalValidation {
    long double returned_cost_ld = 0.0L;
    for (std::size_t i = 0; i + 1 < candidate.size(); ++i) {
      ++validation_stats.collision_checks;
      try {
        if (!detail::segment_collision_free(
                candidate[i], candidate[i + 1], resolution, checker)) {
          return {};
        }
      } catch (const std::length_error &) {
        return {};
      } catch (const std::invalid_argument &) {
        return {};
      }

      ++validation_stats.cost_evaluations;
      double edge = std::numeric_limits<double>::infinity();
      try {
        edge = cost.edge_cost(candidate[i], candidate[i + 1], resolution);
      } catch (const std::length_error &) {
        return {};
      } catch (const std::invalid_argument &) {
        return {};
      }
      if (!std::isfinite(edge) || edge < 0.0) return {};
      returned_cost_ld += static_cast<long double>(edge);
      if (!std::isfinite(returned_cost_ld) ||
          returned_cost_ld >
              static_cast<long double>(
                  std::numeric_limits<double>::max())) {
        return {};
      }
    }
    const double returned_cost =
        static_cast<double>(returned_cost_ld);
    if (returned_cost > global_allowed_cost) return {};
    return {true, returned_cost};
  };

  return detail::finalize_or_fallback(
      raw_path, simplified, raw_cost, final_validator, stats);
}

} // namespace object_planner
