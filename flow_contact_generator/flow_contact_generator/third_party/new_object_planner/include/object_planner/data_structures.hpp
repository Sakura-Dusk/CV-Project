#pragma once

#include <Eigen/Dense>

#include <utility>
#include <vector>

namespace object_planner {

struct Config {
  double x, y, theta;
  Config(double x_ = 0.0, double y_ = 0.0, double t = 0.0)
      : x(x_), y(y_), theta(t) {}
};

// One ordered object transition rejected by the low-level push checker.
// Directional failure cost uses start -> goal; reversing the endpoints is a
// different transition.
struct FailedTransition {
  Config start;
  Config goal;

  FailedTransition(Config start_ = {}, Config goal_ = {})
      : start(std::move(start_)), goal(std::move(goal_)) {}
};

// The complete, immutable failure-memory snapshot used by one BIT* plan.
struct FailureCostContext {
  std::vector<Config> failed_poses;
  std::vector<FailedTransition> failed_transitions;

  FailureCostContext(std::vector<Config> failed_poses_ = {},
                     std::vector<FailedTransition> failed_transitions_ = {})
      : failed_poses(std::move(failed_poses_)),
        failed_transitions(std::move(failed_transitions_)) {}
};

using Point3D = Eigen::Vector3d;

struct Sphere {
  Point3D center;
  double radius;
};

struct SphereTreeNode {
  Sphere sphere;
  int parent_id = -1;
  int child1_id = -1;
  int child2_id = -1;
};

} // namespace object_planner
