// Thin stdin/stdout adapter to Yuan's unmodified header-only SE(2) object planner.
#include "object_planner/bit_star.hpp"
#include "object_planner/sphere_tree_builder.hpp"
#include <iomanip>
#include <iostream>
using namespace object_planner;

int main() {
    Config start, goal;
    int count;
    if (!(std::cin >> start.x >> start.y >> start.theta >> goal.x >> goal.y >> goal.theta >> count) || count < 3)
        return 2;
    std::vector<Point3D> body, walls;
    for (int i = 0; i < count; ++i) {
        double x, y;
        if (!(std::cin >> x >> y)) return 2;
        body.emplace_back(x, y, 0);
    }
    for (int i = 5; i <= 506; i += 2) {
        for (int border : {5, 506}) {
            walls.emplace_back(i / 512., border / 512., 0);
            walls.emplace_back(border / 512., i / 512., 0);
        }
    }
    auto tree = SphereTreeBuilder::build(body);
    BatchedCollisionChecker collision(tree, walls, .008f);
    BITStarPlanner planner(&collision, {0., 0., -M_PI}, {1., 1., M_PI});
    BITStarPlanner::PlanParams params;
    params.max_batches = 20;
    params.samples_per_batch = 200;
    params.shortcut_simplification.enabled = true;
    auto path = planner.plan(start, goal, params);
    if (path.size() < 2) return 3;
    std::cout << std::setprecision(16);
    for (const auto &p : path) std::cout << p.x << " " << p.y << " " << p.theta << "\n";
}
