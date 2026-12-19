"""Regression tests for planning and executing continuous inward-normal strokes."""
from unittest.mock import Mock

import numpy as np
import pytest
import torch

from adaptive_force_trajectory import NormalPushPlanner
from feedback_pusht_baseline import DirectForceConfig, PushTDirectForceEnv
from models import FlowContactModel, FlowContactModelConfig
from pusht_flow_contact_viz import RigidFlowBiasCache, parse_args, predict_single_flow_scores


@pytest.fixture
def env():
    plant = PushTDirectForceEnv(obs_type="state", render_mode=None)
    plant.reset(seed=0)
    plant.block.angle = 0.0
    plant.block.position = (256, 256)
    try:
        yield plant
    finally:
        plant.close()


def controller(env):
    # Two opposite faces through the COG, one perpendicular face and one pad.
    return NormalPushPlanner(
        env,
        np.array([[-15, 45], [15, 45], [0, 0], [0, 0]]),
        np.array([[-1, 0], [1, 0], [0, -1], [0, 0]]),
        DirectForceConfig(), tolerance=10,
    )


def test_long_push_does_not_reselect_at_progress_checks(env):
    planner = controller(env)
    before = env.current_pose().copy()
    # The highest network score pushes backwards. The padding row scores high too.
    score = Mock(return_value=np.array([0.5, 1., 0., 1.]))
    plan = planner.plan(np.linspace(before, before + [135, 0, 0], 16), score)
    assert not env.direct_force_history
    np.testing.assert_array_equal(env.current_pose(), before)
    assert len(plan.strokes) == 1 and plan.strokes[0].index == 0
    result = planner.execute(env, plan, 0, check_steps=30)
    assert result["status"] == "stroke_complete"
    assert result["steps"] == 301
    assert result["max_path_error_pixels"] < 1e-6
    np.testing.assert_allclose(env.current_pose(), before + [135, 0, 0], atol=1e-5)
    assert score.call_count == 8
    assert result["first_flow"] == 1 and result["last_flow"] == result["reference_flows"] == 8
    assert result["first_control"] == 1 and result["last_control"] == result["reference_controls"] == 32
    for i, call in enumerate(score.call_args_list):
        np.testing.assert_allclose(call.args, plan.flow_poses[i:i + 2])
    assert not np.any(env.block.velocity)


def test_reference_bend_is_not_shortcut_to_endpoint(env):
    planner = controller(env)
    path = np.array([[256, 256, 0], [346, 256, 0], [346, 346, 0]])
    plan = planner.plan(path, lambda a, b: np.ones(4))
    np.testing.assert_array_equal(plan.offsets, [0, 6, 12])
    np.testing.assert_allclose(plan.flow_poses[plan.offsets], path)
    assert [(s.index, s.segment) for s in plan.strokes] == [(0, 0), (2, 1)]
    for i in range(2):
        result = planner.execute(env, plan, i, check_steps=120)
        assert result["status"] == "stroke_complete"
        assert result["first_flow"] == 1 + i * 6
        assert result["last_flow"] == 6 + i * 6
        assert result["first_control"] == 1 + i * 21
        assert result["last_control"] == 21 + i * 21
        np.testing.assert_allclose(env.current_pose(), path[i + 1], atol=1e-5)


@pytest.mark.parametrize("translation", [0, 53])
def test_flow_limits_apply_to_rotating_material_points_across_wrap(env, translation):
    planner = controller(env)
    planner.points[-1] = [1e5, 1e5]  # padding must not affect sampling
    start = np.array([300, 300, np.deg2rad(171) * planner.radius])
    end = start + [translation, 0, np.deg2rad(19) * planner.radius]
    path = np.stack((planner.pose(start), planner.pose(end)))
    path[-1, 2] -= 2 * np.pi
    previous = 0
    for step, angle in [(5, 2), (2.5, 1)]:
        plan = planner.plan(path, lambda a, b: np.ones(4), flow_step=step, flow_angle=np.deg2rad(angle))
        assert previous < len(plan.control_poses) < 50
        previous = len(plan.control_poses)
        np.testing.assert_allclose(plan.control_poses[plan.control_offsets], plan.flow_poses)
        np.testing.assert_allclose(plan.path[[0, -1]], [start, end])
        turns = np.rad2deg(np.diff(plan.control_poses[:, 2]))
        assert -1e-8 <= turns.min() <= turns.max() <= angle + 1e-8
        assert turns.sum() == pytest.approx(19)
        points = planner.points[planner.valid]
        world = []
        for x, y, theta in plan.control_poses:
            c, s = np.cos(theta), np.sin(theta)
            world.append(points @ np.array([[c, s], [-s, c]]) + [x, y])
        assert np.linalg.norm(np.diff(world, axis=0), axis=-1).max() <= step + 1e-8


def test_generator_clips_independently_and_control_density_does_not_change_plan(env):
    from pusht_generator.pusht_generator.generate import PLANNER_CENTER, world

    planner = controller(env)
    start = env.current_pose()
    goal = start + [91, 0, 0.35]
    predictions = []
    for step, angle in [(5, 2), (3, 1)]:
        score = Mock(return_value=np.arange(4) / 4)
        plan = planner.plan([start, goal], score, flow_step=step, flow_angle=np.deg2rad(angle))
        centers = np.array([world(PLANNER_CENTER, q) for q in plan.flow_poses])
        motion = np.linalg.norm(np.diff(centers, axis=0), axis=1)
        assert score.call_count == len(motion) == 5
        np.testing.assert_allclose(motion[:-1], 17)
        assert 0 < motion[-1] < 17
        np.testing.assert_allclose(np.diff(plan.flow_poses[:, 2]), [0.21, 0.14, 0, 0, 0], atol=1e-12)
        for i, boundary in enumerate(plan.control_offsets[:-1]):
            flow, control, error = plan.project(0, plan.path[boundary])
            assert (flow, control) == (i, boundary)
            assert error == pytest.approx(0.)
        predictions.append(plan)
    a, b = predictions
    assert len(a.path) < len(b.path)
    np.testing.assert_array_equal(a.flow_poses, b.flow_poses)
    np.testing.assert_array_equal(a.flow_scores, b.flow_scores)
    assert a.strokes
    assert [(s.index, len(s.states)) for s in a.strokes] == [(s.index, len(s.states)) for s in b.strokes]


def test_partial_flow_score_and_lateral_correction():
    scores = np.array([[1., 0.], [0., 1.], [1., 0.]])
    stops = np.array([[0., 1., 2., 2.5], [0., 1., 2., 2.5]])
    actual = NormalPushPlanner._flow_confidence(scores, np.arange(4), 0.5, stops)
    np.testing.assert_allclose(actual, [[1., 1., 1/3, 0.5], [0., 0., 2/3, 0.5]])
    unequal = NormalPushPlanner._flow_confidence(
        scores[:2], np.array([0., 17., 20.]), 5., np.full((2, 1), 20.),
    )
    np.testing.assert_allclose(unequal[:, 0], [12/15, 3/15])


def test_later_flow_scores_influence_the_single_contact(env):
    # Both inward normals give the same motion. The first Flow favors point 0.
    planner = NormalPushPlanner(
        env, np.array([[-15, 45], [-30, 45]]), np.array([[-1, 0], [-1, 0]]),
        DirectForceConfig(),
    )
    start = env.current_pose()
    path = [start, start + [49, 0, 0]]
    score = Mock(side_effect=[[1, 0], [0, 1], [0, 1]])
    plan = planner.plan(path, score)
    assert score.call_count == 3 and len(plan.strokes) == 1
    assert plan.strokes[0].index == 1
    assert planner.plan(path, lambda a, b: [1, 0]).strokes[0].index == 0


@pytest.mark.parametrize("options, limits", [
    ([], (5, 2)),
    (["--push-backend", "normal", "--adaptive-policy", "waypoint"], (17, 12.03)),
    (["--push-backend", "force"], (5, 2)),
    (["--push-backend", "force", "--adaptive-policy", "waypoint"], (17, 12.03)),
    (["--push-backend", "force", "--flow-step", "3", "--flow-angle-deg", "1"], (3, 1)),
])
def test_flow_cli_defaults(monkeypatch, options, limits):
    monkeypatch.setattr("sys.argv", ["viz", "--env", "feedback", *options])
    args = parse_args()
    assert (args.flow_step, args.flow_angle_deg) == limits


def test_bias_reuse_preserves_independent_scores_and_resets_on_turn():
    config = FlowContactModelConfig(
        point_count=6, base_point_count=4, local_width=8, hidden_width=16,
        transformer_layers=2, attention_heads=2, feed_forward_width=32, knn_neighbors=3,
    )
    model = FlowContactModel(config).eval()
    points = np.array([[-2, -1], [2, -1], [2, 1], [-2, 1], [2, 1], [0, 0]], dtype=np.float32)
    normals = np.array([[0, -1], [1, 0], [0, 1], [-1, 0], [1, 0], [0, 0]], dtype=np.float32)
    cache = RigidFlowBiasCache()
    source = np.zeros(3)
    first = model.transformer[0].attention
    for i, target in enumerate(([1, 0, 0.1], [0, 1, 0.1], [0, 1, 0.2])):
        query = (model, source, np.array(target), points, normals, np.zeros(2),
                 np.linalg.norm(normals, axis=1) > 0.5, torch.device("cpu"))
        before = cache.biases.get(first)
        cached = predict_single_flow_scores(*query, cache=cache)[0]
        fresh = predict_single_flow_scores(*query)[0]
        np.testing.assert_allclose(cached, fresh, atol=1e-6)
        assert (cache.biases[first] is before) == (i == 1)


@pytest.mark.parametrize("mode", ["follow", "fixed"])
def test_angular_wrap_and_offset_force_match_native_physics(env, mode):
    env.block.angle = np.pi - 0.02
    controller = NormalPushPlanner(
        env, np.array([[-15, 20]]), np.array([[-1, 0]]), DirectForceConfig(mode=mode),
    )
    source = env.current_pose().astype(float)
    target = controller.pose(controller.rollouts(controller.state(source), 80)[0, -1])
    target[2] -= 2 * np.pi
    plan = controller.plan([source, target], lambda a, b: np.ones(1))
    assert len(plan.strokes) == 1
    result = controller.execute(env, plan, 0, check_steps=30)
    assert result["status"] == "stroke_complete"
    assert result["max_prediction_error_pixels"] < 1e-4
    assert result["steps"] == 81
    assert env.block.angle > np.pi


def test_disturbance_aborts_stroke_and_releases_before_new_plan(env):
    planner = controller(env)
    goal = env.current_pose() + [90, 0, 0]
    plan = planner.plan([env.current_pose(), goal], lambda a, b: np.ones(4))

    def disturb(point):
        if len(env.direct_force_history) == 10:
            env.block.position += (0, 12)

    result = planner.execute(env, plan, 0, check_steps=120, on_step=disturb)
    assert result["status"] == "outside_path"
    assert result["steps"] == 11
    assert not np.any(env.block.velocity)
    assert not np.any(env.direct_force_history[-1][3:5])
    assert planner.execute(env, plan, 0, 120)["steps"] == 0
    new = planner.plan([env.current_pose(), goal], lambda a, b: np.ones(4))
    np.testing.assert_allclose(new.path[0], planner.state(env.current_pose()))


def test_no_feasible_push_does_not_create_empty_actions(env):
    planner = controller(env)
    start = env.current_pose()
    # No candidate supplies force in the negative y direction.
    plan = planner.plan([start, start - [0, 30, 0]], lambda a, b: np.ones(4))
    assert not plan.strokes
    assert not env.direct_force_history
