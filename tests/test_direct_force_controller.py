from __future__ import annotations

import numpy as np

from feedback_pusht_baseline import (
    DirectForceConfig,
    DirectForceContact,
    PushTDirectForceEnv,
    advance_direct_force_substep,
    predict_direct_force_rollout,
    predict_direct_force_sequence,
    run_direct_force_flow_target,
)
from pusht_adapter import tee_boundary_local


def make_force_contact(env: PushTDirectForceEnv) -> DirectForceContact:
    points, normals = tee_boundary_local(64)
    return DirectForceContact(
        points[0],
        normals[0],
        float(env.block.angle),
    )


def test_direct_force_env_detaches_kinematic_agent() -> None:
    env = PushTDirectForceEnv(obs_type="state", render_mode=None)
    try:
        env.reset(seed=0)
        assert env.agent not in env.space.bodies
        assert len(env.space.bodies) == 1
    finally:
        env.close()


def test_direct_force_step_moves_and_records_force() -> None:
    env = PushTDirectForceEnv(obs_type="state", render_mode=None)
    try:
        env.reset(seed=0)
        contact = make_force_contact(env)
        before = env.current_pose().copy()
        result = advance_direct_force_substep(env, contact, 30.0)
        # Pymunk integrates the position before applying the current force, so
        # the first step changes velocity and the next step changes position.
        advance_direct_force_substep(env, contact, 30.0)
        after = env.current_pose()
        assert float(result["force_magnitude"]) > 0.0
        assert not np.allclose(before, after)
        assert len(env.direct_force_history) == 2
    finally:
        env.close()


def test_target_force_rejects_tangential_motion_and_pulling() -> None:
    env = PushTDirectForceEnv(obs_type="state", render_mode=None)
    try:
        env.reset(seed=0)
        # A normal through the center of gravity can only translate the body.
        contact = DirectForceContact([-15, 45], [-1, 0], env.block.angle)
        _, outward, pose = contact.world_geometry(env)
        tangent = np.array([-outward[1], outward[0]])
        for delta in (10 * outward, 10 * tangent):
            target = pose.copy()
            target[:2] += delta
            result = advance_direct_force_substep(env, contact, 45, target_pose=target)
            np.testing.assert_array_equal(result["force"], [0, 0])
        target = pose.copy()
        target[:2] += -10 * outward + 5 * tangent
        result = advance_direct_force_substep(env, contact, 45, target_pose=target)
        assert result["force"] @ outward < 0
        assert abs(result["force"] @ tangent) < 1e-9
    finally:
        env.close()


def test_fixed_reference_only_supplies_compressive_normal_component() -> None:
    env = PushTDirectForceEnv(obs_type="state", render_mode=None)
    try:
        env.reset(seed=0)
        for turn in (np.pi / 3, np.pi):
            contact = DirectForceContact([-15, 45], [-1, 0], env.block.angle - turn, "fixed")
            result = advance_direct_force_substep(env, contact, 45)
            _, outward, _ = contact.world_geometry(env)
            magnitude = 45 * max(0, np.cos(turn)) * env.block.mass / env.dt
            np.testing.assert_allclose(result["force"], -outward * magnitude, atol=1e-9)
    finally:
        env.close()


def test_release_leaves_existing_dynamics_in_control() -> None:
    env = PushTDirectForceEnv(obs_type="state", render_mode=None)
    try:
        env.reset(seed=0)
        # Nonzero damping exposes a hidden velocity reset at the Flow boundary.
        env.space.damping = 0.8
        env.block.velocity = (10, -3)
        env.block.angular_velocity = 0.5
        initial = (env.dt, env.space.gravity, env.space.damping, env.block.mass, env.block.moment)
        result = run_direct_force_flow_target(
            env, make_force_contact(env), env.current_pose() + [20, 0, 0], max_steps=1,
        )
        assert result["status"] == "direct_force_timeout"
        assert initial == (env.dt, env.space.gravity, env.space.damping, env.block.mass, env.block.moment)
        np.testing.assert_allclose(env.block.velocity, np.array([10, -3]) * 0.8**env.dt)
        np.testing.assert_allclose(env.block.angular_velocity, 0.5 * 0.8**env.dt)
    finally:
        env.close()


def test_direct_force_stops_inside_target_tube() -> None:
    env = PushTDirectForceEnv(obs_type="state", render_mode=None)
    try:
        env.reset(seed=0)
        contact = make_force_contact(env)
        _, outward, _ = contact.world_geometry(env)
        target = env.current_pose().copy()
        target[:2] += (-outward * 5.0).astype(np.float32)
        result = run_direct_force_flow_target(
            env,
            contact,
            target,
            config=DirectForceConfig(point_speed_pixels_per_second=45.0),
            max_steps=60,
            min_steps=0,
        )
        assert result["status"] == "direct_force_target_reached"
        assert bool(result["target_reached"])
        assert np.allclose(np.asarray(env.block.velocity), 0.0)
        assert abs(float(env.block.angular_velocity)) <= 1e-8
    finally:
        env.close()


def test_shadow_rollout_predicts_direct_force_duration() -> None:
    env = PushTDirectForceEnv(obs_type="state", render_mode=None)
    try:
        env.reset(seed=0)
        contact = make_force_contact(env)
        _, outward, _ = contact.world_geometry(env)
        target = env.current_pose().copy()
        target[:2] += (-outward * 18.0).astype(np.float32)
        config = DirectForceConfig(point_speed_pixels_per_second=45.0)
        result = run_direct_force_flow_target(
            env,
            contact,
            target,
            config=config,
            max_steps=120,
            min_steps=0,
        )
        assert result["prediction_status"] == "predicted_target_reached"
        assert result["predicted_steps"] == result["steps"]
        assert result["predicted_time_seconds"] == result["steps"] * env.dt
        assert result["predicted_distance_pixels"] > 0.0
    finally:
        env.close()


def test_shadow_sequence_rollout_does_not_mutate_env() -> None:
    env = PushTDirectForceEnv(obs_type="state", render_mode=None)
    try:
        env.reset(seed=0)
        contact = make_force_contact(env)
        pose = env.current_pose().copy()
        result = predict_direct_force_sequence(
            env,
            contact,
            np.stack((pose, pose), axis=0),
            config=DirectForceConfig(point_speed_pixels_per_second=45.0),
            max_steps=30,
            translation_tolerance=2.0,
            rotation_tolerance=np.deg2rad(2.0),
        )
        assert result["target_reached"]
        assert result["reached_count"] == 2
        assert np.allclose(env.current_pose(), pose)
    finally:
        env.close()


def test_straight_flow_cannot_correct_a_lateral_miss_by_sliding() -> None:
    # Seed 0, original window 20. The normal takes the body almost the
    # requested distance but leaves a lateral error outside the 2 px tube.
    env = PushTDirectForceEnv(obs_type="state", render_mode=None)
    try:
        env.reset(seed=0)
        env.block.angle = -5.52109814
        env.block.position = (461.95407104, 449.03948975)
        contact = DirectForceContact([-15, 44.0625], [-1, 0], env.block.angle)
        target = np.array([473.17700195, 463.05627441, 0.78539801])
        result = run_direct_force_flow_target(env, contact, target, max_steps=120, min_steps=0)
        assert not result["target_reached"]
        assert result["translation_error"] > 2.0
        assert result["rotation_error"] <= np.deg2rad(2)
        assert abs(result["target_distance_pixels"] - result["distance_pixels"]) < 0.5
        assert result["steps"] == result["predicted_steps"]
        assert result["time_seconds"] == result["predicted_time_seconds"]
        assert abs(result["distance_pixels"] - result["predicted_distance_pixels"]) < 1e-5
    finally:
        env.close()


def test_turn_across_angle_wrap_keeps_the_same_material_point() -> None:
    env = PushTDirectForceEnv(obs_type="state", render_mode=None)
    try:
        env.reset(seed=0)
        env.block.angle = -3.012709617614746
        env.block.position = (257.4090270996094, 284.70318603515625)
        contact = DirectForceContact([60, 30], [0.5, np.sqrt(0.75)], env.block.angle)
        # A pose on the path traced by this corner normal at 45 px/s.
        target = np.array([271.79938, 294.17563, 3.061676686])
        before = env.current_pose().copy()
        config = DirectForceConfig()
        prediction = predict_direct_force_rollout(
            env, contact, target, config=config, max_steps=120,
            translation_tolerance=2, rotation_tolerance=np.deg2rad(2),
        )
        np.testing.assert_array_equal(env.current_pose(), before)
        assert not env.direct_force_history
        anchors = []
        normals = []
        velocities = []

        def record_anchor(phase, point):
            anchors.append(env.block.local_to_world((60, 30)))
            normals.append(contact.world_geometry(env)[1])
            velocities.append([*env.block.velocity, env.block.angular_velocity])

        result = run_direct_force_flow_target(
            env, contact, target, config=config, max_steps=120, min_steps=0,
            on_step=record_anchor,
        )
        assert result["target_reached"] and prediction["target_reached"]
        assert result["steps"] == prediction["steps"] <= 120
        assert result["translation_error"] <= 2
        assert result["rotation_error"] <= np.deg2rad(2)
        np.testing.assert_allclose(prediction["pose"], result["pose"], atol=1e-5)
        history = np.asarray(env.direct_force_history)
        np.testing.assert_allclose(history[:, 1:3], anchors, rtol=0, atol=1e-9)
        force = history[:, 3:5]
        magnitude = np.linalg.norm(force, axis=1)
        assert np.count_nonzero(magnitude) > 10
        np.testing.assert_allclose(force, -np.asarray(normals) * magnitude[:, None], atol=1e-9)
        # With PushT's native zero damping the previous velocity is consumed
        # before each force update. No extra torque or velocity reset is needed.
        arm = np.array([60, 30]) - np.asarray(env.block.center_of_gravity)
        torque = -np.cross(arm, contact.outward_normal_local) * magnitude
        np.testing.assert_allclose(np.asarray(velocities)[:, :2], force * env.dt / env.block.mass, atol=1e-10)
        np.testing.assert_allclose(np.asarray(velocities)[:, 2], torque * env.dt / env.block.moment, atol=1e-10)
        assert magnitude[-1] == 0.0
        np.testing.assert_array_equal(velocities[-1], [0, 0, 0])
        assert np.linalg.norm(history[:, 3:5], axis=1).max() <= config.maximum_force
        assert history[:, 5].max() <= config.point_speed_pixels_per_second + 1e-6
    finally:
        env.close()


def test_force_limits_and_step_budget_cannot_report_success() -> None:
    env = PushTDirectForceEnv(obs_type="state", render_mode=None)
    try:
        for limit, budget, expected in [(0.0, 120, "stalled"), (50.0, 8, "timeout")]:
            env.reset(seed=0)
            contact = make_force_contact(env)
            target = env.current_pose() + [18.0, 0.0, 0.0]
            result = run_direct_force_flow_target(
                env, contact, target, config=DirectForceConfig(maximum_force=limit),
                max_steps=budget, min_steps=0,
            )
            assert result["status"] == "direct_force_" + expected
            assert result["prediction_status"] == "predicted_" + expected
            assert result["steps"] == result["predicted_steps"] <= budget
            assert not result["target_reached"]
            assert result["translation_error"] > 2
            assert np.linalg.norm(np.asarray(env.direct_force_history)[:, 3:5], axis=1).max() <= limit + 1e-6
    finally:
        env.close()
