"""The kinematic circle must produce the requested response via real collision impulses."""

from unittest.mock import patch

import numpy as np
import pytest
from pymunk import Body

from adaptive_force_trajectory import NormalPushPlanner
from adaptive_pusher import TrajectoryPusherEnv
from feedback_pusht_baseline import (
    DirectForceConfig, DirectForceContact, PushTDirectForceEnv, advance_direct_force_substep,
)


@pytest.fixture
def env():
    pusher = TrajectoryPusherEnv(obs_type="state", render_mode=None)
    pusher.reset(seed=0)
    try:
        yield pusher
    finally:
        pusher.close()


def state(env):
    b = env.block
    return np.array([*b.position, b.angle, *b.velocity, b.angular_velocity])


@pytest.mark.parametrize("point,normal,mode,limit", [
    ([-15, 60], [-1, 0], "follow", 10000),
    ([60, 30], [0.5, np.sqrt(0.75)], "follow", 10000),
    ([-60, 0], [-1, 0], "follow", 10000),
    ([60, 0], [0, -1], "fixed", 10000),
    ([-15, 120], [-0.5, np.sqrt(0.75)], "follow", 800),
])
def test_native_impulse_matches_direct_force_each_tick(env, point, normal, mode, limit):
    direct = PushTDirectForceEnv(obs_type="state", render_mode=None)
    direct.reset(seed=0)
    config = DirectForceConfig(mode=mode, maximum_force=limit)
    contact = DirectForceContact(point, normal, env.block.angle, mode)
    assert env.agent in env.space.bodies
    assert env.agent.body_type == Body.KINEMATIC
    try:
        env.prepare(contact, config)
        assert env.failure is None
        assert not env.contact_events
        np.testing.assert_array_equal(state(env), state(direct))
        for tick in range(301):
            release = tick == 300
            step = advance_direct_force_substep(
                direct, contact, 0 if release else 45, maximum_force=limit,
            )
            env.advance(config, release)
            assert env.failure is None
            assert len(env.contact_events) == tick + 1
            local = env.block.world_to_local(env.body_point)
            np.testing.assert_allclose(local, point, atol=1e-6, rtol=0.)
            np.testing.assert_allclose(env.last_impulse, step["force"] * env.dt, atol=2e-6, rtol=0.)
            np.testing.assert_allclose(state(env), state(direct), atol=1e-5, rtol=0.)
        assert env.measurements.driven_steps == 300
        assert env.measurements.max_slip_speed < 1e-5
        assert env.measurements.max_impulse_angle_degrees < 1e-5
        assert env.block.velocity.length < 1e-8
    finally:
        direct.close()


def test_pusher_reachability_and_real_contact_transfer(env):
    points = np.array([[15.9375, 30], [-15, 60], [60, 0], [0, 0]])
    normals = np.array([[0, 1], [-1, 0], [1, 0], [0, -1]])
    planner = NormalPushPlanner(env, points, normals, DirectForceConfig(),
                                reachability_mask=np.array([True, True, True, False]))
    assert planner.valid.tolist() == [1, 2]
    for i in (1, 2):
        initial = state(env)
        count = len(env.contact_events)
        phases = []
        c = DirectForceContact(points[i], normals[i], env.block.angle)
        env.prepare(c, planner.config, phases.append)
        assert env.failure is None
        assert "approach" in phases and "transit" in phases
        assert ("withdraw" in phases) == (i == 2)
        assert len(env.contact_events) == count
        np.testing.assert_allclose(state(env), initial, atol=1e-9)
        env.advance(planner.config, False)
        env.advance(planner.config, True)
        assert env.failure is None
        env.prepare(c, planner.config, phases.append)
        assert env.measurements.transit_steps == 0


def test_displaced_pusher_aborts_instead_of_chasing_anchor(env):
    planner = NormalPushPlanner(env, np.array([[-15., 65.]]), np.array([[-1., 0.]]), DirectForceConfig())
    start = env.current_pose()
    end = planner.pose(planner.rollouts(planner.state(start), 100)[0, -1])
    plan = planner.plan([start, end], lambda *_: np.ones(1))

    def disturb(point):
        if env.measurements.driven_steps == 10:
            env.agent.position += (0, 0.5)

    with patch("adaptive_force_trajectory.advance_direct_force_substep", side_effect=AssertionError):
        result = planner.execute(env, plan, 0, 120, on_step=disturb)
    assert result["status"] == "contact_lost"
    assert result["steps"] == result["driven_steps"] == 10
    assert env.agent.velocity.length == 0
    assert env.locked is None


def test_wrong_manifold_stops_before_applying_pressure(env):
    c = DirectForceContact([-15, 65], [-1, 0], env.block.angle)
    config = DirectForceConfig()
    env.prepare(c, config)
    original = env._anchor(c)
    # Feed the collision solver an off-anchor destination even though the
    # initial position was valid. The manifold check must catch the change.
    with patch.object(env, "_anchor", return_value=original + (0, 0.5)):
        env.advance(config, False)
    assert env.failure == "contact_switched"
    assert env.measurements.driven_steps == 0
    assert env.block.velocity.length == 0


def test_missing_collision_is_not_a_successful_geometric_contact(env):
    c = DirectForceContact([-15, 65], [-1, 0], env.block.angle)
    config = DirectForceConfig()
    env.prepare(c, config)
    with patch.object(env, "_anchor", return_value=env._anchor(c) - (0.01, 0)):
        env.advance(config, False)
    assert env.failure == "contact_lost"
    assert env.measurements.contact_steps == 0
    assert env.block.velocity.length == 0
