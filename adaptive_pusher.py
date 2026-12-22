"""Kinematic circle actuator for the normal-stroke PushT trajectory planner."""

from __future__ import annotations

from dataclasses import dataclass
from math import atan2, cos, degrees

import numpy as np
from pymunk import Vec2d
from shapely.geometry import LineString, Polygon

from feedback_pusht_baseline import DirectForceConfig, DirectForceContact, PushTFeedbackEnv
from pusht_adapter import PusherTransitPlanner, tee_outline_local


# Positive overlap keeps contact detection stable, well below Chipmunk's
# native 0.1 px collision slop. No position correction or preload is needed.
OVERLAP = 0.001
POINT_TOLERANCE = 1e-4
DIRECTION_TOLERANCE = 1e-6  # unit vector distance, approximately radians


@dataclass
class PusherMeasurements:
    transit_steps: int = 0
    contact_steps: int = 0
    driven_steps: int = 0
    max_contact_error_pixels: float = 0.
    max_normal_error_degrees: float = 0.
    max_impulse_angle_degrees: float = 0.
    max_impulse_error: float = 0.
    max_slip_speed: float = 0.


class _CircleTransitPlanner(PusherTransitPlanner):
    """Check the full swept disk, including the rounded corners of the offset."""

    def _segment_is_free(self, start, end):
        return self.polygon.distance(LineString([start, end])) > self.env.radius + self.safety_margin


class TrajectoryPusherEnv(PushTFeedbackEnv):
    """Use the original kinematic circle and the stock Pymunk contact solver."""

    show_contact_trail = False

    def __init__(self, *args, safety_margin=4.0, **kwargs):
        self.safety_margin = float(safety_margin)
        if not np.isfinite(self.safety_margin) or self.safety_margin < 0:
            raise ValueError("Pusher safety margin must be finite and nonnegative")
        super().__init__(*args, **kwargs)

    def _setup(self):
        super()._setup()
        self.radius = float(next(iter(self.agent.shapes)).radius)
        self.transit = _CircleTransitPlanner(self, safety_margin=self.safety_margin)
        self.locked = None
        self.driving = False
        self.transferring = False
        self.last_impulse = None
        self.failure = None
        self.measurements = PusherMeasurements()
        self.last_transit_path = None
        self.planned_transit_path = None
        self.collision_handeler.pre_solve = self._before_contact

    def _anchor(self, contact):
        point = Vec2d(*contact.point_local)
        normal = Vec2d(*contact.outward_normal_local)
        # Snap template roundoff at a vertex. For an exact face-end normal,
        # bias the circle into the vertex's normal cone by a sub-micropixel
        # to avoid an ambiguous support edge in the collision detector.
        outline = tee_outline_local()
        distances = np.linalg.norm(outline - contact.point_local, axis=1)
        k = int(distances.argmin())
        if distances[k] < POINT_TOLERANCE:
            point = Vec2d(*outline[k])
            if min(abs(normal.x), abs(normal.y)) < 1e-9:
                bisector = (point - Vec2d(*outline[k - 1])).normalized() + (
                    point - Vec2d(*outline[(k + 1) % len(outline)])
                ).normalized()
                normal = (normal + bisector * 1e-8).normalized()
        return point + normal * (self.radius - OVERLAP)

    def ready_position(self, contact):
        center = self._anchor(contact)
        normal = Vec2d(*contact.outward_normal_local)
        return self.block.local_to_world(center + normal * (self.safety_margin + 2. + OVERLAP))

    def available(self, contact):
        """Require a single body-side point and room for a straight approach."""
        center = self.block.local_to_world(self._anchor(contact))
        ready = self.ready_position(contact)
        if not self.transit._point_is_free(ready):
            return False
        hits = []
        for shape in self.block.shapes:
            hit = shape.point_query(center)
            if hit.distance <= self.radius + POINT_TOLERANCE:
                hits.append(hit)
            elif shape.segment_query(ready, center, self.radius).shape is not None:
                return False
        if len(hits) != 1:
            return False
        hit = hits[0]
        local = self.block.world_to_local(hit.point)
        normal = hit.gradient.rotated(-self.block.angle)
        return ((local - Vec2d(*contact.point_local)).length <= POINT_TOLERANCE
                and (normal - Vec2d(*contact.outward_normal_local)).length <= DIRECTION_TOLERANCE)

    def _stop(self):
        self.agent.velocity = (0., 0.)
        self.agent.angular_velocity = 0.

    def _move(self, target, speed, phase, on_move):
        """Execute a straight transfer by bounded kinematic velocity commands."""
        start = np.asarray(self.agent.position)
        self.last_transit_path = np.vstack((start, np.asarray(target))).astype(np.float32)
        length = np.linalg.norm(np.asarray(target) - start)
        count = int(np.ceil(length / (self.dt * speed)))
        self._stop()
        for q in np.linspace(start, target, count + 1)[1:]:
            before = len(self.contact_events)
            self.transferring = True
            try:
                self.step_substep(q, exact_target=True)
            finally:
                self.transferring = False
            self.measurements.transit_steps += 1
            if len(self.contact_events) != before:
                self._stop()
                self.failure = "unexpected_transit_contact"
                return False
            if on_move is not None:
                on_move(phase)
        self._stop()
        return True

    def verify_lock(self):
        """Never pull a displaced pusher back onto the point in one servo tick."""
        if self.locked is None:
            return False
        actual = self.block.world_to_local(self.agent.position)
        if (actual - self.expected_center).length > POINT_TOLERANCE:
            self.failure = "contact_lost"
            self._stop()
            self.locked = None
            return False
        return True

    def prepare(self, contact, config, on_move=None):
        """Withdraw on the old normal and approach the new anchor from outside."""
        self.measurements = PusherMeasurements()
        self.failure = None
        self.last_impulse = None
        if self.locked is not None:
            if not self.verify_lock():
                return
            same = np.array_equal(self.locked.point_local, contact.point_local)
            if same and np.array_equal(self.locked.outward_normal_local, contact.outward_normal_local):
                self.locked = contact
                return
            ready = self.ready_position(self.locked)
            self.locked = None
            if not self._move(ready, 150., "withdraw", on_move):
                return
        if not self.available(contact):
            self.failure = "unreachable_contact"
            return
        ready = np.asarray(self.ready_position(contact))
        start = np.asarray(self.agent.position)
        self.transit.polygon = Polygon([self.block.local_to_world(tuple(q)) for q in tee_outline_local()])
        if not self.transit._point_is_free(start):
            # Reset may put a free pusher inside the path planner's padding.
            nearest = min((s.point_query(tuple(start)) for s in self.block.shapes), key=lambda h: h.distance)
            clear = np.asarray(nearest.point + nearest.gradient * (self.radius + self.safety_margin + 2))
            swept = LineString([start, clear])
            if (self.transit.polygon.distance(swept) <= self.radius
                    or not self.transit._point_is_free(clear)):
                self.failure = "unsafe_pusher_start"
                return
            if not self._move(clear, 150., "withdraw", on_move):
                return
            start = clear
        if self.transit._segment_is_free(start, ready):
            path = [start, ready]
        else:
            try:
                path = self.transit.plan(start, ready)
            except RuntimeError:
                self.failure = "no_pusher_path"
                return
        self.planned_transit_path = np.asarray(path, dtype=np.float32)
        # Remove unnecessary grid waypoints, checking the complete swept circle.
        i = 0
        while i < len(path) - 1:
            j = len(path) - 1
            while j > i + 1 and not self.transit._segment_is_free(path[i], path[j]):
                j -= 1
            if not self._move(path[j], 300., "transit", on_move):
                return
            i = j
        _, outward, _ = contact.world_geometry(self)
        gap = np.clip(self.dt * config.point_speed_pixels_per_second - OVERLAP, 0.01, 0.9)
        # Keep the same side of the vertex's support boundary during approach.
        touch = self.block.local_to_world(self._anchor(contact))
        approach = np.asarray(touch) + outward * (OVERLAP + gap)
        if self._move(approach, 90., "approach", on_move):
            self.locked = contact
            self.expected_center = self.block.world_to_local(tuple(approach))

    def _body_side(self, arbiter):
        a, b = arbiter.shapes
        if a.body is self.block and b.body is self.agent:
            return 1
        if b.body is self.block and a.body is self.agent:
            return -1
        return 0

    def _before_contact(self, arbiter, space, data):
        """Validate the actual manifold before commanding the end-of-step twist.

        Only the kinematic circle is actuated. Every collision goes through
        Pymunk, including unexpected contacts, with all material properties intact.
        """
        side = self._body_side(arbiter)
        if self.transferring and side:
            self._stop()
        if not self.driving or not side:
            return True
        self.manifolds += 1
        points = arbiter.contact_point_set
        if self.manifolds != 1 or len(points.points) != 1:
            self.failure = "multiple_contacts"
        else:
            pair = points.points[0]
            self.body_point = pair.point_a if side == 1 else pair.point_b
            local = self.block.world_to_local(self.body_point)
            drift = (local - Vec2d(*self.locked.point_local)).length
            outward = points.normal * side
            direction = self.inward
            angle = abs(atan2(outward.cross(-direction), outward.dot(-direction)))
            stats = self.measurements
            stats.max_contact_error_pixels = max(stats.max_contact_error_pixels, drift)
            stats.max_normal_error_degrees = max(stats.max_normal_error_degrees, degrees(angle))
            if drift > POINT_TOLERANCE:
                self.failure = "contact_switched"
            elif angle > DIRECTION_TOLERANCE:
                self.failure = "normal_mismatch"
            elif abs(pair.distance + OVERLAP) > POINT_TOLERANCE:
                self.failure = "contact_depth_error"
        if self.failure:
            self._stop()
        else:
            self.agent.velocity = self.center_velocity
            self.agent.angular_velocity = self.spin
        return True

    def _handle_collision(self, arbiter, space, data):
        super()._handle_collision(arbiter, space, data)
        side = self._body_side(arbiter)
        if not self.driving or not side or self.failure:
            return
        stats = self.measurements
        stats.contact_steps += 1
        impulse = arbiter.total_impulse * side
        self.last_impulse = impulse
        error = (impulse - self.inward * self.desired_impulse).length
        stats.max_impulse_error = max(stats.max_impulse_error, error)
        if self.desired_impulse > 1e-8:
            stats.driven_steps += 1
            angle = abs(atan2(impulse.cross(self.inward), impulse.dot(self.inward)))
            stats.max_impulse_angle_degrees = max(stats.max_impulse_angle_degrees, degrees(angle))
            if angle > DIRECTION_TOLERANCE:
                self.failure = "impulse_direction_error"
        relative = (self.agent.velocity_at_world_point(self.body_point)
                    - self.block.velocity_at_world_point(self.body_point))
        slip = abs(relative.cross(self.inward))
        stats.max_slip_speed = max(stats.max_slip_speed, slip)
        if error > 1e-5 * max(1., self.desired_impulse) or slip > 1e-4:
            self.failure = self.failure or "contact_response_error"

    def advance(self, config: DirectForceConfig, release: bool):
        """Follow the same local anchor through the upcoming position integration."""
        if not self.verify_lock():
            self.failure = self.failure or "contact_lost"
            return None
        contact = self.locked
        b = self.block
        dt = float(self.dt)
        angle = b.angle + b.angular_velocity * dt
        cog = b.local_to_world(b.center_of_gravity) + b.velocity * dt
        self.expected_center = self._anchor(contact)
        offset = (self.expected_center - b.center_of_gravity).rotated(angle)
        target = cog + offset
        self.inward = -Vec2d(*contact.outward_normal_local).rotated(angle)
        lever = (Vec2d(*contact.point_local) - b.center_of_gravity).rotated(angle)
        arm = lever.cross(self.inward)
        speed = 0. if release else config.point_speed_pixels_per_second
        if contact.mode == "fixed":
            speed *= max(0., cos(angle - contact.initial_angle))
        inverse_mass = 1. / b.mass + arm**2 / b.moment
        self.desired_impulse = min(speed / inverse_mass, config.maximum_force * dt)
        # Matching the contact's rigid velocity field gives the correct normal
        # speed and cancels tangential relative motion even on a rotating face.
        self.spin = arm * self.desired_impulse / b.moment
        self.center_velocity = self.inward * (self.desired_impulse / b.mass) + offset.perpendicular() * self.spin
        self.manifolds = 0
        self.last_impulse = None
        before = self.measurements.contact_steps
        self.driving = True
        try:
            self.step_substep(target, exact_target=True)
        finally:
            self.driving = False
        if self.measurements.contact_steps == before and not self.failure:
            self.failure = "contact_lost"
        if self.failure:
            self._stop()
            self.locked = None
        return np.asarray(b.local_to_world(tuple(contact.point_local)))
