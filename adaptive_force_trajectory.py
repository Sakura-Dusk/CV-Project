"""Plan long, constant-normal pushes along a PushT pose path."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Callable

import numpy as np

from adaptive_pusher import TrajectoryPusherEnv
from feedback_pusht_baseline import (
    DirectForceConfig,
    DirectForceContact,
    PushTDirectForceEnv,
    advance_direct_force_substep,
)


@dataclass
class NormalStroke:
    index: int
    segment: int
    states: np.ndarray  # predicted after each force has produced its displacement
    score: float


@dataclass
class TrajectoryPlan:
    path: np.ndarray  # dense control reference in COG state space
    control_poses: np.ndarray  # the same reference in body poses
    flow_poses: np.ndarray  # model Flow boundaries, in body poses
    flow_scores: np.ndarray  # one score vector per model Flow
    offsets: np.ndarray  # geometric vertex -> model Flow boundary
    control_offsets: np.ndarray  # model Flow boundary -> control boundary
    tolerance: float
    strokes: list[NormalStroke]

    def project(self, segment: int, state: np.ndarray) -> tuple[int, int, float]:
        """Find the current model Flow, control interval and measured path error."""
        begin, end = self.control_offsets[self.offsets[segment:segment + 2]]
        path = self.path[begin:end + 1]
        lines = np.diff(path, axis=0)
        delta = state - path[:-1]
        fraction = np.sum(delta * lines, axis=1) / np.sum(lines * lines, axis=1)
        residuals = delta - np.clip(fraction, 0, 1)[:, None] * lines
        errors = np.linalg.norm(residuals, axis=1)
        # At a shared boundary select the outgoing interval.
        index = len(errors) - 1 - int(errors[::-1].argmin())
        control = int(begin) + index
        flow = int(self.control_offsets.searchsorted(control, side="right")) - 1
        return flow, control, float(errors[index])


class NormalPushPlanner:
    """Predict the same tool-free, zero-damping dynamics used by PushT.

    State is (world COG x/y, unwrapped angle times radius of gyration).
    Its Euclidean metric measures translation and turning in pixel units.
    """

    def __init__(
        self,
        env: PushTDirectForceEnv | TrajectoryPusherEnv,
        points: np.ndarray,
        normals: np.ndarray,
        config: DirectForceConfig,
        tolerance: float = 15.0,
        reachability_mask: np.ndarray | None = None,
        model_flow_builder: Callable[["NormalPushPlanner", np.ndarray], tuple[np.ndarray, np.ndarray]] | None = None,
    ):
        self.env = env
        self.model_flow_builder = model_flow_builder
        if env.space.damping != 0 or tuple(env.space.gravity) != (0, 0):
            raise ValueError("Normal push planning requires the native PushT dynamics")
        if not np.isfinite(tolerance) or tolerance <= 0:
            raise ValueError("Trajectory tolerance must be positive and finite")
        self.config = config
        self.tolerance = tolerance
        self.dt = float(env.dt)
        block = env.block
        self.cog = np.asarray(block.center_of_gravity, dtype=float)
        self.radius = np.sqrt(block.moment / block.mass)
        self.points = np.asarray(points, dtype=float)
        normals = np.asarray(normals, dtype=float)
        lengths = np.linalg.norm(normals, axis=1)
        self.geometry = lengths > 0.5
        self.reachability_mask = (
            np.ones(len(self.points), dtype=bool)
            if reachability_mask is None
            else np.asarray(reachability_mask, dtype=bool).copy()
        )
        self.eligible = self.geometry & self.reachability_mask
        # Keep the planner independent of the concrete workspace.  PushT and
        # PushAny expose the same small pusher protocol (``available``) while
        # using different collision geometries.
        if isinstance(env, TrajectoryPusherEnv) or (
            callable(getattr(env, "available", None))
            and bool(getattr(env, "is_trajectory_pusher", False))
        ):
            for i in np.flatnonzero(self.eligible):
                contact = DirectForceContact(self.points[i], normals[i], block.angle)
                self.eligible[i] = env.available(contact)
        self.normals = normals
        self.lengths = lengths
        self.force_limit = config.maximum_force * self.dt**2 / block.mass
        self._rebuild_valid_contacts()
        # PushT's original trajectory controller may choose another contact
        # for a later stroke.  A physical PushAny pusher has a much stricter
        # requirement: once a plan starts, the material point and its normal
        # are the actuator's reference frame.  Subclasses can enable this
        # without changing the PushT controller's default behaviour.
        self.lock_contact_within_plan = False
        # Do not turn an infeasible long stroke into dozens of one-tick
        # pseudo-strokes. Both PushT and PushAny use the same guard. A shorter
        # stroke is allowed only when the remaining endpoint error is already
        # within the terminal correction band.
        self.minimum_stroke_steps = 10
        self.minimum_terminal_error = 2.0

    def _rebuild_valid_contacts(self) -> None:
        """Recompute compact rollout arrays after a reachability refresh."""
        self.valid = np.flatnonzero(self.eligible)
        self.inward = -self.normals[self.valid] / self.lengths[self.valid, None]
        lever = self.points[self.valid] - self.cog
        arm = lever[:, 0] * self.inward[:, 1] - lever[:, 1] * self.inward[:, 0]
        self.turn_gain = arm / self.radius**2
        self.step = self.config.point_speed_pixels_per_second * self.dt / (
            1 + arm * self.turn_gain
        )

    def refresh_reachability(self) -> None:
        """Refresh physical pusher candidates at the current measured pose.

        PushT's fixed template can use a static reachability table.  PushAny
        can expose a hole or a concave passage after the object has moved, so
        its kinematic pusher must recheck the approach geometry at each
        adaptive window.  Direct-force environments simply retain the mask.
        """
        if not (
            callable(getattr(self.env, "available", None))
            and bool(getattr(self.env, "is_trajectory_pusher", False))
        ):
            return
        self.eligible = self.geometry & self.reachability_mask
        block = self.env.block
        for i in np.flatnonzero(self.eligible):
            contact = DirectForceContact(
                self.points[i], self.normals[i], block.angle
            )
            self.eligible[i] = bool(self.env.available(contact))
        self._rebuild_valid_contacts()

    def offset(self, angle: float) -> np.ndarray:
        c, s = np.cos(angle), np.sin(angle)
        return np.array([[c, -s], [s, c]]) @ self.cog

    def state(self, pose: np.ndarray) -> np.ndarray:
        return np.r_[pose[:2] + self.offset(pose[2]), self.radius * pose[2]]

    def pose(self, state: np.ndarray) -> np.ndarray:
        angle = state[2] / self.radius
        return np.r_[state[:2] - self.offset(angle), angle]

    def rollouts(self, state: np.ndarray, count: int) -> np.ndarray:
        """Vectorize the point-force response over all candidates and stop times."""
        angle = state[2] / self.radius
        if self.config.mode == "follow":
            # Identical body-frame lever and direction at every integration.
            distance = np.minimum(self.step, self.force_limit)[:, None]
            turn = self.turn_gain[:, None] * distance
            before = turn * np.arange(count)
            after = before + turn
        else:
            # Project the initial command onto the instantaneous normal.
            after = np.empty((len(self.valid), count))
            distance = np.empty_like(after)
            delta = np.zeros(len(self.valid))
            for i in range(count):
                distance[:, i] = np.minimum(self.step * np.maximum(0, np.cos(delta)), self.force_limit)
                delta += self.turn_gain * distance[:, i]
                after[:, i] = delta
            before = np.column_stack((np.zeros(len(self.valid)), after[:, :-1]))
        c, s = np.cos(angle + before), np.sin(angle + before)
        nx, ny = self.inward.T[..., None]
        return state + np.stack((
            np.cumsum((nx * c - ny * s) * distance, axis=1),
            np.cumsum((nx * s + ny * c) * distance, axis=1),
            after * self.radius,
        ), axis=-1)

    def _model_flows(self, vertices: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Repeat the training generator's independent translation/angle clipping."""
        from pusht_generator.pusht_generator.generate import PLANNER_CENTER, first_step, wrap

        poses = [self.pose(vertices[0])]
        offsets = [0]
        for vertex in vertices[1:]:
            target = self.pose(vertex)
            while True:
                source = poses[-1]
                next_pose = first_step(source, np.stack((source, target)), PLANNER_CENTER)
                poses.append(next_pose)
                if (np.linalg.norm(next_pose[:2] - target[:2]) < 1e-7
                        and abs(wrap(next_pose[2] - target[2])) < 1e-9):
                    break
            offsets.append(len(poses) - 1)
        return np.asarray(poses), np.asarray(offsets)

    def _sample_controls(
        self, vertices: np.ndarray, max_motion: float, max_turn: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Subdivide in COG space, preserving every bend and the unwrapped angle."""
        if not np.isfinite([max_motion, max_turn]).all() or min(max_motion, max_turn) <= 0:
            raise ValueError("Control motion and rotation limits must be positive and finite")
        # Bound motion of the farthest material point, even during pure rotation.
        radii = np.linalg.norm(self.points[self.geometry] - self.cog, axis=1)
        radius = max(np.linalg.norm(self.cog), radii.max(initial=0.0))
        states = [vertices[0]]
        offsets = [0]
        for a, b in zip(vertices[:-1], vertices[1:]):
            turn = abs(b[2] - a[2]) / self.radius
            motion = np.linalg.norm(b[:2] - a[:2]) + radius * turn
            # Roundoff at a generator boundary can turn 5 px into 5.00000000000006.
            count = max(1, int(np.ceil(max(motion / max_motion, turn / max_turn) - 1e-12)))
            states.extend(np.linspace(a, b, count + 1)[1:])
            offsets.append(len(states) - 1)
        return np.asarray(states), np.asarray(offsets)

    @staticmethod
    def _project_rollouts(
        reference: np.ndarray, distances: np.ndarray, states: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Project candidates onto the same polyline as the subdivided control path.

        Only the model boundaries can bend. Process one line at a time to
        avoid allocating a candidates x ticks x control steps distance array.
        """
        best = np.full(states.shape[:-1], np.inf)
        progress = np.zeros_like(best)
        for i, length in enumerate(np.diff(distances)):
            direction = (reference[i + 1] - reference[i]) / length
            relative = states - reference[i]
            along = np.clip(relative @ direction, 0, length)
            error = relative - along[..., None] * direction
            squared = np.einsum("...i,...i->...", error, error)
            closer = squared <= best
            np.copyto(progress, distances[i] + along, where=closer)
            np.minimum(best, squared, out=best)
        return progress, np.sqrt(best)

    @staticmethod
    def _flow_confidence(
        scores: np.ndarray, distances: np.ndarray, start: float, stops: np.ndarray,
    ) -> np.ndarray:
        """Average the overlapping model scores by arc length, including partial Flows."""
        first = min(int(distances.searchsorted(start, side="right")) - 1, len(scores) - 1)
        weighted = scores * np.diff(distances)[:, None]
        prefix = np.vstack((np.zeros(scores.shape[1]), weighted.cumsum(axis=0)))
        base = prefix[first] + (start - distances[first]) * scores[first]
        last = np.clip(distances.searchsorted(stops, side="right") - 1, 0, len(scores) - 1)
        rows = np.arange(scores.shape[1])[:, None]
        total = prefix[last, rows] + (stops - distances[last]) * scores[last, rows]
        width = stops - start
        return np.where(width > 1e-8, (total - base[:, None]) / np.maximum(width, 1e-8),
                        scores[first, :, None])

    def choose(
        self, state: np.ndarray, reference: np.ndarray, scores: np.ndarray,
        previous: int | None, segment: int, locked_index: int | None = None,
    ) -> NormalStroke | None:
        """Choose one contact and its duration across any number of model Flows."""
        distances = np.r_[0., np.cumsum(np.linalg.norm(np.diff(reference, axis=0), axis=1))]
        length = distances[-1]
        start, error = self._project_rollouts(reference, distances, state)
        remaining = np.hypot(length - start, error)
        speed = self.config.point_speed_pixels_per_second
        if speed <= 0 or self.force_limit <= 0 or not len(self.valid):
            return None
        # Search two nominal travel times, with bounded allocation at low speed.
        count = min(2048, max(1, int(np.ceil(2 * remaining / (speed * self.dt)))))
        bank = self.rollouts(state, count)
        progress, deviation = self._project_rollouts(reference, distances, bank)
        valid = np.logical_and.accumulate(deviation <= self.tolerance, axis=1)
        left = np.hypot(length - progress, deviation)
        valid &= left < remaining - 1e-4
        if locked_index is not None:
            # Keep both the sampled material point and its local normal.  A
            # geometric corner can have several rows with identical points,
            # but those rows represent different push directions.
            valid &= (self.valid == int(locked_index))[:, None]
        if not valid.any():
            return None

        # Reward long advances while keeping room for the next push. Near
        # the endpoint, accuracy takes precedence over the learned prior.
        cost = left + deviation * np.minimum(1.0, (length - progress) / self.tolerance)
        # Limit the angular excursion of one physical stroke.  This allows a
        # temporary rotation while translating, while preventing one contact
        # from turning the object far away from the requested endpoint and
        # forcing an unproductive replan on the next window.
        max_stroke_angle = getattr(self, "max_stroke_angle_error", None)
        if max_stroke_angle is not None and np.isfinite(max_stroke_angle):
            angle_delta = np.abs(bank[..., 2] - state[2])
            valid &= angle_delta <= float(max_stroke_angle) + 1e-9
            if not valid.any():
                return None
        minimum_steps = int(getattr(self, "minimum_stroke_steps", 0))
        if minimum_steps > 1:
            # A one- or two-tick result is useful only as the final correction.
            # Otherwise it creates a rapid sequence of nominally completed
            # strokes that repeatedly re-enters the same contact.
            if count >= minimum_steps:
                valid[:, : minimum_steps - 1] = False
            elif remaining > float(getattr(self, "minimum_terminal_error", self.tolerance)):
                return None
            if not valid.any():
                return None
        angle_error = np.abs(reference[-1, 2] - bank[..., 2])
        configured_angle_growth = getattr(self, "max_angle_error_growth", None)
        if configured_angle_growth is not None:
            max_angle_growth = float(configured_angle_growth)
            # A long translational stroke may tolerate a tiny transient
            # angular increase, but it must not keep turning away from the
            # endpoint after the angular error has become small.  Without
            # this gate a corner candidate can make the controller drift in
            # rotation while still projecting forward along the path.
            before_angle_error = abs(float(reference[-1, 2] - state[2]))
            valid &= angle_error <= before_angle_error + max_angle_growth + 1e-9
            if not valid.any():
                return None
        configured_angle_limit = getattr(self, "max_predicted_angle_error", None)
        if configured_angle_limit is not None:
            angle_limit = float(configured_angle_limit)
            before_angle_error = abs(float(reference[-1, 2] - state[2]))
            if before_angle_error <= angle_limit:
                valid &= angle_error <= angle_limit + 1e-9
            else:
                # If a previous measured window already exceeded the soft
                # bound, do not deadlock the controller.  Permit only
                # candidates that reduce the existing angular error.  The
                # next plan can then recover without accepting further drift.
                valid &= angle_error <= before_angle_error + 1e-9
            if not valid.any():
                return None
        angle_weight = float(getattr(self, "angle_error_weight", 0.0))
        if angle_weight > 0.0:
            # Score the endpoint angle explicitly.  Path projection alone can
            # prefer a translationally advancing push that turns in the wrong
            # direction, especially at a corner with duplicated candidates.
            cost += angle_weight * angle_error
        confidence = self._flow_confidence(scores[:, self.valid], distances, float(start), progress)
        bonus = confidence * 0.25
        if previous is not None:
            same = np.all(self.points[self.valid] == self.points[previous], axis=1)
            bonus += 0.5 * same[:, None]
            # Preserve the exact material point and local normal across a
            # measured replan whenever that contact still produces a valid
            # advancing stroke.  A different contact remains available when
            # the continuity candidate is physically or geometrically
            # infeasible.
            bonus += 1.5 * (self.valid == int(previous))[:, None]
        # A tiny correction at the previous point should only earn a tiny
        # bonus. In particular, avoid nearly stationary pushes at the goal.
        gain = np.maximum(remaining - left, 0.)
        cost -= bonus * np.minimum(np.minimum(self.tolerance, left), gain)
        row, tick = np.unravel_index(np.where(valid, cost, np.inf).argmin(), cost.shape)
        return NormalStroke(
            int(self.valid[row]), segment, bank[row, :tick + 1].copy(), float(confidence[row, tick])
        )

    def plan(
        self,
        path: np.ndarray,
        score: Callable[[np.ndarray, np.ndarray], np.ndarray],
        previous: int | None = None,
        flow_step: float = 5.0,
        flow_angle: float = np.deg2rad(2.0),
        reached: Callable[[np.ndarray], bool] | None = None,
        on_score: Callable[[int, int], None] | None = None,
    ) -> TrajectoryPlan:
        """Compile the reference into strokes without changing the simulator."""
        path = np.asarray(path, dtype=float).copy()
        if path.ndim != 2 or path.shape[1] != 3 or len(path) < 2 or not np.isfinite(path).all():
            raise ValueError("Expected a finite path of at least two poses")
        # Use the generator's [-pi, pi) convention, including exact half turns.
        turns = (np.diff(path[:, 2]) + np.pi) % (2 * np.pi) - np.pi
        path[1:, 2] = path[0, 2] + np.cumsum(turns)
        # Sampling density must not force contact changes. Keep true bends
        # and reversals, discard duplicate and collinear samples.
        vertices = []
        for pose in path:
            q = self.state(pose)
            if vertices and np.linalg.norm(q - vertices[-1]) < 1e-7:
                continue
            if len(vertices) > 1:
                u, v = vertices[-1] - vertices[-2], q - vertices[-1]
                if np.linalg.norm(u / np.linalg.norm(u) - v / np.linalg.norm(v)) < 1e-6:
                    vertices.pop()
            vertices.append(q)
        reference = np.array(vertices)
        state = reference[0]
        if self.model_flow_builder is None:
            poses, offsets = self._model_flows(reference)
        else:
            poses, offsets = self.model_flow_builder(self, reference)
        model_states = np.asarray([self.state(q) for q in poses])
        states, control_offsets = self._sample_controls(model_states, flow_step, flow_angle)
        control_poses = np.asarray([self.pose(q) for q in states])
        scores = np.empty((len(poses) - 1, len(self.points)), dtype=float)
        batch_score = getattr(score, "batch", None)
        if callable(batch_score) and getattr(score, "supports_batch", False) is True:
            # Model inference is considerably cheaper when all model Flows
            # from this adaptive window share one forward pass.  Keep the
            # scalar callback as the public fallback for PushT and for tests.
            pairs = np.asarray(
                [[a, b] for a, b in zip(poses[:-1], poses[1:])], dtype=float
            )
            supports_progress = bool(getattr(batch_score, "supports_progress", False))
            if supports_progress and on_score is not None:
                batch_output = batch_score(
                    pairs[:, 0],
                    pairs[:, 1],
                    progress=on_score,
                )
            else:
                batch_output = batch_score(pairs[:, 0], pairs[:, 1])
            batch = np.asarray(batch_output, dtype=float)
            if batch.shape != scores.shape:
                raise ValueError(
                    f"batched score returned {batch.shape}, expected {scores.shape}"
                )
            scores[...] = batch
            if on_score is not None and not supports_progress:
                for i in range(len(scores)):
                    on_score(i + 1, len(scores))
        else:
            for i, (a, b) in enumerate(zip(poses[:-1], poses[1:])):
                if on_score is not None:
                    on_score(i + 1, len(scores))
                scores[i] = score(a, b)
        scores = np.clip(np.nan_to_num(scores), 0, 1)
        plan = TrajectoryPlan(
            states, control_poses, poses, scores, offsets, control_offsets, self.tolerance, [],
        )
        for segment, (start, end) in enumerate(zip(reference[:-1], reference[1:])):
            length = np.linalg.norm(end - start)
            if length < 1e-8:
                continue
            begin, stop = offsets[segment:segment + 2]
            segment_scores = scores[begin:stop]
            segment_path = model_states[begin:stop + 1]
            final = segment == len(reference) - 2
            threshold = min(1.0 if final else self.tolerance * 0.5, self.tolerance)
            locked_index = None
            while np.linalg.norm(end - state) > threshold:
                stroke = self.choose(
                    state, segment_path, segment_scores, previous, segment,
                    locked_index=locked_index,
                )
                if stroke is None and locked_index is not None and self.lock_contact_within_plan:
                    # A locked contact is the normal path.  If its normal can
                    # no longer make a sufficiently long, bounded-angle
                    # advance, deliberately release that lock and select one
                    # replacement contact.  This is an explicit controller
                    # decision, never a collision-induced point change.
                    stroke = self.choose(
                        state, segment_path, segment_scores, previous, segment,
                        locked_index=None,
                    )
                if stroke is None:
                    return plan
                plan.strokes.append(stroke)
                previous = stroke.index
                if self.lock_contact_within_plan:
                    locked_index = stroke.index
                state = stroke.states[-1]
                if final and reached is not None and reached(self.pose(state)):
                    return plan
                if len(plan.strokes) >= 32:
                    return plan
        return plan

    def execute(
        self,
        env: PushTDirectForceEnv | TrajectoryPusherEnv,
        plan: TrajectoryPlan,
        number: int,
        check_steps: int,
        on_step: Callable[[np.ndarray], None] | None = None,
        on_move: Callable[[str], None] | None = None,
    ) -> dict:
        """Execute a single planned stroke. Only measured motion can veto it."""
        stroke = plan.strokes[number]
        expected = plan.strokes[number - 1].states[-1] if number else plan.path[0]
        row = self.valid.searchsorted(stroke.index)
        contact = DirectForceContact(
            self.points[stroke.index], -self.inward[row], env.block.angle, self.config.mode
        )

        def measured():
            b = env.block
            return self.state(np.array([*b.position, b.angle]))

        if check_steps < 1:
            raise ValueError("check_steps must be positive")
        pusher = isinstance(env, TrajectoryPusherEnv) or bool(
            getattr(env, "is_trajectory_pusher", False)
        )
        if pusher:
            env.prepare(contact, self.config, on_move)
        elif not hasattr(env, "block") or not hasattr(env, "space"):
            raise TypeError("A trajectory requires an environment with a dynamic block and space")
        count = len(stroke.states)
        actual = measured()
        initial = actual.copy()
        checkpoint = actual
        first_flow = first_control = None
        peak_error = 0.0
        peak_drift = 0.0
        reason = "stroke_complete"
        # At tick i the position reflects the first i-1 force commands.
        # Finish with one unforced integration, including on early release.
        ticks = 0
        released = False
        while True:
            flow, control, error = plan.project(stroke.segment, actual)
            if first_flow is None:
                first_flow, first_control = flow, control
            drift = float(np.linalg.norm(actual - expected))
            peak_error = max(peak_error, error)
            peak_drift = max(peak_drift, drift)
            if pusher and env.failure:
                reason = env.failure
                break
            if error > plan.tolerance + 1e-5:
                reason = "outside_path"
            elif drift > 0.5 * plan.tolerance:
                reason = "tracking_error"
            elif ticks > 1 and (ticks - 1) % check_steps == 0:
                if np.linalg.norm(actual - checkpoint) <= self.config.progress_epsilon:
                    reason = "no_progress"
                checkpoint = actual
            if released or (reason != "stroke_complete" and not ticks):
                break
            released = ticks == count or reason != "stroke_complete"
            if pusher:
                point = env.advance(self.config, released)
                if point is None:
                    reason = env.failure
                    break
            else:
                step = advance_direct_force_substep(
                    env, contact, 0.0 if released else self.config.point_speed_pixels_per_second,
                    maximum_force=self.config.maximum_force,
                )
                point = step["point"]
            if on_step is not None:
                on_step(point)
            ticks += 1
            actual = measured()
            if ticks > 1:
                expected = stroke.states[ticks - 2]
        return {
            "status": reason,
            "actuator": "pusher" if pusher else "force",
            **(asdict(env.measurements) if pusher else {}),
            "index": stroke.index,
            "score": stroke.score,
            "segment": stroke.segment + 1,
            "first_flow": first_flow + 1,
            "last_flow": flow + 1,
            "reference_flows": len(plan.flow_scores),
            "first_control": first_control + 1,
            "last_control": control + 1,
            "reference_controls": len(plan.path) - 1,
            "steps": ticks,
            "predicted_steps": len(stroke.states) + 1,
            "time_seconds": ticks * self.dt,
            "max_path_error_pixels": peak_error,
            "max_prediction_error_pixels": peak_drift,
            "distance_pixels": float(np.linalg.norm(actual[:2] - initial[:2])),
            "predicted_pose": self.pose(stroke.states[-1]).tolist(),
            "pose": self.pose(actual).tolist(),
        }
