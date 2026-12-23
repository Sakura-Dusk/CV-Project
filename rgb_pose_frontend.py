"""Training-free RGB pose estimation for the standard gym-pusht renderer.

The public PushT environment draws three useful colors on a white canvas

* ``LightSlateGray`` for the movable T,
* ``LightGreen`` for the target T, and
* ``RoyalBlue`` for the circular pusher.

This module uses those colors as a fast segmentation front end and registers a
known T silhouette in :math:`SE(2)`.  It deliberately has no learned weights,
so it can be used for an RGB-only evaluation without adding training data.  A
SAM/SAM2 mask can be supplied later through :meth:`estimate_from_masks` while
keeping the pose registration and Flow conversion unchanged.

``TemporalGoalPoseTracker`` adds an optional image-only history for PushT's
static target.  It rejects implausible target updates caused by occlusion while
continuing to estimate the movable object and pusher from every new frame.

Coordinates returned by this module use the gym-pusht convention.  The pose
translation is the Pymunk body position, which is the centre of the lower bar
of the T.  The upstream gym-pusht renderer keeps Pymunk's screen-compatible
coordinate orientation, so image rows and simulator y coordinates have the
same direction.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np


def wrap_angle(angle: float) -> float:
    """Wrap an angle to ``[-pi, pi)``."""

    return float((float(angle) + np.pi) % (2.0 * np.pi) - np.pi)


def rotation_2d(angle: float) -> np.ndarray:
    cosine = np.cos(float(angle))
    sine = np.sin(float(angle))
    return np.array([[cosine, -sine], [sine, cosine]], dtype=np.float32)


def tee_outline_local(scale: float = 30.0, length: float = 4.0) -> np.ndarray:
    """Return the body-frame outline used by ``gym_pusht.PushTEnv.add_tee``."""

    half_bar = length * scale / 2.0
    half_stem = scale / 2.0
    return np.array(
        [
            [-half_bar, 0.0],
            [half_bar, 0.0],
            [half_bar, scale],
            [half_stem, scale],
            [half_stem, length * scale],
            [-half_stem, length * scale],
            [-half_stem, scale],
            [-half_bar, scale],
        ],
        dtype=np.float32,
    )


def render_pusht_rgb_frame(env: Any, image_size: int = 96) -> np.ndarray:
    """Render a minimal RGB observation from the simulator's *actual* state.

    This is used for RGB-in-the-loop simulation when a custom PushT feedback
    environment does not expose ``render_mode='rgb_array'``.  It reads the
    current Pymunk bodies only to produce an image.  The returned image is then
    passed through the same segmentation and registration code as a camera
    frame.  Physics and collision code never consume the estimated pose.
    """

    if image_size <= 0:
        raise ValueError("image_size must be positive")
    canvas_size = float(getattr(env, "world_size", 512.0))
    image = np.full((int(image_size), int(image_size), 3), 255, dtype=np.uint8)
    scale = float(image_size) / canvas_size

    def polygon_for_pose(pose: np.ndarray) -> np.ndarray:
        world = tee_outline_local() @ rotation_2d(float(pose[2])).T + pose[:2]
        return np.round(world * scale).astype(np.int32)

    goal_pose = np.asarray(env.goal_pose, dtype=np.float32)
    cv2.fillPoly(image, [polygon_for_pose(goal_pose)], (144, 238, 144))

    if hasattr(env, "agent") and hasattr(env.agent, "position"):
        pusher = np.asarray(env.agent.position, dtype=np.float32)
        radius = 15.0
        shapes = list(getattr(env.agent, "shapes", []))
        if shapes and hasattr(shapes[0], "radius"):
            radius = float(shapes[0].radius)
        centre = tuple(np.round(pusher * scale).astype(int))
        cv2.circle(
            image,
            centre,
            max(1, int(round(radius * scale))),
            (65, 105, 225),
            thickness=-1,
            lineType=cv2.LINE_AA,
        )

    if hasattr(env, "block") and hasattr(env.block, "position"):
        object_pose = np.array(
            [env.block.position.x, env.block.position.y, env.block.angle],
            dtype=np.float32,
        )
        # gym-pusht's debug draw paints the T after the pusher, so an actual
        # contact naturally creates the same partial blue occlusion.
        cv2.fillPoly(image, [polygon_for_pose(object_pose)], (119, 136, 153))
    return image


def resize_rgb_frame(frame: np.ndarray, image_size: int) -> np.ndarray:
    """Resize an RGB frame for the pose frontend while preserving RGB order."""

    if image_size <= 0:
        raise ValueError("image_size must be positive")
    image = np.asarray(frame)
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(f"RGB frame must have shape (H, W, 3), got {image.shape}")
    if image.shape[0] == image_size and image.shape[1] == image_size:
        return image.astype(np.uint8, copy=True)
    return cv2.resize(image, (int(image_size), int(image_size)), interpolation=cv2.INTER_LINEAR)


@dataclass
class PoseEstimate:
    """Result of one RGB pose estimation pass."""

    object_pose: np.ndarray
    goal_pose: np.ndarray
    pusher_pose: np.ndarray
    object_mask: np.ndarray
    goal_mask: np.ndarray
    pusher_mask: np.ndarray
    diagnostics: dict[str, Any]

    @property
    def current_object_pose(self) -> np.ndarray:
        """Alias matching the FlowContact interface documentation."""

        return self.object_pose


class PushTRGBPoseEstimator:
    """Estimate PushT object, target, and pusher poses from an RGB frame.

    Parameters are expressed in simulator pixels.  The input image can be the
    default 96x96 observation or a 512x512 render.  The registration operates
    at the input resolution and converts the result to ``canvas_size`` units.
    The default colour prototypes are the exact pygame colours used by
    gym-pusht.  Anti-aliased pixels are assigned to the nearest prototype.
    """

    COLOR_PROTOTYPES = {
        "object": np.array([119.0, 136.0, 153.0], dtype=np.float32),
        "goal": np.array([144.0, 238.0, 144.0], dtype=np.float32),
        "pusher": np.array([65.0, 105.0, 225.0], dtype=np.float32),
    }

    def __init__(
        self,
        *,
        canvas_size: float = 512.0,
        shape_scale: float = 30.0,
        shape_length: float = 4.0,
        color_threshold: float = 82.0,
        morphology_kernel: int = 1,
        angle_step_deg: float = 2.0,
        angle_refine_deg: float = 0.25,
        translation_refine_pixels: float = 3.0,
    ) -> None:
        if canvas_size <= 0:
            raise ValueError("canvas_size must be positive")
        if shape_scale <= 0 or shape_length <= 0:
            raise ValueError("shape dimensions must be positive")
        if angle_step_deg <= 0 or angle_refine_deg <= 0:
            raise ValueError("angle search steps must be positive")
        self.canvas_size = float(canvas_size)
        self.outline_local = tee_outline_local(shape_scale, shape_length)
        self.color_threshold = float(color_threshold)
        self.morphology_kernel = int(morphology_kernel)
        self.angle_step = np.deg2rad(float(angle_step_deg))
        self.angle_refine = np.deg2rad(float(angle_refine_deg))
        self.translation_refine_pixels = float(translation_refine_pixels)

    # ------------------------------------------------------------------
    # Segmentation and coordinate conversion
    # ------------------------------------------------------------------
    @staticmethod
    def _as_rgb_uint8(frame: np.ndarray) -> np.ndarray:
        image = np.asarray(frame)
        if image.ndim != 3 or image.shape[2] != 3:
            raise ValueError(f"RGB frame must have shape (H, W, 3), got {image.shape}")
        if image.dtype != np.uint8:
            image = np.clip(image, 0, 255).astype(np.uint8)
        return image

    def _segment_color(self, image: np.ndarray, name: str) -> np.ndarray:
        prototype = self.COLOR_PROTOTYPES[name]
        distances = np.linalg.norm(image.astype(np.float32) - prototype, axis=2)
        labels = np.zeros(image.shape[:2], dtype=np.uint8)
        # The nearest-colour condition prevents neutral wall pixels from being
        # classified as the low-saturation LightSlateGray object.
        all_distances = np.stack(
            [
                np.linalg.norm(
                    image.astype(np.float32) - value.reshape(1, 1, 3), axis=2
                )
                for value in self.COLOR_PROTOTYPES.values()
            ],
            axis=2,
        )
        index = list(self.COLOR_PROTOTYPES).index(name)
        labels[(all_distances.argmin(axis=2) == index) & (distances <= self.color_threshold)] = 255
        if self.morphology_kernel > 1:
            kernel = np.ones(
                (self.morphology_kernel, self.morphology_kernel), dtype=np.uint8
            )
            labels = cv2.morphologyEx(labels, cv2.MORPH_CLOSE, kernel)
        return labels.astype(bool)

    @staticmethod
    def _largest_component(mask: np.ndarray, minimum_area: int = 1) -> np.ndarray:
        binary = np.asarray(mask, dtype=np.uint8)
        count, labels, stats, _ = cv2.connectedComponentsWithStats(binary, 8)
        if count <= 1:
            return binary.astype(bool)
        areas = stats[1:, cv2.CC_STAT_AREA]
        component = int(np.argmax(areas)) + 1
        if int(areas[component - 1]) < minimum_area:
            return np.zeros_like(binary, dtype=bool)
        return labels == component

    def segment(self, frame: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Segment object, goal, and pusher masks from an RGB observation."""

        image = self._as_rgb_uint8(frame)
        object_mask = self._largest_component(self._segment_color(image, "object"), 3)
        # Keep all visible green components.  The movable T can occlude the
        # target and split its mask into several pieces at 96x96.  Selecting
        # only the largest component discards valid target evidence and makes
        # image-only registration drift toward the visible fragment.
        goal_mask = self._segment_color(image, "goal")
        pusher_mask = self._largest_component(self._segment_color(image, "pusher"), 3)
        return object_mask, goal_mask, pusher_mask

    def _pixel_to_world(self, xy: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
        height, width = shape
        scale_x = self.canvas_size / float(width)
        scale_y = self.canvas_size / float(height)
        points = np.asarray(xy, dtype=np.float32)
        return np.column_stack(
            [points[:, 0] * scale_x, points[:, 1] * scale_y]
        ).astype(np.float32)

    def _world_to_pixel(self, xy: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
        height, width = shape
        scale_x = float(width) / self.canvas_size
        scale_y = float(height) / self.canvas_size
        points = np.asarray(xy, dtype=np.float32)
        return np.column_stack(
            [points[:, 0] * scale_x, points[:, 1] * scale_y]
        ).astype(np.float32)

    # ------------------------------------------------------------------
    # Silhouette registration
    # ------------------------------------------------------------------
    def _pose_polygon(self, pose: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
        world = self.outline_local @ rotation_2d(float(pose[2])).T + pose[:2]
        return self._world_to_pixel(world, shape)

    def _render_pose_mask(self, pose: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
        polygon = np.round(self._pose_polygon(pose, shape)).astype(np.int32)
        mask = np.zeros(shape, dtype=np.uint8)
        cv2.fillPoly(mask, [polygon], 255)
        return mask.astype(bool)

    @staticmethod
    def _mask_centroid_world(mask: np.ndarray, converter) -> np.ndarray:
        ys, xs = np.where(mask)
        if len(xs) == 0:
            raise ValueError("cannot estimate a pose from an empty mask")
        return converter(np.column_stack([xs, ys])).mean(axis=0)

    def _local_area_centroid(self) -> np.ndarray:
        # Polygon moments are independent of image resolution and avoid using
        # the simulator's body CoM, which is a different convention.
        polygon = self.outline_local.reshape(-1, 1, 2).astype(np.float32)
        moments = cv2.moments(polygon)
        if abs(moments["m00"]) < 1e-8:
            return self.outline_local.mean(axis=0)
        return np.array(
            [moments["m10"] / moments["m00"], moments["m01"] / moments["m00"]],
            dtype=np.float32,
        )

    def _silhouette_score(
        self,
        rendered: np.ndarray,
        observed: np.ndarray,
        *,
        partial: bool,
        occlusion_mask: np.ndarray | None = None,
    ) -> float:
        if partial and occlusion_mask is not None:
            rendered = np.asarray(rendered, dtype=bool) & ~np.asarray(
                occlusion_mask, dtype=bool
            )
        intersection = float(np.logical_and(rendered, observed).sum())
        rendered_area = float(rendered.sum())
        observed_area = float(observed.sum())
        if rendered_area <= 0 or observed_area <= 0:
            return -np.inf
        if partial:
            # The green goal is allowed to be hidden by the movable T.  The
            # precision term rejects translations that include unrelated green
            # pixels, while recall contributes a weak orientation signal.
            precision = intersection / observed_area
            recall = intersection / rendered_area
            return precision + 0.20 * recall
        union = rendered_area + observed_area - intersection
        return intersection / union if union > 0 else -np.inf

    def register_known_shape(
        self,
        mask: np.ndarray,
        *,
        partial: bool = False,
        occlusion_mask: np.ndarray | None = None,
    ) -> tuple[np.ndarray, dict[str, float]]:
        """Register the known T outline against a binary mask.

        A coarse angle sweep is followed by a fine sweep and a small integer
        translation refinement.  ``partial=True`` is useful for the target,
        whose green pixels can be occluded by the movable T.  An optional
        occlusion mask removes known object and pusher pixels from each
        rendered target candidate before scoring.
        """

        observed = np.asarray(mask, dtype=bool)
        if observed.ndim != 2 or not observed.any():
            raise ValueError("shape registration requires a non-empty 2-D mask")
        if occlusion_mask is not None:
            occlusion_mask = np.asarray(occlusion_mask, dtype=bool)
            if occlusion_mask.shape != observed.shape:
                raise ValueError("occlusion_mask must have the same shape as mask")
        image_shape = observed.shape
        centroid = self._mask_centroid_world(
            observed,
            lambda points: self._pixel_to_world(points, image_shape),
        )
        local_centroid = self._local_area_centroid()
        coarse_angles = np.arange(-np.pi, np.pi, self.angle_step, dtype=np.float32)

        def initial_pose(angle: float) -> np.ndarray:
            rotated_centroid = local_centroid @ rotation_2d(angle).T
            return np.array([*(centroid - rotated_centroid), angle], dtype=np.float32)

        def score_pose(candidate: np.ndarray) -> float:
            score = self._silhouette_score(
                self._render_pose_mask(candidate, image_shape),
                observed,
                partial=partial,
                occlusion_mask=occlusion_mask,
            )
            return score

        best_pose: np.ndarray | None = None
        best_score = -np.inf
        for angle in coarse_angles:
            candidate = initial_pose(float(angle))
            score = score_pose(candidate)
            if score > best_score:
                best_pose, best_score = candidate, score

        assert best_pose is not None
        fine_angles = np.arange(
            float(best_pose[2]) - self.angle_step,
            float(best_pose[2]) + self.angle_step + self.angle_refine / 2.0,
            self.angle_refine,
            dtype=np.float32,
        )
        for angle in fine_angles:
            candidate = initial_pose(float(angle))
            # At 96x96, one input pixel is 5.33 simulator pixels.  Refining in
            # simulator units by a fraction of that pixel is unnecessary and
            # can overfit anti-aliasing, so use the image pixel scale below.
            sx = self.canvas_size / float(image_shape[1])
            sy = self.canvas_size / float(image_shape[0])
            translation_step = min(sx, sy)
            offsets = np.arange(
                -self.translation_refine_pixels,
                self.translation_refine_pixels + 0.5,
                1.0,
                dtype=np.float32,
            )
            for dx in offsets:
                for dy in offsets:
                    translated = candidate.copy()
                    translated[:2] += np.array(
                        [dx * translation_step, dy * translation_step], dtype=np.float32
                    )
                    score = score_pose(translated)
                    if score > best_score:
                        best_pose, best_score = translated, score

        best_pose[2] = wrap_angle(float(best_pose[2]))
        return best_pose.astype(np.float32), {
            "silhouette_score": float(best_score),
            "mask_area": float(observed.sum()),
        }

    def register_partial_goal_global(
        self,
        goal_mask: np.ndarray,
        *,
        occlusion_mask: np.ndarray | None = None,
        angle_step_deg: float = 4.0,
    ) -> tuple[np.ndarray, dict[str, float]]:
        """Register a partially visible target with a global image search.

        This fallback is used only before a temporal goal has been locked.
        For each coarse angle it correlates the rendered T template with the
        visible green mask over all translations.  Known object and pusher
        pixels are removed from the rendered candidate area, so an occluded
        target is scored by the part that should actually be visible.
        """

        observed = np.asarray(goal_mask, dtype=bool)
        if observed.ndim != 2 or not observed.any():
            raise ValueError("partial goal registration requires a non-empty mask")
        if occlusion_mask is None:
            occluded = np.zeros_like(observed, dtype=bool)
        else:
            occluded = np.asarray(occlusion_mask, dtype=bool)
            if occluded.shape != observed.shape:
                raise ValueError("occlusion_mask must have the same shape as goal_mask")
        if angle_step_deg <= 0:
            raise ValueError("angle_step_deg must be positive")

        height, width = observed.shape
        scale = np.array(
            [float(width) / self.canvas_size, float(height) / self.canvas_size],
            dtype=np.float32,
        )
        observed_float = observed.astype(np.float32)
        visible_float = (~occluded).astype(np.float32)
        observed_area = float(observed.sum())
        best_score = -np.inf
        best_pose: np.ndarray | None = None
        angles = np.arange(
            -np.pi,
            np.pi,
            np.deg2rad(float(angle_step_deg)),
            dtype=np.float32,
        )
        for angle in angles:
            rotated_pixels = self.outline_local @ rotation_2d(float(angle)).T
            rotated_pixels = rotated_pixels * scale[None]
            minimum = np.floor(rotated_pixels.min(axis=0)).astype(np.int32)
            maximum = np.ceil(rotated_pixels.max(axis=0)).astype(np.int32)
            template_shape = tuple((maximum - minimum + 1).tolist())
            if template_shape[0] <= 0 or template_shape[1] <= 0:
                continue
            template = np.zeros((template_shape[1], template_shape[0]), dtype=np.uint8)
            polygon = np.round(rotated_pixels - minimum[None]).astype(np.int32)
            cv2.fillPoly(template, [polygon], 1)
            if template.shape[0] > height or template.shape[1] > width:
                continue
            intersections = cv2.matchTemplate(
                observed_float, template.astype(np.float32), cv2.TM_CCORR
            )
            visible_area = cv2.matchTemplate(
                visible_float, template.astype(np.float32), cv2.TM_CCORR
            )
            precision = intersections / max(observed_area, 1.0)
            recall = intersections / np.maximum(visible_area, 1.0)
            scores = precision + 0.20 * recall
            row, column = np.unravel_index(int(np.argmax(scores)), scores.shape)
            score = float(scores[row, column])
            if score <= best_score:
                continue
            translation_pixels = np.array(
                [column, row], dtype=np.float32
            ) - minimum.astype(np.float32)
            best_pose = np.array(
                [
                    translation_pixels[0] / scale[0],
                    translation_pixels[1] / scale[1],
                    wrap_angle(float(angle)),
                ],
                dtype=np.float32,
            )
            best_score = score
        if best_pose is None:
            raise ValueError("global partial goal registration found no candidate")
        return best_pose, {
            "silhouette_score": float(best_score),
            "mask_area": float(observed.sum()),
            "global_search": 1.0,
        }

    def estimate_pusher_pose(
        self, pusher_mask: np.ndarray, *, image_shape: tuple[int, int] | None = None
    ) -> np.ndarray:
        """Estimate the circular pusher centre from its blue component."""

        mask = np.asarray(pusher_mask, dtype=bool)
        if mask.ndim != 2 or not mask.any():
            raise ValueError("pusher mask is empty")
        if image_shape is None:
            image_shape = mask.shape
        ys, xs = np.where(mask)
        points = np.column_stack([xs, ys]).astype(np.float32)
        # The centroid is less biased than a bounding-box centre when a few
        # anti-aliased pixels are missing.  A small component is common at 96px.
        centre_pixel = points.mean(axis=0, keepdims=True)
        if len(points) >= 5:
            (_, _), radius = cv2.minEnclosingCircle(points.reshape(-1, 1, 2))
            if radius > 1.0:
                # Blend only very lightly.  This retains robustness when the
                # circle is partly occluded by the T.
                enclosing = cv2.minEnclosingCircle(points.reshape(-1, 1, 2))[0]
                centre_pixel = 0.75 * centre_pixel + 0.25 * np.asarray(enclosing)[None]
        return self._pixel_to_world(centre_pixel, image_shape)[0].astype(np.float32)

    def estimate_from_masks(
        self,
        object_mask: np.ndarray,
        goal_mask: np.ndarray,
        pusher_mask: np.ndarray,
        *,
        allow_empty_goal: bool = False,
    ) -> PoseEstimate:
        """Run registration using externally supplied masks, such as SAM2."""

        object_mask = np.asarray(object_mask, dtype=bool)
        goal_mask = np.asarray(goal_mask, dtype=bool)
        pusher_mask = np.asarray(pusher_mask, dtype=bool)
        if (
            object_mask.ndim != 2
            or goal_mask.shape != object_mask.shape
            or pusher_mask.shape != object_mask.shape
        ):
            raise ValueError("object, goal, and pusher masks must share a 2-D shape")
        object_pose, object_diag = self.register_known_shape(object_mask, partial=False)
        if goal_mask.any():
            goal_pose, goal_diag = self.register_known_shape(
                goal_mask,
                partial=True,
                occlusion_mask=object_mask | pusher_mask,
            )
        elif allow_empty_goal:
            goal_pose = np.full(3, np.nan, dtype=np.float32)
            goal_diag = {
                "silhouette_score": float("-inf"),
                "mask_area": 0.0,
            }
        else:
            raise ValueError("shape registration requires a non-empty goal mask")
        pusher_pose = self.estimate_pusher_pose(pusher_mask, image_shape=object_mask.shape)
        diagnostics = {
            "object": object_diag,
            "goal": goal_diag,
            "image_shape": tuple(int(value) for value in object_mask.shape),
            "canvas_size": self.canvas_size,
        }
        return PoseEstimate(
            object_pose=object_pose,
            goal_pose=goal_pose,
            pusher_pose=pusher_pose,
            object_mask=object_mask,
            goal_mask=goal_mask,
            pusher_mask=pusher_mask,
            diagnostics=diagnostics,
        )

    def estimate(
        self,
        frame: np.ndarray,
        *,
        allow_empty_goal: bool = False,
    ) -> PoseEstimate:
        """Segment and estimate all three poses from one RGB frame."""

        object_mask, goal_mask, pusher_mask = self.segment(frame)
        return self.estimate_from_masks(
            object_mask,
            goal_mask,
            pusher_mask,
            allow_empty_goal=allow_empty_goal,
        )

    def estimate_env(self, env: Any) -> PoseEstimate:
        """Estimate from an environment exposing ``render()`` or ``get_obs()``.

        The method first requests a 96x96 RGB observation when possible.  It
        falls back to ``env.render()`` for environments configured with another
        observation type.  All three poses are estimated from that RGB frame.
        """

        frame = None
        if getattr(env, "obs_type", None) == "pixels":
            frame = env.get_obs()
            if frame is None and hasattr(env, "_draw") and hasattr(env, "_get_img"):
                # gym-pusht returns ``None`` from get_obs when a pixels
                # environment uses ``render_mode='human'``.  Reuse its own
                # rasterizer in that case instead of requiring a second env.
                draw_surface = env._draw()
                width = int(getattr(env, "observation_width", 96))
                height = int(getattr(env, "observation_height", 96))
                frame = env._get_img(draw_surface, width=width, height=height)
        if frame is None and hasattr(env, "render"):
            frame = env.render()
        if isinstance(frame, dict):
            frame = frame["pixels"]
        if frame is None:
            raise ValueError("environment did not provide an RGB frame")
        return self.estimate(frame)


class TemporalGoalPoseTracker:
    """Gate RGB goal estimates with a history of previous RGB observations.

    PushT's target is static, while the movable T can hide a large part of it.
    Every call still segments and registers the latest RGB frame.  A candidate
    goal is accepted only when its visible area, overlap with the previously
    accepted target, registration score, and pose jump are plausible.  When a
    candidate fails those checks, the tracker keeps the last accepted goal.

    The tracker stores only estimates produced by earlier RGB frames.  It does
    not consume simulator or dataset coordinates, so the frontend remains an
    image-only module with temporal state.
    """

    def __init__(
        self,
        estimator: PushTRGBPoseEstimator,
        *,
        initial_min_recall: float = 0.85,
        initial_min_precision: float = 0.85,
        min_area_ratio: float = 0.75,
        min_visible_fraction: float = 0.75,
        min_candidate_recall: float = 0.75,
        min_candidate_precision: float = 0.80,
        min_score_ratio: float = 0.85,
        max_translation_jump: float = 2.0,
        max_angle_jump_deg: float = 3.0,
        max_object_translation_jump: float = 20.0,
        max_object_angle_jump_deg: float = 25.0,
        min_object_recall: float = 0.55,
        min_object_precision: float = 0.55,
    ) -> None:
        self.estimator = estimator
        self.initial_min_recall = float(initial_min_recall)
        self.initial_min_precision = float(initial_min_precision)
        self.min_area_ratio = float(min_area_ratio)
        self.min_visible_fraction = float(min_visible_fraction)
        self.min_candidate_recall = float(min_candidate_recall)
        self.min_candidate_precision = float(min_candidate_precision)
        self.min_score_ratio = float(min_score_ratio)
        self.max_translation_jump = float(max_translation_jump)
        self.max_angle_jump = np.deg2rad(float(max_angle_jump_deg))
        self.max_object_translation_jump = float(max_object_translation_jump)
        self.max_object_angle_jump = np.deg2rad(float(max_object_angle_jump_deg))
        self.min_object_recall = float(min_object_recall)
        self.min_object_precision = float(min_object_precision)
        if not 0.0 < self.initial_min_recall <= 1.0:
            raise ValueError("initial_min_recall must be in (0, 1]")
        if not 0.0 < self.initial_min_precision <= 1.0:
            raise ValueError("initial_min_precision must be in (0, 1]")
        if not 0.0 < self.min_area_ratio <= 1.0:
            raise ValueError("min_area_ratio must be in (0, 1]")
        if not 0.0 < self.min_visible_fraction <= 1.0:
            raise ValueError("min_visible_fraction must be in (0, 1]")
        if not 0.0 < self.min_candidate_recall <= 1.0:
            raise ValueError("min_candidate_recall must be in (0, 1]")
        if not 0.0 < self.min_candidate_precision <= 1.0:
            raise ValueError("min_candidate_precision must be in (0, 1]")
        if not 0.0 < self.min_score_ratio <= 1.0:
            raise ValueError("min_score_ratio must be in (0, 1]")
        if self.max_translation_jump <= 0.0 or self.max_angle_jump <= 0.0:
            raise ValueError("goal jump thresholds must be positive")
        if self.max_object_translation_jump <= 0.0 or self.max_object_angle_jump <= 0.0:
            raise ValueError("object jump thresholds must be positive")
        if not 0.0 < self.min_object_recall <= 1.0:
            raise ValueError("min_object_recall must be in (0, 1]")
        if not 0.0 < self.min_object_precision <= 1.0:
            raise ValueError("min_object_precision must be in (0, 1]")
        self.reset()

    def reset(self) -> None:
        """Forget the previous target when a new episode or camera starts."""

        self.locked_goal_pose: np.ndarray | None = None
        self.goal_anchor_pose: np.ndarray | None = None
        self.locked_object_pose: np.ndarray | None = None
        self.last_object_pose: np.ndarray | None = None
        self.initial_goal_area: float | None = None
        self.initial_goal_score: float | None = None
        self.accepted_updates = 0
        self.rejected_updates = 0

    @staticmethod
    def _overlap_metrics(
        rendered: np.ndarray,
        observed: np.ndarray,
    ) -> tuple[float, float]:
        rendered = np.asarray(rendered, dtype=bool)
        observed = np.asarray(observed, dtype=bool)
        intersection = float(np.logical_and(rendered, observed).sum())
        rendered_area = float(rendered.sum())
        observed_area = float(observed.sum())
        recall = intersection / rendered_area if rendered_area > 0 else 0.0
        precision = intersection / observed_area if observed_area > 0 else 0.0
        return recall, precision

    def _candidate_metrics(
        self,
        estimate: PoseEstimate,
    ) -> dict[str, float]:
        mask = np.asarray(estimate.goal_mask, dtype=bool)
        candidate = np.asarray(estimate.goal_pose, dtype=np.float32)
        if mask.ndim != 2 or not mask.any() or not np.isfinite(candidate).all():
            return {
                "area": float(mask.sum()),
                "candidate_recall": 0.0,
                "candidate_precision": 0.0,
                "visible_fraction": 0.0,
                "score": float("-inf"),
            }
        rendered_candidate = self.estimator._render_pose_mask(candidate, mask.shape)
        # The green target may be hidden by the currently visible movable T or
        # pusher.  A full rendered template therefore contains pixels that
        # cannot occur in ``goal_mask``.  Exclude those known occluders before
        # computing recall so a geometrically correct partial registration is
        # not rejected solely because it is hidden.
        occlusion_mask = np.asarray(
            estimate.object_mask, dtype=bool
        ) | np.asarray(estimate.pusher_mask, dtype=bool)
        visible_rendered_candidate = rendered_candidate & ~occlusion_mask
        candidate_recall, candidate_precision = self._overlap_metrics(
            visible_rendered_candidate, mask
        )
        visible_fraction = 0.0
        if self.locked_goal_pose is not None:
            rendered_previous = self.estimator._render_pose_mask(
                self.locked_goal_pose, mask.shape
            )
            visible_rendered_previous = rendered_previous & ~occlusion_mask
            visible_fraction, _ = self._overlap_metrics(
                visible_rendered_previous, mask
            )
        score = float(
            estimate.diagnostics.get("goal", {}).get(
                "silhouette_score", float("-inf")
            )
        )
        return {
            "area": float(mask.sum()),
            "candidate_recall": float(candidate_recall),
            "candidate_precision": float(candidate_precision),
            "visible_fraction": float(visible_fraction),
            "score": score,
        }

    def _object_metrics(self, estimate: PoseEstimate) -> dict[str, float]:
        """Measure how well the current object pose explains visible pixels."""

        mask = np.asarray(estimate.object_mask, dtype=bool)
        candidate = np.asarray(estimate.object_pose, dtype=np.float32)
        if mask.ndim != 2 or not mask.any() or not np.isfinite(candidate).all():
            return {
                "area": float(mask.sum()),
                "recall": 0.0,
                "precision": 0.0,
            }
        rendered = self.estimator._render_pose_mask(candidate, mask.shape)
        # The blue pusher can hide the gray T.  Ignore those pixels when
        # validating an otherwise correct partial object registration.
        visible_rendered = rendered & ~np.asarray(estimate.pusher_mask, dtype=bool)
        recall, precision = self._overlap_metrics(visible_rendered, mask)
        return {
            "area": float(mask.sum()),
            "recall": float(recall),
            "precision": float(precision),
        }

    def update(self, estimate: PoseEstimate) -> PoseEstimate:
        """Return the current RGB estimate with a gated goal pose."""

        # ``register_known_shape`` returns a principal angle in [-pi, pi).
        # Keep the current object's angle on the nearest branch of the
        # previous RGB estimate so a physical turn through the branch cut does
        # not look like a 2*pi jump to the trajectory controller.  This uses
        # only RGB history and never reads the simulator pose.
        object_pose = np.asarray(estimate.object_pose, dtype=np.float32).copy()
        if (
            self.locked_object_pose is not None
            and np.isfinite(object_pose).all()
            and np.isfinite(self.locked_object_pose).all()
        ):
            object_pose[2] += 2.0 * np.pi * round(
                float(self.locked_object_pose[2] - object_pose[2]) / (2.0 * np.pi)
            )
            estimate.object_pose = object_pose

        object_metrics = self._object_metrics(estimate)
        object_translation_jump = 0.0
        object_angle_jump = 0.0
        object_accepted = np.isfinite(object_pose).all()
        object_reason = "initial_accept"
        if self.locked_object_pose is None:
            if object_accepted:
                self.locked_object_pose = object_pose.copy()
                self.last_object_pose = object_pose.copy()
            else:
                object_reason = "invalid"
        else:
            object_translation_jump = float(
                np.linalg.norm(object_pose[:2] - self.locked_object_pose[:2])
            ) if object_accepted else float("inf")
            object_angle_jump = abs(
                wrap_angle(float(object_pose[2] - self.locked_object_pose[2]))
            ) if object_accepted else float("inf")
            object_accepted = bool(
                object_accepted
                and object_metrics["recall"] >= self.min_object_recall
                and object_metrics["precision"] >= self.min_object_precision
                and object_translation_jump <= self.max_object_translation_jump
                and object_angle_jump <= self.max_object_angle_jump
            )
            if object_accepted:
                self.locked_object_pose = object_pose.copy()
                self.last_object_pose = object_pose.copy()
            else:
                object_reason = "occluded_or_implausible"
                estimate.object_pose = self.locked_object_pose.copy()
        estimate.diagnostics["object_tracker"] = {
            **object_metrics,
            "accepted": bool(object_accepted),
            "reason": object_reason,
            "locked": self.locked_object_pose is not None,
            "translation_jump": float(object_translation_jump),
            "angle_jump": float(object_angle_jump),
        }

        metrics = self._candidate_metrics(estimate)
        candidate = np.asarray(estimate.goal_pose, dtype=np.float32)
        score = metrics["score"]
        if self.locked_goal_pose is None:
            accepted = (
                np.isfinite(candidate).all()
                and metrics["candidate_recall"] >= self.initial_min_recall
                and metrics["candidate_precision"] >= self.initial_min_precision
                and np.isfinite(score)
            )
            reason = "initial_accept" if accepted else "initial_low_confidence"
            if accepted:
                self.locked_goal_pose = candidate.copy()
                self.goal_anchor_pose = candidate.copy()
                self.initial_goal_area = max(metrics["area"], 1.0)
                self.initial_goal_score = max(score, 1e-6)
                self.accepted_updates += 1
            else:
                self.rejected_updates += 1
            estimate.diagnostics["goal_tracker"] = {
                **metrics,
                "accepted": bool(accepted),
                "reason": reason,
                "locked": self.locked_goal_pose is not None,
            }
            return estimate

        assert self.initial_goal_area is not None
        assert self.initial_goal_score is not None
        assert self.goal_anchor_pose is not None
        translation_jump = float(
            np.linalg.norm(candidate[:2] - self.goal_anchor_pose[:2])
        ) if np.isfinite(candidate).all() else float("inf")
        angle_jump = abs(
            wrap_angle(float(candidate[2] - self.goal_anchor_pose[2]))
        ) if np.isfinite(candidate).all() else float("inf")
        area_ratio = metrics["area"] / self.initial_goal_area
        score_ratio = metrics["score"] / self.initial_goal_score
        accepted = (
            np.isfinite(candidate).all()
            and area_ratio >= self.min_area_ratio
            and metrics["visible_fraction"] >= self.min_visible_fraction
            and metrics["candidate_recall"] >= self.min_candidate_recall
            and metrics["candidate_precision"] >= self.min_candidate_precision
            and score_ratio >= self.min_score_ratio
            and translation_jump <= self.max_translation_jump
            and angle_jump <= self.max_angle_jump
        )
        if accepted:
            self.locked_goal_pose = candidate.copy()
            self.accepted_updates += 1
            reason = "accepted"
        else:
            self.rejected_updates += 1
            reason = "occluded_or_implausible"
        estimate.diagnostics["goal_tracker"] = {
            **metrics,
            "accepted": bool(accepted),
            "reason": reason,
            "locked": True,
            "area_ratio": float(area_ratio),
            "score_ratio": float(score_ratio),
            "translation_jump": float(translation_jump),
            "angle_jump": float(angle_jump),
        }
        estimate.goal_pose = self.locked_goal_pose.copy()
        return estimate

    def estimate(self, frame: np.ndarray) -> PoseEstimate:
        """Estimate the latest frame and apply temporal goal gating."""

        estimate = self.estimator.estimate(frame, allow_empty_goal=True)
        if self.locked_goal_pose is None:
            # A centroid-initialized local registration can be biased when the
            # first green observation is only a fragment of the target.  Run
            # the global occlusion-aware search once before the target is
            # locked, then keep whichever candidate has the stronger
            # render-and-compare score.  This is still image-only and is paid
            # only once per episode.  Subsequent calls use the inexpensive
            # temporal gate below.
            initial_metrics = self._candidate_metrics(estimate)
            if estimate.goal_mask.any():
                try:
                    fallback_pose, fallback_diag = (
                        self.estimator.register_partial_goal_global(
                            estimate.goal_mask,
                            occlusion_mask=(
                                estimate.object_mask | estimate.pusher_mask
                            ),
                        )
                    )
                except ValueError:
                    pass
                else:
                    current_score = initial_metrics["score"]
                    fallback_score = float(
                        fallback_diag.get("silhouette_score", float("-inf"))
                    )
                    if fallback_score > current_score:
                        estimate.goal_pose = fallback_pose
                        estimate.diagnostics["goal"] = fallback_diag
        return self.update(estimate)


def rigid_flow(
    points_local: np.ndarray,
    current_pose: np.ndarray,
    target_pose: np.ndarray,
) -> np.ndarray:
    """Convert two SE(2) poses into the local FlowContact displacement."""

    points = np.asarray(points_local, dtype=np.float32)
    source = np.asarray(current_pose, dtype=np.float32)
    target = np.asarray(target_pose, dtype=np.float32)
    source_world = points @ rotation_2d(float(source[2])).T + source[:2]
    target_world = points @ rotation_2d(float(target[2])).T + target[:2]
    # Row-vector equivalent of R(source)^T * world displacement.
    return ((target_world - source_world) @ rotation_2d(float(source[2]))).astype(np.float32)


def make_flow_contact_inputs(
    estimate: PoseEstimate,
    points_local: np.ndarray,
    normals_local: np.ndarray,
    *,
    candidate_mask: np.ndarray | None = None,
    geometry_points: np.ndarray | None = None,
    ring_offset: np.ndarray | None = None,
    moment_per_mass: np.ndarray | None = None,
    body_frame_shift: np.ndarray | None = None,
    flow_target_pose: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Build the geometry and Flow fields expected by FlowContact inference.

    Static geometry fields remain the caller's known shape asset.  RGB only
    supplies the three poses and the resulting ``flow_ref``.  Passing
    ``geometry_points``, ``ring_offset`` and ``moment_per_mass`` carries the
    complete seven-field asset through the same dictionary used by the final
    model.  If ``points_local`` comes from the training CoM frame, pass the
    existing template ``shift`` as ``body_frame_shift`` for the Flow transform.
    ``flow_target_pose`` can be a short planner waypoint.  It defaults to the
    estimated goal pose for a one-shot query.
    """

    points = np.asarray(points_local, dtype=np.float32)
    normals = np.asarray(normals_local, dtype=np.float32)
    if points.ndim != 2 or points.shape[1] != 2:
        raise ValueError("points_local must have shape (N, 2)")
    if normals.shape != points.shape:
        raise ValueError("normals_local must have the same shape as points_local")
    flow_points = points
    if body_frame_shift is not None:
        shift = np.asarray(body_frame_shift, dtype=np.float32)
        if shift.shape != (2,):
            raise ValueError("body_frame_shift must have shape (2,)")
        # Training candidates are stored in the physical-CoM frame.  The
        # simulator pose translation is the Pymunk body origin, so the Flow
        # calculation uses the body-frame points while the returned model
        # input keeps the original training frame.
        flow_points = points - shift[None]
    target_pose = (
        np.asarray(estimate.goal_pose, dtype=np.float32)
        if flow_target_pose is None
        else np.asarray(flow_target_pose, dtype=np.float32)
    )
    if target_pose.shape != (3,):
        raise ValueError("flow_target_pose must have shape (3,)")
    result: dict[str, np.ndarray] = {
        "points_local": points,
        "normals_local": normals,
        "flow_ref": rigid_flow(flow_points, estimate.object_pose, target_pose),
        "current_object_pose": np.asarray(estimate.object_pose, dtype=np.float32),
        "goal_object_pose": np.asarray(estimate.goal_pose, dtype=np.float32),
        "pusher_pose": np.asarray(estimate.pusher_pose, dtype=np.float32),
    }
    if candidate_mask is not None:
        result["candidate_mask"] = np.asarray(candidate_mask, dtype=bool)
    if geometry_points is not None:
        result["geometry_points"] = np.asarray(geometry_points, dtype=np.float32)
    if ring_offset is not None:
        result["ring_offset"] = np.asarray(ring_offset, dtype=np.int64)
    if moment_per_mass is not None:
        result["moment_per_mass"] = np.asarray(moment_per_mass, dtype=np.float32)
    return result


__all__ = [
    "PoseEstimate",
    "PushTRGBPoseEstimator",
    "TemporalGoalPoseTracker",
    "make_flow_contact_inputs",
    "render_pusht_rgb_frame",
    "resize_rgb_frame",
    "rigid_flow",
    "tee_outline_local",
    "wrap_angle",
]
