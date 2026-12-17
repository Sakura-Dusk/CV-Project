"""Interactive PushT viewer: BIT* short flow -> FlowContactModel heatmap.

The script uses the official BIT* object planner to produce one bounded
short-step target pose, builds ``flow_ref`` in the object frame used by the
training data, and colors the T-block boundary by the predicted contact score.

The boundary candidate template is loaded from a training NPZ instead of
being re-sampled with ``tee_boundary_local``.  The training pipeline used the
T-block's area centroid as the local origin (y = 40.714 px for the default
geometry), while Pymunk's ``body.position`` is the body-frame origin (y = 0 at
the bottom edge), and the training normals contain face normals only.
Re-sampling would shift the local origin by 40.714 px and introduce radial
corner normals, so the checkpoint would see a different input distribution.

Usage:
    python pusht_flow_contact_viz.py \
        --checkpoint outputs/flow_contact/best.pt \
        --planner-root third_party/Receding-Horizon-Pushing

    # Use feedback_pusht_baseline's 1024px no-wall PushT environment.
    python pusht_flow_contact_viz.py \
        --env feedback \
        --checkpoint outputs/flow_contact/best.pt \
        --planner-root third_party/Receding-Horizon-Pushing

Keys:
    P       plan one BIT* short flow and draw the contact-score heatmap
    R       reset the PushT scene
    Esc     quit
    mouse   move the pusher

Headless smoke test:
    python pusht_flow_contact_viz.py --headless --once \
        --save-frame /tmp/flow_contact_heatmap.png
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path

# Must be set before pygame is imported.  The dummy driver lets the script
# render and save a frame on a machine without an X11/Wayland session.
if "--headless" in sys.argv:
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

import numpy as np
import pygame
import torch

from models import FlowContactModel, FlowContactModelConfig
from pusht_adapter import (
    BITStar2DPlanner,
    PushTContactEnv,
    PusherTransitPlanner,
    ShortFlowPlanner,
    active_tee_face,
    rotation_2d,
    tee_outline_local,
    wrap_angle,
)


@dataclass
class HeatmapPrediction:
    """One short-flow prediction and its boundary scores."""

    current_pose: np.ndarray
    target_pose: np.ndarray
    current_points_world: np.ndarray
    future_points_world: np.ndarray
    normals_world: np.ndarray
    scores: np.ndarray
    candidate_mask: np.ndarray
    planner_name: str
    planner_status: str
    plan_seconds: float
    top_index: int


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("outputs/flow_contact/best.pt"),
        help="FlowContactModel checkpoint produced by train_contact.py",
    )
    parser.add_argument(
        "--geometry-template",
        type=Path,
        default=Path("train/sample_000.npz"),
        help="NPZ sample whose points_local/normals_local define the input frame",
    )
    parser.add_argument(
        "--planner-root",
        type=Path,
        default=Path("third_party/Receding-Horizon-Pushing"),
        help="planner checkout used by the BIT* planner",
    )
    parser.add_argument(
        "--env",
        choices=("gym", "feedback"),
        default="gym",
        help=(
            "gym: 512px walled PushTEnv; "
            "feedback: 1024px no-wall PushTFeedbackEnv from feedback_pusht_baseline"
        ),
    )
    parser.add_argument(
        "--score-scale",
        choices=("auto", "absolute"),
        default="auto",
        help=(
            "auto: stretch each prediction's [min, max] to the full color range; "
            "absolute: map the raw [0, 1] score"
        ),
    )
    parser.add_argument(
        "--flow-planner",
        choices=("generator", "bitstar", "linear"),
        default="generator",
        help=(
            "generator: match flow_contact_generator (thin-solid center, "
            "path[1], 17px/0.21rad); bitstar: previous body-origin behavior; "
            "linear: straight short step"
        ),
    )
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default="auto",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--damping", type=float, default=0.0)
    parser.add_argument(
        "--auto-replan",
        action="store_true",
        help=(
            "feedback mode: repeatedly run P then E until coverage >= success "
            "threshold or --max-replans is reached"
        ),
    )
    parser.add_argument(
        "--max-replans",
        type=int,
        default=40,
        help="maximum P+E iterations in --auto-replan mode",
    )
    parser.add_argument(
        "--video",
        type=Path,
        default=None,
        help="save the auto-replan visualization to this MP4 path",
    )
    parser.add_argument(
        "--video-fps",
        type=int,
        default=10,
        help="MP4 frame rate for --video",
    )
    parser.add_argument(
        "--push-backend",
        choices=("normal", "generator", "mpc"),
        default="normal",
        help=(
            "normal: slow inward-normal push that stops at peak coverage; "
            "generator: data-collector ready/end straight push; "
            "mpc: Feedback Family-of-Modes MPC"
        ),
    )
    parser.add_argument(
        "--push-steps",
        type=int,
        default=40,
        help="MPC action budget for one E-key push (mpc backend only)",
    )
    parser.add_argument(
        "--normal-step-pixels",
        type=float,
        default=0.75,
        help="pusher target advance per 0.1 s control step (normal backend)",
    )
    parser.add_argument(
        "--normal-max-travel",
        type=float,
        default=58.0,
        help="maximum inward travel from the ready point (normal backend)",
    )
    parser.add_argument(
        "--normal-patience",
        type=int,
        default=4,
        help="stop after this many control steps without coverage gain",
    )
    parser.add_argument(
        "--normal-min-gain",
        type=float,
        default=0.0005,
        help="coverage improvement that counts as progress",
    )
    parser.add_argument(
        "--normal-drop-tolerance",
        type=float,
        default=0.01,
        help="stop immediately when coverage drops this far below the best",
    )
    parser.add_argument(
        "--normal-release-pixels",
        type=float,
        default=5.0,
        help="outward release distance after the coverage peak",
    )
    parser.add_argument(
        "--normal-distance-mode",
        choices=("flow", "fixed"),
        default="flow",
        help=(
            "flow: push distance from the short-flow normal component at the "
            "selected contact; fixed: use --normal-fixed-push"
        ),
    )
    parser.add_argument(
        "--normal-fixed-push",
        type=float,
        default=20.0,
        help="push distance for --normal-distance-mode fixed",
    )
    parser.add_argument(
        "--normal-min-push",
        type=float,
        default=4.0,
        help="minimum feed-forward push distance",
    )
    parser.add_argument(
        "--normal-max-push",
        type=float,
        default=30.0,
        help="maximum feed-forward push distance",
    )
    parser.add_argument(
        "--normal-overshoot",
        type=float,
        default=0.0,
        help="extra travel beyond the feed-forward push distance",
    )
    parser.add_argument(
        "--push-top-k",
        type=int,
        default=16,
        help="try this many scored contacts until a feasible push is found",
    )
    parser.add_argument(
        "--push-safety-margin",
        type=float,
        default=8.0,
        help="clearance used when checking a pusher approach point",
    )
    parser.add_argument(
        "--push-allow-corners",
        action="store_true",
        help=(
            "also try reflex/concave corners; convex corners are tried by "
            "default"
        ),
    )
    parser.add_argument(
        "--push-allow-occluded",
        action="store_true",
        help=(
            "also try points whose ready point was pushed far out by "
            "occlusion; skipped by default for execution"
        ),
    )
    parser.add_argument(
        "--push-on-start",
        action="store_true",
        help="run one E-equivalent push after the first prediction",
    )
    parser.add_argument(
        "--flow-step",
        type=float,
        default=17.0,
        help="max short-step translation in pixels (generator default: 17)",
    )
    parser.add_argument(
        "--flow-angle-deg",
        type=float,
        default=12.03,
        help="max short-step rotation in degrees (0.21 rad = 12.03 deg)",
    )
    parser.add_argument(
        "--planner-scale",
        type=float,
        default=0.002,
        help="pixels-to-metres scale for bitstar; generator mode uses 1/512",
    )
    parser.add_argument(
        "--once",
        action="store_true",
        help="predict, render one frame, optionally save it, and exit",
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        help="use SDL's dummy video driver (for smoke tests)",
    )
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument(
        "--save-frame",
        type=Path,
        default=None,
        help="save the rendered window to this PNG path",
    )
    return parser.parse_args()


def choose_device(requested: str) -> torch.device:
    if requested == "auto":
        requested = "cuda" if torch.cuda.is_available() else "cpu"
    if requested == "cuda" and not torch.cuda.is_available():
        raise SystemExit("--device cuda was requested but CUDA is unavailable")
    return torch.device(requested)


def load_model(
    checkpoint_path: Path,
    device: torch.device,
) -> tuple[FlowContactModel, dict, int]:
    if not checkpoint_path.is_file():
        raise SystemExit(f"checkpoint does not exist: {checkpoint_path}")

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=True,
    )
    config = FlowContactModelConfig(**checkpoint["model_config"])
    model = FlowContactModel(config).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    epoch = int(checkpoint.get("epoch", -1))
    return model, checkpoint, epoch


def load_geometry_template(
    template_path: Path,
    point_count: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load the training candidate template and the body-frame shift.

    Returns ``(points_template, normals_template, shift)`` where
    ``body_points = points_template - shift`` are coordinates in the Pymunk
    body frame, i.e. relative to ``body.position``.
    """

    if not template_path.is_file():
        raise SystemExit(f"geometry template does not exist: {template_path}")

    with np.load(template_path, allow_pickle=False) as data:
        points = np.asarray(data["points_local"], dtype=np.float32)
        normals = np.asarray(data["normals_local"], dtype=np.float32)
        if "candidate_mask" in data.files:
            candidate_mask = np.asarray(data["candidate_mask"], dtype=bool)
        else:
            candidate_mask = np.ones(points.shape[0], dtype=bool)

    if points.shape != (point_count, 2):
        raise SystemExit(
            f"{template_path}: points_local has shape {points.shape}, "
            f"expected {(point_count, 2)}"
        )
    if normals.shape != (point_count, 2):
        raise SystemExit(
            f"{template_path}: normals_local has shape {normals.shape}, "
            f"expected {(point_count, 2)}"
        )
    if candidate_mask.shape != (point_count,):
        raise SystemExit(
            f"{template_path}: candidate_mask has shape {candidate_mask.shape}, "
            f"expected {(point_count,)}"
        )

    lengths = np.linalg.norm(normals[candidate_mask], axis=1)
    if lengths.size and not np.allclose(lengths, 1.0, atol=1e-3, rtol=1e-3):
        raise SystemExit(
            f"{template_path}: normals_local are not unit vectors "
            f"(max error {np.max(np.abs(lengths - 1.0)):.3e})"
        )

    # The training data uses the T-block's area centroid as the local origin
    # (y = 40.714 for scale=30, length=4).  Pymunk's ``body.position`` is the
    # body-frame origin, not the centre of gravity; ``tee_outline_local()``
    # is expressed in that same body frame (y = 0 at the bottom edge).  Both
    # frames share axes, so the difference is a pure translation.
    body_frame_min = tee_outline_local().min(axis=0)
    shift = (points[candidate_mask].min(axis=0) - body_frame_min).astype(np.float32)
    if abs(float(shift[0])) > 1e-3:
        raise SystemExit(
            f"{template_path}: template x-axis is not aligned with the gym "
            f"body (shift {shift})"
        )

    return points, normals, shift


def predict_heatmap(
    env: PushTContactEnv,
    planner: ShortFlowPlanner | BITStar2DPlanner,
    model: FlowContactModel,
    template_points: np.ndarray,
    template_normals: np.ndarray,
    shift: np.ndarray,
    device: torch.device,
) -> HeatmapPrediction:
    current_pose = env.current_pose().astype(np.float32)
    goal_pose = np.asarray(env.goal_pose, dtype=np.float32)

    plan_started = time.perf_counter()
    target_pose = np.asarray(
        planner.next_pose(current_pose, goal_pose),
        dtype=np.float32,
    )
    plan_seconds = time.perf_counter() - plan_started

    body_points = template_points - shift
    current_rotation = rotation_2d(float(current_pose[2]))
    target_rotation = rotation_2d(float(target_pose[2]))

    current_world = body_points @ current_rotation.T + current_pose[:2]
    future_world = body_points @ target_rotation.T + target_pose[:2]

    # Convert the world-frame material displacement to the initial object
    # frame.  Row-vector form: flow = displacement @ R_current.
    flow_template = (future_world - current_world) @ current_rotation
    normals_world = template_normals @ current_rotation.T

    def batch(array: np.ndarray) -> torch.Tensor:
        return torch.from_numpy(
            np.ascontiguousarray(array[None], dtype=np.float32)
        ).to(device)

    # New geometry NPZ files use zero normals for padding rows.  The mask is
    # derived here because the legacy visualization API only passes points and
    # normals through its existing call sites.
    candidate_mask = np.linalg.norm(template_normals, axis=1) > 0.5
    mask_tensor = torch.from_numpy(candidate_mask[None]).to(device)

    with torch.no_grad():
        outputs = model(
            batch(template_points),
            batch(template_normals),
            batch(flow_template),
            point_mask=mask_tensor,
        )
    scores = outputs["contact_score"][0].detach().cpu().numpy()
    masked_scores = np.where(candidate_mask, scores, -np.inf)
    top_index = int(np.argmax(masked_scores))

    return HeatmapPrediction(
        current_pose=current_pose,
        target_pose=target_pose,
        current_points_world=current_world,
        future_points_world=future_world,
        normals_world=normals_world,
        scores=scores,
        candidate_mask=candidate_mask,
        planner_name=type(planner).__name__,
        planner_status=getattr(planner, "last_status", "linear short flow"),
        plan_seconds=plan_seconds,
        top_index=top_index,
    )


def normalized_scores(scores: np.ndarray) -> np.ndarray:
    score_min = float(np.min(scores))
    score_range = float(np.max(scores) - score_min)
    if score_range < 1e-6:
        return np.full_like(scores, 0.5, dtype=np.float32)
    return ((scores - score_min) / score_range).astype(np.float32)


def scored_candidate_order(prediction: HeatmapPrediction) -> np.ndarray:
    """Return valid candidate indices in descending predicted-score order."""

    valid_indices = np.flatnonzero(prediction.candidate_mask)
    return valid_indices[np.argsort(-prediction.scores[valid_indices])]


def score_color(value: float) -> tuple[int, int, int]:
    value = float(np.clip(value, 0.0, 1.0))
    if value < 0.5:
        amount = value / 0.5
        return (int(30 + 225 * amount), int(80 + 175 * amount), 255)
    amount = (value - 0.5) / 0.5
    return (255, int(255 - 215 * amount), int(255 - 255 * amount))


def pixel(point: np.ndarray) -> tuple[int, int]:
    return tuple(np.round(point[:2]).astype(int))


def is_reflex_corner(corner_index: int) -> bool:
    """Return True for a re-entrant (concave) T-block corner.

    ``tee_outline_local`` is counter-clockwise, so a negative cross product
    at a vertex means the interior angle is greater than 180 degrees.  Those
    are the corners a round pusher cannot approach from outside without
    hitting the adjacent arm.  Convex corners (positive cross) are reachable.
    """

    vertices = tee_outline_local()
    count = len(vertices)
    index = int(corner_index) % count
    previous = vertices[(index - 1) % count]
    current = vertices[index]
    following = vertices[(index + 1) % count]
    incoming = current - previous
    outgoing = following - current
    cross = float(incoming[0] * outgoing[1] - incoming[1] * outgoing[0])
    return cross < 0.0


def draw_text_panel(
    surface: pygame.Surface,
    lines: list[str],
    height: int = 64,
) -> None:
    panel = pygame.Surface((surface.get_width(), height), pygame.SRCALPHA)
    panel.fill((255, 255, 255, 215))
    surface.blit(panel, (0, 0))
    font = pygame.font.Font(None, 18)
    for index, line in enumerate(lines):
        text = font.render(line, True, (25, 25, 25))
        surface.blit(text, (8, 6 + index * 18))


def draw_legend(
    surface: pygame.Surface,
    low_label: str,
    high_label: str,
) -> None:
    left = 8
    top = surface.get_height() - 24
    width = 140
    height = 10
    segments = 70
    for index in range(segments):
        color = score_color(index / (segments - 1))
        x = left + int(index * width / segments)
        pygame.draw.rect(surface, color, (x, top, width // segments + 1, height))
    font = pygame.font.Font(None, 16)
    high_surface = font.render(high_label, True, (25, 25, 25))
    surface.blit(font.render(low_label, True, (25, 25, 25)), (left, top - 14))
    surface.blit(
        high_surface,
        (left + width - high_surface.get_width(), top - 14),
    )


def draw_heatmap(
    surface: pygame.Surface,
    prediction: HeatmapPrediction,
    epoch: int,
    coverage: float,
    planner: ShortFlowPlanner | BITStar2DPlanner,
    score_scale: str = "auto",
    draw_panel: bool = True,
) -> None:
    if surface is None:
        return

    # BIT* path, if the planner kept one.
    path = getattr(planner, "last_path", None)
    if path is not None and len(path) > 1:
        path = np.asarray(path, dtype=np.float32)
        for start, end in zip(path[:-1], path[1:]):
            pygame.draw.line(
                surface,
                (185, 185, 185),
                pixel(start),
                pixel(end),
                1,
            )

    # Short-flow arrows.
    valid_indices = np.flatnonzero(prediction.candidate_mask)
    stride = max(1, len(valid_indices) // 24)
    for current, future in zip(
        prediction.current_points_world[valid_indices[::stride]],
        prediction.future_points_world[valid_indices[::stride]],
    ):
        pygame.draw.line(surface, (70, 150, 255), pixel(current), pixel(future), 1)
        pygame.draw.circle(surface, (70, 150, 255), pixel(future), 2)

    # Target pose marker.
    target = prediction.target_pose
    target_rotation = rotation_2d(float(target[2]))
    heading = target[:2] + 18.0 * target_rotation[:, 0]
    pygame.draw.circle(surface, (0, 120, 255), pixel(target), 5, 2)
    pygame.draw.line(surface, (0, 120, 255), pixel(target), pixel(heading), 2)

    # Heatmap band along the ordered boundary.  Consecutive training points
    # are adjacent material points, so the closing segment is also a boundary
    # segment.
    valid_scores = prediction.scores[valid_indices]
    score_min = float(np.min(valid_scores))
    score_max = float(np.max(valid_scores))
    if score_scale == "absolute":
        norm = np.clip(valid_scores, 0.0, 1.0).astype(np.float32)
    else:
        # Normalize this prediction's [min, max] to [0, 1].  The highest
        # contact therefore always receives the 1.0 color, while the panel
        # still reports the raw score range.
        norm = normalized_scores(valid_scores)
    low_label, high_label = "0.00", "1.00"
    points = prediction.current_points_world
    count = len(valid_indices)
    for position, index in enumerate(valid_indices):
        next_index = int(valid_indices[(position + 1) % count])
        color = score_color(
            (float(norm[position]) + float(norm[(position + 1) % count])) / 2.0
        )
        pygame.draw.line(
            surface,
            color,
            pixel(points[index]),
            pixel(points[next_index]),
            6,
        )

    if draw_panel:
        status = prediction.planner_status
        if len(status) > 72:
            status = status[:69] + "..."
        draw_text_panel(
            surface,
            [
                f"FlowContact epoch {epoch} | {prediction.planner_name} | "
                f"plan {prediction.plan_seconds:.2f}s",
                f"status: {status}",
                f"score range [{score_min:.3f}, {score_max:.3f}] | "
                f"top {float(prediction.scores[prediction.top_index]):.3f} | "
                f"coverage {coverage:.3f}",
                "P predict | E push | R reset | Esc quit",
            ],
            height=82,
        )
    draw_legend(surface, low_label, high_label)


def draw_help(surface: pygame.Surface) -> None:
    if surface is None:
        return
    draw_text_panel(
        surface,
        [
            "BIT* short flow -> FlowContactModel heatmap",
            "P: predict | E: push (feedback mode) | R: reset | Esc: quit",
            "Mouse moves the pusher",
        ],
        height=50,
    )


def print_prediction(prediction: HeatmapPrediction) -> None:
    top = int(prediction.top_index)
    print(f"current pose: {np.round(prediction.current_pose, 3)}")
    print(f"target pose:  {np.round(prediction.target_pose, 3)}")
    print(
        f"planner: {prediction.planner_name} | {prediction.planner_status} | "
        f"{prediction.plan_seconds:.2f}s"
    )
    print(
        "scores: "
        f"min={float(prediction.scores.min()):.4f} "
        f"max={float(prediction.scores.max()):.4f} "
        f"mean={float(prediction.scores.mean()):.4f}"
    )
    print(
        f"top: index={top} score={float(prediction.scores[top]):.4f} "
        f"world={np.round(prediction.current_points_world[top], 3)}"
    )


def load_generator_geometry() -> tuple[np.ndarray, np.ndarray]:
    """Load the exact 64-point cloud and thin-solid centre used by the data."""

    root = (
        Path(__file__).resolve().parent
        / "flow_contact_generator"
        / "flow_contact_generator"
    )
    if not root.is_dir():
        raise SystemExit(
            "generator planner requires the flow_contact_generator directory: "
            f"{root}"
        )
    for path in (root, root / "clients" / "contact_peers"):
        text = str(path)
        if text not in sys.path:
            sys.path.insert(0, text)
    try:
        from picture_flow.core import boundary
        from yuan_rollout import thin_solid_cloud
    except (ImportError, ModuleNotFoundError) as error:
        raise SystemExit(
            "Unable to import flow_contact_generator geometry helpers: "
            f"{error}"
        ) from error

    points = np.asarray(boundary(64), dtype=np.float32)
    _, center, _ = thin_solid_cloud()
    points = np.asarray(points, dtype=np.float32)
    center = np.asarray(center, dtype=np.float32)
    if points.shape != (64, 2):
        raise SystemExit(f"Unexpected generator point cloud shape: {points.shape}")
    return points, center


class GeneratorAlignedPlanner(BITStar2DPlanner):
    """BIT* short-step policy copied from flow_contact_generator.

    The planner state is the thin-solid point-cloud centre, the object cloud
    is expressed relative to that centre, and the short goal is
    ``path[1]`` with independent 17 px / 0.21 rad clipping.
    """

    def __init__(
        self,
        generator_points: np.ndarray,
        center: np.ndarray,
        *,
        planner_root: str | Path,
        max_translation: float,
        max_rotation: float,
        pixel_scale: float,
        world_size: float,
        include_walls: bool,
    ) -> None:
        super().__init__(
            generator_points - center,
            planner_root=planner_root,
            max_translation=max_translation,
            max_rotation=max_rotation,
            pixel_scale=pixel_scale,
            world_size=world_size,
            include_walls=include_walls,
            point_inflation=0.008,
            collision_check_resolution=0.002,
        )
        self.center = np.asarray(center, dtype=np.float32)
        self.max_translation = float(max_translation)
        self.max_rotation = float(max_rotation)

    def _center_world(self, pose: np.ndarray) -> np.ndarray:
        pose = np.asarray(pose, dtype=np.float32)
        return self.center @ rotation_2d(float(pose[2])).T + pose[:2]

    def _plan_body(self, current_pose: np.ndarray, goal_pose: np.ndarray) -> np.ndarray:
        start_center = self._center_world(current_pose)
        goal_center = self._center_world(goal_pose)
        path_center = super()._plan(
            np.r_[start_center, current_pose[2]].astype(np.float32),
            np.r_[goal_center, goal_pose[2]].astype(np.float32),
        )
        path = np.asarray(path_center, dtype=np.float32).copy()
        for point in path:
            point[:2] -= self.center @ rotation_2d(float(point[2])).T
        return path

    def next_pose(self, current_pose: np.ndarray, goal_pose: np.ndarray) -> np.ndarray:
        current_pose = np.asarray(current_pose, dtype=np.float32)
        goal_pose = np.asarray(goal_pose, dtype=np.float32)
        try:
            path = self._plan_body(current_pose, goal_pose)
            self.last_path = path
            self.last_status = f"generator BIT* path with {len(path)} states"
        except (RuntimeError, ValueError) as error:
            self.last_path = np.vstack((current_pose, goal_pose)).astype(np.float32)
            self.last_status = f"generator BIT* fallback: {error}"
            return self.short_step.next_pose(current_pose, goal_pose)

        if len(path) < 2:
            self.last_status = "generator BIT* fallback: path shorter than two states"
            return self.short_step.next_pose(current_pose, goal_pose)

        start_center = self._center_world(current_pose)
        target_center = self._center_world(path[1])
        relative_angle = wrap_angle(float(path[1, 2] - current_pose[2]))
        angle = wrap_angle(
            float(
                current_pose[2]
                + np.clip(relative_angle, -self.max_rotation, self.max_rotation)
            )
        )
        delta = target_center - start_center
        distance = float(np.linalg.norm(delta))
        if distance > self.max_translation:
            target_center = start_center + delta * (self.max_translation / distance)
        subgoal_xy = target_center - self.center @ rotation_2d(angle).T
        return np.r_[subgoal_xy, angle].astype(np.float32)

    def reached(self, current_pose: np.ndarray, goal_pose: np.ndarray) -> bool:
        return self.short_step.reached(current_pose, goal_pose)


_GENERATOR_PUSH_GEOMETRY: tuple[np.ndarray, ...] | None = None


def load_generator_push_geometry() -> tuple[np.ndarray, ...]:
    """Load the per-point ready/end positions used by the data collector."""

    global _GENERATOR_PUSH_GEOMETRY
    if _GENERATOR_PUSH_GEOMETRY is not None:
        return _GENERATOR_PUSH_GEOMETRY

    root = (
        Path(__file__).resolve().parent
        / "flow_contact_generator"
        / "flow_contact_generator"
    )
    if not root.is_dir():
        raise SystemExit(
            "generator push backend requires the flow_contact_generator "
            f"directory: {root}"
        )
    for path in (
        root,
        root / "clients" / "flow_contact_data",
        root / "clients" / "contact_peers",
    ):
        text = str(path)
        if text not in sys.path:
            sys.path.insert(0, text)
    try:
        from collect import probe_geometry
    except (ImportError, ModuleNotFoundError) as error:
        raise SystemExit(
            "Unable to import flow_contact_generator probe geometry: "
            f"{error}"
        ) from error

    points, normals, ready, end, offsets = probe_geometry()
    _GENERATOR_PUSH_GEOMETRY = (
        np.asarray(points, dtype=np.float32),
        np.asarray(normals, dtype=np.float32),
        np.asarray(ready, dtype=np.float32),
        np.asarray(end, dtype=np.float32),
        np.asarray(offsets, dtype=np.float32),
    )
    return _GENERATOR_PUSH_GEOMETRY


def plan_transit_with_fallback(
    env: PushTContactEnv,
    ready_world: np.ndarray,
    outward_world: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float] | None:
    """Plan to a pre-ready point, reducing clearance only if necessary.

    A T-block notch can cap the face-normal clearance below the preferred
    8 px margin (for example 19.69 px for radius 15).  Try 8/4/2/1 px before
    giving up, starting each attempt from the untouched pusher position.
    """

    outward_world = np.asarray(outward_world, dtype=np.float64)
    ready_world = np.asarray(ready_world, dtype=np.float64)
    for margin in (8.0, 4.0, 2.0, 1.0):
        planner = PusherTransitPlanner(
            env,
            grid_resolution=8.0,
            safety_margin=margin,
        )
        pre_ready = ready_world + outward_world * 12.0
        for _ in range(10):
            if planner._point_is_free(pre_ready):
                break
            pre_ready = pre_ready + outward_world * 6.0
        else:
            continue
        try:
            path = planner.plan(
                np.asarray(env.agent.position),
                pre_ready,
            )
        except RuntimeError:
            continue
        return pre_ready, path, margin
    return None


def planned_retreat(
    env: PushTContactEnv,
    target: np.ndarray,
    outward: np.ndarray,
    *,
    release_pixels: float = 6.0,
    on_step: object | None = None,
) -> bool:
    """Release contact, then plan and execute a collision-free retreat path.

    The pusher may be inside the block after a push, so a short straight
    outward release is unavoidable.  Once its centre is collision-free, the
    remaining retreat is planned with ``PusherTransitPlanner``; the supplied
    target is used when it is still free, otherwise a point further outward
    from the current contact is selected.
    """

    outward = np.asarray(outward, dtype=np.float64)
    norm = float(np.linalg.norm(outward))
    if norm < 1e-6:
        return False
    outward = outward / norm

    old_dynamics = (env.control_hz, env.k_p, env.k_v)
    env.control_hz, env.k_p, env.k_v = 10.0, 100.0, 20.0
    try:
        release_step = max(1.0, float(release_pixels) * 0.6)
        for margin in (8.0, 4.0, 2.0, 1.0):
            planner = PusherTransitPlanner(
                env,
                grid_resolution=8.0,
                safety_margin=margin,
            )
            for _ in range(12):
                actual = np.asarray(env.agent.position, dtype=np.float64)
                if planner._point_is_free(actual):
                    break
                release = actual + outward * release_step
                env.step(np.clip(release, 0.0, float(env.world_size)))
                if on_step is not None:
                    on_step(
                        "release",
                        np.asarray(target, dtype=np.float32),
                        None,
                    )
            else:
                continue

            candidate = np.asarray(target, dtype=np.float64)
            if not planner._point_is_free(candidate):
                candidate = (
                    np.asarray(env.agent.position, dtype=np.float64)
                    + outward * 30.0
                )
            for _ in range(12):
                if planner._point_is_free(candidate):
                    break
                candidate = candidate + outward * 10.0
            else:
                continue

            try:
                path = planner.plan(
                    np.asarray(env.agent.position),
                    candidate,
                )
            except RuntimeError:
                continue

            for start_segment, end_segment in zip(path[:-1], path[1:]):
                distance = float(
                    np.linalg.norm(end_segment - start_segment)
                )
                steps = max(1, int(np.ceil(distance / 3.0)))
                for point in np.linspace(
                    start_segment,
                    end_segment,
                    steps + 1,
                    dtype=np.float32,
                )[1:]:
                    env.step(np.clip(point, 0.0, float(env.world_size)))
                    if on_step is not None:
                        on_step(
                            "retreat",
                            candidate.astype(np.float32),
                            path,
                        )
            return True
        return False
    finally:
        env.control_hz, env.k_p, env.k_v = old_dynamics


def run_generator_push(
    env: PushTContactEnv,
    prediction: HeatmapPrediction,
    index: int,
    *,
    on_step: object | None = None,
) -> dict[str, object]:
    """Push one model-selected contact exactly like the data collector.

    The data generator places the pusher at the precomputed ``ready`` point
    and commands ``env.step(end)`` for ten 10-Hz control steps.  It does not
    use a feedback controller.  This helper makes the same open-loop push,
    after transiting to the ready point with the existing grid planner.
    """

    from feedback_pusht_baseline import coverage_for_pose

    points, normals, ready, end, offsets = load_generator_push_geometry()
    current_pose = np.asarray(env.current_pose(), dtype=np.float32)
    rotation = rotation_2d(float(current_pose[2]))
    ready_world = ready[index] @ rotation.T + current_pose[:2]
    end_world = end[index] @ rotation.T + current_pose[:2]
    aim_world = points[index] @ rotation.T + current_pose[:2]
    initial_short = float(coverage_for_pose(env, prediction.target_pose))

    if not np.all(
        (ready_world >= 0.0) & (ready_world <= float(env.world_size))
    ):
        return {
            "status": "generator_ready_out_of_bounds",
            "steps": 0,
            "short_coverage": initial_short,
            "final_short_coverage": initial_short,
            "contact_events": len(env.contact_events),
        }

    contacts_before_transit = len(env.contact_events)
    old_dynamics = (env.control_hz, env.k_p, env.k_v)
    env.control_hz, env.k_p, env.k_v = 10.0, 100.0, 20.0
    outward_world = normals[index] @ rotation.T
    planned_transit = plan_transit_with_fallback(
        env,
        ready_world,
        outward_world,
    )
    if planned_transit is None:
        env.control_hz, env.k_p, env.k_v = old_dynamics
        return {
            "status": "generator_transit_failed",
            "steps": 0,
            "short_coverage": initial_short,
            "final_short_coverage": initial_short,
            "contact_events": len(env.contact_events),
        }
    pre_ready, transit_path, transit_margin = planned_transit

    display_path = np.vstack(
        (transit_path, ready_world[None].astype(np.float32))
    )

    def notify(phase: str) -> None:
        if on_step is not None:
            on_step(phase, aim_world, display_path)

    notify("transit")
    for start, end_segment in zip(transit_path[:-1], transit_path[1:]):
        distance = float(np.linalg.norm(end_segment - start))
        steps = max(1, int(np.ceil(distance / 4.0)))
        for target in np.linspace(
            start,
            end_segment,
            steps + 1,
            dtype=np.float32,
        )[1:]:
            env.step(np.clip(target, 0.0, float(env.world_size)))
            notify("transit")

    approach_distance = float(np.linalg.norm(ready_world - pre_ready))
    approach_steps = max(1, int(np.ceil(approach_distance / 3.0)))
    for target in np.linspace(
        pre_ready,
        ready_world,
        approach_steps + 1,
        dtype=np.float32,
    )[1:]:
        env.step(np.clip(target, 0.0, float(env.world_size)))
        notify("transit")

    # The collector resets both bodies with zero velocity before the probe.
    transit_contacts = len(env.contact_events) - contacts_before_transit
    env.agent.velocity = (0.0, 0.0)
    env.block.velocity = (0.0, 0.0)
    env.block.angular_velocity = 0.0
    env.space.reindex_shapes_for_body(env.agent)
    env.space.reindex_shapes_for_body(env.block)
    coverages = [initial_short]
    original_step = env.space.step

    def observed_step(dt: float) -> None:
        original_step(dt)
        coverages.append(
            float(coverage_for_pose(env, prediction.target_pose))
        )

    env.space.step = observed_step
    try:
        for _ in range(10):
            env.step(np.clip(end_world, 0.0, float(env.world_size)))
            notify("push")
    finally:
        del env.space.step
        env.control_hz, env.k_p, env.k_v = old_dynamics

    contacts_before_retreat = len(env.contact_events)
    retreat_ok = planned_retreat(
        env,
        ready_world,
        outward_world,
        on_step=on_step,
    )
    retreat_contacts = len(env.contact_events) - contacts_before_retreat

    return {
        "status": "generator_push",
        "steps": 10,
        "short_coverage": max(coverages),
        "final_short_coverage": float(
            coverage_for_pose(env, prediction.target_pose)
        ),
        "contact_events": len(env.contact_events),
        "transit_contacts": transit_contacts,
        "transit_margin": float(transit_margin),
        "retreat_contacts": retreat_contacts,
        "retreat_ok": retreat_ok,
        "ready": ready_world.tolist(),
        "end": end_world.tolist(),
        "aim": aim_world.tolist(),
        "tangent_offset": float(offsets[index]),
    }


def run_normal_peak_push(
    env: PushTContactEnv,
    prediction: HeatmapPrediction,
    index: int,
    *,
    step_pixels: float,
    max_travel: float,
    patience: int,
    min_gain: float,
    drop_tolerance: float = 0.01,
    release_pixels: float,
    distance_mode: str = "flow",
    fixed_push: float = 20.0,
    min_push: float = 4.0,
    max_push: float = 30.0,
    overshoot: float = 6.0,
    final_retreat: bool = True,
    on_step: object | None = None,
) -> dict[str, object]:
    """Slow inward-normal push that stops at the peak short-flow coverage.

    The pusher starts at the data collector's collision-free ``ready`` point
    and advances along the inward face normal in small increments.  Coverage
    is sampled after every physics substep.  When coverage stops improving for
    ``patience`` control steps, the pusher backs off by
    ``release_pixels`` instead of continuing to the generator's fixed end.
    """

    from feedback_pusht_baseline import coverage_for_pose

    points, normals, ready, _, offsets = load_generator_push_geometry()
    current_pose = np.asarray(env.current_pose(), dtype=np.float32)
    rotation = rotation_2d(float(current_pose[2]))
    ready_world = ready[index] @ rotation.T + current_pose[:2]
    inward_world = -(normals[index] @ rotation.T)
    aim_world = points[index] @ rotation.T + current_pose[:2]
    initial_short = float(coverage_for_pose(env, prediction.target_pose))
    # The pusher only touches the boundary after travelling most of the
    # ready-to-contact distance.  Do not count "no gain" before then.
    contact_travel = max(
        0.0,
        float(np.linalg.norm(ready_world - aim_world)) - 15.0,
    )
    flow_world = (
        prediction.future_points_world[index]
        - prediction.current_points_world[index]
    )
    flow_push = float(np.dot(flow_world, inward_world))
    if distance_mode == "fixed":
        push_distance = float(fixed_push)
    else:
        push_distance = flow_push if flow_push > 0.0 else float(min_push)
    push_distance = float(np.clip(push_distance, min_push, max_push))
    effective_max_travel = min(
        float(max_travel),
        contact_travel + push_distance + float(overshoot),
    )
    if contact_travel >= effective_max_travel:
        return {
            "status": "normal_contact_out_of_range",
            "steps": 0,
            "short_coverage": initial_short,
            "final_short_coverage": initial_short,
            "contact_events": len(env.contact_events),
            "flow_push": flow_push,
            "push_distance": push_distance,
            "max_travel": effective_max_travel,
        }

    if not np.all(
        (ready_world >= 0.0) & (ready_world <= float(env.world_size))
    ):
        return {
            "status": "normal_ready_out_of_bounds",
            "steps": 0,
            "short_coverage": initial_short,
            "final_short_coverage": initial_short,
            "contact_events": len(env.contact_events),
        }

    contacts_before_transit = len(env.contact_events)
    old_dynamics = (env.control_hz, env.k_p, env.k_v)
    env.control_hz, env.k_p, env.k_v = 10.0, 100.0, 20.0

    # Plan with full clearance, then make a short straight approach along the
    # outward normal to the 2px-clearance ready point.  If a T-block notch
    # caps the clearance below 8 px, retry with 4/2/1 px.
    outward_world = -inward_world
    planned_transit = plan_transit_with_fallback(
        env,
        ready_world,
        outward_world,
    )
    if planned_transit is None:
        env.control_hz, env.k_p, env.k_v = old_dynamics
        return {
            "status": "normal_transit_failed",
            "steps": 0,
            "short_coverage": initial_short,
            "final_short_coverage": initial_short,
            "contact_events": len(env.contact_events),
        }
    pre_ready, transit_path, transit_margin = planned_transit

    display_path = np.vstack(
        (transit_path, ready_world[None].astype(np.float32))
    )

    def notify(phase: str) -> None:
        if on_step is not None:
            on_step(phase, aim_world, display_path)

    notify("transit")
    for start, end_segment in zip(transit_path[:-1], transit_path[1:]):
        distance = float(np.linalg.norm(end_segment - start))
        path_steps = max(1, int(np.ceil(distance / 4.0)))
        for target in np.linspace(
            start,
            end_segment,
            path_steps + 1,
            dtype=np.float32,
        )[1:]:
            env.step(np.clip(target, 0.0, float(env.world_size)))
            notify("transit")

    approach_distance = float(np.linalg.norm(ready_world - pre_ready))
    approach_steps = max(1, int(np.ceil(approach_distance / 3.0)))
    for target in np.linspace(
        pre_ready,
        ready_world,
        approach_steps + 1,
        dtype=np.float32,
    )[1:]:
        env.step(np.clip(target, 0.0, float(env.world_size)))
        notify("transit")

    transit_contacts = len(env.contact_events) - contacts_before_transit
    env.agent.velocity = (0.0, 0.0)
    env.block.velocity = (0.0, 0.0)
    env.block.angular_velocity = 0.0
    env.space.reindex_shapes_for_body(env.agent)
    env.space.reindex_shapes_for_body(env.block)

    best_coverage = initial_short
    best_travel = 0.0
    steps_without_gain = 0
    steps = 0
    travel = 0.0
    original_step = env.space.step

    def observed_step(dt: float) -> None:
        nonlocal best_coverage, best_travel
        original_step(dt)
        coverage = float(coverage_for_pose(env, prediction.target_pose))
        pusher = np.asarray(env.agent.position, dtype=np.float64)
        current_travel = float(
            np.dot(pusher - ready_world, inward_world)
        )
        if coverage > best_coverage + min_gain:
            best_coverage = coverage
            best_travel = float(
                np.clip(current_travel, 0.0, effective_max_travel)
            )

    env.space.step = observed_step
    try:
        while travel < effective_max_travel:
            before = best_coverage
            travel = min(
                effective_max_travel,
                travel + max(step_pixels, 1e-3),
            )
            target = ready_world + inward_world * travel
            env.step(np.clip(target, 0.0, float(env.world_size)))
            steps += 1
            notify("normal")
            current_coverage = float(
                coverage_for_pose(env, prediction.target_pose)
            )
            if current_coverage < best_coverage - drop_tolerance:
                break
            if travel < contact_travel:
                # Still approaching the boundary; no contact yet.
                steps_without_gain = 0
            elif best_coverage > before + min_gain:
                steps_without_gain = 0
            else:
                steps_without_gain += 1
            if steps_without_gain >= max(1, patience):
                break
    finally:
        del env.space.step

    contacts_before_retreat = len(env.contact_events)
    retreat_ok = True
    if final_retreat:
        retreat_ok = planned_retreat(
            env,
            ready_world,
            -inward_world,
            release_pixels=release_pixels,
            on_step=on_step,
        )
    retreat_contacts = len(env.contact_events) - contacts_before_retreat

    env.control_hz, env.k_p, env.k_v = old_dynamics
    final_short = float(coverage_for_pose(env, prediction.target_pose))
    hit_max_travel = steps >= int(
        np.ceil(effective_max_travel / max(step_pixels, 1e-3))
    )
    return {
        "status": "normal_max_travel" if hit_max_travel else "normal_peak",
        "steps": steps,
        "short_coverage": best_coverage,
        "final_short_coverage": final_short,
        "best_travel": best_travel,
        "contact_events": len(env.contact_events),
        "transit_contacts": transit_contacts,
        "transit_margin": float(transit_margin),
        "retreat_contacts": retreat_contacts,
        "retreat_ok": retreat_ok,
        "distance_mode": distance_mode,
        "flow_push": flow_push,
        "push_distance": push_distance,
        "max_travel": effective_max_travel,
        "ready": ready_world.tolist(),
        "aim": aim_world.tolist(),
        "inward": inward_world.tolist(),
        "tangent_offset": float(offsets[index]),
    }


def build_planner(
    args: argparse.Namespace,
    planner_points: np.ndarray,
    *,
    world_size: float,
    include_walls: bool,
) -> ShortFlowPlanner | BITStar2DPlanner:
    max_rotation = np.deg2rad(args.flow_angle_deg)
    if args.flow_planner == "linear":
        return ShortFlowPlanner(
            max_translation=args.flow_step,
            max_rotation=max_rotation,
        )

    if args.flow_planner == "generator":
        generator_points, center = load_generator_geometry()
        try:
            return GeneratorAlignedPlanner(
                generator_points,
                center,
                planner_root=args.planner_root,
                max_translation=args.flow_step,
                max_rotation=max_rotation,
                pixel_scale=1.0 / 512.0,
                world_size=world_size,
                include_walls=include_walls,
            )
        except (FileNotFoundError, ImportError, ModuleNotFoundError) as error:
            raise SystemExit(
                "Unable to load the generator-aligned BIT* planner.\n"
                f"{error}\n"
                "Check --planner-root and object_planner_py."
            ) from error

    try:
        return BITStar2DPlanner(
            planner_points,
            planner_root=args.planner_root,
            max_translation=args.flow_step,
            max_rotation=max_rotation,
            pixel_scale=args.planner_scale,
            world_size=world_size,
            include_walls=include_walls,
        )
    except (FileNotFoundError, ImportError, ModuleNotFoundError) as error:
        raise SystemExit(
            "Unable to load the BIT* planner.\n"
            f"{error}\n"
            "Install the planner with:\n"
            "  python -m pip install open3d==0.19.0 scikit-build-core nanobind\n"
            "  python -m pip install -e "
            "third_party/Receding-Horizon-Pushing/third_part/new_object_planner\n"
            "Or use --flow-planner linear."
        ) from error


def save_frame(surface: pygame.Surface, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pygame.image.save(surface, str(path))
    print(f"saved frame: {path}")


def render_gym_scene(
    env: PushTContactEnv,
    prediction: HeatmapPrediction | None,
    epoch: int,
    planner: ShortFlowPlanner | BITStar2DPlanner,
    score_scale: str,
) -> None:
    """Draw the gym scene and the heatmap in a single display update."""

    scene = env._draw()
    if prediction is None:
        draw_help(scene)
    else:
        draw_heatmap(
            scene,
            prediction,
            epoch,
            float(env._get_coverage()),
            planner,
            score_scale=score_scale,
        )
    env.window.blit(scene, scene.get_rect())
    pygame.display.flip()
    if env.clock is not None:
        env.clock.tick(30)


def run_gym_viewer(
    args: argparse.Namespace,
    model: FlowContactModel,
    epoch: int,
    template_points: np.ndarray,
    template_normals: np.ndarray,
    shift: np.ndarray,
    planner_points: np.ndarray,
    device: torch.device,
) -> None:
    planner = build_planner(
        args,
        planner_points,
        world_size=512.0,
        include_walls=True,
    )
    env = PushTContactEnv(
        obs_type="state",
        render_mode="human",
        damping=args.damping,
    )
    env.control_hz = 30
    env.k_p = 50.0
    env.k_v = 14.0
    env.reset(seed=args.seed)
    # Create the window once with double buffering; per-frame rendering uses
    # env._draw() so the scene and heatmap are presented with one flip.
    pygame.init()
    pygame.display.init()
    try:
        env.window = pygame.display.set_mode((512, 512), pygame.DOUBLEBUF)
    except pygame.error:
        env.window = pygame.display.set_mode((512, 512))
    env.clock = pygame.time.Clock()
    pygame.display.set_caption("FlowContact PushT")

    prediction: HeatmapPrediction | None = None
    saved = False
    try:
        if args.once or args.headless:
            print("BIT* planning...")
            prediction = predict_heatmap(
                env,
                planner,
                model,
                template_points,
                template_normals,
                shift,
                device,
            )
            print_prediction(prediction)
            render_gym_scene(env, prediction, epoch, planner, args.score_scale)
            if args.save_frame is not None:
                save_frame(env.window, args.save_frame)
                saved = True
            if args.once:
                return

        frame = 0
        running = True
        while running:
            predict_requested = False
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                elif event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_ESCAPE:
                        running = False
                    elif event.key == pygame.K_p:
                        predict_requested = True
                    elif event.key == pygame.K_e:
                        print(
                            "E push requires --env feedback "
                            "(baseline 1024 MPC)."
                        )
                    elif event.key == pygame.K_r:
                        env.reset()
                        prediction = None
                        saved = False

            if not running:
                break

            if predict_requested:
                print("BIT* planning...")
                prediction = predict_heatmap(
                    env,
                    planner,
                    model,
                    template_points,
                    template_normals,
                    shift,
                    device,
                )
                print_prediction(prediction)
                saved = False

            mouse = np.clip(
                np.asarray(pygame.mouse.get_pos(), dtype=np.float32),
                0.0,
                float(env.world_size),
            )
            env.step(mouse)
            render_gym_scene(env, prediction, epoch, planner, args.score_scale)
            if (
                prediction is not None
                and args.save_frame is not None
                and not saved
            ):
                save_frame(env.window, args.save_frame)
                saved = True

            frame += 1
            if args.max_frames is not None and frame >= args.max_frames:
                running = False
    finally:
        env.close()


def run_feedback_viewer(
    args: argparse.Namespace,
    model: FlowContactModel,
    epoch: int,
    template_points: np.ndarray,
    template_normals: np.ndarray,
    shift: np.ndarray,
    planner_points: np.ndarray,
    device: torch.device,
) -> None:
    from feedback_pusht_baseline import (
        ContactApproach,
        FamilyOfModesMPC,
        FeedbackMPCConfig,
        FeedbackVisualizer,
        PushTFeedbackEnv,
        coverage_for_pose,
        run_short_feedback_push,
    )

    class HeatmapFeedbackVisualizer(FeedbackVisualizer):
        """Present once per capture, without the baseline's event loop.

        ``auto_present`` is True during an MPC push, so every internal
        ``capture`` updates the window once.  The heatmap presenter turns it
        off, draws the heatmap on the surface, and presents once itself.
        """

        auto_present = True

        def _handle_events(self) -> None:
            return

        def _present(self) -> None:
            if self.surface is None or self.window is None:
                return
            display = pygame.transform.smoothscale(
                self.surface,
                (self.window_size, self.window_size),
            )
            self.window.blit(display, (0, 0))
            pygame.display.flip()
            if self.clock is not None:
                self.clock.tick(self.fps)

        def capture(self, *args: object, **kwargs: object) -> None:
            kwargs["present"] = False
            super().capture(*args, **kwargs)
            if self.auto_present:
                self._present()

    env = PushTFeedbackEnv(obs_type="state", render_mode=None)
    env.control_hz = 30
    env.k_p = 50.0
    env.k_v = 14.0
    planner = build_planner(
        args,
        planner_points,
        world_size=float(env.world_size),
        include_walls=False,
    )
    controller = FamilyOfModesMPC(FeedbackMPCConfig())
    visualizer = HeatmapFeedbackVisualizer(
        env,
        show=True,
        window_size=768,
        fps=args.video_fps if args.video is not None else 30,
        video_path=args.video,
    )
    # Suppress the baseline's text panel during heatmap display; the push
    # temporarily restores it to show transit/MPC progress.
    visualizer.font = None
    env.reset(seed=args.seed)
    transit_check = PusherTransitPlanner(
        env,
        grid_resolution=8.0,
        safety_margin=args.push_safety_margin,
    )

    prediction: HeatmapPrediction | None = None
    saved = False

    def present() -> None:
        # The target pose is already drawn by draw_heatmap; skip the
        # baseline's purple short-target outline so it does not cover the
        # heatmap band.  present=False avoids capture() flipping the display
        # before the heatmap is drawn.
        visualizer.auto_present = False
        try:
            visualizer.capture(
                "FlowContact heatmap",
                short_target=None,
                present=False,
            )
            if prediction is None:
                draw_help(visualizer.surface)
            else:
                draw_heatmap(
                    visualizer.surface,
                    prediction,
                    epoch,
                    float(coverage_for_pose(env, env.goal_pose)),
                    planner,
                    score_scale=args.score_scale,
                )
            visualizer._present()
        finally:
            visualizer.auto_present = True

    def execute_normal_backend() -> bool:
        nonlocal prediction, saved
        if prediction is None:
            print("Press P first: E needs a predicted contact heatmap.")
            return False

        start_checker = PusherTransitPlanner(
            env,
            grid_resolution=8.0,
            safety_margin=0.0,
        )
        if not start_checker._point_is_free(
            np.asarray(env.agent.position)
        ):
            print(
                json.dumps(
                    {
                        "status": "normal_start_in_collision",
                        "push_backend": "normal",
                        "agent_position": [
                            float(env.agent.position.x),
                            float(env.agent.position.y),
                        ],
                        "block_position": [
                            float(env.block.position.x),
                            float(env.block.position.y),
                        ],
                        "block_angle": float(env.block.angle),
                    },
                    indent=2,
                )
            )
            return False

        order = scored_candidate_order(prediction)
        attempts: list[dict[str, object]] = []
        eligible: list[tuple[int, int, object]] = []
        generator_points, _, _, _, tangent_offsets = (
            load_generator_push_geometry()
        )
        radius = float(next(iter(env.agent.shapes)).radius)
        for rank in range(min(max(1, args.push_top_k), len(order))):
            index = int(order[rank])
            if index >= len(tangent_offsets):
                attempts.append(
                    {
                        "rank": rank,
                        "index": index,
                        "score": float(prediction.scores[index]),
                        "status": "direction_candidate_without_action_geometry",
                    }
                )
                continue
            contact = active_tee_face(
                prediction.current_points_world[index],
                env.current_pose(),
                approach_direction_world=-prediction.normals_world[index],
            )
            if contact.is_corner and not args.push_allow_corners:
                if contact.corner_index is None or is_reflex_corner(
                    contact.corner_index
                ):
                    attempts.append(
                        {
                            "rank": rank,
                            "index": index,
                            "score": float(prediction.scores[index]),
                            "status": "skipped_reflex_corner",
                        }
                    )
                    continue
            if (
                not args.push_allow_occluded
                and float(tangent_offsets[index]) > radius + 1.0
            ):
                attempts.append(
                    {
                        "rank": rank,
                        "index": index,
                        "score": float(prediction.scores[index]),
                        "status": "skipped_occluded",
                    }
                )
                continue
            eligible.append((rank, index, contact))

        if not eligible:
            print(
                json.dumps(
                    {
                        "status": "no_feasible_candidate",
                        "push_backend": "normal",
                        "attempts": attempts,
                    },
                    indent=2,
                )
            )
            return False

        initial_coverage = float(
            coverage_for_pose(env, prediction.target_pose)
        )
        planning_failures = {
            "normal_pre_ready_failed",
            "normal_ready_out_of_bounds",
            "normal_contact_out_of_range",
            "normal_transit_failed",
        }
        chosen_rank: int | None = None
        chosen_index: int | None = None
        result: dict[str, object] | None = None

        for rank, index, contact in eligible:
            print(
                f"E normal rank={rank} index={index} "
                f"score={float(prediction.scores[index]):.4f}"
            )

            def on_normal_step(
                phase: str,
                contact_point: np.ndarray,
                path: np.ndarray,
                _index: int = index,
            ) -> None:
                visualizer.capture(
                    f"normal {phase}",
                    short_target=prediction.target_pose,
                    planned_contact=contact_point,
                    planned_contact_local=generator_points[_index].astype(
                        np.float32
                    ),
                    transit_path=path,
                    replan_index=1,
                )

            visualizer.font = pygame.font.Font(None, 24)
            try:
                result = run_normal_peak_push(
                    env,
                    prediction,
                    index,
                    step_pixels=args.normal_step_pixels,
                    max_travel=args.normal_max_travel,
                    patience=args.normal_patience,
                    min_gain=args.normal_min_gain,
                    drop_tolerance=args.normal_drop_tolerance,
                    release_pixels=args.normal_release_pixels,
                    distance_mode=args.normal_distance_mode,
                    fixed_push=args.normal_fixed_push,
                    min_push=args.normal_min_push,
                    max_push=args.normal_max_push,
                    overshoot=args.normal_overshoot,
                    on_step=on_normal_step,
                )
            finally:
                visualizer.font = None

            attempts.append(
                {
                    "rank": rank,
                    "index": index,
                    "score": float(prediction.scores[index]),
                    "status": str(result["status"]),
                    "steps": int(result["steps"]),
                    "short_coverage": float(result["short_coverage"]),
                    "best_travel": float(result.get("best_travel", 0.0)),
                    "flow_push": float(result.get("flow_push", 0.0)),
                    "push_distance": float(result.get("push_distance", 0.0)),
                    "transit_margin": float(
                        result.get("transit_margin", 0.0)
                    ),
                    "transit_contacts": int(
                        result.get("transit_contacts", 0)
                    ),
                    "retreat_contacts": int(
                        result.get("retreat_contacts", 0)
                    ),
                }
            )
            if str(result["status"]) not in planning_failures:
                chosen_rank = rank
                chosen_index = index
                break

        if chosen_index is None or result is None:
            print(
                json.dumps(
                    {
                        "status": "no_feasible_candidate",
                        "push_backend": "normal",
                        "attempts": attempts,
                    },
                    indent=2,
                )
            )
            return False

        improved = (
            float(result["short_coverage"])
            > initial_coverage + args.normal_min_gain
        )
        summary: dict[str, object] = {
            "status": str(result["status"]),
            "push_backend": "normal",
            "chosen_rank": chosen_rank,
            "chosen_index": chosen_index,
            "chosen_score": float(prediction.scores[chosen_index]),
            "steps": int(result["steps"]),
            "short_coverage": float(result["short_coverage"]),
            "final_short_coverage": float(result["final_short_coverage"]),
            "best_travel": float(result.get("best_travel", 0.0)),
            "retreat_ok": bool(result.get("retreat_ok", False)),
            "improved": improved,
            "initial_short_coverage": initial_coverage,
            "distance_mode": args.normal_distance_mode,
            "flow_push": float(result.get("flow_push", 0.0)),
            "push_distance": float(result.get("push_distance", 0.0)),
            "max_travel": float(result.get("max_travel", 0.0)),
            "transit_margin": float(result.get("transit_margin", 0.0)),
            "transit_contacts": int(result.get("transit_contacts", 0)),
            "retreat_contacts": int(result.get("retreat_contacts", 0)),
            "global_coverage": float(coverage_for_pose(env, env.goal_pose)),
            "attempts": attempts,
        }
        print(json.dumps(summary, indent=2))
        prediction = None
        saved = False
        return True

    def execute_push() -> None:
        nonlocal prediction, saved
        if prediction is None:
            print("Press P first: E needs a predicted contact heatmap.")
            return
        if args.push_backend == "normal":
            execute_normal_backend()
            return

        order = scored_candidate_order(prediction)
        attempts: list[dict[str, object]] = []
        chosen_rank: int | None = None
        chosen_index: int | None = None
        result: dict[str, object] | None = None
        for rank in range(min(max(1, args.push_top_k), len(order))):
            index = int(order[rank])
            generator_geometry = load_generator_push_geometry()
            if index >= len(generator_geometry[0]):
                attempts.append(
                    {
                        "rank": rank,
                        "index": index,
                        "score": float(prediction.scores[index]),
                        "status": "direction_candidate_without_action_geometry",
                    }
                )
                continue
            contact = active_tee_face(
                prediction.current_points_world[index],
                env.current_pose(),
                approach_direction_world=-prediction.normals_world[index],
            )
            if contact.is_corner and not args.push_allow_corners:
                if contact.corner_index is None or is_reflex_corner(
                    contact.corner_index
                ):
                    attempts.append(
                        {
                            "rank": rank,
                            "index": index,
                            "score": float(prediction.scores[index]),
                            "status": "skipped_reflex_corner",
                        }
                    )
                    continue

            if not args.push_allow_occluded:
                _, _, _, _, tangent_offsets = load_generator_push_geometry()
                radius = float(next(iter(env.agent.shapes)).radius)
                if float(tangent_offsets[index]) > radius + 1.0:
                    attempts.append(
                        {
                            "rank": rank,
                            "index": index,
                            "score": float(prediction.scores[index]),
                            "status": "skipped_occluded",
                        }
                    )
                    continue

            if args.push_backend == "generator":
                print(
                    f"E generator rank={rank} index={index} "
                    f"score={float(prediction.scores[index]):.4f}"
                )

                generator_points = load_generator_push_geometry()[0]

                def on_generator_step(
                    phase: str,
                    contact_point: np.ndarray,
                    path: np.ndarray,
                ) -> None:
                    visualizer.capture(
                        f"generator {phase}",
                        short_target=prediction.target_pose,
                        planned_contact=contact_point,
                        planned_contact_local=generator_points[index].astype(np.float32),
                        transit_path=path,
                        replan_index=1,
                    )

                visualizer.font = pygame.font.Font(None, 24)
                try:
                    result = run_generator_push(
                        env,
                        prediction,
                        index,
                        on_step=on_generator_step,
                    )
                finally:
                    visualizer.font = None
                attempts.append(
                    {
                        "rank": rank,
                        "index": index,
                        "score": float(prediction.scores[index]),
                        "status": str(result["status"]),
                        "steps": int(result["steps"]),
                        "short_coverage": float(result["short_coverage"]),
                        "transit_contacts": int(
                            result.get("transit_contacts", 0)
                        ),
                        "retreat_contacts": int(
                            result.get("retreat_contacts", 0)
                        ),
                        "retreat_ok": bool(result.get("retreat_ok", False)),
                    }
                )
                if result["status"] not in (
                    "generator_pre_ready_failed",
                    "generator_transit_failed",
                    "generator_ready_out_of_bounds",
                ):
                    chosen_rank = rank
                    chosen_index = index
                    break
                continue

            generator_points, generator_normals, _, _, _ = (
                load_generator_push_geometry()
            )
            current_pose = np.asarray(env.current_pose(), dtype=np.float32)
            rotation = rotation_2d(float(current_pose[2]))
            contact_point_local = generator_points[index].astype(np.float32)
            contact_point_world = (
                contact_point_local @ rotation.T + current_pose[:2]
            )
            outward = (
                generator_normals[index] @ rotation.T
            ).astype(np.float32)
            outward = outward / max(float(np.linalg.norm(outward)), 1e-8)
            contact = active_tee_face(
                contact_point_world,
                current_pose,
                approach_direction_world=-outward,
                corner_tolerance=1e-4,
            )
            radius = float(next(iter(env.agent.shapes)).radius)
            approach = (
                contact_point_world
                + outward * (radius + args.push_safety_margin + 4.0)
            ).astype(np.float32)
            if not transit_check._point_is_free(approach):
                attempts.append(
                    {
                        "rank": rank,
                        "index": index,
                        "score": float(prediction.scores[index]),
                        "status": "approach_not_free",
                    }
                )
                continue

            candidate = ContactApproach(
                face=contact.face,
                contact_point_local=contact_point_local,
                contact_point=contact_point_world.astype(np.float32),
                outward=outward,
                approach=approach,
                fast_score=float(prediction.scores[index]),
                full_score=float("inf"),
                transit_path=None,
            )
            print(
                f"E push rank={rank} index={index} "
                f"score={float(prediction.scores[index]):.4f} "
                f"face={candidate.face.index}"
            )
            old_dynamics = (env.control_hz, env.k_p, env.k_v)
            env.control_hz, env.k_p, env.k_v = 10.0, 100.0, 20.0
            visualizer.font = pygame.font.Font(None, 24)

            def on_mpc_retreat(
                phase: str,
                target: np.ndarray,
                path: np.ndarray,
            ) -> None:
                visualizer.capture(
                    f"mpc {phase}",
                    short_target=prediction.target_pose,
                    planned_contact=candidate.contact_point,
                    planned_contact_local=candidate.contact_point_local,
                    transit_path=path,
                    replan_index=1,
                )

            try:
                result = run_short_feedback_push(
                    env,
                    controller,
                    prediction.target_pose,
                    args.push_steps,
                    visualizer=visualizer,
                    replan_index=1,
                    contact_override=candidate,
                )
                contacts_before_retreat = len(env.contact_events)
                result["retreat_ok"] = planned_retreat(
                    env,
                    candidate.approach,
                    candidate.outward,
                    on_step=on_mpc_retreat,
                )
                result["retreat_contacts"] = (
                    len(env.contact_events) - contacts_before_retreat
                )
            finally:
                env.control_hz, env.k_p, env.k_v = old_dynamics
                visualizer.font = None
            attempts.append(
                {
                    "rank": rank,
                    "index": index,
                    "score": float(prediction.scores[index]),
                    "status": str(result["status"]),
                    "steps": int(result["steps"]),
                    "short_coverage": float(result["short_coverage"]),
                    "retreat_contacts": int(
                        result.get("retreat_contacts", 0)
                    ),
                    "retreat_ok": bool(result.get("retreat_ok", False)),
                }
            )
            if result["status"] not in (
                "contact_transit_failed",
                "contact_acquisition_failed",
                "mpc_failed",
            ):
                chosen_rank = rank
                chosen_index = index
                break

        summary: dict[str, object] = {
            "status": (
                "no_feasible_candidate"
                if result is None or chosen_index is None
                else str(result["status"])
            ),
            "push_backend": args.push_backend,
            "chosen_rank": chosen_rank,
            "chosen_index": chosen_index,
            "chosen_score": (
                None
                if chosen_index is None
                else float(prediction.scores[chosen_index])
            ),
            "steps": 0 if result is None else int(result["steps"]),
            "short_coverage": (
                0.0 if result is None else float(result["short_coverage"])
            ),
            "final_short_coverage": (
                None
                if result is None
                else float(
                    result.get(
                        "final_short_coverage",
                        result["short_coverage"],
                    )
                )
            ),
            "retreat_ok": (
                None if result is None else bool(result.get("retreat_ok", False))
            ),
            "transit_contacts": (
                None
                if result is None
                else int(result.get("transit_contacts", 0))
            ),
            "retreat_contacts": (
                None
                if result is None
                else int(result.get("retreat_contacts", 0))
            ),
            "global_coverage": float(coverage_for_pose(env, env.goal_pose)),
            "attempts": attempts,
        }
        print(json.dumps(summary, indent=2))
        # The block moved; the heatmap computed for the old pose is stale.
        prediction = None
        saved = False

    try:
        if args.auto_replan:
            for replan in range(1, max(1, args.max_replans) + 1):
                coverage = float(coverage_for_pose(env, env.goal_pose))
                if coverage >= env.success_threshold:
                    print(
                        f"success coverage={coverage:.3f} "
                        f"before replan {replan}"
                    )
                    break
                print(
                    f"replan {replan}/{args.max_replans} "
                    f"coverage={coverage:.3f}"
                )
                prediction = predict_heatmap(
                    env,
                    planner,
                    model,
                    template_points,
                    template_normals,
                    shift,
                    device,
                )
                print_prediction(prediction)
                present()
                if not execute_normal_backend():
                    print("auto replan stopped: no feasible push")
                    break
                present()
            print(
                f"auto final coverage={float(coverage_for_pose(env, env.goal_pose)):.3f}"
            )
            if args.save_frame is not None:
                save_frame(visualizer.surface, args.save_frame)
            return

        if args.once or args.headless:
            print("BIT* planning...")
            prediction = predict_heatmap(
                env,
                planner,
                model,
                template_points,
                template_normals,
                shift,
                device,
            )
            print_prediction(prediction)

        if args.push_on_start:
            if prediction is None:
                print("BIT* planning...")
                prediction = predict_heatmap(
                    env,
                    planner,
                    model,
                    template_points,
                    template_normals,
                    shift,
                    device,
                )
                print_prediction(prediction)
            execute_push()

        if args.once or args.headless:
            present()
            if args.save_frame is not None:
                save_frame(visualizer.surface, args.save_frame)
                saved = True
            if args.once:
                return

        frame = 0
        running = True
        while running:
            predict_requested = False
            push_requested = False
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                elif event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_ESCAPE:
                        running = False
                    elif event.key == pygame.K_p:
                        predict_requested = True
                    elif event.key == pygame.K_e:
                        push_requested = True
                    elif event.key == pygame.K_r:
                        env.reset()
                        prediction = None
                        saved = False

            if not running:
                break

            if predict_requested:
                print("BIT* planning...")
                prediction = predict_heatmap(
                    env,
                    planner,
                    model,
                    template_points,
                    template_normals,
                    shift,
                    device,
                )
                print_prediction(prediction)
                saved = False

            if push_requested:
                execute_push()

            mouse_window = np.asarray(pygame.mouse.get_pos(), dtype=np.float32)
            scale = float(env.world_size) / float(visualizer.window_size)
            mouse = np.clip(
                mouse_window * scale,
                0.0,
                float(env.world_size),
            )
            env.step(mouse)
            present()
            if args.save_frame is not None and prediction is not None and not saved:
                save_frame(visualizer.surface, args.save_frame)
                saved = True

            frame += 1
            if args.max_frames is not None and frame >= args.max_frames:
                running = False
    finally:
        visualizer.close()
        env.close()


def main() -> None:
    args = parse_args()
    if args.auto_replan and args.env != "feedback":
        raise SystemExit("--auto-replan requires --env feedback")
    if args.video is not None and args.env != "feedback":
        raise SystemExit("--video is only supported with --env feedback")
    if args.headless and args.max_frames is None:
        args.max_frames = 1

    device = choose_device(args.device)
    model, _, epoch = load_model(args.checkpoint, device)
    point_count = int(model.config.point_count)
    template_points, template_normals, shift = load_geometry_template(
        args.geometry_template,
        point_count,
    )

    # The planner only needs a collision point cloud.  Reuse every fourth
    # training boundary point, expressed relative to the Pymunk body frame.
    template_mask = np.linalg.norm(template_normals, axis=1) > 0.5
    body_points = template_points[template_mask] - shift
    stride = max(1, len(body_points) // 64)
    planner_points = body_points[::stride]

    if args.env == "feedback":
        run_feedback_viewer(
            args,
            model,
            epoch,
            template_points,
            template_normals,
            shift,
            planner_points,
            device,
        )
    else:
        run_gym_viewer(
            args,
            model,
            epoch,
            template_points,
            template_normals,
            shift,
            planner_points,
            device,
        )


if __name__ == "__main__":
    main()
