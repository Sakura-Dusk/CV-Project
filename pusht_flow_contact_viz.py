"""Interactive PushT viewer: BIT* Flow -> weighted FlowContactModel heatmap.

With --env feedback and the normal or force backend, the trajectory policy scores
generator-sized Flows and follows a finer reference with normal strokes.
The optional waypoint policy uses weighted short Flow queries.

The boundary candidate template and complete geometry asset are loaded from
the seven-field training data instead of being re-sampled with
``tee_boundary_local``.  The candidate and geometry coordinates use the
PushT physical-CoM frame, while Pymunk's ``body.position`` is the body-frame
origin (y = 0 at the bottom edge).  Re-sampling would change the local frame
and introduce radial corner normals, so the checkpoint would see a different
input distribution.
The default feedback environment is the 512px no-wall setup.  In the waypoint policy, four virtual
waypoints are scored independently and combined with exponential weights.
The waypoint policy selects the highest weighted score across all valid
candidates.  Physical pushers additionally require a reachable approach.
One window uses one body-fixed contact.  Each subsequent waypoint requires
the same contact to score strictly above the keep threshold from the
measured pose.  Only a new window can choose a different contact.

During a push, the pusher target and contact check are updated after every
physics substep, so rotation-induced tangential motion follows that same
material point.  A drifted or additional contact ends the current push.
The ``force`` backend removes the pusher body and applies a calibrated force
at the selected material point. The trajectory policy executes one planned
stroke at a time and monitors measured path deviation and progress.

Usage:
    # Automatically plan, push, replan when needed, and save an MP4.
    python pusht_flow_contact_viz.py --auto-record

    python pusht_flow_contact_viz.py \
        --checkpoint checkpoints/pushany/latest/best.pt \
        --planner-root third_party/Receding-Horizon-Pushing

    # Use feedback_pusht_baseline's 512px no-wall PushT environment.
    python pusht_flow_contact_viz.py \
        --env feedback \
        --checkpoint checkpoints/pushany/latest/best.pt \
        --planner-root third_party/Receding-Horizon-Pushing

Keys:
    P       plan one BIT* short flow and draw the contact-score heatmap
    E       execute the current prediction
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
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Callable

if TYPE_CHECKING:
    from adaptive_force_trajectory import TrajectoryPlan

# Must be set before pygame is imported.  The dummy driver lets the script
# render and save a frame on a machine without an X11/Wayland session.
if "--headless" in sys.argv:
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

import numpy as np
import pygame
import torch

from models.flow_contact_model_final import (
    FlowContactModelFinal,
    FlowContactModelFinalConfig,
)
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
from flow_contact_viewer import run_shared_trajectory_viewer
from rgb_pose_frontend import (
    PoseEstimate,
    PushTRGBPoseEstimator,
    TemporalGoalPoseTracker,
    render_pusht_rgb_frame,
    resize_rgb_frame,
)
from lerobot_pusht_adapter import LeRobotPushTEpisode, load_lerobot_pusht_episode


@dataclass
class HeatmapPrediction:
    """One adaptive window prediction and its boundary scores."""

    current_pose: np.ndarray
    target_pose: np.ndarray
    current_points_world: np.ndarray
    future_points_world: np.ndarray
    normals_world: np.ndarray
    scores: np.ndarray
    step_scores: np.ndarray
    weights: np.ndarray
    candidate_mask: np.ndarray
    reachability_mask: np.ndarray
    selection_mask: np.ndarray
    planner_name: str
    planner_status: str
    plan_seconds: float
    top_index: int
    window_length: int
    flow_poses: np.ndarray
    trajectory: TrajectoryPlan | None = None


@dataclass
class ActiveAdaptiveContact:
    """The contact that remains attached across consecutive Flow targets."""

    index: int
    point_local_body: np.ndarray
    normal_local_body: np.ndarray
    tracker: object
    acquired: bool = True


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("checkpoints/pushany/latest/best.pt"),
        help="latest geometry-aware FlowContactModel checkpoint",
    )
    parser.add_argument(
        "--geometry-template",
        type=Path,
        default=Path("training/samples/pusht/sample_000.npz"),
        help="PushT sample whose points_local/normals_local define the candidate frame",
    )
    parser.add_argument(
        "--geometry-asset",
        type=Path,
        default=Path("training/assets/pusht.npz"),
        help="geometry asset containing geometry_points, ring_offset and moment_per_mass",
    )
    parser.add_argument(
        "--reachability-candidates",
        type=Path,
        default=None,
        help=(
            "optional candidates.npz from adaptive_contact_reachability.py. "
            "When omitted, the T-block candidates are recomputed automatically"
        ),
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
        default="feedback",
        help=(
            "gym: 512px walled PushTEnv; "
            "feedback: 512px no-wall PushTFeedbackEnv from feedback_pusht_baseline"
        ),
    )
    parser.add_argument(
        "--pose-source",
        choices=("state", "rgb"),
        default=None,
        help=(
            "compatibility alias for --input. state uses exact simulator "
            "coordinates and rgb uses the RGB pose frontend"
        ),
    )
    parser.add_argument(
        "--input",
        dest="input_source",
        choices=("state", "rgb"),
        default=None,
        help=(
            "PushT controller input. state uses exact simulator coordinates. "
            "rgb initializes the physical scene from the supplied start/goal "
            "state, then uses only RGB-estimated poses for model inputs and "
            "closed-loop control"
        ),
    )
    parser.add_argument(
        "--rgb-image-size",
        type=int,
        choices=(96, 512),
        default=512,
        help=(
            "RGB pose input resolution. 512 renders a native 512x512 "
            "simulator frame after exact-state initialization. The LeRobot "
            "frame is used only with --rgb-initial-frame dataset"
        ),
    )
    parser.add_argument(
        "--rgb-feedback-stride",
        type=int,
        default=10,
        help=(
            "number of physics substeps that reuse one RGB pose during "
            "execution. 10 matches the default 10 Hz control period, while "
            "1 refreshes RGB on every physics substep"
        ),
    )
    parser.add_argument(
        "--rgb-initial-frame",
        choices=("simulator", "dataset"),
        default="simulator",
        help=(
            "RGB frame used for the first pose estimate when a LeRobot episode "
            "is supplied. simulator initializes the exact state first and then "
            "renders a native frame. dataset uses the LeRobot video frame"
        ),
    )
    parser.add_argument(
        "--lerobot-root",
        type=Path,
        default=None,
        help=(
            "local LeRobot PushT dataset directory. When supplied with "
            "--pose-source rgb, the selected episode provides its pusher "
            "state. Its first RGB frame is used only with "
            "--rgb-initial-frame dataset"
        ),
    )
    parser.add_argument(
        "--lerobot-repo-id",
        default="lerobot/pusht",
        help="Hugging Face dataset id associated with the local snapshot",
    )
    parser.add_argument("--lerobot-episode", type=int, default=0)
    parser.add_argument("--lerobot-split", default="train")
    parser.add_argument(
        "--lerobot-endpoints",
        type=Path,
        default=None,
        help=(
            "CSV containing exact LeRobot T start and goal poses. Its first "
            "RGB frame is optional for the frontend, while the CSV T pose and the "
            "LeRobot pusher state initialize the physical simulator"
        ),
    )
    parser.add_argument(
        "--lerobot-state-scale",
        type=float,
        default=1.0,
        help="optional multiplier for raw LeRobot observation.state values",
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
        "--auto-record",
        action="store_true",
        help="automatically plan and push while recording to outputs/ or --video PATH",
    )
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
        "--rgb-max-runtime-seconds",
        type=float,
        default=300.0,
        help=(
            "hard wall-clock limit for PushT RGB runs. The current episode "
            "stops when this limit is reached"
        ),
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
        default=None,
        help="MP4 frames per second (60 for --auto-record, otherwise 10). One frame per trajectory physics step",
    )
    parser.add_argument(
        "--push-backend",
        choices=("normal", "generator", "mpc", "force"),
        default="normal",
        help=(
            "normal: kinematic circle tracking a body-fixed contact; "
            "generator: data-collector ready/end straight push; "
            "mpc: Feedback Family-of-Modes MPC; "
            "force: direct force at the selected material point"
        ),
    )
    parser.add_argument(
        "--force-mode",
        choices=("follow", "fixed"),
        default="follow",
        help=(
            "follow: push along the current inward normal. fixed: project "
            "the initial world direction onto the current inward normal. "
            "Both modes prohibit pulling and tangential forces."
        ),
    )
    parser.add_argument(
        "--force-speed-pixels",
        type=float,
        default=45.0,
        help="desired inward normal speed at the material point, in pixels/s",
    )
    parser.add_argument(
        "--force-min-speed-pixels",
        type=float,
        default=2.0,
        help="minimum direct-force speed while a Flow target is still outside its tube",
    )
    parser.add_argument(
        "--force-max-force",
        type=float,
        default=10000.0,
        help="maximum simulator force magnitude for one direct-force substep",
    )
    parser.add_argument(
        "--force-stall-patience",
        type=int,
        default=20,
        help="stop a direct-force Flow after this many substeps without pose progress",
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
        default=0.25,
        help="pusher target advance per control period for adaptive fixed-contact pushing",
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
        help="candidate budget for non-adaptive pushes (unused by force)",
    )
    parser.add_argument(
        "--push-safety-margin",
        type=float,
        default=4.0,
        help="clearance used when checking a pusher approach point (default: 4 px)",
    )
    parser.add_argument(
        "--contact-tolerance-pixels",
        type=float,
        default=5.0,
        help=(
            "maximum body-local contact-point drift before the current push "
            "is terminated"
        ),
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
        default=None,
        help="max material point motion per control interval (5 px), or waypoint translation (17 px). "
             "Trajectory model Flows always use the generator's 17 px translation limit",
    )
    parser.add_argument(
        "--flow-angle-deg",
        type=float,
        default=None,
        help="max rotation per control interval (2 degrees), or waypoint (12.03 degrees). "
             "Trajectory model Flows always use the generator's 0.21 rad limit",
    )
    parser.add_argument(
        "--adaptive-policy", choices=("trajectory", "waypoint"), default=None,
        help="feedback normal and force default to trajectory. waypoint uses the old Flow window",
    )
    parser.add_argument(
        "--trajectory-tolerance-pixels", type=float, default=15.0,
        help=(
            "rollout and path-selection tolerance in COG/radius-scaled pixels. "
            "PushT physical execution uses this value + 1 px"
        ),
    )
    parser.add_argument(
        "--adaptive-window",
        type=int,
        default=4,
        help=(
            "number of consecutive single-step Flow queries used for the "
            "adaptive score (fewer are used near the goal)"
        ),
    )
    parser.add_argument(
        "--adaptive-gamma",
        type=float,
        default=0.7,
        help="exponential decay for later Flow scores, with first weight 1",
    )
    parser.add_argument(
        "--contact-keep-threshold",
        type=float,
        default=0.5,
        help=(
            "continue the current fixed contact toward the next Flow target "
            "only when its single-step score exceeds this threshold"
        ),
    )
    parser.add_argument(
        "--adaptive-max-flow-steps",
        type=int,
        default=120,
        help="trajectory progress check interval, or hard substep limit per legacy waypoint",
    )
    parser.add_argument(
        "--adaptive-min-flow-steps",
        type=int,
        default=30,
        help=(
            "deprecated compatibility option; receding-horizon adaptive "
            "execution no longer forces a minimum segment"
        ),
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
    args = parser.parse_args()
    if args.input_source is not None and args.pose_source is not None:
        if args.input_source != args.pose_source:
            parser.error("--input and --pose-source specify different input modes")
    args.pose_source = args.input_source or args.pose_source or "state"
    if args.auto_record:
        if args.once:
            parser.error("--auto-record cannot be combined with --once")
        args.auto_replan = True
        if args.video is None:
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            args.video = Path("outputs") / f"pusht_{args.push_backend}_seed{args.seed}_{stamp}.mp4"
    if args.video_fps is None:
        args.video_fps = 60 if args.auto_record else 10
    if args.video_fps < 1:
        parser.error("--video-fps must be positive")
    if args.adaptive_policy is None and args.env == "feedback" and args.push_backend in {"normal", "force"}:
        args.adaptive_policy = "trajectory"
    trajectory = args.adaptive_policy == "trajectory"
    if args.flow_step is None:
        args.flow_step = 5.0 if trajectory else 17.0
    if args.flow_angle_deg is None:
        args.flow_angle_deg = 2.0 if trajectory else 12.03
    for option, value in (("--flow-step", args.flow_step), ("--flow-angle-deg", args.flow_angle_deg)):
        if not np.isfinite(value) or value <= 0:
            parser.error(f"{option} must be positive and finite")
    return args


def choose_device(requested: str) -> torch.device:
    if requested == "auto":
        requested = "cuda" if torch.cuda.is_available() else "cpu"
    if requested == "cuda" and not torch.cuda.is_available():
        raise SystemExit("--device cuda was requested but CUDA is unavailable")
    return torch.device(requested)


def load_optional_lerobot_episode(args: argparse.Namespace) -> LeRobotPushTEpisode | None:
    """Load the requested LeRobot episode without affecting normal runs."""

    if args.lerobot_root is None:
        return None
    if args.pose_source != "rgb" and args.lerobot_endpoints is None:
        raise SystemExit(
            "--pose-source state with --lerobot-root requires "
            "--lerobot-endpoints so the complete five-value physical state is defined"
        )
    if not args.lerobot_root.exists():
        raise SystemExit(f"--lerobot-root does not exist: {args.lerobot_root}")
    try:
        return load_lerobot_pusht_episode(
            repo_id=args.lerobot_repo_id,
            root=args.lerobot_root,
            split=args.lerobot_split,
            episode_index=args.lerobot_episode,
            state_scale=args.lerobot_state_scale,
            endpoints_csv=args.lerobot_endpoints,
        )
    except Exception as error:
        raise SystemExit(f"unable to load LeRobot PushT episode: {error}") from error


def lerobot_goal_pose(
    episode: LeRobotPushTEpisode | None,
    fallback: np.ndarray,
) -> np.ndarray:
    """Return an endpoint CSV goal when one was supplied, otherwise fallback."""

    if episode is not None and episode.initial_goal_pose is not None:
        result = np.asarray(episode.initial_goal_pose, dtype=np.float32).copy()
    else:
        result = np.asarray(fallback, dtype=np.float32).copy()
    if result.shape == (3,):
        result[2] = wrap_angle(float(result[2]))
    return result


class PushTFinalModelAdapter:
    """Expose the old PushT call signature on the final seven-field model.

    The PushT controller only changes the candidate-local Flow at inference
    time.  The complete PushT geometry and its physical inertia are static, so
    this adapter supplies those three final-model inputs for every query while
    preserving the existing planner and visualizer code.
    """

    def __init__(
        self,
        network: FlowContactModelFinal,
        geometry_points: np.ndarray,
        ring_offset: np.ndarray,
        moment_per_mass: np.ndarray,
    ) -> None:
        self.network = network
        self.config = network.config
        self.geometry_points = np.asarray(geometry_points, dtype=np.float32)
        self.ring_offset = np.asarray(ring_offset, dtype=np.int64)
        self.moment_per_mass = np.asarray(moment_per_mass, dtype=np.float32)

    def __call__(
        self,
        points_local: torch.Tensor,
        normals_local: torch.Tensor,
        flow_ref: torch.Tensor,
        point_mask: torch.Tensor | None = None,
        *,
        bias_cache: object | None = None,
    ) -> dict[str, torch.Tensor]:
        del bias_cache  # retained for compatibility with the former model
        unbatched = points_local.ndim == 2
        if unbatched:
            points_local = points_local.unsqueeze(0)
            normals_local = normals_local.unsqueeze(0)
            flow_ref = flow_ref.unsqueeze(0)
        batch_size = points_local.shape[0]
        if point_mask is None:
            point_mask = torch.ones(
                batch_size,
                points_local.shape[1],
                dtype=torch.bool,
                device=points_local.device,
            )
        elif point_mask.ndim == 1:
            point_mask = point_mask.unsqueeze(0)
        geometry_points = torch.as_tensor(
            self.geometry_points,
            dtype=points_local.dtype,
            device=points_local.device,
        ).unsqueeze(0).expand(batch_size, -1, -1)
        ring_offset = torch.as_tensor(
            self.ring_offset,
            dtype=torch.long,
            device=points_local.device,
        ).unsqueeze(0).expand(batch_size, -1)
        moment_per_mass = torch.as_tensor(
            self.moment_per_mass,
            dtype=points_local.dtype,
            device=points_local.device,
        ).reshape(1, 1).expand(batch_size, -1)
        outputs = self.network(
            points_local=points_local,
            normals_local=normals_local,
            flow_ref=flow_ref,
            candidate_mask=point_mask.bool(),
            geometry_points=geometry_points,
            ring_offset=ring_offset,
            moment_per_mass=moment_per_mass,
        )
        if unbatched:
            return {key: value.squeeze(0) for key, value in outputs.items()}
        return outputs


def load_geometry_asset(asset_path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load the static PushT geometry fields used by the final model."""

    if not asset_path.is_file():
        raise SystemExit(f"geometry asset does not exist: {asset_path}")
    with np.load(asset_path, allow_pickle=False) as data:
        required = ("geometry_points", "ring_offset", "moment_per_mass")
        missing = [key for key in required if key not in data.files]
        if missing:
            raise SystemExit(f"{asset_path}: missing fields {missing}")
        geometry_points = np.asarray(data["geometry_points"], dtype=np.float32)
        ring_offset = np.asarray(data["ring_offset"], dtype=np.int64)
        moment_per_mass = np.asarray(data["moment_per_mass"], dtype=np.float32)
    if geometry_points.shape != (400, 2):
        raise SystemExit(
            f"{asset_path}: geometry_points has shape {geometry_points.shape}, expected (400, 2)"
        )
    if ring_offset.ndim != 1 or ring_offset.size < 2 or ring_offset[0] != 0 or ring_offset[-1] != 400:
        raise SystemExit(f"{asset_path}: ring_offset must start at 0 and end at 400")
    if np.any(np.diff(ring_offset) <= 0):
        raise SystemExit(f"{asset_path}: ring_offset must be strictly increasing")
    if moment_per_mass.size != 1 or not np.isfinite(moment_per_mass).all() or float(moment_per_mass[0]) <= 0:
        raise SystemExit(f"{asset_path}: moment_per_mass must contain one positive finite value")
    return geometry_points, ring_offset, moment_per_mass


def resolve_training_file(path: Path) -> Path:
    """Resolve legacy ``training/...`` defaults in split train/dev layouts."""

    if path.is_file():
        return path
    parts = path.parts
    if parts and parts[0] == "training":
        relative = Path(*parts[1:])
        for split in ("train", "dev", "validation", "test"):
            candidate = Path("training") / split / relative
            if candidate.is_file():
                return candidate
    return path


def load_model(
    checkpoint_path: Path,
    device: torch.device,
    geometry_asset_path: Path,
) -> tuple[PushTFinalModelAdapter, dict, int]:
    if not checkpoint_path.is_file():
        raise SystemExit(f"checkpoint does not exist: {checkpoint_path}")

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=True,
    )
    config_data = dict(checkpoint["model_config"])
    if "geometry_count" not in config_data:
        raise SystemExit(
            f"{checkpoint_path} is an older candidate-only checkpoint. "
            "PushT now requires the latest seven-field geometry-aware checkpoint."
        )
    config = FlowContactModelFinalConfig(**config_data)
    network = FlowContactModelFinal(config).to(device)
    network.load_state_dict(checkpoint["model_state_dict"])
    network.eval()
    geometry_points, ring_offset, moment_per_mass = load_geometry_asset(geometry_asset_path)
    model = PushTFinalModelAdapter(
        network,
        geometry_points,
        ring_offset,
        moment_per_mass,
    )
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

    # The seven-field training data uses the physical-CoM frame. Pymunk's
    # ``body.position`` is the body-frame origin, while ``tee_outline_local``
    # is expressed in that frame with y = 0 at the bottom edge. Both frames
    # share axes, so the conversion is a pure translation inferred from the
    # minimum boundary coordinate.
    body_frame_min = tee_outline_local().min(axis=0)
    shift = (points[candidate_mask].min(axis=0) - body_frame_min).astype(np.float32)
    if abs(float(shift[0])) > 1e-3:
        raise SystemExit(
            f"{template_path}: template x-axis is not aligned with the gym "
            f"body (shift {shift})"
        )

    return points, normals, shift


def load_reachability_mask(
    candidate_path: Path | None,
    template_points: np.ndarray,
    template_normals: np.ndarray,
    shift: np.ndarray,
    point_count: int,
) -> np.ndarray:
    """Load or compute the Action-side reachable-candidate mask.

    The training template stores the 256 base rows followed by corner
    directions and then zero padding.  A reachability NPZ may contain only
    its ``N_valid`` rows, so the mask is mapped onto the template's valid
    rows.  With no file, the current T geometry is sampled by the same
    protocol and checked against the template before its mask is used.
    """

    template_points = np.asarray(template_points, dtype=np.float32)
    template_normals = np.asarray(template_normals, dtype=np.float32)
    candidate_mask = np.linalg.norm(template_normals, axis=1) > 0.5
    valid_indices = np.flatnonzero(candidate_mask)
    if candidate_path is not None:
        if not candidate_path.is_file():
            raise SystemExit(f"reachability candidates do not exist: {candidate_path}")
        with np.load(candidate_path, allow_pickle=False) as data:
            if "reachability_mask" not in data.files:
                raise SystemExit(
                    f"{candidate_path}: missing reachability_mask"
                )
            raw_mask = np.asarray(data["reachability_mask"], dtype=bool)
            raw_points = (
                None
                if "points_local" not in data.files
                else np.asarray(data["points_local"], dtype=np.float32)
            )
        if raw_mask.ndim != 1:
            raise SystemExit(
                f"{candidate_path}: reachability_mask must be one-dimensional"
            )
        if raw_mask.shape == (point_count,):
            result = raw_mask.copy()
        elif raw_mask.shape == (len(valid_indices),):
            result = np.zeros(point_count, dtype=bool)
            result[valid_indices] = raw_mask
        else:
            raise SystemExit(
                f"{candidate_path}: mask shape {raw_mask.shape} does not match "
                f"model point_count={point_count} or valid count={len(valid_indices)}"
            )
        if raw_points is not None and raw_points.shape == (len(valid_indices), 2):
            # A supplied candidate file is expected to preserve row ordering.
            # This catches silently applying a mask generated for another shape.
            template_valid_points = template_points[valid_indices]
            same_frame = np.allclose(
                raw_points,
                template_valid_points,
                atol=2e-3,
            )
            translated_frame = np.allclose(
                raw_points - raw_points.mean(axis=0),
                template_valid_points - template_valid_points.mean(axis=0),
                atol=2e-3,
            )
            if not same_frame and not translated_frame:
                raise SystemExit(
                    f"{candidate_path}: candidate point order/frame does not "
                    "match --geometry-template"
                )
        result &= candidate_mask
        if not result.any():
            raise SystemExit(f"{candidate_path}: no reachable candidate remains")
        return result

    try:
        from adaptive_contact_reachability import build_adaptive_candidates
    except ImportError as error:
        raise SystemExit(f"unable to load adaptive reachability module: {error}") from error

    generated = build_adaptive_candidates((tee_outline_local(),))
    generated_points = (
        np.asarray(generated["points_local"], dtype=np.float32) + shift[None]
    )
    if generated_points.shape != (len(valid_indices), 2):
        raise SystemExit(
            "geometry template does not contain the expected adaptive candidate "
            f"count {generated_points.shape[0]} (got {len(valid_indices)})"
        )
    if not np.allclose(
        generated_points,
        template_points[valid_indices],
        atol=2e-3,
        rtol=0.0,
    ):
        raise SystemExit(
            "geometry template candidate order differs from the adaptive T "
            "sampling protocol. Supply --reachability-candidates generated "
            "for the same template."
        )
    result = np.zeros(point_count, dtype=bool)
    result[valid_indices] = np.asarray(generated["reachability_mask"], dtype=bool)
    if not result.any():
        raise SystemExit("adaptive reachability preprocessing produced no reachable point")
    return result


def predict_heatmap(
    env: PushTContactEnv,
    planner: ShortFlowPlanner | BITStar2DPlanner,
    model: PushTFinalModelAdapter,
    template_points: np.ndarray,
    template_normals: np.ndarray,
    shift: np.ndarray,
    device: torch.device,
    reachability_mask: np.ndarray | None = None,
    adaptive_window: int = 4,
    adaptive_gamma: float = 0.7,
    current_pose_override: np.ndarray | None = None,
    goal_pose_override: np.ndarray | None = None,
    pose_provider: Callable[[], tuple[np.ndarray, np.ndarray]] | None = None,
) -> HeatmapPrediction:
    """Predict and combine contact scores over a short future Flow window.

    The model remains a single-step predictor.  We first construct up to
    ``adaptive_window`` virtual planner steps without changing the simulator
    state.  Each adjacent pose pair is converted to a local ``flow_ref`` and
    evaluated by one independent model call.  The resulting score vectors are
    combined with weights ``adaptive_gamma ** step``.  The execution loop
    keeps these waypoints and the winning index for the entire window.  When
    ``pose_provider`` is supplied, it is called before every model Flow and
    the same virtual relative motion is re-anchored at the latest RGB pose.
    This changes model input only and never writes to simulator state.
    """
    if adaptive_window <= 0:
        raise ValueError("adaptive_window must be positive")
    if not 0.0 < adaptive_gamma <= 1.0:
        raise ValueError("adaptive_gamma must be in (0, 1]")

    current_pose = (
        env.current_pose()
        if current_pose_override is None
        else np.asarray(current_pose_override, dtype=np.float32)
    ).astype(np.float32)
    goal_pose = (
        np.asarray(env.goal_pose, dtype=np.float32)
        if goal_pose_override is None
        else np.asarray(goal_pose_override, dtype=np.float32)
    )

    plan_started = time.perf_counter()
    virtual_poses = [current_pose.copy()]
    virtual_pose = current_pose.copy()
    first_path = None
    first_status = ""
    for step in range(int(adaptive_window)):
        # Always make the first query so the viewer still has a score map if
        # the object is already within the planner tolerance.  Later queries
        # stop as soon as the virtual state reaches the goal.
        if step > 0 and planner.reached(virtual_pose, goal_pose):
            break
        if step == 0 or first_path is None:
            next_pose = np.asarray(
                planner.next_pose(virtual_pose, goal_pose),
                dtype=np.float32,
            )
        else:
            next_pose = np.asarray(
                next_pose_from_saved_path(planner, virtual_pose, first_path),
                dtype=np.float32,
            )
        if step == 0:
            path = getattr(planner, "last_path", None)
            first_path = None if path is None else np.asarray(path).copy()
            first_status = getattr(planner, "last_status", "")
        virtual_poses.append(next_pose)
        virtual_pose = next_pose
    plan_seconds = time.perf_counter() - plan_started
    if first_path is not None:
        # Later virtual planning calls should not replace the path drawn for
        # the real current state.
        planner.last_path = first_path
        planner.last_status = first_status or "linear short flow"

    target_pose = virtual_poses[1]

    body_points = template_points - shift
    current_world = body_points @ rotation_2d(float(current_pose[2])).T + current_pose[:2]
    normals_world = template_normals @ rotation_2d(float(current_pose[2])).T

    def batch(array: np.ndarray) -> torch.Tensor:
        return torch.from_numpy(
            np.ascontiguousarray(array[None], dtype=np.float32)
        ).to(device)

    # New geometry NPZ files use zero normals for padding rows.
    candidate_mask = np.linalg.norm(template_normals, axis=1) > 0.5
    if reachability_mask is None:
        reachability_mask = candidate_mask.copy()
    reachability_mask = np.asarray(reachability_mask, dtype=bool)
    if reachability_mask.shape != candidate_mask.shape:
        raise ValueError("reachability_mask must have one entry per model candidate")
    reachability_mask = reachability_mask & candidate_mask
    mask_tensor = torch.from_numpy(candidate_mask[None]).to(device)

    step_scores: list[np.ndarray] = []
    future_world = None
    with torch.no_grad():
        for source_pose, destination_pose in zip(
            virtual_poses[:-1], virtual_poses[1:]
        ):
            model_source_pose = source_pose
            model_destination_pose = destination_pose
            if pose_provider is not None:
                latest_current, _latest_goal = pose_provider()
                latest_current = np.asarray(latest_current, dtype=np.float32)
                model_source_pose = latest_current
                model_destination_pose = latest_current.copy()
                model_destination_pose[:2] += (
                    np.asarray(destination_pose[:2]) - np.asarray(source_pose[:2])
                )
                model_destination_pose[2] = latest_current[2] + wrap_angle(
                    float(destination_pose[2] - source_pose[2])
                )
            source_rotation = rotation_2d(float(model_source_pose[2]))
            destination_rotation = rotation_2d(float(model_destination_pose[2]))
            source_world = body_points @ source_rotation.T + model_source_pose[:2]
            destination_world = (
                body_points @ destination_rotation.T + model_destination_pose[:2]
            )
            # Row-vector equivalent of R(source)^T * displacement.
            flow_template = (destination_world - source_world) @ source_rotation
            outputs = model(
                batch(template_points),
                batch(template_normals),
                batch(flow_template),
                point_mask=mask_tensor,
            )
            step_scores.append(outputs["contact_score"][0].detach().cpu().numpy())
            if future_world is None:
                future_world = destination_world

    step_score_array = np.stack(step_scores, axis=0).astype(np.float32)
    weights = adaptive_gamma ** np.arange(
        step_score_array.shape[0], dtype=np.float32
    )
    scores = np.sum(step_score_array * weights[:, None], axis=0) / float(
        weights.sum()
    )
    selection_mask = candidate_mask & reachability_mask
    masked_scores = np.where(selection_mask, scores, -np.inf)
    top_index = int(np.argmax(masked_scores)) if selection_mask.any() else -1

    return HeatmapPrediction(
        current_pose=current_pose,
        target_pose=target_pose,
        current_points_world=current_world,
        future_points_world=np.asarray(future_world, dtype=np.float32),
        normals_world=normals_world,
        scores=scores,
        step_scores=step_score_array,
        weights=weights,
        candidate_mask=candidate_mask,
        reachability_mask=reachability_mask,
        selection_mask=selection_mask,
        planner_name=type(planner).__name__,
        planner_status=(
            f"{first_status or getattr(planner, 'last_status', None) or 'linear short flow'}"
            f" | adaptive window={step_score_array.shape[0]}"
        ),
        plan_seconds=plan_seconds,
        top_index=top_index,
        window_length=step_score_array.shape[0],
        flow_poses=np.stack(virtual_poses, axis=0).astype(np.float32),
    )


@dataclass
class RigidFlowBiasCache:
    """Attention biases for one fixed object template during one trajectory plan."""

    turn: float | None = None
    biases: dict = field(default_factory=dict)

    def for_turn(self, turn: float) -> dict:
        # For rigid Flow f(x) = (R - I)x + t, f(x_i) - f(x_j) cancels t.
        # The point pair bias therefore stays constant at equal angle increments.
        if self.turn is None or abs(self.turn - turn) > 1e-12:
            self.biases.clear()
            self.turn = turn
        return self.biases


def predict_single_flow_scores(
    model: PushTFinalModelAdapter,
    source_pose: np.ndarray,
    target_pose: np.ndarray,
    template_points: np.ndarray,
    template_normals: np.ndarray,
    shift: np.ndarray,
    candidate_mask: np.ndarray,
    device: torch.device,
    *,
    cache: RigidFlowBiasCache | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Score an adjacent reference pose pair or a measured pose to a waypoint."""
    biases = None if cache is None else cache.for_turn(float(target_pose[2] - source_pose[2]))
    source_pose = np.asarray(source_pose, dtype=np.float32)
    target_pose = np.asarray(target_pose, dtype=np.float32)
    body_points = np.asarray(template_points, dtype=np.float32) - shift
    source_rotation = rotation_2d(float(source_pose[2]))
    target_rotation = rotation_2d(float(target_pose[2]))
    source_world = body_points @ source_rotation.T + source_pose[:2]
    target_world = body_points @ target_rotation.T + target_pose[:2]
    flow_template = (target_world - source_world) @ source_rotation

    def batch(array: np.ndarray) -> torch.Tensor:
        return torch.from_numpy(
            np.ascontiguousarray(array[None], dtype=np.float32)
        ).to(device)

    mask_tensor = torch.from_numpy(
        np.asarray(candidate_mask, dtype=bool)[None]
    ).to(device)
    with torch.no_grad():
        outputs = model(
            batch(template_points),
            batch(template_normals),
            batch(flow_template),
            point_mask=mask_tensor,
            bias_cache=biases,
        )
    scores = outputs["contact_score"][0].detach().cpu().numpy().astype(np.float32)
    return scores, source_world.astype(np.float32), target_world.astype(np.float32)


def normalized_scores(scores: np.ndarray) -> np.ndarray:
    score_min = float(np.min(scores))
    score_range = float(np.max(scores) - score_min)
    if score_range < 1e-6:
        return np.full_like(scores, 0.5, dtype=np.float32)
    return ((scores - score_min) / score_range).astype(np.float32)


def scored_candidate_order(prediction: HeatmapPrediction) -> np.ndarray:
    """Return valid candidate indices in descending predicted-score order."""

    valid_indices = np.flatnonzero(prediction.selection_mask)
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


def draw_flow_waypoint_overlays(
    surface: pygame.Surface,
    flow_poses: np.ndarray,
) -> None:
    """Draw the complete predicted T outline for every future Flow pose."""

    poses = np.asarray(flow_poses, dtype=np.float32)
    if poses.ndim != 2 or poses.shape[1] < 3 or poses.shape[0] < 2:
        return

    waypoint_colors = (
        (0, 120, 255),
        (160, 80, 220),
        (190, 90, 180),
        (220, 110, 150),
    )
    waypoint_font = pygame.font.Font(None, 18)
    outline_local = tee_outline_local().astype(np.float32)
    previous = poses[0]
    for waypoint_index, waypoint in enumerate(poses[1:], start=1):
        start = np.asarray(previous[:2], dtype=np.float32)
        end = np.asarray(waypoint[:2], dtype=np.float32)
        segment = end - start
        segment_length = float(np.linalg.norm(segment))
        if segment_length > 1e-6:
            direction = segment / segment_length
            dash_length = 4.0
            dash_gap = 3.0
            distance = 0.0
            while distance < segment_length:
                dash_end = min(distance + dash_length, segment_length)
                pygame.draw.line(
                    surface,
                    (125, 125, 180),
                    pixel(start + direction * distance),
                    pixel(start + direction * dash_end),
                    1,
                )
                distance += dash_length + dash_gap

        color = waypoint_colors[(waypoint_index - 1) % len(waypoint_colors)]
        outline_world = (
            outline_local @ rotation_2d(float(waypoint[2])).T
            + waypoint[:2]
        )
        pygame.draw.lines(
            surface,
            color,
            True,
            [pixel(point) for point in outline_world],
            2,
        )
        label = waypoint_font.render(str(waypoint_index), True, color)
        surface.blit(
            label,
            (int(waypoint[0]) + 8, int(waypoint[1]) - label.get_height() - 2),
        )
        previous = waypoint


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


def draw_stroke_paths(
    surface: pygame.Surface, plan: TrajectoryPlan, flow: int = 0, control: int = 0,
    rings_local: list[np.ndarray] | None = None,
) -> None:
    """Mark the model boundaries, the fine control target and predicted COG traces."""
    if not len(plan.flow_scores):
        return
    centers = [pixel(q) for q in plan.path]
    pygame.draw.lines(surface, (150, 155, 165), False, centers, 1)
    previous = centers[0]
    for stroke in plan.strokes:
        end = pixel(stroke.states[-1, :2])
        points = [previous, *(pixel(q[:2]) for q in stroke.states[::8]), end]
        pygame.draw.lines(surface, (0, 147, 165), False, points, 3)
        pygame.draw.circle(surface, (0, 94, 115), end, 4)
        previous = end
    orange, purple = (220, 117, 13), (147, 61, 193)
    for point in centers:
        pygame.draw.circle(surface, (69, 76, 98), point, 1)
    for index in plan.control_offsets:
        pygame.draw.circle(surface, orange, centers[index], 3)
    if rings_local is None:
        rings_local = [tee_outline_local()]
    for target, color in ((plan.flow_poses[flow + 1], orange),
                          (plan.control_poses[control + 1], purple)):
        for ring in rings_local:
            outline = np.asarray(ring) @ rotation_2d(target[2]).T + target[:2]
            pygame.draw.lines(surface, color, True, [pixel(q) for q in outline], 2)
    pygame.draw.circle(surface, purple, centers[control + 1], 5, 2)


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
    if prediction.trajectory is None and path is not None and len(path) > 1:
        path = np.asarray(path, dtype=np.float32)
        for start, end in zip(path[:-1], path[1:]):
            pygame.draw.line(
                surface,
                (185, 185, 185),
                pixel(start),
                pixel(end),
                1,
            )

    if prediction.trajectory is not None:
        draw_stroke_paths(surface, prediction.trajectory)

    # Short-flow arrows.
    valid_indices = np.flatnonzero(prediction.candidate_mask)
    stride = max(1, len(valid_indices) // 24)
    for current, future in zip(
        prediction.current_points_world[valid_indices[::stride]],
        prediction.future_points_world[valid_indices[::stride]],
    ):
        pygame.draw.line(surface, (70, 150, 255), pixel(current), pixel(future), 1)
        pygame.draw.circle(surface, (70, 150, 255), pixel(future), 2)

    # Future Flow target poses.  ``flow_poses[0]`` is the measured current
    # pose, so every displayed marker after it is one virtual waypoint.  The
    # first target is highlighted because it is the Action target for this
    # prediction.  Later targets show the continuation horizon used by the
    # adaptive score.
    flow_poses = np.asarray(prediction.flow_poses, dtype=np.float32)
    if prediction.trajectory is None and flow_poses.ndim == 2 and flow_poses.shape[0] >= 2:
        waypoint_font = pygame.font.Font(None, 18)
        waypoint_colors = (
            (0, 120, 255),
            (160, 80, 220),
            (190, 90, 180),
            (220, 110, 150),
        )
        previous = flow_poses[0]
        for waypoint_index, waypoint in enumerate(flow_poses[1:], start=1):
            start = np.asarray(previous[:2], dtype=np.float32)
            end = np.asarray(waypoint[:2], dtype=np.float32)
            segment = end - start
            segment_length = float(np.linalg.norm(segment))
            if segment_length > 1e-6:
                direction = segment / segment_length
                dash_length = 4.0
                dash_gap = 3.0
                distance = 0.0
                while distance < segment_length:
                    dash_end = min(distance + dash_length, segment_length)
                    dash_start_point = start + direction * distance
                    dash_end_point = start + direction * dash_end
                    pygame.draw.line(
                        surface,
                        (125, 125, 180),
                        pixel(dash_start_point),
                        pixel(dash_end_point),
                        1,
                    )
                    distance += dash_length + dash_gap
            color = waypoint_colors[(waypoint_index - 1) % len(waypoint_colors)]
            # Draw the complete predicted T shape at this waypoint.  The
            # waypoint marker below identifies its pose, while the outline
            # shows the actual target object boundary.
            target_outline = tee_outline_local().astype(np.float32)
            target_outline = (
                target_outline @ rotation_2d(float(waypoint[2])).T
                + waypoint[:2]
            )
            pygame.draw.lines(
                surface,
                color,
                True,
                [pixel(point) for point in target_outline],
                2,
            )
            label = waypoint_font.render(str(waypoint_index), True, color)
            surface.blit(
                label,
                (int(waypoint[0]) + 8, int(waypoint[1]) - label.get_height() - 2),
            )
            previous = waypoint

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
        if not prediction.reachability_mask[index] or not prediction.reachability_mask[next_index]:
            color = (145, 145, 145)
        else:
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

    # Show every valid contact candidate.  The first 256 rows are the
    # arc-length samples and the remaining rows are the corner-direction
    # candidates.  Unreachable rows remain visible in gray, but are excluded
    # from selection.
    for position, index in enumerate(valid_indices):
        if prediction.reachability_mask[index]:
            candidate_color = score_color(float(norm[position]))
        else:
            candidate_color = (145, 145, 145)
        candidate_point = pixel(points[index])
        if position >= 256:
            pygame.draw.circle(surface, (40, 40, 40), candidate_point, 4)
            pygame.draw.circle(surface, candidate_color, candidate_point, 3)
        else:
            pygame.draw.circle(surface, candidate_color, candidate_point, 2)

    if prediction.trajectory is not None:
        if prediction.top_index >= 0:
            selected = pixel(points[prediction.top_index])
            pygame.draw.circle(surface, (0, 0, 0), selected, 9, 2)
        if draw_panel:
            draw_text_panel(
                surface,
                [f"{prediction.planner_name} | {prediction.planner_status} | coverage {coverage:.3f}",
                 f"Flow 1 heatmap | contact {prediction.top_index} | orange = model | purple = control | cyan = strokes | P plan | E execute | R reset"],
                height=48,
            )
        draw_legend(surface, low_label, high_label)
        return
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
                f"reachable {int(prediction.selection_mask.sum())}/{int(prediction.candidate_mask.sum())} | "
                f"weighted top {('-' if prediction.top_index < 0 else f'{float(prediction.scores[prediction.top_index]):.3f}')} | "
                f"K={prediction.window_length} gamma="
                f"{float(prediction.weights[1] / prediction.weights[0]) if prediction.window_length > 1 else 1.0:.2f} | "
                f"coverage {coverage:.3f}",
                f"waypoint outlines: {max(0, flow_poses.shape[0] - 1)} | "
                f"candidates shown: {len(valid_indices)} (256 base + "
                f"{max(0, len(valid_indices) - 256)} corner) | "
                "P predict | E push | R reset | Esc quit",
            ],
            height=118,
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
    if prediction.trajectory is not None:
        planned = [(s.index, len(s.states)) for s in prediction.trajectory.strokes]
        print(f"planner: {prediction.planner_name} | {prediction.planner_status} | {prediction.plan_seconds:.2f}s")
        print(f"planned (index, force ticks): {planned}")
        return
    print(f"current pose: {np.round(prediction.current_pose, 3)}")
    print(f"target pose:  {np.round(prediction.target_pose, 3)}")
    print(
        f"planner: {prediction.planner_name} | {prediction.planner_status} | "
        f"{prediction.plan_seconds:.2f}s"
    )
    print(
        "weighted scores: "
        f"min={float(prediction.scores.min()):.4f} "
        f"max={float(prediction.scores.max()):.4f} "
        f"mean={float(prediction.scores.mean()):.4f}"
    )
    print(
        f"adaptive window: K={prediction.window_length} "
        f"weights={np.round(prediction.weights, 4).tolist()}"
    )
    if top < 0:
        print(
            f"top: no reachable candidate "
            f"({int(prediction.candidate_mask.sum())} candidates)"
        )
        return
    print(
        f"top: index={top} weighted_score={float(prediction.scores[top]):.4f} "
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


def next_pose_from_saved_path(
    planner: ShortFlowPlanner | BITStar2DPlanner,
    current_pose: np.ndarray,
    path: np.ndarray,
) -> np.ndarray:
    """Advance one virtual step along ``path`` without invoking BIT* again."""
    path = np.asarray(path, dtype=np.float32)
    current_pose = np.asarray(current_pose, dtype=np.float32)
    if len(path) < 2:
        return current_pose.copy()

    waypoint = path[-1]
    if isinstance(planner, GeneratorAlignedPlanner):
        for candidate in path[1:]:
            translation_error = np.linalg.norm(candidate[:2] - current_pose[:2])
            rotation_error = abs(wrap_angle(float(candidate[2] - current_pose[2])))
            if (
                translation_error > planner.short_step.translation_tolerance
                or rotation_error > planner.short_step.rotation_tolerance
            ):
                waypoint = candidate
                break
        start_center = planner._center_world(current_pose)
        target_center = planner._center_world(waypoint)
        relative_angle = wrap_angle(float(waypoint[2] - current_pose[2]))
        angle = wrap_angle(
            float(
                current_pose[2]
                + np.clip(relative_angle, -planner.max_rotation, planner.max_rotation)
            )
        )
        delta = target_center - start_center
        distance = float(np.linalg.norm(delta))
        if distance > planner.max_translation:
            target_center = start_center + delta * (planner.max_translation / distance)
        subgoal_xy = target_center - planner.center @ rotation_2d(angle).T
        planner.last_path = path.copy()
        return np.r_[subgoal_xy, angle].astype(np.float32)

    if isinstance(planner, BITStar2DPlanner):
        for candidate in path[1:]:
            translation_error = np.linalg.norm(candidate[:2] - current_pose[:2])
            rotation_error = abs(wrap_angle(float(candidate[2] - current_pose[2])))
            if (
                translation_error > planner.short_step.translation_tolerance
                or rotation_error > planner.short_step.rotation_tolerance
            ):
                waypoint = candidate
                break
        next_pose = planner.short_step.next_pose(current_pose, waypoint)
        planner.last_path = path.copy()
        return next_pose

    # Linear planners do not have a separate BIT* path representation.
    next_pose = planner.next_pose(current_pose, waypoint)
    planner.last_path = path.copy()
    return next_pose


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
    for margin in (8.0, 4.0, 2.0, 1.0, 0.0):
        for grid_resolution in (8.0, 4.0):
            planner = PusherTransitPlanner(
                env,
                grid_resolution=grid_resolution,
                safety_margin=margin,
            )
            pre_ready = ready_world + outward_world * 12.0
            for _ in range(20):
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


def run_generator_push(
    env: PushTContactEnv,
    prediction: HeatmapPrediction,
    index: int,
    *,
    on_step: object | None = None,
    contact_tolerance_pixels: float = 3.0,
) -> dict[str, object]:
    """Push one model-selected contact exactly like the data collector.

    The data generator places the pusher at the precomputed ``ready`` point
    and applies ten inward-normal increments.  Once contact is acquired, a
    body-fixed contact tracker rebuilds the pusher target from the selected
    local point and normal at every step.  A drifted or additional contact
    terminates the push.  The pusher stays at the final pushed position after
    the action and is not actively retracted.
    """

    from feedback_pusht_baseline import (
        FixedContactTracker,
        advance_fixed_contact,
        advance_normal_approach,
        coverage_for_pose,
    )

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
    fixed_contact = FixedContactTracker(
        points[index],
        normals[index],
        float(next(iter(env.agent.shapes)).radius),
        tolerance_pixels=contact_tolerance_pixels,
    )
    contact_acquired = False
    contact_error = float("inf")
    inward_local = -normals[index].astype(np.float32)
    push_step = float(np.linalg.norm(end[index] - ready[index])) / 10.0
    try:
        for _ in range(10):
            if contact_acquired:
                fixed_step = advance_fixed_contact(
                    env,
                    fixed_contact,
                    push_step,
                )
                aim_world = np.asarray(fixed_step["point"], dtype=np.float32)
            else:
                new_events = advance_normal_approach(
                    env,
                    normals[index],
                    push_step,
                )
                aim_world = fixed_contact.world_geometry(env)[0]
                valid, contact_error, source = fixed_contact.observe(
                    env,
                    new_events,
                )
                if valid and new_events:
                    contact_acquired = True
                elif not valid and new_events:
                    return {
                        "status": (
                            "generator_contact_switched"
                            if source == "collision_event"
                            else "generator_contact_lost"
                        ),
                        "steps": _ + 1,
                        "short_coverage": max(coverages),
                        "final_short_coverage": float(
                            coverage_for_pose(env, prediction.target_pose)
                        ),
                        "contact_error": float(contact_error),
                        "contact_events": len(env.contact_events),
                        "transit_contacts": transit_contacts,
                        "retreat_contacts": 0,
                        "retreat_ok": True,
                        "retreat_performed": False,
                    }
                notify("push")
                continue
            if not bool(fixed_step["ok"]):
                return {
                    "status": (
                        "generator_contact_switched"
                        if fixed_step["source"] == "collision_event"
                        else "generator_contact_lost"
                    ),
                    "steps": _ + 1,
                    "short_coverage": max(coverages),
                    "final_short_coverage": float(
                        coverage_for_pose(env, prediction.target_pose)
                    ),
                    "contact_error": float(fixed_step["error"]),
                    "contact_events": len(env.contact_events),
                    "transit_contacts": transit_contacts,
                    "retreat_contacts": 0,
                    "retreat_ok": True,
                    "retreat_performed": False,
                }
            contact_acquired = True
            notify("push")
    finally:
        del env.space.step
        env.control_hz, env.k_p, env.k_v = old_dynamics

    if not contact_acquired:
        return {
            "status": "generator_contact_acquisition_failed",
            "steps": 10,
            "short_coverage": max(coverages),
            "final_short_coverage": float(
                coverage_for_pose(env, prediction.target_pose)
            ),
            "contact_error": float(fixed_contact.max_error_pixels),
            "contact_events": len(env.contact_events),
            "transit_contacts": transit_contacts,
            "retreat_contacts": 0,
            "retreat_ok": True,
            "retreat_performed": False,
        }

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
        "retreat_contacts": 0,
        "retreat_ok": True,
        "retreat_performed": False,
        "contact_error": float(fixed_contact.max_error_pixels),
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
    distance_mode: str = "flow",
    fixed_push: float = 20.0,
    min_push: float = 4.0,
    max_push: float = 30.0,
    overshoot: float = 6.0,
    on_step: object | None = None,
    contact_tolerance_pixels: float = 3.0,
) -> dict[str, object]:
    """Slow continuously inward-normal push that stops at the peak coverage.

    The pusher starts at the data collector's collision-free ``ready`` point
    and approaches along the selected normal.  After contact, a body-fixed
    tracker follows the same local material point while advancing inward.
    Coverage is sampled after every physics substep.  When coverage stops
    improving for ``patience`` control steps, the push stops at the current
    position and leaves the pusher in contact.
    """

    from feedback_pusht_baseline import (
        FixedContactTracker,
        advance_fixed_contact,
        advance_normal_approach,
        coverage_for_pose,
    )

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
    fixed_contact = FixedContactTracker(
        points[index],
        normals[index],
        float(next(iter(env.agent.shapes)).radius),
        tolerance_pixels=contact_tolerance_pixels,
    )
    contact_acquired = False
    contact_error = float("inf")
    original_step = env.space.step

    def observed_step(dt: float) -> None:
        nonlocal best_coverage, best_travel
        original_step(dt)
        coverage = float(coverage_for_pose(env, prediction.target_pose))
        current_travel = float(travel)
        if coverage > best_coverage + min_gain:
            best_coverage = coverage
            best_travel = float(
                np.clip(current_travel, 0.0, effective_max_travel)
            )

    env.space.step = observed_step
    try:
        while travel < effective_max_travel:
            before = best_coverage
            previous_travel = travel
            travel = min(
                effective_max_travel,
                travel + max(step_pixels, 1e-3),
            )
            travel_step = travel - previous_travel
            if contact_acquired:
                fixed_step = advance_fixed_contact(
                    env,
                    fixed_contact,
                    travel_step,
                )
                new_events: list[object] = []
            else:
                fixed_step = None
                new_events = advance_normal_approach(
                    env,
                    normals[index],
                    travel_step,
                )
            steps += 1
            notify("normal")
            if fixed_step is not None and not bool(fixed_step["ok"]):
                return {
                    "status": str(fixed_step["status"]),
                    "steps": steps,
                    "short_coverage": best_coverage,
                    "final_short_coverage": float(
                        coverage_for_pose(env, prediction.target_pose)
                    ),
                    "best_travel": best_travel,
                    "contact_error": float(fixed_step["error"]),
                    "contact_events": len(env.contact_events),
                    "transit_contacts": transit_contacts,
                    "retreat_contacts": 0,
                    "retreat_ok": True,
                    "retreat_performed": False,
                }
            valid, contact_error, source = fixed_contact.observe(env, new_events)
            if not valid and new_events:
                return {
                    "status": (
                        "normal_contact_switched"
                        if source == "collision_event"
                        else "normal_contact_lost"
                    ),
                    "steps": steps,
                    "short_coverage": best_coverage,
                    "final_short_coverage": float(
                        coverage_for_pose(env, prediction.target_pose)
                    ),
                    "best_travel": best_travel,
                    "contact_error": float(contact_error),
                    "contact_events": len(env.contact_events),
                    "transit_contacts": transit_contacts,
                    "retreat_contacts": 0,
                    "retreat_ok": True,
                    "retreat_performed": False,
                }
            if valid and new_events:
                contact_acquired = True
            elif contact_acquired and not valid:
                return {
                    "status": "normal_contact_lost",
                    "steps": steps,
                    "short_coverage": best_coverage,
                    "final_short_coverage": float(
                        coverage_for_pose(env, prediction.target_pose)
                    ),
                    "best_travel": best_travel,
                    "contact_error": float(contact_error),
                    "contact_events": len(env.contact_events),
                    "transit_contacts": transit_contacts,
                    "retreat_contacts": 0,
                    "retreat_ok": True,
                    "retreat_performed": False,
                }
            if not valid:
                # Still approaching the selected boundary point.
                pass
            elif contact_acquired:
                contact_acquired = True
            if fixed_step is not None and bool(fixed_step["ok"]):
                contact_acquired = True
            current_coverage = float(
                coverage_for_pose(env, prediction.target_pose)
            )
            if current_coverage < best_coverage - drop_tolerance:
                break
            if not contact_acquired or travel < contact_travel:
                # The PD target may still be approaching the boundary even
                # after the nominal ready-point distance has been consumed.
                # Do not stop for a lack of coverage before contact exists.
                steps_without_gain = 0
            elif best_coverage > before + min_gain:
                steps_without_gain = 0
            else:
                steps_without_gain += 1
            if steps_without_gain >= max(1, patience):
                break
    finally:
        del env.space.step

    env.control_hz, env.k_p, env.k_v = old_dynamics
    final_short = float(coverage_for_pose(env, prediction.target_pose))
    if not contact_acquired:
        return {
            "status": "normal_contact_acquisition_failed",
            "steps": steps,
            "short_coverage": best_coverage,
            "final_short_coverage": final_short,
            "best_travel": best_travel,
            "contact_error": float(fixed_contact.max_error_pixels),
            "contact_events": len(env.contact_events),
            "transit_contacts": transit_contacts,
            "retreat_contacts": 0,
            "retreat_ok": True,
            "retreat_performed": False,
        }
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
        "retreat_contacts": 0,
        "retreat_ok": True,
        "retreat_performed": False,
        "contact_error": float(fixed_contact.max_error_pixels),
        "distance_mode": distance_mode,
        "flow_push": flow_push,
        "push_distance": push_distance,
        "max_travel": effective_max_travel,
        "ready": ready_world.tolist(),
        "aim": aim_world.tolist(),
        "inward": inward_world.tolist(),
        "tangent_offset": float(offsets[index]),
    }


def release_adaptive_contact(
    env: PushTContactEnv,
    active: ActiveAdaptiveContact,
    *,
    release_distance: float = 8.0,
    on_step: object | None = None,
) -> dict[str, object]:
    """Move outward until the currently held contact is released.

    This is called only after a new contact has already been selected.  It is
    deliberately separate from the continuation path, where the pusher stays
    attached to ``active.tracker`` and no release is performed.
    """
    from feedback_pusht_baseline import advance_to_target

    tracker = active.tracker
    radius = float(tracker.pusher_radius)
    release_distance = max(float(release_distance), 1.0)
    periods = 30
    # A corner-expanded contact may still overlap the incident edge at the
    # nominal release distance. Increase the clearance progressively instead
    # of retrying the same blocked target.
    release_distance_step = 2.0
    transit_checker = PusherTransitPlanner(
        env,
        grid_resolution=4.0,
        safety_margin=0.0,
    )
    released = False
    last_distance = 0.0
    release_steps = 0
    for release_index in range(periods):
        release_steps = release_index + 1
        # Rebuild the release target from the body-fixed anchor every control
        # period.  A fixed world target can sweep into an adjacent edge when
        # the object rotates while the old contact is being released.
        point_world, outward_world, _body_pose = tracker.world_geometry(env)
        current_release_distance = (
            release_distance + release_index * release_distance_step
        )
        target = point_world + outward_world * (
            radius + current_release_distance
        )
        contact_count = len(env.contact_events)
        advance_to_target(env, target, exact_target=True)
        new_events = env.contact_events[contact_count:]
        # Collision callbacks from the old contact are expected while the
        # pusher is being pulled away.  Do not feed those callbacks through
        # the push-time fixed-contact validator, since the intentional change
        # in distance would be reported as a false contact switch.  The
        # release decision is based on actual clearance and the free-space
        # check below.
        if on_step is not None:
            on_step("release", target)
        agent_position = np.asarray(env.agent.position, dtype=np.float64)
        point_world, _, _ = tracker.world_geometry(env)
        last_distance = float(np.linalg.norm(agent_position - point_world))
        released = (
            last_distance > radius + 1.0
            and transit_checker._point_is_free(agent_position)
        )
        if released:
            break
    env.agent.velocity = (0.0, 0.0)
    return {
        "released": bool(released),
        "steps": release_steps,
        "distance": last_distance,
        "status": "released" if released else "release_clearance_failed",
    }


def acquire_adaptive_contact(
    env: PushTContactEnv,
    index: int,
    template_points: np.ndarray,
    template_normals: np.ndarray,
    shift: np.ndarray,
    *,
    contact_tolerance_pixels: float,
    on_step: object | None = None,
) -> tuple[ActiveAdaptiveContact | None, dict[str, object]]:
    """Transit to and acquire one adaptive candidate without an old contact."""
    from feedback_pusht_baseline import (
        FixedContactTracker,
        advance_to_target,
    )

    radius = float(next(iter(env.agent.shapes)).radius)
    point_local_body = (
        np.asarray(template_points[index], dtype=np.float64)
        - np.asarray(shift, dtype=np.float64)
    )
    normal_local_body = np.asarray(template_normals[index], dtype=np.float64)
    current_pose = np.asarray(env.current_pose(), dtype=np.float64)
    rotation = rotation_2d(float(current_pose[2]))
    point_world = point_local_body @ rotation.T + current_pose[:2]
    outward_world = normal_local_body @ rotation.T
    outward_world = outward_world / max(float(np.linalg.norm(outward_world)), 1e-8)
    ready_world = point_world + outward_world * (radius + 2.0)
    planned = plan_transit_with_fallback(env, ready_world, outward_world)
    if planned is None:
        return None, {"status": "adaptive_transit_failed", "steps": 0}
    pre_ready, transit_path, transit_margin = planned
    contact_count_before = len(env.contact_events)
    for start, end in zip(transit_path[:-1], transit_path[1:]):
        segment_steps = max(1, int(np.ceil(np.linalg.norm(end - start) / 4.0)))
        for target in np.linspace(start, end, segment_steps + 1, dtype=np.float32)[1:]:
            env.step(np.clip(target, 0.0, float(env.world_size)))
            if on_step is not None:
                on_step("transit", np.asarray(target, dtype=np.float32), transit_path)
    approach_distance = float(np.linalg.norm(ready_world - pre_ready))
    approach_steps = max(1, int(np.ceil(approach_distance / 3.0)))
    for target in np.linspace(
        pre_ready,
        ready_world,
        approach_steps + 1,
        dtype=np.float32,
    )[1:]:
        env.step(np.clip(target, 0.0, float(env.world_size)))
        if on_step is not None:
            on_step("transit", np.asarray(target, dtype=np.float32), transit_path)

    tracker = FixedContactTracker(
        point_local_body,
        normal_local_body,
        radius,
        tolerance_pixels=contact_tolerance_pixels,
    )
    # Use a very small penetration to establish the contact.  A full pixel of
    # penetration is acceptable on a flat edge but can move a finite pusher
    # from a corner-direction candidate onto an adjacent edge.
    acquisition_target = point_world + outward_world * (radius - 0.1)
    acquired = False
    acquisition_error = float("inf")
    acquisition_source = "geometric_check"
    for period in range(24):
        contact_count = len(env.contact_events)
        advance_to_target(env, acquisition_target, exact_target=True)
        new_events = env.contact_events[contact_count:]
        valid, acquisition_error, acquisition_source = tracker.observe(env, new_events)
        if on_step is not None:
            on_step("contact", np.asarray(acquisition_target, dtype=np.float32), transit_path)
        if valid and (new_events or period >= 4):
            acquired = True
            break
        if new_events and not valid:
            break
    if not acquired:
        return None, {
            "status": (
                "adaptive_contact_acquisition_mismatch"
                if acquisition_source == "collision_event"
                else "adaptive_contact_acquisition_failed"
            ),
            "steps": 24,
            "contact_error": float(acquisition_error),
            "transit_margin": float(transit_margin),
        }

    # The transit and normal approach can leave the kinematic pusher with
    # residual velocity.  Clear it once the requested contact has been
    # verified, before the first fixed-contact push starts.  This is an
    # instantaneous state reset and does not add a settling period.  The
    # velocity is left untouched between continuation Flow targets.
    env.agent.velocity = (0.0, 0.0)
    active = ActiveAdaptiveContact(
        index=int(index),
        point_local_body=point_local_body.astype(np.float32),
        normal_local_body=normal_local_body.astype(np.float32),
        tracker=tracker,
    )
    return active, {
        "status": "adaptive_contact_acquired",
        "steps": 0,
        "contact_error": float(acquisition_error),
        "transit_margin": float(transit_margin),
        "transit_path": transit_path,
    }


def acquire_direct_force_contact(
    env: PushTContactEnv,
    index: int,
    template_points: np.ndarray,
    template_normals: np.ndarray,
    shift: np.ndarray,
    *,
    mode: str = "follow",
) -> tuple[ActiveAdaptiveContact, dict[str, object]]:
    """Create a direct-force contact without introducing a pusher body."""

    from feedback_pusht_baseline import DirectForceContact

    point_local_body = (
        np.asarray(template_points[index], dtype=np.float64)
        - np.asarray(shift, dtype=np.float64)
    )
    normal_local_body = np.asarray(template_normals[index], dtype=np.float64)
    contact = DirectForceContact(
        point_local=point_local_body,
        outward_normal_local=normal_local_body,
        initial_angle=float(env.block.angle),
        mode=mode,
    )
    point_world, outward_world, _ = contact.world_geometry(env)
    active = ActiveAdaptiveContact(
        index=int(index),
        point_local_body=point_local_body.astype(np.float32),
        normal_local_body=normal_local_body.astype(np.float32),
        tracker=contact,
    )
    return active, {
        "status": "direct_force_contact_ready",
        "steps": 0,
        "point": point_world.astype(np.float32),
        "normal": outward_world.astype(np.float32),
    }


def run_adaptive_flow_target(
    env: PushTContactEnv,
    active: ActiveAdaptiveContact,
    target_pose: np.ndarray,
    planner: ShortFlowPlanner | BITStar2DPlanner,
    controller: object,
    *,
    max_steps: int,
    min_steps: int = 1,
    on_step: object | None = None,
) -> dict[str, object]:
    """Execute one Flow target with a 0.1-second receding horizon.

    One MPC solve supplies one control period.  The controller then executes
    at most the corresponding physics substeps, reads the actual body pose,
    and solves MPC again from that measured state.  The predicted horizon is
    kept for the MPC model and diagnostics, while it no longer determines an
    open-loop pushing duration.
    """
    from feedback_pusht_baseline import (
        _contact_state,
        _model_cog_pose_from_body_pose,
        active_tee_face,
        advance_fixed_contact,
    )

    target_pose = np.asarray(target_pose, dtype=np.float32)
    max_physics_steps = max(1, int(max_steps))
    physics_per_control = max(
        1,
        int(round(1.0 / (float(env.dt) * float(env.control_hz)))),
    )
    target_model = _model_cog_pose_from_body_pose(
        target_pose,
        controller.config.pixel_scale,
    )

    current_pose = np.asarray(env.current_pose(), dtype=np.float32)
    # A short Flow is a waypoint that must be reached before continuation.
    # The baseline MPC tolerances of 8 px and 5 deg are too wide for this
    # contract, so adaptive execution caps them at 2 px and 2 deg.
    default_translation_tolerance = min(
        2.0,
        float(controller.config.short_pose_translation_tolerance_pixels),
    )
    default_rotation_tolerance = min(
        np.deg2rad(2.0),
        float(controller.config.short_pose_rotation_tolerance),
    )
    initial_translation_error = float(
        np.linalg.norm(current_pose[:2] - target_pose[:2])
    )
    initial_rotation_error = abs(
        wrap_angle(float(current_pose[2] - target_pose[2]))
    )

    # The MPC tolerance is suitable for ordinary short Flow segments.  Near
    # the final few pixels, using the same fixed 8 px / 5 degree band can
    # classify a short target as complete before any useful push occurs.  Use
    # a tighter band only when the whole segment is already short.
    translation_tolerance = default_translation_tolerance
    if initial_translation_error <= 2.0 * default_translation_tolerance:
        translation_tolerance = max(
            1.0,
            min(default_translation_tolerance, 0.25 * initial_translation_error),
        )
    rotation_tolerance = default_rotation_tolerance
    if initial_rotation_error <= 2.0 * default_rotation_tolerance:
        rotation_tolerance = max(
            np.deg2rad(1.0),
            min(default_rotation_tolerance, 0.25 * initial_rotation_error),
        )

    def target_reached(pose: np.ndarray) -> bool:
        translation_error = float(
            np.linalg.norm(np.asarray(pose[:2]) - target_pose[:2])
        )
        rotation_error = abs(
            wrap_angle(float(pose[2] - target_pose[2]))
        )
        return (
            translation_error
            <= translation_tolerance
            and rotation_error
            <= rotation_tolerance
        )

    if target_reached(current_pose):
        return {
            "status": "adaptive_flow_target_reached",
            "steps": 0,
            "control_steps": 0,
            "physics_substeps": 0,
            "pose": current_pose,
            "target_reached": True,
            "translation_tolerance": translation_tolerance,
            "rotation_tolerance": rotation_tolerance,
        }

    physics_steps = 0
    control_steps = 0
    last_mpc_result = None
    last_result: dict[str, object] = {"ok": True, "point": None}

    while physics_steps < max_physics_steps:
        current_pose = np.asarray(env.current_pose(), dtype=np.float32)
        if target_reached(current_pose):
            return {
                "status": "adaptive_flow_target_reached",
                "steps": physics_steps,
                "control_steps": control_steps,
                "physics_substeps": physics_steps,
                "pose": current_pose,
                "target_reached": True,
                "translation_tolerance": translation_tolerance,
                "rotation_tolerance": rotation_tolerance,
            }

        # Reconstruct the MPC state from the currently anchored material
        # point.  This is repeated every 0.1-second control period so the
        # prediction follows the measured object response.
        point_world, outward_world, body_pose = active.tracker.world_geometry(env)
        body_pose = np.asarray(body_pose, dtype=np.float32)
        contact = active_tee_face(
            point_world,
            body_pose,
            approach_direction_world=-outward_world,
            corner_tolerance=1.0,
        )
        feedback_state = _contact_state(
            env,
            contact,
            controller.model.config,
        )
        current_state = np.array(
            [*feedback_state.cog_pose, feedback_state.p_y],
            dtype=np.float64,
        )
        try:
            mpc_result = controller.solve(
                current_state,
                target_model,
                feedback_state.contact.face,
                feedback_state.p_x,
            )
        except RuntimeError as error:
            return {
                "status": f"mpc_failed:{error}",
                "steps": physics_steps,
                "control_steps": control_steps,
                "physics_substeps": physics_steps,
                "pose": current_pose,
                "target_reached": False,
                "translation_tolerance": translation_tolerance,
                "rotation_tolerance": rotation_tolerance,
            }
        last_mpc_result = mpc_result
        control_steps += 1

        cycle_steps = min(
            physics_per_control,
            max_physics_steps - physics_steps,
        )
        normal_step_pixels = max(
            float(mpc_result.command_local[0])
            * float(env.dt)
            / float(controller.config.pixel_scale),
            1e-3,
        )
        # A truncated final control period must receive the same per-physics
        # step command as a full 0.1-second period.  Scale its total amount
        # before dividing across the available substeps.
        cycle_step_pixels = normal_step_pixels * (
            cycle_steps / physics_per_control
        )
        per_substep_pixels = cycle_step_pixels / cycle_steps

        for _ in range(cycle_steps):
            last_result = advance_fixed_contact(
                env,
                active.tracker,
                per_substep_pixels,
                substeps=1,
            )
            physics_steps += 1
            if on_step is not None:
                on_step(
                    "push",
                    np.asarray(last_result["point"], dtype=np.float32),
                )
            if not bool(last_result["ok"]):
                return {
                    "status": str(last_result["status"]),
                    "steps": physics_steps,
                    "control_steps": control_steps,
                    "physics_substeps": physics_steps,
                    "pose": np.asarray(env.current_pose(), dtype=np.float32),
                    "contact_error": float(last_result["error"]),
                    "contact_line_error": float(
                        active.tracker.last_line_error_pixels
                    ),
                    "contact_radial_error": float(
                        active.tracker.last_radial_error_pixels
                    ),
                    "contact_collision_count": int(
                        active.tracker.last_collision_count
                    ),
                    "mpc_mode": str(mpc_result.mode),
                    "normal_step_pixels": float(normal_step_pixels),
                    "planned_substeps": physics_per_control,
                    "target_reached": False,
                    "translation_tolerance": translation_tolerance,
                    "rotation_tolerance": rotation_tolerance,
                }

            # Stop inside the target tube immediately.  The remaining
            # substeps of this control period are intentionally skipped.
            current_pose = np.asarray(env.current_pose(), dtype=np.float32)
            if target_reached(current_pose):
                return {
                    "status": "adaptive_flow_target_reached",
                    "steps": physics_steps,
                    "control_steps": control_steps,
                    "physics_substeps": physics_steps,
                    "pose": current_pose,
                    "contact_error": float(active.tracker.max_error_pixels),
                    "contact_line_error": float(
                        active.tracker.last_line_error_pixels
                    ),
                    "contact_radial_error": float(
                        active.tracker.last_radial_error_pixels
                    ),
                    "contact_collision_count": int(
                        active.tracker.last_collision_count
                    ),
                    "mpc_mode": str(mpc_result.mode),
                    "normal_step_pixels": float(normal_step_pixels),
                    "planned_substeps": physics_per_control,
                    "target_reached": True,
                    "translation_tolerance": translation_tolerance,
                    "rotation_tolerance": rotation_tolerance,
                }

    final_pose = np.asarray(env.current_pose(), dtype=np.float32)
    return {
        "status": "adaptive_flow_target_timeout",
        "steps": physics_steps,
        "control_steps": control_steps,
        "physics_substeps": physics_steps,
        "pose": final_pose,
        "contact_error": float(active.tracker.max_error_pixels),
        "contact_line_error": float(active.tracker.last_line_error_pixels),
        "contact_radial_error": float(active.tracker.last_radial_error_pixels),
        "contact_collision_count": int(active.tracker.last_collision_count),
        "mpc_mode": "" if last_mpc_result is None else str(last_mpc_result.mode),
        "normal_step_pixels": (
            0.0
            if last_mpc_result is None
            else float(
                max(
                    float(last_mpc_result.command_local[0])
                    * float(env.dt)
                    / float(controller.config.pixel_scale),
                    1e-3,
                )
            )
        ),
        "planned_substeps": physics_per_control,
        "target_reached": False,
        "translation_tolerance": translation_tolerance,
        "rotation_tolerance": rotation_tolerance,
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


def rgb_reset_request_state(env: PushTContactEnv, state: np.ndarray) -> np.ndarray:
    """Convert an RGB pose into gym-pusht's legacy reset-state convention.

    ``gym-pusht._set_state`` assigns the body position before its angle.  The
    T has an off-centre body origin, so that order adds
    ``cog - R(angle) @ cog`` to the final body position.  This helper returns
    the inverse-transformed state that must be passed to ``reset(options=...)``
    so the resulting physical body pose equals the RGB estimate.  It is used
    only during initialization.  Later RGB estimates are planning inputs and
    never call ``reset``.
    """

    values = np.asarray(state, dtype=np.float32)
    if values.shape != (5,):
        raise ValueError("RGB reset state must be [pusher_x, pusher_y, object_x, object_y, angle]")
    # Keep the physical angle in the same principal branch as the RGB
    # registration frontend.  Angles differing by 2*pi are geometrically
    # identical, but the trajectory controller's path-error metric is
    # evaluated in an unwrapped state space.
    values = values.copy()
    values[4] = wrap_angle(float(values[4]))
    if hasattr(env, "block"):
        cog = np.asarray(env.block.center_of_gravity, dtype=np.float32)
        rotated_cog = rotation_2d(float(values[4])) @ cog
        requested_object_position = values[2:4] - (cog - rotated_cog)
        values[2:4] = requested_object_position
    return values.astype(np.float64)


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
    model: PushTFinalModelAdapter,
    epoch: int,
    template_points: np.ndarray,
    template_normals: np.ndarray,
    shift: np.ndarray,
    reachability_mask: np.ndarray,
    planner_points: np.ndarray,
    device: torch.device,
) -> None:
    planner = build_planner(
        args,
        planner_points,
        world_size=512.0,
        include_walls=True,
    )
    rgb_pose_estimator: PushTRGBPoseEstimator | None = None
    rgb_goal_tracker: TemporalGoalPoseTracker | None = None
    env = PushTContactEnv(
        obs_type="pixels" if args.pose_source == "rgb" else "state",
        render_mode="rgb_array" if args.pose_source == "rgb" else "human",
        observation_width=args.rgb_image_size,
        observation_height=args.rgb_image_size,
        damping=args.damping,
    )
    env.control_hz = 10
    env.k_p = 50.0
    env.k_v = 14.0
    env.reset(seed=args.seed)
    lerobot_episode = load_optional_lerobot_episode(args)
    physical_goal_pose = lerobot_goal_pose(lerobot_episode, env.goal_pose)
    if args.pose_source == "rgb":
        rgb_pose_estimator = PushTRGBPoseEstimator(
            canvas_size=float(env.world_size),
        )
        rgb_goal_tracker = TemporalGoalPoseTracker(rgb_pose_estimator)

    initial_dataset_frame = (
        None
        if lerobot_episode is None or args.rgb_initial_frame != "dataset"
        else resize_rgb_frame(
            lerobot_episode.image_for_world(float(env.world_size)),
            args.rgb_image_size,
        )
    )
    use_initial_dataset_frame = initial_dataset_frame is not None

    def rgb_pose() -> PoseEstimate:
        nonlocal use_initial_dataset_frame
        if rgb_pose_estimator is None:
            raise RuntimeError("RGB pose estimator is not configured")
        if use_initial_dataset_frame:
            frame = initial_dataset_frame
            use_initial_dataset_frame = False
        else:
            frame = env._render()
        if rgb_goal_tracker is None:
            raise RuntimeError("RGB goal tracker is not configured")
        return rgb_goal_tracker.estimate(frame)

    def planning_poses() -> tuple[np.ndarray | None, np.ndarray | None]:
        if rgb_pose_estimator is None:
            return None, None
        estimate = rgb_pose()
        print(
            "RGB pose | object="
            f"{np.round(estimate.object_pose, 2).tolist()} "
            "goal="
            f"{np.round(estimate.goal_pose, 2).tolist()} "
            "pusher="
            f"{np.round(estimate.pusher_pose, 2).tolist()}"
        )
        return estimate.object_pose, estimate.goal_pose

    if rgb_pose_estimator is not None:
        # The physical simulator state is initialized exactly once. RGB
        # observations after reset are used for planning and feedback and are
        # never written back into the physical bodies.
        if (
            lerobot_episode is not None
            and args.rgb_initial_frame == "simulator"
        ):
            initial_state = lerobot_episode.state_for_world(float(env.world_size))
            env.reset(
                options={"reset_to_state": rgb_reset_request_state(env, initial_state)}
            )
            env.goal_pose = physical_goal_pose.astype(np.float32).copy()
            use_initial_dataset_frame = False
            print(
                "LeRobot exact state + simulator RGB frame"
                + " | object="
                + f"{np.round(initial_state[2:], 2).tolist()} "
                + "goal="
                + f"{np.round(physical_goal_pose, 2).tolist()} "
                + "pusher="
                + f"{np.round(initial_state[:2], 2).tolist()}"
            )
        elif lerobot_episode is not None:
            initial_estimate = rgb_pose()
            initial_state = lerobot_episode.state_for_world(float(env.world_size))
            # Reuse the dataset frame at the first planning call after the
            # exact state reset, rather than consuming it for diagnostics.
            use_initial_dataset_frame = True
        else:
            # Preserve the exact simulator reset for physical initialization.
            # The RGB frontend starts observing after this reset.
            current = np.asarray(env.current_pose(), dtype=np.float32)
            pusher = np.asarray(env.agent.position, dtype=np.float32)
            initial_state = np.array(
                [
                    pusher[0],
                    pusher[1],
                    current[0],
                    current[1],
                    current[2],
                ],
                dtype=np.float32,
            )
        env.reset(
            options={"reset_to_state": rgb_reset_request_state(env, initial_state)}
        )
        env.goal_pose = physical_goal_pose.astype(np.float32).copy()
        print(
            ("LeRobot exact state + RGB feedback" if lerobot_episode is not None else "Simulator exact state + RGB feedback")
            + " | object="
            + f"{np.round(initial_state[2:], 2).tolist()} "
            + "goal="
            + f"{np.round(physical_goal_pose, 2).tolist()} "
            + "pusher="
            + f"{np.round(initial_state[:2], 2).tolist()}"
        )
    elif lerobot_episode is not None:
        initial_state = lerobot_episode.state_for_world(float(env.world_size))
        reset_options = {
            "reset_to_state": rgb_reset_request_state(env, initial_state)
        }
        initial_rgb_goal = lerobot_goal_pose(lerobot_episode, env.goal_pose)
        print(
            "LeRobot oracle state"
            + " | object="
            + f"{np.round(initial_state[2:], 2).tolist()} "
            + "goal="
            + f"{np.round(initial_rgb_goal, 2).tolist()} "
            + "pusher="
            + f"{np.round(initial_state[:2], 2).tolist()}"
        )
        env.reset(seed=args.seed, options=reset_options)
        env.goal_pose = initial_rgb_goal.astype(np.float32).copy()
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
            current_pose, goal_pose = planning_poses()
            prediction = predict_heatmap(
                env,
                planner,
                model,
                template_points,
                template_normals,
                shift,
                device,
                reachability_mask=reachability_mask,
                adaptive_window=args.adaptive_window,
                adaptive_gamma=args.adaptive_gamma,
                current_pose_override=current_pose,
                goal_pose_override=goal_pose,
                pose_provider=planning_poses if rgb_pose_estimator is not None else None,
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
                            "(baseline 512 MPC)."
                        )
                    elif event.key == pygame.K_r:
                        env.reset()
                        prediction = None
                        saved = False

            if not running:
                break

            if predict_requested:
                print("BIT* planning...")
                current_pose, goal_pose = planning_poses()
                prediction = predict_heatmap(
                    env,
                    planner,
                    model,
                    template_points,
                    template_normals,
                    shift,
                    device,
                    reachability_mask=reachability_mask,
                    adaptive_window=args.adaptive_window,
                    adaptive_gamma=args.adaptive_gamma,
                    current_pose_override=current_pose,
                    goal_pose_override=goal_pose,
                    pose_provider=planning_poses if rgb_pose_estimator is not None else None,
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


class PushTViewerAdapter:
    """PushT object implementation for the shared trajectory viewer."""

    name = "PushT"
    # Keep the PushT execution view focused on planning and control progress.
    # PushAny can opt into the score heatmap through its own adapter flag.
    show_contact_heatmap = False

    def __init__(
        self,
        *,
        env,
        model,
        epoch,
        device,
        template_points,
        template_normals,
        shift,
        reachability_mask,
        planner,
        controller,
        args,
        rgb_pose_estimator: PushTRGBPoseEstimator | None = None,
    ):
        self.env = env
        self.model = model
        self.epoch = int(epoch)
        self.device = device
        self.template_points = np.asarray(template_points, dtype=np.float32)
        self.template_normals = np.asarray(template_normals, dtype=np.float32)
        self.shift = np.asarray(shift, dtype=np.float32)
        self.points = self.template_points.astype(np.float64) - self.shift
        self.normals = self.template_normals.astype(np.float64)
        self.selection_mask = np.asarray(reachability_mask, dtype=bool)
        self.rings_local = [tee_outline_local().astype(np.float64)]
        self.planner = planner
        self.controller = controller
        self.args = args
        self.rgb_image_size = int(getattr(args, "rgb_image_size", 512))
        self.rgb_initial_frame = str(
            getattr(args, "rgb_initial_frame", "simulator")
        )
        self.planner_name = type(planner).__name__
        self.score_cache = RigidFlowBiasCache()
        self.goal_text = f"goal {self.env.success_threshold:.0%}"
        self.rgb_pose_estimator = rgb_pose_estimator
        self.rgb_goal_tracker = (
            None
            if rgb_pose_estimator is None
            else TemporalGoalPoseTracker(rgb_pose_estimator)
        )
        self.latest_rgb_estimate: PoseEstimate | None = None
        self.initial_rgb_state: np.ndarray | None = None
        self.initial_rgb_reset_state: np.ndarray | None = None
        self.initial_rgb_goal: np.ndarray | None = None
        self.initial_rgb_frame: np.ndarray | None = None
        self.use_initial_rgb_frame = False

    def reset_options(self):
        if self.initial_rgb_state is None:
            return {}
        reset_state = (
            self.initial_rgb_reset_state
            if self.initial_rgb_reset_state is not None
            else self.initial_rgb_state
        )
        return {"reset_to_state": reset_state.copy()}

    def after_reset(self):
        """Apply the physical initial goal to the simulator setup.

        The object and pusher are reset from exact simulator or LeRobot state.
        From this point onward the Pymunk bodies evolve normally and are never
        overwritten by visual estimates.
        """

        if self.initial_rgb_goal is not None:
            self.env.goal_pose = self.initial_rgb_goal.copy()

    @property
    def uses_rgb_pose(self) -> bool:
        return self.rgb_pose_estimator is not None

    def refresh_rgb_pose(self) -> PoseEstimate:
        if self.rgb_pose_estimator is None:
            raise RuntimeError("RGB pose estimator is not configured")
        if self.use_initial_rgb_frame and self.initial_rgb_frame is not None:
            frame = self.initial_rgb_frame
            self.use_initial_rgb_frame = False
        else:
            frame = render_pusht_rgb_frame(self.env, image_size=self.rgb_image_size)
        if self.rgb_goal_tracker is None:
            raise RuntimeError("RGB goal tracker is not configured")
        estimate = self.rgb_goal_tracker.estimate(frame)
        self.latest_rgb_estimate = estimate
        return estimate

    def initialize_from_rgb(
        self, lerobot_episode: LeRobotPushTEpisode | None = None
    ) -> None:
        """Prepare the physical reset state without feeding it to control.

        LeRobot supplies an exact start state when present.  Without a
        dataset, the state already sampled by the simulator is retained as
        the physical initialization.  The first rendered frame is consumed
        later by ``reference_path`` and the controller feedback callbacks.
        """

        if self.rgb_pose_estimator is None:
            if lerobot_episode is not None:
                self.initial_rgb_state = lerobot_episode.state_for_world(
                    float(self.env.world_size)
                )
                self.initial_rgb_reset_state = rgb_reset_request_state(
                    self.env, self.initial_rgb_state
                )
                self.initial_rgb_goal = lerobot_goal_pose(
                    lerobot_episode, self.env.goal_pose
                )
                print(
                    "LeRobot oracle state"
                    + " | object="
                    + f"{np.round(self.initial_rgb_state[2:], 2).tolist()} "
                    + "goal="
                    + f"{np.round(self.initial_rgb_goal, 2).tolist()} "
                    + "pusher="
                    + f"{np.round(self.initial_rgb_state[:2], 2).tolist()}"
                )
            return
        if lerobot_episode is not None:
            self.initial_rgb_state = lerobot_episode.state_for_world(
                float(self.env.world_size)
            )
            if self.rgb_initial_frame == "dataset":
                self.initial_rgb_frame = resize_rgb_frame(
                    lerobot_episode.image_for_world(float(self.env.world_size)),
                    self.rgb_image_size,
                )
                self.use_initial_rgb_frame = True
                if self.rgb_goal_tracker is None:
                    raise RuntimeError("RGB goal tracker is not configured")
                estimate = self.rgb_goal_tracker.estimate(self.initial_rgb_frame)
            else:
                # The exact endpoint state is applied by the shared viewer's
                # reset. The first RGB estimate then comes from that native
                # simulator frame after reset.
                self.initial_rgb_frame = None
                self.use_initial_rgb_frame = False
                estimate = None
        else:
            # Keep the simulator's exact reset state for physical
            # initialization.  RGB is an observation source after reset, not
            # an oracle replacement for the initial simulator state.
            current = np.asarray(self.env.current_pose(), dtype=np.float32)
            pusher = np.asarray(self.env.agent.position, dtype=np.float32)
            self.initial_rgb_state = np.array(
                [
                    pusher[0],
                    pusher[1],
                    current[0],
                    current[1],
                    current[2],
                ],
                dtype=np.float32,
            )
            estimate = None
        self.initial_rgb_reset_state = rgb_reset_request_state(
            self.env, self.initial_rgb_state
        )
        self.initial_rgb_goal = lerobot_goal_pose(
            lerobot_episode,
            self.env.goal_pose if estimate is None else estimate.goal_pose,
        )
        print(
            ("LeRobot exact state + RGB feedback" if lerobot_episode is not None else "Simulator exact state + RGB feedback")
            + " | object="
            + f"{np.round(self.initial_rgb_state[2:], 2).tolist()} "
            + "goal="
            + f"{np.round(self.initial_rgb_goal, 2).tolist()} "
            "pusher="
            + f"{np.round(self.initial_rgb_state[:2], 2).tolist()}"
        )

    def refresh(self):
        self.controller.refresh_reachability()
        self.selection_mask = self.controller.eligible.copy()

    def feedback_pose(self) -> np.ndarray:
        """Return the pose exposed to the adaptive controller.

        RGB runs refresh the image and return the estimated object pose.  The
        coordinate/oracle path keeps reading the simulator pose exactly as it
        did before RGB feedback was added.
        """

        if self.rgb_pose_estimator is None:
            return np.asarray(self.env.current_pose(), dtype=np.float32)
        return self.refresh_rgb_pose().object_pose.astype(np.float32, copy=True)

    def feedback_pusher_pose(self) -> np.ndarray:
        """Return the latest RGB pusher centre for geometric reachability."""

        if self.rgb_pose_estimator is None:
            return np.asarray(self.env.agent.position, dtype=np.float32)
        if self.latest_rgb_estimate is None:
            self.refresh_rgb_pose()
        assert self.latest_rgb_estimate is not None
        return self.latest_rgb_estimate.pusher_pose.astype(np.float32, copy=True)

    def reference_path(self, current):
        if self.rgb_pose_estimator is not None:
            estimate = self.refresh_rgb_pose()
            current = estimate.object_pose.copy()
            goal = estimate.goal_pose.copy()
        else:
            goal = self.env.goal_pose
        self.planner.next_pose(current, goal)
        path = np.asarray(getattr(self.planner, "last_path", None), dtype=np.float64)
        if path.ndim != 2 or len(path) < 2:
            path = np.stack((current, goal))
        path[0] = current
        path[-1] = goal
        return path

    def score(self, source, target):
        # Refresh the actual RGB observation before every model call.  The
        # source/target pair describes a virtual short Flow.  Re-anchor that
        # same relative Flow at the latest RGB pose, so visual estimates affect
        # model input while the physical Pymunk state remains untouched.
        if self.rgb_pose_estimator is not None:
            estimate = self.refresh_rgb_pose()
            source = np.asarray(source, dtype=np.float32)
            target = np.asarray(target, dtype=np.float32)
            source_delta = estimate.object_pose - source
            model_source = estimate.object_pose.copy()
            model_target = target.copy()
            model_target[:2] += source_delta[:2]
            model_target[2] = model_source[2] + wrap_angle(float(target[2] - source[2]))
            source, target = model_source, model_target
        values, _, _ = predict_single_flow_scores(
            self.model,
            np.asarray(source),
            np.asarray(target),
            self.template_points,
            self.template_normals,
            self.shift,
            np.linalg.norm(self.template_normals, axis=1) > 0.5,
            self.device,
            cache=self.score_cache,
        )
        return values

    def goal_reached(self, pose):
        from feedback_pusht_baseline import coverage_for_pose

        if self.rgb_pose_estimator is not None:
            if self.latest_rgb_estimate is None:
                self.refresh_rgb_pose()
            assert self.latest_rgb_estimate is not None
            target = self.latest_rgb_estimate.goal_pose
            return bool(
                coverage_for_pose(self.env, target, body_pose=np.asarray(pose))
                >= self.env.success_threshold
            )
        return bool(
            coverage_for_pose(self.env, self.env.goal_pose, body_pose=pose)
            >= self.env.success_threshold
        )

    def feedback_goal_reached(self) -> bool:
        """Evaluate termination from the latest RGB object and goal estimate."""

        if self.rgb_pose_estimator is None:
            return bool(
                self.coverage() >= self.env.success_threshold
            )
        # ``NormalPushPlanner.execute`` already refreshed RGB after the last
        # physics substep.  Reusing that latest visual estimate avoids taking
        # an additional frame while the pusher is still settling on the final
        # contact, where a transient occlusion could otherwise replace a good
        # estimate with a rejected fragment.
        estimate = self.latest_rgb_estimate
        if estimate is None:
            estimate = self.refresh_rgb_pose()
        from feedback_pusht_baseline import coverage_for_pose

        visual_coverage = float(
            coverage_for_pose(
                self.env,
                estimate.goal_pose,
                body_pose=estimate.object_pose,
            )
        )
        if os.environ.get("PUSHT_RGB_DEBUG"):
            print(
                "RGB goal feedback | object="
                f"{np.round(estimate.object_pose, 3).tolist()} "
                "goal="
                f"{np.round(estimate.goal_pose, 3).tolist()} "
                f"coverage={visual_coverage:.4f} "
                f"threshold={self.env.success_threshold:.4f}"
            )
        return bool(visual_coverage >= self.env.success_threshold)

    def coverage(self):
        from feedback_pusht_baseline import coverage_for_pose

        return float(coverage_for_pose(self.env, self.env.goal_pose))

    def force_config(self, args):
        from feedback_pusht_baseline import DirectForceConfig

        return DirectForceConfig(
            mode=args.force_mode,
            point_speed_pixels_per_second=args.force_speed_pixels,
            minimum_speed_pixels_per_second=args.force_min_speed_pixels,
            maximum_force=args.force_max_force,
            stall_patience=args.force_stall_patience,
        )


def make_pusht_shared_adapter(
    args,
    model,
    epoch,
    template_points,
    template_normals,
    shift,
    reachability_mask,
    planner_points,
    device,
):
    from adaptive_force_trajectory import NormalPushPlanner
    from adaptive_pusher import TrajectoryPusherEnv
    from feedback_pusht_baseline import (
        DirectForceConfig,
        PushTDirectForceEnv,
        PushTFeedbackEnv,
    )

    pusher_trajectory = args.push_backend == "normal"
    if pusher_trajectory:
        env = TrajectoryPusherEnv(
            obs_type="state",
            render_mode=None,
            safety_margin=args.push_safety_margin,
        )
    else:
        env_class = PushTDirectForceEnv if args.push_backend == "force" else PushTFeedbackEnv
        env = env_class(obs_type="state", render_mode=None)
    if args.push_backend != "force":
        env.control_hz = 10
        env.k_p = 50.0
        env.k_v = 14.0
    env.reset(seed=args.seed)
    lerobot_episode = load_optional_lerobot_episode(args)
    rgb_pose_estimator = (
        PushTRGBPoseEstimator(
            canvas_size=float(env.world_size),
        )
        if args.pose_source == "rgb"
        else None
    )
    rgb_goal_tracker = (
        None
        if rgb_pose_estimator is None
        else TemporalGoalPoseTracker(rgb_pose_estimator)
    )
    planner = build_planner(
        args,
        planner_points,
        world_size=float(env.world_size),
        include_walls=False,
    )
    force_config = DirectForceConfig(
        mode=args.force_mode,
        point_speed_pixels_per_second=args.force_speed_pixels,
        minimum_speed_pixels_per_second=args.force_min_speed_pixels,
        maximum_force=args.force_max_force,
        stall_patience=args.force_stall_patience,
    )
    selection_mask = None if args.push_backend == "force" else reachability_mask
    controller = NormalPushPlanner(
        env,
        template_points.astype(float) - shift,
        template_normals,
        force_config,
        args.trajectory_tolerance_pixels,
        execution_tolerance=args.trajectory_tolerance_pixels + 1.0,
        reachability_mask=selection_mask,
    )
    adapter = PushTViewerAdapter(
        env=env,
        model=model,
        epoch=epoch,
        device=device,
        template_points=template_points,
        template_normals=template_normals,
        shift=shift,
        reachability_mask=controller.eligible,
        planner=planner,
        controller=controller,
        args=args,
        rgb_pose_estimator=rgb_pose_estimator,
    )
    if rgb_pose_estimator is not None:
        # The physical simulator remains the actuator and collision engine.
        # Adaptive feedback, measured path error, and replan decisions use the
        # latest RGB object pose through this callback.
        controller.pose_provider = adapter.feedback_pose
        controller.pusher_pose_provider = adapter.feedback_pusher_pose
        controller.pose_refresh_interval = int(args.rgb_feedback_stride)
    adapter.initialize_from_rgb(lerobot_episode)
    return adapter


def run_feedback_viewer(
    args: argparse.Namespace,
    model: PushTFinalModelAdapter,
    epoch: int,
    template_points: np.ndarray,
    template_normals: np.ndarray,
    shift: np.ndarray,
    reachability_mask: np.ndarray,
    planner_points: np.ndarray,
    device: torch.device,
) -> None:
    from feedback_pusht_baseline import (
        ContactApproach,
        DirectForceConfig,
        FamilyOfModesMPC,
        FeedbackMPCConfig,
        FeedbackVisualizer,
        PushTDirectForceEnv,
        PushTFeedbackEnv,
        VisualizationStopped,
        coverage_for_pose,
        run_direct_force_flow_target,
        run_short_feedback_push,
    )

    if args.adaptive_policy == "trajectory":
        adapter = make_pusht_shared_adapter(
            args,
            model,
            epoch,
            template_points,
            template_normals,
            shift,
            reachability_mask,
            planner_points,
            device,
        )
        run_shared_trajectory_viewer(adapter, args)
        return

    class HeatmapFeedbackVisualizer(FeedbackVisualizer):
        """Present once per capture, without the baseline's event loop.

        ``auto_present`` is True during an MPC push, so every internal
        ``capture`` updates the window once. Static slides manage their own
        display duration and record the overlay with the scene.
        """

        auto_present = True

        def _handle_events(self) -> None:
            if self.auto_present and args.adaptive_policy == "trajectory":
                super()._handle_events()

        def _present(self) -> None:
            if self.surface is None or self.window is None:
                return
            display = pygame.transform.smoothscale(
                self.surface,
                (self.window_size, self.window_size),
            )
            self.window.blit(display, (0, 0))
            pygame.display.flip()
            if self.clock is not None and not args.headless:
                self.clock.tick(self.fps)

        def capture(
            self,
            *args: object,
            flow_poses: np.ndarray | None = None,
            **kwargs: object,
        ) -> None:
            kwargs["present"] = False
            if flow_poses is not None:
                kwargs["draw_overlay"] = lambda surface: draw_flow_waypoint_overlays(surface, flow_poses)
            super().capture(*args, **kwargs)
            if self.auto_present:
                self._present()

    pusher_trajectory = args.push_backend == "normal" and args.adaptive_policy == "trajectory"
    if pusher_trajectory:
        from adaptive_pusher import TrajectoryPusherEnv
        env = TrajectoryPusherEnv(obs_type="state", render_mode=None, safety_margin=args.push_safety_margin)
    else:
        env_class = PushTDirectForceEnv if args.push_backend == "force" else PushTFeedbackEnv
        env = env_class(obs_type="state", render_mode=None)
    if args.push_backend != "force":
        env.control_hz = 10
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
    if args.video is not None:
        print(f"Recording {args.video} at {args.video_fps} fps")
    # Suppress the baseline's text panel during heatmap display; the push
    # temporarily restores it to show transit/MPC progress.
    visualizer.font = None
    # Build the physical scene first. RGB observes the resulting frame after
    # reset and never replaces the simulator state.
    env.reset(seed=args.seed)
    lerobot_episode = load_optional_lerobot_episode(args)
    physical_goal_pose = lerobot_goal_pose(lerobot_episode, env.goal_pose)
    rgb_pose_estimator = (
        PushTRGBPoseEstimator(
            canvas_size=float(env.world_size),
        )
        if args.pose_source == "rgb"
        else None
    )
    initial_rgb_goal = None
    reset_options = None
    initial_dataset_frame = (
        None
        if lerobot_episode is None or args.rgb_initial_frame != "dataset"
        else resize_rgb_frame(
            lerobot_episode.image_for_world(float(env.world_size)),
            args.rgb_image_size,
        )
    )
    use_initial_dataset_frame = initial_dataset_frame is not None
    rgb_runtime_deadline = (
        time.monotonic() + float(args.rgb_max_runtime_seconds)
        if args.pose_source == "rgb"
        else None
    )
    runtime_limit_reported = False

    def check_rgb_runtime() -> None:
        nonlocal runtime_limit_reported
        if rgb_runtime_deadline is None or time.monotonic() < rgb_runtime_deadline:
            return
        if not runtime_limit_reported:
            print(
                "RGB runtime limit reached "
                f"({float(args.rgb_max_runtime_seconds):.1f}s)"
            )
            runtime_limit_reported = True
        raise VisualizationStopped()

    if rgb_pose_estimator is not None:
        if (
            lerobot_episode is not None
            and args.rgb_initial_frame == "simulator"
        ):
            initial_state = lerobot_episode.state_for_world(float(env.world_size))
            reset_options = {
                "reset_to_state": rgb_reset_request_state(env, initial_state)
            }
            initial_rgb_goal = physical_goal_pose.astype(np.float32).copy()
            print(
                "LeRobot exact state + simulator RGB frame"
                + " | object="
                + f"{np.round(initial_state[2:], 2).tolist()} "
                + "goal="
                + f"{np.round(initial_rgb_goal, 2).tolist()} "
                + "pusher="
                + f"{np.round(initial_state[:2], 2).tolist()}"
            )
        else:
            if lerobot_episode is not None:
                initial_state = lerobot_episode.state_for_world(float(env.world_size))
            else:
                # The simulator reset provides the exact physical start
                # state.  RGB observes this state after reset and does not
                # overwrite it with an estimated initialization.
                current = np.asarray(env.current_pose(), dtype=np.float32)
                pusher = np.asarray(env.agent.position, dtype=np.float32)
                initial_state = np.array(
                    [
                        pusher[0],
                        pusher[1],
                        current[0],
                        current[1],
                        current[2],
                    ],
                    dtype=np.float32,
                )
            reset_options = {
                "reset_to_state": rgb_reset_request_state(env, initial_state)
            }
            initial_rgb_goal = physical_goal_pose.astype(np.float32).copy()
            print(
                ("LeRobot exact state + RGB feedback" if lerobot_episode is not None else "Simulator exact state + RGB feedback")
                + " | object="
                + f"{np.round(initial_state[2:], 2).tolist()} "
                + "goal="
                + f"{np.round(initial_rgb_goal, 2).tolist()} "
                + "pusher="
                + f"{np.round(initial_state[:2], 2).tolist()}"
            )
    elif lerobot_episode is not None:
        initial_state = lerobot_episode.state_for_world(float(env.world_size))
        reset_options = {
            "reset_to_state": rgb_reset_request_state(env, initial_state)
        }
        initial_rgb_goal = physical_goal_pose.astype(np.float32).copy()
        print(
            "LeRobot oracle state"
            + " | object="
            + f"{np.round(initial_state[2:], 2).tolist()} "
            + "goal="
            + f"{np.round(initial_rgb_goal, 2).tolist()} "
            + "pusher="
            + f"{np.round(initial_state[:2], 2).tolist()}"
        )
    env.reset(seed=args.seed, options=reset_options)
    if initial_rgb_goal is not None:
        env.goal_pose = initial_rgb_goal

    def latest_rgb_poses() -> tuple[np.ndarray, np.ndarray]:
        check_rgb_runtime()
        if rgb_pose_estimator is None:
            raise RuntimeError("RGB pose estimator is not configured")
        nonlocal use_initial_dataset_frame
        frame = (
            initial_dataset_frame
            if use_initial_dataset_frame
            else render_pusht_rgb_frame(env, image_size=args.rgb_image_size)
        )
        use_initial_dataset_frame = False
        if rgb_goal_tracker is None:
            raise RuntimeError("RGB goal tracker is not configured")
        estimate = rgb_goal_tracker.estimate(frame)
        check_rgb_runtime()
        print(
            "RGB model state | object="
            f"{np.round(estimate.object_pose, 2).tolist()} "
            "goal="
            f"{np.round(estimate.goal_pose, 2).tolist()} "
            "pusher="
            f"{np.round(estimate.pusher_pose, 2).tolist()}"
        )
        return estimate.object_pose, estimate.goal_pose
    transit_check = None
    if args.push_backend != "force":
        transit_check = PusherTransitPlanner(
            env,
            grid_resolution=8.0,
            safety_margin=args.push_safety_margin,
        )
    force_config = DirectForceConfig(
        mode=args.force_mode,
        point_speed_pixels_per_second=args.force_speed_pixels,
        minimum_speed_pixels_per_second=args.force_min_speed_pixels,
        maximum_force=args.force_max_force,
        stall_patience=args.force_stall_patience,
    )
    # A direct force can act at every geometric candidate.  Pusher transit
    # reachability would incorrectly discard candidates in this backend.
    selection_reachability_mask = (
        None if args.push_backend == "force" else reachability_mask
    )

    prediction: HeatmapPrediction | None = None
    active_contact: ActiveAdaptiveContact | None = None
    previous_force_index: int | None = None
    window_index = 0
    saved = False

    trajectory_controller = None
    if args.adaptive_policy == "trajectory":
        from adaptive_force_trajectory import NormalPushPlanner
        trajectory_controller = NormalPushPlanner(
            env, template_points.astype(float) - shift, template_normals,
            force_config, args.trajectory_tolerance_pixels,
            execution_tolerance=args.trajectory_tolerance_pixels + 1.0,
            reachability_mask=selection_reachability_mask,
        )
    stroke_count = 0
    switch_count = 0

    def plan_feedback() -> HeatmapPrediction:
        if trajectory_controller is None:
            current_override = goal_override = None
            if rgb_pose_estimator is not None:
                current_override, goal_override = latest_rgb_poses()
            return predict_heatmap(
                env, planner, model, template_points, template_normals, shift, device,
                reachability_mask=selection_reachability_mask,
                adaptive_window=args.adaptive_window, adaptive_gamma=args.adaptive_gamma,
                current_pose_override=current_override,
                goal_pose_override=goal_override,
                pose_provider=latest_rgb_poses if rgb_pose_estimator is not None else None,
            )
        started = time.perf_counter()
        source = np.array([*env.block.position, env.block.angle])
        # Only ask the object planner once. The clipped short target is unused.
        planner.next_pose(source, env.goal_pose)
        path = np.asarray(planner.last_path, dtype=float).copy()
        if len(path) < 2:
            path = np.stack((source, env.goal_pose))
        path[0], path[-1] = source, env.goal_pose
        mask = np.linalg.norm(template_normals, axis=1) > 0.5
        cache = RigidFlowBiasCache()

        def score(a, b):
            return predict_single_flow_scores(
                model, a, b, template_points, template_normals, shift, mask, device,
                cache=cache,
            )[0]

        last_update = 0.0

        def scoring_progress(i, count):
            nonlocal last_update
            visualizer._handle_events()
            now = time.perf_counter()
            if now - last_update < 0.15 and i < count:
                return
            last_update = now
            draw_text_panel(visualizer.surface, [f"Scoring model Flow {i}/{count} | Esc stop"], height=30)
            visualizer._present()

        plan = trajectory_controller.plan(
            path, score, previous_force_index, flow_step=args.flow_step,
            flow_angle=np.deg2rad(args.flow_angle_deg),
            reached=lambda q: coverage_for_pose(env, env.goal_pose, body_pose=q) >= env.success_threshold,
            on_score=None if args.headless else scoring_progress,
        )
        points = template_points - shift
        rotation = rotation_2d(source[2])
        count = len(plan.flow_scores)
        query = plan.flow_poses[1] if count else source
        first_scores = plan.flow_scores[0] if count else np.zeros(len(template_points))
        return HeatmapPrediction(
            current_pose=source, target_pose=query,
            current_points_world=points @ rotation.T + source[:2],
            future_points_world=points @ rotation_2d(query[2]).T + query[:2],
            normals_world=template_normals @ rotation.T,
            scores=first_scores, step_scores=plan.flow_scores,
            weights=np.ones(count), candidate_mask=mask, reachability_mask=trajectory_controller.eligible,
            selection_mask=trajectory_controller.eligible, planner_name=type(planner).__name__,
            planner_status=(
                f"{count} model Flows | {len(plan.path) - 1} controls ({args.flow_step:g} px / {args.flow_angle_deg:g} deg) | "
                f"{len(plan.strokes)} strokes | rollout tolerance {plan.tolerance:g} px | "
                f"execution tolerance {trajectory_controller.execution_tolerance:g} px"
            ),
            plan_seconds=time.perf_counter() - started,
            top_index=plan.strokes[0].index if plan.strokes else -1,
            window_length=count, flow_poses=plan.flow_poses, trajectory=plan,
        )

    def present(*, final: bool = False) -> None:
        # Compose the heatmap and summary before the video writer captures the scene.
        def overlay(surface):
            if final:
                coverage = float(coverage_for_pose(env, env.goal_pose))
                outcome = "Goal reached" if coverage >= env.success_threshold else "Stopped before goal"
                summary = f"Seed {args.seed} | {args.push_backend} | plans {window_index}"
                if trajectory_controller is not None:
                    summary += f" | strokes {stroke_count} | point changes {switch_count}"
                draw_text_panel(
                    surface,
                    [f"{outcome} | coverage {coverage:.2%} | goal {env.success_threshold:.0%}", summary],
                    height=48,
                )
            elif prediction is None and trajectory_controller is not None:
                draw_text_panel(
                    surface,
                    [f"Model Flow 17 px / 0.21 rad | control {args.flow_step:g} px / {args.flow_angle_deg:g} deg",
                     "P plan | E execute | R reset | Esc quit"],
                    height=48,
                )
            elif prediction is None:
                draw_help(surface)
            else:
                draw_heatmap(
                    surface,
                    prediction,
                    epoch,
                    float(coverage_for_pose(env, env.goal_pose)),
                    planner,
                    score_scale=args.score_scale,
                    draw_panel=not args.auto_replan,
                )
                if args.auto_replan:
                    draw_text_panel(
                        surface,
                        [f"Plan {window_index + 1} | {prediction.planner_status}",
                         f"Contact scores | first contact {prediction.top_index} | planning {prediction.plan_seconds:.2f} s"],
                        height=48,
                    )

        frames = 1
        if args.auto_replan and args.video is not None:
            frames = round(visualizer.fps * (2 if final else 1.5))
        visualizer.auto_present = False
        try:
            visualizer.capture("FlowContact", draw_overlay=overlay, video_frames=frames)
            visualizer._present()
        finally:
            visualizer.auto_present = True
        if not args.headless and frames > 1:
            # Keep the preview visible without advancing physics or adding frames.
            until = time.monotonic() + (frames - 1) / visualizer.fps
            while time.monotonic() < until:
                FeedbackVisualizer._handle_events(visualizer)
                visualizer.clock.tick(60)

    def execute_trajectory(plan: TrajectoryPlan) -> bool:
        nonlocal window_index, prediction, previous_force_index, saved, stroke_count, switch_count
        window_index += 1
        saved = False
        if not plan.strokes:
            print("trajectory stopped: no normal push makes progress inside tolerance")
            prediction = None
            return False
        for number, stroke in enumerate(plan.strokes):
            def capture(point):
                if args.headless and args.video is None:
                    return
                actual = trajectory_controller.state(env.current_pose())
                flow, control, error = plan.project(stroke.segment, actual)
                status = (
                    f"Model Flow {flow + 1}/{len(plan.flow_scores)} | control {control + 1}/{len(plan.path) - 1} | "
                    f"stroke {number + 1}/{len(plan.strokes)} | "
                    f"contact {stroke.index} | replans {window_index - 1} | path error {error:.1f} px"
                )

                def overlay(surface):
                    draw_stroke_paths(surface, plan, flow, control)
                    legend = "Orange = model target | purple = control target | cyan = planned pushes | red = contact | Space pause | Esc stop"
                    if pusher_trajectory:
                        stats = env.measurements
                        legend = (
                            f"Max anchor error {stats.max_contact_error_pixels:.2g} px | "
                            f"max impulse angle error {stats.max_impulse_angle_degrees:.2g} deg | "
                            "red arrow = measured impulse | Space pause | Esc stop"
                        )
                        if env.last_impulse is not None and env.last_impulse.length > 1e-8:
                            direction = env.last_impulse.normalized()
                            tip = env.body_point + direction * 29
                            base = tip - direction * 9
                            side = direction.perpendicular() * 4
                            red = (220, 35, 35)
                            pygame.draw.line(surface, red, pixel(env.body_point), pixel(tip), 3)
                            pygame.draw.polygon(surface, red, [pixel(tip), pixel(base + side), pixel(base - side)])
                    draw_text_panel(
                        surface,
                        [status, legend],
                        height=68,
                    )
                    # Show the two sampling rates even during pure rotation.
                    spacing = (surface.get_width() - 24) / (len(plan.path) - 1)
                    x = lambda k: 12 + round(k * spacing)
                    pygame.draw.line(surface, (210, 214, 218), (12, 52), (x(len(plan.path) - 1), 52), 4)
                    pygame.draw.line(surface, (0, 147, 165), (12, 52), (x(control), 52), 4)
                    for k in plan.control_offsets:
                        pygame.draw.line(surface, (220, 117, 13), (x(k), 46), (x(k), 58), 2)
                    pygame.draw.circle(surface, (147, 61, 193), (x(control + 1), 52), 6)

                visualizer.capture(
                    status,
                    planned_contact=point, planned_contact_local=template_points[stroke.index] - shift,
                    draw_overlay=overlay,
                )

            def capture_move(phase):
                if args.headless and args.video is None:
                    return
                status = f"Pusher {phase} | next contact {stroke.index} | stroke {number + 1}/{len(plan.strokes)}"
                visualizer.capture(status, draw_overlay=lambda surface: draw_text_panel(surface, [status], height=32))

            result = trajectory_controller.execute(
                env, plan, number, args.adaptive_max_flow_steps, on_step=capture, on_move=capture_move,
            )
            changed = previous_force_index is not None and not np.array_equal(
                template_points[previous_force_index], template_points[stroke.index]
            )
            if result["steps"]:
                previous_force_index = stroke.index
                stroke_count += 1
                switch_count += int(changed)
            coverage = float(coverage_for_pose(env, env.goal_pose))
            print(json.dumps(dict(
                result, plan_index=window_index, stroke_index=number + 1,
                material_point_changed=changed and bool(result["steps"]), coverage=coverage,
            ), indent=2))
            if coverage >= env.success_threshold:
                break
            if result["status"] != "stroke_complete":
                if pusher_trajectory and result["steps"] == 0:
                    print(f"pusher stopped before applying pressure reason={result['status']}")
                    prediction = None
                    return False
                print(f"trajectory requests replan reason={result['status']}")
                break
        else:
            print("trajectory requests replan reason=plan_exhausted")
        print(f"trajectory plans={window_index} replans={window_index - 1} "
              f"strokes={stroke_count} point_changes={switch_count}")
        prediction = None
        return True

    def execute_adaptive_sequence() -> bool:
        """Lock the weighted winner until this window ends or needs replanning."""
        nonlocal prediction, active_contact, saved, window_index, previous_force_index
        if prediction is None:
            print("Press P first: E needs a predicted contact heatmap.")
            return False
        if prediction.trajectory is not None:
            return execute_trajectory(prediction.trajectory)
        if prediction.top_index < 0:
            print("adaptive action stopped: no reachable contact candidate")
            return False

        window_index += 1
        flow_index = 1
        selected_index = int(prediction.top_index)
        if args.push_backend != "force":
            old_dynamics = (env.control_hz, env.k_p, env.k_v)
            env.control_hz, env.k_p, env.k_v = 10.0, 100.0, 20.0

        def capture_push(phase: str, point: np.ndarray, path: np.ndarray | None = None) -> None:
            check_rgb_runtime()
            if visualizer.surface is None:
                return
            visualizer.capture(
                f"adaptive {phase} flow={flow_index} index={selected_index}",
                short_target=None,
                planned_contact=point,
                planned_contact_local=template_points[selected_index] - shift,
                transit_path=path,
                replan_index=window_index,
                flow_poses=(
                    None
                    if prediction is None
                    else prediction.flow_poses
                ),
            )

        def request_replan_after_contact_failure(status: str) -> bool:
            """Clear a failed contact and let the outer loop replan.

            A contact switch or loss is an execution outcome rather than a
            terminal run failure.  Before the next candidate is selected,
            pull the pusher away from the old anchor when possible.  This
            prevents the next transit planner from starting with the pusher
            still embedded in, or touching, the block.
            """

            nonlocal active_contact, prediction, saved
            print(
                f"adaptive window={window_index} requests replan "
                f"reason={status} flow={flow_index} index={selected_index}"
            )
            if args.push_backend != "force" and active_contact is not None:
                release_result = release_adaptive_contact(
                    env,
                    active_contact,
                    on_step=lambda phase, target: capture_push(phase, target),
                )
                print(json.dumps(release_result, indent=2, default=float))
                if not bool(release_result["released"]):
                    # Keep the replan request alive.  The next transit
                    # attempt will decide whether the current state is usable.
                    print(
                        "adaptive contact release was incomplete; "
                        "continuing with replan"
                    )
            active_contact = None
            prediction = None
            saved = False
            return True

        try:
            # Selection happens before release.  This preserves the old contact
            # while the next weighted window is being scored.
            if active_contact is None or active_contact.index != selected_index:
                if args.push_backend != "force" and active_contact is not None:
                    release_result = release_adaptive_contact(
                        env,
                        active_contact,
                        on_step=lambda phase, target: capture_push(phase, target),
                    )
                    active_contact = None
                    if not bool(release_result["released"]):
                        print(json.dumps(release_result, indent=2, default=float))
                        print(
                            "adaptive action stopped: old contact could not be released "
                            "before selecting the new contact"
                        )
                        prediction = None
                        saved = False
                        return False
                if args.push_backend == "force":
                    active_contact, acquisition = acquire_direct_force_contact(
                        env,
                        selected_index,
                        template_points,
                        template_normals,
                        shift,
                        mode=args.force_mode,
                    )
                else:
                    active_contact, acquisition = acquire_adaptive_contact(
                        env,
                        selected_index,
                        template_points,
                        template_normals,
                        shift,
                        contact_tolerance_pixels=args.contact_tolerance_pixels,
                        on_step=lambda phase, target, path: capture_push(phase, target, path),
                    )
                if active_contact is None:
                    print(json.dumps(acquisition, indent=2, default=float))
                    prediction = None
                    return False

            visualizer.font = pygame.font.Font(None, 24)
            expected_target_status = (
                "direct_force_target_reached"
                if args.push_backend == "force"
                else "adaptive_flow_target_reached"
            )
            for flow_index, next_target in enumerate(prediction.flow_poses[1:], start=1):
                if flow_index == 1:
                    score_field = {
                        "weighted_score": float(prediction.scores[selected_index])
                    }
                else:
                    # The measured source may differ from the preceding waypoint.
                    # Only the score of the locked contact can authorize this push.
                    score_source = np.asarray(env.current_pose(), dtype=np.float32)
                    score_target = np.asarray(next_target, dtype=np.float32)
                    if rgb_pose_estimator is not None:
                        # A continuation score is a new Contact-model query.
                        # Refresh the latest RGB frame and re-anchor the same
                        # virtual displacement at the visually estimated pose.
                        latest_object, _latest_goal = latest_rgb_poses()
                        previous_virtual = np.asarray(
                            prediction.flow_poses[flow_index - 1],
                            dtype=np.float32,
                        )
                        score_source = np.asarray(latest_object, dtype=np.float32)
                        score_target = score_source.copy()
                        score_target[:2] += (
                            np.asarray(next_target, dtype=np.float32)[:2]
                            - previous_virtual[:2]
                        )
                        score_target[2] = score_source[2] + wrap_angle(
                            float(next_target[2] - previous_virtual[2])
                        )
                    next_scores, _, _ = predict_single_flow_scores(
                        model,
                        score_source,
                        score_target,
                        template_points,
                        template_normals,
                        shift,
                        prediction.candidate_mask,
                        device,
                    )
                    keep_score = float(next_scores[selected_index])
                    print(
                        f"adaptive continuation flow={flow_index} "
                        f"index={selected_index} score={keep_score:.4f} "
                        f"threshold={args.contact_keep_threshold:.4f}"
                    )
                    if not np.isfinite(keep_score) or keep_score <= args.contact_keep_threshold:
                        print(
                            f"adaptive window={window_index} requests replan "
                            f"reason=keep_score flow={flow_index} index={selected_index}"
                        )
                        break
                    score_field = {"score": keep_score}

                if args.push_backend == "force":
                    result = run_direct_force_flow_target(
                        env,
                        active_contact.tracker,
                        next_target,
                        config=force_config,
                        max_steps=args.adaptive_max_flow_steps,
                        min_steps=0,
                        on_step=lambda phase, point: capture_push(phase, point),
                    )
                    if flow_index == 1:
                        # Corners can have several indices with different normals
                        # at the same material point. Compare local positions.
                        score_field["previous_index"] = previous_force_index
                        score_field["material_point_changed"] = (
                            previous_force_index is not None
                            and not np.array_equal(
                                template_points[previous_force_index],
                                template_points[selected_index],
                            )
                        )
                        previous_force_index = selected_index
                    score_field.update(
                        force_path=result.get("force_path"),
                        target_distance_pixels=result.get("target_distance_pixels"),
                        actual_distance_pixels=result.get("distance_pixels"),
                        actual_time_seconds=result.get("time_seconds"),
                    )
                else:
                    result = run_adaptive_flow_target(
                        env,
                        active_contact,
                        next_target,
                        planner,
                        controller,
                        max_steps=args.adaptive_max_flow_steps,
                        min_steps=args.adaptive_min_flow_steps,
                        on_step=lambda phase, point: capture_push(phase, point),
                    )
                print(
                    json.dumps(
                        {
                            "status": str(result["status"]),
                            "index": selected_index,
                            "window_index": window_index,
                            "flow_index": flow_index,
                            **score_field,
                            "steps": int(result["steps"]),
                            "physics_substeps": int(result.get("physics_substeps", 0)),
                            "planned_substeps": int(result.get("planned_substeps", 0)),
                            "mpc_mode": str(result.get("mpc_mode", "")),
                            "target_pose": np.asarray(next_target).tolist(),
                            "translation_tolerance": float(
                                result.get("translation_tolerance", 0.0)
                            ),
                            "rotation_tolerance": float(
                                result.get("rotation_tolerance", 0.0)
                            ),
                            "contact_error": float(result.get("contact_error", 0.0)),
                            "contact_line_error": float(
                                result.get("contact_line_error", 0.0)
                            ),
                            "contact_radial_error": float(
                                result.get("contact_radial_error", 0.0)
                            ),
                            "contact_collision_count": int(
                                result.get("contact_collision_count", 0)
                            ),
                            "translation_error": float(
                                result.get("translation_error", 0.0)
                            ),
                            "rotation_error": float(
                                result.get("rotation_error", 0.0)
                            ),
                            "force_magnitude": float(
                                result.get("force_magnitude", 0.0)
                            ),
                            "current_point_speed": float(
                                result.get("current_point_speed", 0.0)
                            ),
                            "desired_point_speed": float(
                                result.get("desired_point_speed", 0.0)
                            ),
                            "stall_steps": int(result.get("stall_steps", 0)),
                            "prediction_status": str(
                                result.get("prediction_status", "")
                            ),
                            "predicted_steps": int(
                                result.get("predicted_steps", 0)
                            ),
                            "predicted_time_seconds": float(
                                result.get("predicted_time_seconds", 0.0)
                            ),
                            "predicted_distance_pixels": float(
                                result.get("predicted_distance_pixels", 0.0)
                            ),
                            "pose": np.asarray(result["pose"]).tolist(),
                        },
                        indent=2,
                    )
                )
                status = str(result["status"])
                if status == "fixed_contact_target_out_of_bounds":
                    print(f"adaptive action stopped: {status}")
                    active_contact = None
                    prediction = None
                    saved = False
                    return False
                if status != expected_target_status:
                    return request_replan_after_contact_failure(status)
            else:
                print(
                    f"adaptive window={window_index} complete "
                    f"flows={prediction.window_length} index={selected_index}"
                )
            prediction = None
            saved = False
            return True
        finally:
            if args.push_backend != "force":
                env.control_hz, env.k_p, env.k_v = old_dynamics
            visualizer.font = None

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
            "normal_contact_acquisition_failed",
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
                    distance_mode=args.normal_distance_mode,
                    fixed_push=args.normal_fixed_push,
                    min_push=args.normal_min_push,
                    max_push=args.normal_max_push,
                    overshoot=args.normal_overshoot,
                    contact_tolerance_pixels=args.contact_tolerance_pixels,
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
        if args.push_backend in {"normal", "force"}:
            execute_adaptive_sequence()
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
                        contact_tolerance_pixels=args.contact_tolerance_pixels,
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
                    "generator_contact_acquisition_failed",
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

            try:
                result = run_short_feedback_push(
                    env,
                    controller,
                    prediction.target_pose,
                    args.push_steps,
                    visualizer=visualizer,
                    replan_index=1,
                    contact_override=candidate,
                    normal_only=True,
                    contact_tolerance_pixels=args.contact_tolerance_pixels,
                )
                result["retreat_ok"] = True
                result["retreat_contacts"] = 0
                result["retreat_performed"] = False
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
            plan_label = "plan" if trajectory_controller is not None else "replan"
            for replan in range(1, max(1, args.max_replans) + 1):
                check_rgb_runtime()
                coverage = float(coverage_for_pose(env, env.goal_pose))
                if coverage >= env.success_threshold:
                    print(
                        f"success coverage={coverage:.3f} "
                        f"before {plan_label} {replan}"
                    )
                    break
                print(
                    f"{plan_label} {replan}/{args.max_replans} "
                    f"coverage={coverage:.3f}"
                )
                prediction = plan_feedback()
                print_prediction(prediction)
                present()
                if not execute_adaptive_sequence():
                    print("auto replan stopped: adaptive action failed")
                    break
                coverage = float(coverage_for_pose(env, env.goal_pose))
                if coverage >= float(env.success_threshold):
                    print(
                        f"success coverage={coverage:.3f} "
                        f"after {plan_label} {replan}"
                    )
                    break
            present(final=True)
            print(
                f"auto final coverage={float(coverage_for_pose(env, env.goal_pose)):.3f}"
            )
            if args.save_frame is not None:
                save_frame(visualizer.surface, args.save_frame)
            return

        if args.once or args.headless:
            print("BIT* planning...")
            prediction = plan_feedback()
            print_prediction(prediction)

        if args.push_on_start:
            if prediction is None:
                print("BIT* planning...")
                prediction = plan_feedback()
                print_prediction(prediction)
            execute_push()
            coverage = float(coverage_for_pose(env, env.goal_pose))
            if coverage >= float(env.success_threshold):
                print(f"success coverage={coverage:.3f} after initial push")
                present()
                if args.save_frame is not None:
                    save_frame(visualizer.surface, args.save_frame)
                return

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
                        active_contact = None
                        previous_force_index = None
                        stroke_count = switch_count = 0
                        window_index = 0
                        saved = False

            if not running:
                break

            if predict_requested:
                print("BIT* planning...")
                prediction = plan_feedback()
                print_prediction(prediction)
                saved = False

            if push_requested:
                execute_push()
                coverage = float(coverage_for_pose(env, env.goal_pose))
                if coverage >= float(env.success_threshold):
                    print(f"success coverage={coverage:.3f} after manual push")
                    present()
                    running = False
                    continue

            mouse_window = np.asarray(pygame.mouse.get_pos(), dtype=np.float32)
            scale = float(env.world_size) / float(visualizer.window_size)
            mouse = np.clip(
                mouse_window * scale,
                0.0,
                float(env.world_size),
            )
            if not pusher_trajectory:
                env.step(mouse)
            present()
            if args.save_frame is not None and prediction is not None and not saved:
                save_frame(visualizer.surface, args.save_frame)
                saved = True

            frame += 1
            if args.max_frames is not None and frame >= args.max_frames:
                running = False
    except VisualizationStopped:
        return
    finally:
        visualizer.close()
        env.close()


def main() -> None:
    args = parse_args()
    if not 0.0 <= args.contact_keep_threshold <= 1.0:
        raise SystemExit("--contact-keep-threshold must be in [0, 1]")
    if args.adaptive_policy == "trajectory" and (
        args.env != "feedback" or args.push_backend not in {"normal", "force"}
    ):
        raise SystemExit("--adaptive-policy trajectory requires feedback and the normal or force backend")
    if not np.isfinite(args.trajectory_tolerance_pixels) or args.trajectory_tolerance_pixels <= 0:
        raise SystemExit("--trajectory-tolerance-pixels must be positive and finite")
    if args.adaptive_max_flow_steps <= 0:
        raise SystemExit("--adaptive-max-flow-steps must be positive")
    if args.rgb_feedback_stride <= 0:
        raise SystemExit("--rgb-feedback-stride must be positive")
    if args.adaptive_min_flow_steps <= 0:
        raise SystemExit("--adaptive-min-flow-steps must be positive")
    if not np.isfinite(args.rgb_max_runtime_seconds) or args.rgb_max_runtime_seconds <= 0:
        raise SystemExit("--rgb-max-runtime-seconds must be positive and finite")
    if args.auto_replan and args.env != "feedback":
        raise SystemExit("--auto-replan requires --env feedback")
    if args.push_backend == "force" and args.env != "feedback":
        raise SystemExit("--push-backend force requires --env feedback")
    if args.video is not None and args.env != "feedback":
        raise SystemExit("--video is only supported with --env feedback")
    if args.headless and args.max_frames is None:
        args.max_frames = 1

    args.geometry_template = resolve_training_file(args.geometry_template)
    args.geometry_asset = resolve_training_file(args.geometry_asset)
    device = choose_device(args.device)
    model, _, epoch = load_model(args.checkpoint, device, args.geometry_asset)
    point_count = int(model.config.point_count)
    template_points, template_normals, shift = load_geometry_template(
        args.geometry_template,
        point_count,
    )
    reachability_mask = load_reachability_mask(
        args.reachability_candidates,
        template_points,
        template_normals,
        shift,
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
            reachability_mask,
            planner_points,
            device,
        )
        if args.video is not None:
            print(f"Video saved to {args.video}")
    else:
        run_gym_viewer(
            args,
            model,
            epoch,
            template_points,
            template_normals,
            shift,
            reachability_mask,
            planner_points,
            device,
        )


if __name__ == "__main__":
    main()
