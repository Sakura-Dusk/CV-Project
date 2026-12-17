"""Collect single-step BIT* flow and measured per-point PushT coverage."""
import argparse
from contextlib import closing
from importlib.metadata import version
from pathlib import Path
import socket
import subprocess
import sys
import tempfile

import numpy as np
from gym_pusht.envs.pusht import PushTEnv
from scores import SCORE_CONFIGS, score_transform
from shapely.geometry import Point

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "clients/contact_peers")]
from yuan_rollout import BitstarReference, NoBitstarPath, POLY, RADIUS, VERTICES, rotation, sha, transform, wrap, write_json

N = 256
GAP = 2.
STROKE = 56.  # Inward travel from first geometrically tangent tip pose.
CONTROL_STEPS = 10
CENTROID = np.array(POLY.centroid.coords[0])
# Distance between the two global planner centers. The last band reaches
# every feasible separation on the 512-unit table.
DISTANCE_BANDS = {"near": (0., 64.), "medium": (64., 192.), "far": (192., 300.), "across": (300., None)}
DISTANCE_CYCLE = ("across", "near", "far", "medium", "across", "far")
YAW_BANDS_DEG = ((90., 180.), (0., 10.), (10., 90.))
PINNED_SHA = "7d99178b47f10374a1db943af407b859faa4084ec2fd9c1ada55972f06536cb7"
DEFAULT_PLAN = Path("/NAS2020/Datasets/DMGroup/bojuzhang/pusht_contact_peers/assets/plan")


def probe_geometry():
    edges = np.roll(VERTICES, -1, axis=0) - VERTICES
    lengths = np.linalg.norm(edges, axis=1)
    arcs = (np.arange(N) + .5) * lengths.sum() / N
    ends = np.cumsum(lengths)
    face = np.searchsorted(ends, arcs)
    u = edges[face] / lengths[face, None]
    points = VERTICES[face] + u * (arcs - (ends - lengths)[face])[:, None]
    normals = np.column_stack((u[:, 1], -u[:, 0]))
    # On a T, clearance is nondecreasing on each outward face-normal ray.
    # Near a reentrant corner the first accessible tangent can be on the other arm.
    offsets = np.full(N, RADIUS)
    for i, (p, n) in enumerate(zip(points, normals)):
        if POLY.distance(Point(p + RADIUS * n)) >= RADIUS - 1e-9:
            continue
        low, high = RADIUS, 256.
        for _ in range(44):
            mid = (low + high) / 2
            if POLY.distance(Point(p + mid * n)) < RADIUS:
                low = mid
            else:
                high = mid
        offsets[i] = high
    ready = points + (offsets + GAP)[:, None] * normals
    end = ready - (GAP + STROKE) * normals
    return points, normals, ready, end, offsets


def scene_fits(start, goal, ready, end):
    # Wall centerlines 5/506 with radius 2. The whole line segment is in the
    # convex allowed rectangle if both tip-center endpoints fit.
    tips = transform(np.vstack((ready, end)), start)
    blocks = np.vstack([transform(VERTICES, p) for p in (start, goal)])
    return np.all((tips > 7 + RADIUS) & (tips < 504 - RADIUS)) and np.all((blocks > 7) & (blocks < 504))


def sample_scene(i, seed, planner, ready, end):
    """Sample feasible global pose pairs, then ask BIT* for its first local reference."""
    rng = np.random.default_rng([seed, i])
    block, slot = divmod(i, len(DISTANCE_CYCLE))
    band = DISTANCE_CYCLE[slot]
    low, high = DISTANCE_BANDS[band]
    yaw_lo, yaw_hi = YAW_BANDS_DEG[(slot + block) % len(YAW_BANDS_DEG)]
    turn = 1 if (slot + block) % 2 == 0 else -1
    plan_failures = 0
    for _ in range(20000):
        # Propose both centers over the whole table. Only the initial pose
        # needs room for the contact sweep. The final pose needs room for the T.
        current_xy, final_xy = rng.uniform(7., 504., size=(2, 2))
        distance = np.linalg.norm(final_xy - current_xy)
        if distance < low or (high is not None and distance >= high):
            continue
        a = rng.uniform(-np.pi, np.pi)
        b = wrap(a + turn * np.deg2rad(rng.uniform(yaw_lo, yaw_hi)))
        start = np.r_[current_xy - planner.center @ rotation(a).T, a]
        goal = np.r_[final_xy - planner.center @ rotation(b).T, b]
        if not scene_fits(start, goal, ready, end):
            continue
        try:
            path, subgoal = planner.short_goal(start, goal)
        except (NoBitstarPath, subprocess.TimeoutExpired):
            plan_failures += 1
            if plan_failures >= 12:
                raise RuntimeError(f"BIT* could not solve 12 feasible pose pairs in distance band {band}")
            continue
        return start, goal, path, subgoal, band, plan_failures
    raise RuntimeError(f"No feasible global pose pair for sample {i} in distance band {band}")


def measure_point(env, start, subgoal, ready, end, aim, seed):
    # Neutral reset is collision-free even during Gym's legacy single warm-up step.
    env.reset(seed=seed, options={"reset_to_state": [60., 60., 256., 256., 0.]})
    env.goal_pose = subgoal.copy()
    env.block.angle = start[2]
    env.block.position = tuple(start[:2])
    env.agent.position = tuple(ready)
    for body in (env.agent, env.block):
        body.velocity = (0., 0.)
        body.angular_velocity = 0.
        env.space.reindex_shapes_for_body(body)
    block_pose, tip_xy, coverage = [], [], []
    first_hit_xy = np.full(2, np.nan)
    first_hit_k = -1
    contacts_this_step = []
    hit_steps = []
    def hit(arbiter, space, data):
        env._handle_collision(arbiter, space, data)
        a, b = [s.body for s in arbiter.shapes]
        if {a, b} == {env.block, env.agent}:
            for pair in arbiter.contact_point_set.points:
                contacts_this_step.append(tuple(pair.point_a if a == env.block else pair.point_b))

    def record():
        block_pose.append((*env.block.position, env.block.angle))
        tip_xy.append(tuple(env.agent.position))
        coverage.append(env._get_coverage())
        hit_steps.append(bool(contacts_this_step))

    env.collision_handeler.post_solve = hit
    # Observe every completed physical substep, keeping Gym's own PD loop,
    # timestep, contact solver, and control-step action intact.
    step_physics = env.space.step
    def observed_step(dt):
        nonlocal first_hit_k, first_hit_xy
        contacts_this_step.clear()
        step_physics(dt)
        if contacts_this_step and first_hit_k == -1:
            first_hit_k = len(coverage)
            hits = np.array(contacts_this_step)
            first_hit_xy = hits[np.linalg.norm(hits - aim, axis=1).argmin()]
        record()

    record()
    env.space.step = observed_step
    try:
        for _ in range(CONTROL_STEPS):
            _, _, _, _, info = env.step(end)
            if abs(info["coverage"] - coverage[-1]) > 1e-10:
                raise RuntimeError("Gym control-step and recorded coverage disagree")
    finally:
        del env.space.step
    return dict(block_pose=block_pose, tip_xy=tip_xy, coverage=coverage,
                contact=hit_steps, first_hit_k=first_hit_k, first_hit_xy=first_hit_xy)


def collect_scene(folder, env, planner_center, start, goal, path, subgoal, geometry, seed, score_configs=SCORE_CONFIGS):
    points, normals, ready, end, offsets = geometry
    ready_world, end_world, aim = [transform(x, start) for x in (ready, end, points)]
    rows = [measure_point(env, start, subgoal, a, b, c, seed) for a, b, c in zip(ready_world, end_world, aim)]
    trace = {key: np.asarray([row[key] for row in rows]) for key in rows[0]}
    coverage = trace["coverage"]
    expected_k = CONTROL_STEPS * int(1 / (env.dt * env.control_hz))
    if coverage.shape != (N, expected_k + 1) or not np.isfinite(coverage).all():
        raise ValueError("Missing physical substeps")
    if coverage.min() < -1e-10 or coverage.max() > 1 + 1e-10:
        raise ValueError("Invalid Gym coverage")
    np.testing.assert_allclose(trace["block_pose"][:, 0], np.tile(start, (N, 1)), rtol=0, atol=1e-9)
    np.testing.assert_allclose(coverage[:, 0], coverage[0, 0], rtol=0, atol=1e-12)
    travel = np.linalg.norm(trace["tip_xy"] - ready_world[:, None], axis=2)
    np.testing.assert_allclose(travel[:, -1], STROKE + GAP, atol=.2, rtol=0)
    best_k = coverage.argmax(axis=1)
    q = np.clip(coverage.max(axis=1), 0, 1)
    flow = (transform(points, subgoal) - aim) @ rotation(start[2])
    common = dict(points_local=(points - CENTROID).astype("f4"),
                  normals_local=normals.astype("f4"), flow_ref=flow.astype("f4"))
    for name, config in score_configs.items():
        scores = score_transform(q, config).astype("f4")
        np.savez_compressed(folder / f"{name}.npz", **common, contact_score=scores)
    np.savez_compressed(folder / "physics.npz", **trace, target_tip=end_world, aim_xy=aim,
                        tangent_offset=offsets, raw_q=q, peak_k=best_k, path=path, short_goal=subgoal,
                        start=start, final_goal=goal, vertices=VERTICES, centroid=CENTROID)
    tracking = np.linalg.norm(trace["first_hit_xy"] - aim, axis=1)
    gain = q - coverage[:, 0]
    improved = gain > .001
    # Compare truncation of the very same trace at fixed inward distances.
    prefix_q = {d: np.where(travel <= d + GAP, coverage, 0).max(axis=1) for d in (16, 32, 48)}
    late_gain = q - prefix_q[48]
    idx = int(q.argmax())
    current_xy, final_xy, short_xy = [transform(planner_center, pose) for pose in (start, goal, subgoal)]
    row = dict(id=folder.name, seed=seed, start=start.tolist(), final_goal=goal.tolist(),
               final_distance=float(np.linalg.norm(final_xy - current_xy)),
               step_distance=float(np.linalg.norm(short_xy - current_xy)),
               remaining_distance=float(np.linalg.norm(final_xy - short_xy)),
               final_yaw_delta=float(wrap(goal[2] - start[2])), step_yaw_delta=float(wrap(subgoal[2] - start[2])),
               path_nodes=len(path), short_goal=subgoal.tolist(), q0=float(coverage[0, 0]),
               best_id=idx, best_q=float(q[idx]), best_k=int(best_k[idx]), best_final=float(coverage[idx, -1]),
               improving_points=int(improved.sum()), points_hit=int((trace["first_hit_k"] >= 0).sum()),
               occluded_points=int((offsets > RADIUS + 1e-5).sum()), first_hit_over_2=int((tracking > 2).sum()),
               peak_exceeds_end_001=int((q - coverage[:, -1] > .01).sum()),
               prefix_best_q={str(d): float(values.max()) for d, values in prefix_q.items()},
               gain_after_48_over_001=int((late_gain > .01).sum()),
               max_gain_after_48=float(late_gain.max()), tip_travel=float(travel[:, -1].mean()))
    return row


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True, type=Path, help="New output directory")
    p.add_argument("--plan-bin", type=Path, default=DEFAULT_PLAN)
    p.add_argument("--seed", type=int, default=41)
    p.add_argument("--samples", type=int, help="Number of stratified pose pairs (default 6)")
    p.add_argument("--start", nargs=3, type=float, metavar=("X", "Y", "RAD"), help="Gym block pose")
    p.add_argument("--goal", nargs=3, type=float, metavar=("X", "Y", "RAD"), help="Gym final goal pose")
    args = p.parse_args()
    if (args.start is None) != (args.goal is None) or (args.start is not None and args.samples is not None):
        p.error("use either --start with --goal, or --samples")
    count = 1 if args.start is not None else (6 if args.samples is None else args.samples)
    if count < 1 or args.seed < 0:
        p.error("samples must be positive and seed nonnegative")
    versions = {k: version(k) for k in ("gym-pusht", "pymunk", "gymnasium", "shapely", "numpy")}
    if versions["gym-pusht"] != "0.1.8" or versions["pymunk"] != "6.11.1":
        p.error("requires the pinned gym-pusht 0.1.8 / Pymunk 6.11.1 plant")
    digest = sha(args.plan_bin)
    if digest != PINNED_SHA:
        p.error("BIT* executable differs from the pinned gpu15 build")
    planner = BitstarReference(args.plan_bin.resolve())
    geometry = probe_geometry()
    args.out.mkdir(parents=True, exist_ok=False)
    rows = []
    with closing(PushTEnv(obs_type="state")) as env:
        for i in range(count):
            if args.start is not None:
                start, goal = np.array(args.start), np.array(args.goal)
                if not scene_fits(start, goal, *geometry[2:4]):
                    p.error("pose pair leaves insufficient wall clearance for the T or the complete 256-probe sweep")
                path, subgoal = planner.short_goal(start, goal)
                band, plan_failures = "given", 0
            else:
                start, goal, path, subgoal, band, plan_failures = sample_scene(i, args.seed, planner, *geometry[2:4])
            name = f"sample_{i:03d}"
            with tempfile.TemporaryDirectory(dir=args.out) as tmp:
                folder = Path(tmp) / name
                folder.mkdir()
                row = collect_scene(folder, env, planner.center, start, goal, path, subgoal, geometry, args.seed + i)
                row.update(distance_band=band, planner_rejections=plan_failures)
                folder.rename(args.out / name)
            rows.append(row)
            print(f"{name} final={row['final_distance']:.1f} first={row['step_distance']:.1f}: {row['points_hit']}/{N} hit, q0={row['q0']:.4f}, best={row['best_q']:.4f}", flush=True)
    write_json(args.out / "manifest.json", dict(samples=rows, versions=versions, seed=args.seed, host=socket.gethostname(),
               global_distance_bands=DISTANCE_BANDS, global_distance_cycle=DISTANCE_CYCLE,
               global_yaw_bands_deg=YAW_BANDS_DEG, reference="BIT* path[1] with baseline 17 / 0.21 clipping",
               coverage_target="short_goal", planner_sha256=digest, matches_deployed_binary=digest == PINNED_SHA,
               planner_source_commit="8cca82f059afc858b0a7f8732f4c0d860cfe117c",
               planner_center=planner.center.tolist(), geometric_centroid=CENTROID.tolist(),
               score_configs=SCORE_CONFIGS, point_count=N, tip_radius=RADIUS, gap=GAP, stroke=STROKE,
               control_steps=CONTROL_STEPS, control_hz=env.control_hz, physics_dt=env.dt))


if __name__ == "__main__":
    main()
