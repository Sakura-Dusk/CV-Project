"""Collect random feasible start/final poses with the final fixed contact label."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import closing
import fcntl
from importlib.metadata import version
import json
import multiprocessing
from pathlib import Path
import socket
import subprocess
import tempfile

import numpy as np
from collect import (BitstarReference, CENTROID, CONTROL_STEPS, DEFAULT_PLAN, GAP, N,
                     NoBitstarPath, PINNED_SHA, PushTEnv, RADIUS, STROKE, collect_scene,
                     probe_geometry, rotation, scene_fits, sha, write_json)
from scores import SCORE_CONFIGS

FINAL_SCORE = "logit_T0.40_c0.90"
CONFIGS = {FINAL_SCORE: SCORE_CONFIGS[FINAL_SCORE]}


def random_scene(i, seed, planner, ready, end):
    rng = np.random.default_rng([seed, i])
    plan_rejections = 0
    for proposals in range(1, 20001):
        centers = rng.uniform(7., 504., size=(2, 2))
        angles = rng.uniform(-np.pi, np.pi, size=2)
        start, goal = [np.r_[xy - planner.center @ rotation(a).T, a]
                       for xy, a in zip(centers, angles)]
        if not scene_fits(start, goal, ready, end):
            continue
        try:
            path, step = planner.short_goal(start, goal)
        except (NoBitstarPath, subprocess.TimeoutExpired):
            plan_rejections += 1
            if plan_rejections >= 12:
                raise RuntimeError(f"BIT* failed for 12 feasible pairs for sample {i}")
            continue
        return start, goal, path, step, proposals, plan_rejections
    raise RuntimeError(f"No admissible random pair for sample {i}")


def init_worker(plan_bin):
    global planner, geometry
    planner = BitstarReference(plan_bin)
    geometry = probe_geometry()


def run_scene(i, seed, out):
    name = f"sample_{i:03d}"
    start, goal, path, step, proposals, rejections = random_scene(i, seed, planner, *geometry[2:4])
    with tempfile.TemporaryDirectory(dir=out) as tmp, closing(PushTEnv(obs_type="state")) as env:
        folder = Path(tmp) / name
        folder.mkdir()
        row = collect_scene(folder, env, planner.center, start, goal, path, step, geometry,
                            seed + i, score_configs=CONFIGS)
        row.update(pose_proposals=proposals, planner_rejections=rejections)
        write_json(folder / "scene.json", row)
        folder.rename(out / name)
    return row


def atomic_json(path, value):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        temp = Path(f.name)
    write_json(temp, value)
    temp.replace(path)


def collect_batch(args):
    if sha(args.plan_bin) != PINNED_SHA:
        raise ValueError("Unexpected planner binary")
    planner_ref = BitstarReference(args.plan_bin)
    versions = {k: version(k) for k in ("gym-pusht", "pymunk", "gymnasium", "shapely", "numpy")}
    if (versions["gym-pusht"], versions["pymunk"]) != ("0.1.8", "6.11.1"):
        raise ValueError("Unexpected Gym/physics version")
    with closing(PushTEnv(obs_type="state")) as env:
        meta = dict(seed=args.seed, versions=versions, sampling="iid uniform planner centers on [7,504]^2 and yaw on [-pi,pi), reject wall-infeasible pairs and failed plans",
                    reference="BIT* path[1] with baseline 17 / 0.21 clipping", coverage_target="short_goal",
                    planner_sha256=PINNED_SHA, planner_center=planner_ref.center.tolist(),
                    geometric_centroid=CENTROID.tolist(), score_configs=CONFIGS, point_count=N,
                    tip_radius=RADIUS, gap=GAP, stroke=STROKE, control_steps=CONTROL_STEPS,
                    control_hz=env.control_hz, physics_dt=env.dt)
    runfile = args.out / "run.json"
    if runfile.exists():
        if json.loads(runfile.read_text()) != meta:
            raise ValueError("Existing run uses different sampling, environment or settings")
    else:
        if any(p.name != ".collector.lock" for p in args.out.iterdir()):
            raise ValueError("Refusing nonempty output directory without run metadata")
        atomic_json(runfile, meta)
    rows, missing = {}, []
    for i in range(args.samples):
        folder = args.out / f"sample_{i:03d}"
        if folder.exists():
            row = json.loads((folder / "scene.json").read_text())
            if (row["id"] != folder.name or row["seed"] != args.seed + i or
                    not all((folder / f).is_file() for f in ("physics.npz", f"{FINAL_SCORE}.npz"))):
                raise ValueError(f"Incomplete committed scene {folder}")
            rows[i] = row
        else:
            missing.append(i)
    existing = {p.name for p in args.out.glob("sample_*")}
    if existing - {f"sample_{i:03d}" for i in rows}:
        raise ValueError("Requested count is smaller than the existing batch")
    with ProcessPoolExecutor(max_workers=args.workers, initializer=init_worker,
                             initargs=(args.plan_bin.resolve(),), mp_context=multiprocessing.get_context("fork")) as pool:
        futures = {pool.submit(run_scene, i, args.seed, args.out): i for i in missing}
        for f in as_completed(futures):
            i = futures[f]
            rows[i] = f.result()
            row = rows[i]
            print(f'{len(rows)}/{args.samples} {row["id"]} distance={row["final_distance"]:.1f} '
                  f'hit={row["points_hit"]} best_q={row["best_q"]:.4f}', flush=True)
    atomic_json(args.out / "manifest.json", dict(meta, host=socket.gethostname(),
                                                samples=[rows[i] for i in range(args.samples)]))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--samples", type=int, default=100, help="Total scenes, including completed ones")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--seed", type=int, default=20261210)
    p.add_argument("--plan-bin", type=Path, default=DEFAULT_PLAN)
    args = p.parse_args()
    if min(args.samples, args.workers) < 1 or args.seed < 0:
        p.error("positive samples/workers and nonnegative seed required")
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / ".collector.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        collect_batch(args)


if __name__ == "__main__":
    main()
