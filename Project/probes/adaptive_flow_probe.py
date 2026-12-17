"""Small Adaptive Flow feasibility study. Only training shapes, no model or dataset writes."""

import argparse
from dataclasses import replace
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from flow_contact_pushany_geometry import build_shape_asset, load_shape_asset
from pushany_bank import PrimitiveConfig
from pushany_env import PushAnyContactEnv

SHAPES = ("upper-T", "geo-c-shape", "geo-star")
RADII = (15, 10)
DATA = ROOT / "data/pushany/mixed-v1"
ORIGIN = np.array([256., 256., 0.])
K = 300
J = 20.
H = 10
CONTROL = PrimitiveConfig(push_distance=40., push_targets=60, hold_substeps=240)
PATH_TOL, END_TOL = 1.5, 1.


def distances(points, poses, refs):
    """RMS displacement of the same material points. Shapes [...,3] x [H+1,3]."""
    mean = points.mean(axis=0)
    variance = points.var(axis=0).sum()

    def transformed_mean(z):
        x, y, a = np.moveaxis(z, -1, 0)
        c, s = np.cos(a), np.sin(a)
        return x + mean[0]*c - mean[1]*s, y + mean[0]*s + mean[1]*c, a

    x, y, a = transformed_mean(poses)
    u, v, b = transformed_mean(refs)
    return np.sqrt((x[..., None]-u)**2 + (y[..., None]-v)**2
                   + 4*variance*np.sin((a[..., None]-b)/2)**2)


def frechet(d):
    """All prefix distances, batch dimension = contact. Includes initial states."""
    # For one reference row, scan the physical steps in order.
    f = np.empty_like(d)
    f[:, :, 0] = np.maximum.accumulate(d[:, :, 0], axis=1)
    for k in range(1, d.shape[2]):
        prev = f[:, :, k-1]
        row = f[:, :, k]
        row[:, 0] = np.maximum(prev[:, 0], d[:, 0, k])
        incoming = np.minimum(prev[:, 1:], prev[:, :-1])
        for t in range(1, row.shape[1]):
            row[:, t] = np.maximum(d[:, t, k], np.minimum(row[:, t-1], incoming[:, t-1]))
    return f


def errors(d, f, path_tol=PATH_TOL, end_tol=END_TOL):
    """[H, N] normalized errors, equivalent to score exp(-0.5*error**2)."""
    return np.maximum(f[:, 1:, 1:]/path_tol, d[:, 1:, 1:]/end_tol).min(axis=1).T


def recommend(error, allowed=None):
    if allowed is not None:
        error = np.where(allowed, error, np.inf)
    rows = np.flatnonzero(error.min(axis=1) <= 1)
    if not len(rows):
        return 0, None
    k = rows[-1]
    return int(k+1), int(error[k].argmin())


def ideal_bank(asset, points, normals):
    """Simulate the proposed local impulse teacher and check its analytic equivalent."""
    env = PushAnyContactEnv(asset, object_pose=(0., 0., 0.), tool_pose=ORIGIN)
    poses = np.zeros((len(points), K+1, 3))
    try:
        assert env.space.damping == 0
        for i, (point, normal) in enumerate(zip(points, normals)):
            env.reset(seed=0)
            env.space.remove(env.agent_shape, env.agent)
            for t in range(1, K+1):
                env.block.apply_impulse_at_local_point(tuple(-J*normal), tuple(point))
                env.space.step(env.dt)
                poses[i, t] = env.current_pose()
            env.space.add(env.agent, env.agent_shape)
    finally:
        env.close()
    jx, jy = (-J*normals).T
    da = (points[:, 0]*jy - points[:, 1]*jx)*env.dt/asset.moment
    angles = da[:, None]*np.arange(K)
    delta = (jx + 1j*jy)[:, None]*np.exp(1j*angles)*env.dt/asset.mass
    expected = np.stack([delta.real.cumsum(1), delta.imag.cumsum(1), angles+da[:, None]], -1)
    err = np.abs(poses[:, 1:] - expected).max()
    assert err < 1e-8
    return poses, float(err)


def roll_tool(asset, index, stop=None):
    """Same normal PD ramp as collect_candidate. Optionally freeze at a causal trigger."""
    cfg = CONTROL
    p = asset.boundary_points_local[2*index]
    n = asset.boundary_normals_local[2*index]
    pre = ORIGIN[:2]+asset.boundary_precontact_centers[2*index]
    env = PushAnyContactEnv(asset, object_pose=ORIGIN, tool_pose=(*pre, 0.))
    try:
        env.reset(seed=0)
        for t in range(cfg.approach_max_substeps):
            cycle = t//cfg.target_substeps+1
            env._step_substep(pre-n*cfg.approach_speed*env.dt*cfg.target_substeps*cycle)
            if env.contact_events:
                break
        # All three polygons have flat faces. Never silently drop an unsuccessful rollout.
        if len(env.contact_events) != 1:
            raise RuntimeError(f"Initial contact count {len(env.contact_events)} at {index}")
        x = env.block.world_to_local(tuple(env.contact_events[0].object_point))
        if np.linalg.norm(x-p) > cfg.contact_tolerance:
            raise RuntimeError(f"First contact mismatch at {index}")
        init = env.current_pose()-ORIGIN
        np.testing.assert_allclose(init, 0., atol=1e-8)
        poses = [init]
        center = np.array(env.agent.position)
        for t in range(1, cfg.target_substeps*cfg.push_targets+1):
            step = (t-1)//cfg.target_substeps+1
            env._step_substep(center-n*(step/cfg.push_targets)*cfg.push_distance)
            poses.append(env.current_pose()-ORIGIN)
            if t == stop:
                # Immediate kinematic stop, then let the block and contacts settle.
                env.agent.velocity = (0., 0.)
                for _ in range(20):
                    env.space.step(env.dt)
                    poses.append(env.current_pose()-ORIGIN)
                break
        if min(e.distance for e in env.contact_events) < -cfg.max_penetration:
            raise RuntimeError(f"Excess penetration at {index}")
        if not np.isfinite(poses).all():
            raise RuntimeError(f"Non-finite trajectory at {index}")
        return np.asarray(poses)
    finally:
        env.close()


def get_asset(name, radius=15):
    a = load_shape_asset(DATA/"assets"/name)
    if radius != a.config.pusher_radius:
        b = build_shape_asset(a.source_rings[0], a.source_rings[1:],
                              config=replace(a.config, pusher_radius=float(radius)))
        np.testing.assert_array_equal(a.boundary_points_local, b.boundary_points_local)
        np.testing.assert_array_equal(a.boundary_normals_local, b.boundary_normals_local)
        a = b
    return a


def generate_banks(output):
    for name in SHAPES:
        with np.load(DATA/"datasets"/name/"training.npz") as archive:
            assert set(archive["split"]) == {"train"}
        a = get_asset(name)
        points, normals = a.boundary_points_local[::2], a.boundary_normals_local[::2]
        assert points.shape == (256, 2)
        ideal, diff = ideal_bank(a, points, normals)
        np.savez(output/f"{name}-ideal.npz", ideal=ideal, points=points, normals=normals, diff=diff)
        print(name, "ideal checked", diff, flush=True)
        for radius in RADII:
            tool = a if radius == 15 else get_asset(name, radius)
            ids = np.flatnonzero(tool.boundary_geom_valid_mask[::2])
            real = np.stack([roll_tool(tool, i) for i in ids])
            np.savez(output/f"{name}-r{radius}.npz", ids=ids, real=real)
            print(name, "radius", radius, real.shape, flush=True)


def references(asset, points, ideal):
    """22 free-space BIT* calls and 12 paired trajectory controls."""
    from pusht_adapter import BITStar2DPlanner

    planner = BITStar2DPlanner(asset.boundary_points_local,
                               ROOT/"third_party/Receding-Horizon-Pushing",
                               include_walls=False, max_batches=10, samples_per_batch=40)
    rng = np.random.default_rng(20261215)
    # A fixed 16 px material RMS endpoint for all planner goals, including pure rotation.
    rms_radius = np.sqrt(np.mean((points**2).sum(axis=1)))
    goals = []
    for angle in np.arange(8)*np.pi/4:
        goals.append(("translation", [np.cos(angle), np.sin(angle), 0.]))
    for angle in rng.uniform(-np.pi, np.pi, 12):
        goals.append(("coupled", [np.cos(angle), np.sin(angle),
                                  rng.choice([-1, 1])*rng.uniform(.25, 1.25)/rms_radius]))
    goals.extend(("rotation", [0., 0., sign/rms_radius]) for sign in (-1., 1.))
    for kind, direction in goals:
        lo, hi = 0., 32.
        for _ in range(40):
            mid = (lo+hi)/2
            err = distances(points, np.asarray(direction)*mid, np.zeros((1, 3)))[0]
            if err > 16:
                hi = mid
            else:
                lo = mid
        goal = ORIGIN+mid*np.array(direction)
        path = planner._plan(ORIGIN, goal).astype(float)   # no fallback
        np.testing.assert_allclose(path, [ORIGIN, goal], atol=5e-5)
        yield kind, np.linspace(path[0], path[-1], H+1)-ORIGIN, None

    # Independent of the pusher mask. Perturb only the middle, keeping endpoints identical.
    for index in np.linspace(0, len(points), 12, endpoint=False, dtype=int):
        raw = ideal[index]
        delta = distances(points, raw[1], raw[:1])[0]
        times = np.rint(1.6*np.arange(H+1)/delta).astype(int)
        ref = raw[times]
        yield "anchor", ref, int(index)
        unit = raw[1, :2]/np.linalg.norm(raw[1, :2])
        bend = ref.copy()
        bend[5:10, :2] += np.array([2, 4, 6, 4, 2])[:, None]*[-unit[1], unit[0]]
        yield "bend", bend, int(index)


def evaluate_tool(asset, ids, trajectories, points, ref, ideal_error):
    # Policy selection reads only ideal scores and geometric reachability.
    eligible = ideal_error[:, ids]
    h, local = recommend(eligible)
    d = distances(points, trajectories, ref)
    f = frechet(d)
    actual = errors(d, f)
    short = errors(d[:, :91], f[:, :91])
    oracle, _ = recommend(actual)
    full_h, full_index = recommend(ideal_error)
    row = dict(h=h, contact=int(ids[local]) if h else None, oracle=oracle,
               blocked=bool(full_h and full_index not in ids), hit=False, hit90=False,
               stop_ok=False, stop=None, one_ok=False, top5_hit=False, random_hit=0.)
    if eligible[0].min() <= 1.:
        row["one_ok"] = bool(actual[0, eligible[0].argmin()] <= 1.)
    if not h:
        return row
    row["hit90"] = bool(short[h-1, local] <= 1.)
    row["random_hit"] = float(np.mean(actual[h-1] <= 1.))
    top5 = np.argsort(eligible[h-1], kind="stable")[:5]
    row["top5_hit"] = bool(np.any(actual[h-1, top5] <= 1.))
    # First passage uses only the observed prefix. Replay the action with the
    # kinematic pusher stopped at that instant; check the final pose after settling.
    meets = (f[local, 1:, h] <= PATH_TOL) & (d[local, 1:, h] <= END_TOL)
    if meets.any():
        t = int(np.flatnonzero(meets)[0]+1)
        held = roll_tool(asset, ids[local], stop=t)
        np.testing.assert_allclose(held[:t+1], trajectories[local, :t+1], atol=1e-8)
        held_d = distances(points, held[None], ref[:h+1])
        row.update(hit=True, stop=t, end_px=float(held_d[0, -1, -1]),
                   stop_ok=bool(held_d[0, -1, -1] <= END_TOL
                                and frechet(held_d)[0, -1, -1] <= PATH_TOL))
    return row


def evaluate(output):
    rows = []
    for name in SHAPES:
        with np.load(output/f"{name}-ideal.npz") as bank:
            points, ideal = bank["points"], bank["ideal"]
        tools = {}
        for r in RADII:
            with np.load(output/f"{name}-r{r}.npz") as bank:
                tools[r] = (get_asset(name, r), bank["ids"], bank["real"])
        for kind, ref, source in references(tools[15][0], points, ideal):
            d = distances(points, ideal, ref)
            f = frechet(d)
            err = errors(d, f)
            h, _ = recommend(err)
            if kind == "anchor":
                assert err[-1, source] <= 1.
            row = dict(shape=name, kind=kind, source=source, reference=ref.tolist(), h=h,
                       endpoint_only=int(recommend(d[:, 1:, 1:].min(1).T/END_TOL)[0]),
                       shorter_budget=recommend(errors(d[:, :91], f[:, :91]))[0],
                       sensitivity=[recommend(errors(d, f, 1.5*a, a))[0] for a in (.75, 1., 1.25)],
                       positives=(err <= 1).sum(axis=1).tolist())
            if source is None:
                row["spacing"] = spacing_probe(points, ideal, ref)
            for r, (asset, ids, real) in tools.items():
                row[str(r)] = evaluate_tool(asset, ids, real, points, ref, err)
            rows.append(row)
        print("scored", name, flush=True)
        (output/"paths.json").write_text(json.dumps(rows, indent=2, allow_nan=False)+"\n")
    return rows


def spacing_probe(points, ideal, ref):
    """Same continuous BIT* segment, same endpoints, different reference spacing."""
    dense = np.linspace(ref[0], ref[-1], 21)
    d = distances(points, ideal, dense)
    dense_error = errors(d, frechet(d))
    result = {}
    for stride in (4, 2, 1):
        sample = d[:, :, ::stride]
        error = errors(sample, frechet(sample)) if stride > 1 else dense_error
        h = recommend(error)[0]
        # Keep the same set of stopping waypoints. Only densify the path metric.
        fine_h = recommend(dense_error[stride-1::stride])[0]
        result[str(20//stride)] = [h, fine_h]
    return result


def summarize(output, rows):
    def totals(group):
        metrics = {"paths": len(group), "h_ideal": sum(q["h"] for q in group),
                   "h_histogram": np.bincount([q["h"] for q in group], minlength=11).tolist(),
                   "endpoint_only_histogram": np.bincount([q["endpoint_only"] for q in group],
                                                          minlength=11).tolist(),
                   "h_total_tolerance_sweep": np.sum([q["sensitivity"] for q in group], axis=0).tolist(),
                   "h_changed_K90": sum(q["shorter_budget"] != q["h"] for q in group),
                   "n_positive_by_step": np.sum([q["positives"] for q in group], axis=0).tolist()}
        for radius in RADII:
            items = [q[str(radius)] for q in group]
            table = {key: sum(x[key] for x in items)
                     for key in ["h", "blocked", "oracle", "hit90", "hit", "stop_ok", "one_ok", "top5_hit"]}
            table.update(proposed=sum(x["h"] > 0 for x in items),
                         available=sum(x["oracle"] > 0 for x in items),
                         abstain_feasible=sum(x["h"] == 0 < x["oracle"] for x in items),
                         too_long=sum(x["h"] > x["oracle"] for x in items),
                         too_short=sum(x["h"] < x["oracle"] for x in items),
                         multistep=sum(x["h"] > 1 for x in items),
                         multistep_success=sum(x["h"] > 1 and x["stop_ok"] for x in items),
                         executed_steps=sum(x["h"] for x in items if x["stop_ok"]),
                         random_expected_hits=round(sum(x["random_hit"] for x in items), 4))
            metrics[str(radius)] = table
        return metrics

    bit = [q for q in rows if q["source"] is None]
    output_data = dict(bitstar=totals(bit))
    for shape in SHAPES:
        output_data[shape] = totals([q for q in bit if q["shape"] == shape])
        with np.load(output/f"{shape}-ideal.npz") as bank:
            output_data[shape]["max_analytic_error"] = float(bank["diff"])
        for radius in RADII:
            with np.load(output/f"{shape}-r{radius}.npz") as bank:
                output_data[shape][str(radius)]["eligible"] = len(bank["ids"])
    for kind in ("translation", "rotation", "coupled", "anchor", "bend"):
        output_data[kind] = totals([q for q in rows if q["kind"] == kind])
    output_data["spacing"] = {}
    for count in (5, 10, 20):
        horizon = np.array([q["spacing"][str(count)] for q in bit])
        output_data["spacing"][count] = dict(
            raw_available=int((horizon[:, 0] > 0).sum()), raw_full=int((horizon[:, 0] == count).sum()),
            dense_available=int((horizon[:, 1] > 0).sum()), dense_full=int((horizon[:, 1] == count).sum()),
            h_changed=int((horizon[:, 0] != horizon[:, 1]).sum()))
    (output/"summary.json").write_text(json.dumps(output_data, indent=2, allow_nan=False)+"\n")
    return output_data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT/"runs/adaptive-flow-pilot-v1")
    output = parser.parse_args().output
    output.mkdir(parents=True, exist_ok=False)
    generate_banks(output)
    summary = summarize(output, evaluate(output))
    print(json.dumps({k: summary[k] for k in ("bitstar", "spacing")}, indent=2))


if __name__ == "__main__":
    main()
