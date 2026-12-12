"""Verify saved samples against the recorded rigid motions and build an offline demo."""
import argparse
import base64
import csv
import json
from pathlib import Path
import zipfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection, PolyCollection
from matplotlib.colors import Normalize, TwoSlopeNorm
import numpy as np

from scores import uniformity


def xy_at(points, poses):
    a = poses[..., 2, None]
    x, y = points.T
    return np.stack((np.cos(a) * x - np.sin(a) * y, np.sin(a) * x + np.cos(a) * y), axis=-1) + poses[..., None, :2]


def check_first_step(physics, center):
    start, final, step = (physics[k] for k in ("start", "final_goal", "short_goal"))
    path = physics["path"]
    center = np.array(center)[None, :]
    centers = xy_at(center, np.stack((start, final, step, path[1])))[:, 0, :]
    origin, end, local, waypoint = centers
    direction = waypoint - origin
    distance = np.linalg.norm(direction)
    expected = origin + direction * (17 / distance) if distance > 17 else waypoint
    np.testing.assert_allclose(local, expected, rtol=0, atol=1e-8)
    def yaw(a, b):
        return (b[2] - a[2] + np.pi) % (2 * np.pi) - np.pi
    np.testing.assert_allclose(yaw(start, step), np.clip(yaw(start, path[1]), -.21, .21), atol=1e-9)
    np.testing.assert_allclose([yaw(start, path[0]), yaw(final, path[-1])], 0, atol=1e-7)
    return dict(final_distance=float(np.linalg.norm(end - origin)), step_distance=float(np.linalg.norm(local - origin)),
                remaining_distance=float(np.linalg.norm(end - local)), final_yaw_delta=float(yaw(start, final)),
                step_yaw_delta=float(yaw(start, step)))


def validate(folder, physics, configs, planner_center):
    import shapely

    pose, tip, cov = (physics[k] for k in ("block_pose", "tip_xy", "coverage"))
    n, frames = cov.shape
    assert (n, frames) == (256, 101) and pose.shape == (n, frames, 3) and tip.shape == (n, frames, 2)
    goal = physics["short_goal"]
    v = physics["vertices"]
    target = shapely.Polygon(xy_at(v, goal))
    objects = shapely.polygons(xy_at(v, pose))
    check = shapely.area(shapely.intersection(objects, target)) / target.area
    np.testing.assert_allclose(cov, check, rtol=0, atol=2e-10)
    q = physics["raw_q"]
    np.testing.assert_allclose(q, np.max(check, axis=1), rtol=0, atol=2e-10)
    np.testing.assert_array_equal(physics["peak_k"], cov.argmax(axis=1))
    contact = physics["contact"]
    np.testing.assert_array_equal(physics["first_hit_k"], np.where(contact.any(axis=1), contact.argmax(axis=1), -1))
    np.testing.assert_allclose(physics["path"][0, :2], physics["start"][:2], atol=1e-5)
    np.testing.assert_allclose(physics["path"][-1, :2], physics["final_goal"][:2], atol=1e-5)
    data = {}
    first_config = next(iter(configs))
    for name, cfg in configs.items():
        with np.load(folder / f"{name}.npz", allow_pickle=False) as z:
            assert set(z.files) == {"points_local", "normals_local", "flow_ref", "contact_score"}
            for key in z.files:
                assert z[key].dtype == np.float32 and z[key].shape == ((n,) if key == "contact_score" else (n, 2))
                assert np.isfinite(z[key]).all()
            s = z["contact_score"]
            assert np.all((s >= 0) & (s <= 1)) and np.all(np.diff(s[np.argsort(q)]) >= 0)
            if cfg["kind"] == "logit":
                # Equivalent formula expressed as odds, with explicit endpoints.
                inside = (q > 0) & (q < 1)
                expected = q.copy()
                c_odds = cfg["c"] / (1 - cfg["c"])
                odds = c_odds * ((q[inside] / (1 - q[inside])) / c_odds) ** (1 / cfg["T"])
                expected[inside] = odds / (1 + odds)
            else:
                expected = q ** cfg.get("gamma", 1)
            np.testing.assert_allclose(s, expected, atol=3.1e-8, rtol=0)
            data[name] = s
            if name == first_config:
                p, normals, flow = (z[k] for k in ("points_local", "normals_local", "flow_ref"))
            else:
                for key, val in (("points_local", p), ("normals_local", normals), ("flow_ref", flow)):
                    np.testing.assert_array_equal(z[key], val)
    centroid = np.array(shapely.Polygon(v).centroid.coords[0])
    outline = shapely.LineString(np.vstack((v, v[0])))
    sample_points = shapely.line_interpolate_point(outline, (np.arange(n) + .5) / n, normalized=True)
    np.testing.assert_allclose(p, shapely.get_coordinates(sample_points) - centroid, atol=4e-6, rtol=0)
    np.testing.assert_allclose(np.linalg.norm(normals, axis=1), 1, atol=1e-7)
    assert shapely.contains(shapely.Polygon(v), shapely.points(p + centroid - .01 * normals)).all()
    np.testing.assert_allclose(xy_at(p + centroid, physics["start"]), physics["aim_xy"], atol=5e-6, rtol=0)
    np.testing.assert_allclose(xy_at(p + centroid + flow, physics["start"]), xy_at(p + centroid, goal), atol=8e-6, rtol=0)
    np.testing.assert_allclose(physics["target_tip"] - tip[:, 0], -58 * (xy_at(normals, physics["start"]) - physics["start"][:2]), atol=1e-10)
    audit = check_first_step(physics, planner_center)
    final_shape = shapely.Polygon(xy_at(v, physics["final_goal"]))
    final_coverage = shapely.area(shapely.intersection(objects, final_shape)) / final_shape.area
    audit.update(peak_against_short_goal=float(check.max()), peak_against_final_goal=float(final_coverage.max()))
    return data, float(np.max(np.abs(cov - check))), audit


def encoded(a):
    return base64.b64encode(np.ascontiguousarray(a, dtype="<f4").tobytes()).decode("ascii")


SCORE_CMAP = "inferno"


def boundary_cells(outline, points, half_width=3.25):
    """Thicken each measured arc-length bin; adjacent cells share corner edges."""
    edges = np.roll(outline, -1, axis=0) - outline
    lengths = np.linalg.norm(edges, axis=1)
    normals = np.column_stack((edges[:, 1], -edges[:, 0])) / lengths[:, None]
    previous = np.roll(normals, 1, axis=0)
    offsets = half_width * (normals + previous) / (1 + (normals * previous).sum(axis=1)[:, None])
    arcs = np.r_[0, lengths.cumsum()]
    bins = np.linspace(0, arcs[-1], len(points) + 1)
    face = np.searchsorted(arcs[1:], (bins[:-1] + bins[1:]) / 2)
    fractions = (np.column_stack((bins[:-1], bins[1:])) - arcs[face, None]) / lengths[face, None]
    def bin_edges(contour):
        side = np.roll(contour, -1, axis=0) - contour
        return contour[face, None, :] + fractions[..., None] * side[face, None, :]
    cells = np.concatenate((bin_edges(outline + offsets), bin_edges(outline - offsets)[:, ::-1]), axis=1)
    np.testing.assert_allclose(cells.mean(axis=1), points, rtol=0, atol=5e-6)
    return cells


def distribution(values):
    stats = dict(zip(("min", "p10", "median", "p90", "max"),
                     np.quantile(values, [0, .10, .50, .90, 1]).tolist()))
    stats.update(mean=float(values.mean(dtype="f8")), fraction_ge_090=float((values >= .90).mean()),
                 p90_minus_median=stats["p90"] - stats["median"])
    stats.update(uniformity(np.sort(values)))
    return stats


def distribution_plot(out, pooled, configs):
    names = sorted(configs, key=lambda k: (pooled[k]["tv10"], pooled[k]["w2"]))
    counts = np.array([pooled[name]["bins"] for name in names])
    shares = counts / counts.sum(axis=1, keepdims=True)
    norm = TwoSlopeNorm(vmin=0, vcenter=.1, vmax=max(.2, shares.max()))
    fig, ax = plt.subplots(figsize=(12, 2.0 + .4 * len(names)))
    fig.subplots_adjust(left=.19, right=.86, top=1 - .92 / fig.get_figheight(), bottom=.6/fig.get_figheight())
    ax.imshow(shares, cmap="RdBu_r", norm=norm, aspect="auto")
    for i, name in enumerate(names):
        for j, v in enumerate(shares[i]):
            color = "white" if v < .035 or norm(v) > .82 else "#192937"
            ax.text(j, i, f"{v:.1%}", ha="center", va="center", color=color, fontsize=9)
        ax.text(1.02, i, f'{pooled[name]["tv10"]:.3f}      {pooled[name]["w2"]:.3f}',
                transform=ax.get_yaxis_transform(), va="center", fontsize=9)
    ax.text(1.02, 1.012, "TV10        W2", transform=ax.transAxes, fontsize=9)
    ax.set_yticks(np.arange(len(names)), [name.replace("logit_T", "T ").replace("_c", "   c ").replace("power_", "Power ") for name in names])
    ax.set_xticks(range(10), [f"{i/10:.1f}–{(i+1)/10:.1f}" for i in range(10)])
    ax.tick_params(length=0, pad=6)
    fig.suptitle("Score distribution across all measured points", x=.035, y=.97, ha="left", fontsize=17)
    fig.text(.035, 1 - .62/fig.get_figheight(), "Each bin targets 10%. Blue = under target, red = over target. Rows ordered by TV10, then W2.", fontsize=10)
    fig.savefig(out / "score_uniformity.png", dpi=150)
    plt.close(fig)


def heatmaps(out, samples, configs, planner_center, *, scene_scale):
    items = list(configs.items())
    groups = [items[i:i+7] for i in range(0, len(items), 7)]
    columns = len(groups[0]) + 1
    rows = len(samples) * len(groups)
    height = 1.98 * rows + 1.62
    fig = plt.figure(figsize=(2.08 * columns + 1.55, height), facecolor="white")
    grid = fig.add_gridspec(rows, columns, left=.074, right=.988, bottom=.43 / height,
                            top=1 - 1.16 / height, hspace=.30, wspace=.10)
    for r in range(rows):
        scene_idx = r % len(samples)
        row, cells, scores, vertices, path = samples[scene_idx]
        group = groups[r // len(samples)]
        ax = fig.add_subplot(grid[r, 0])
        centers = xy_at(np.array([planner_center]), path)[:, 0, :]
        ax.plot(*centers.T, color="#91649e", lw=1, ls="--")
        for key, color in (("start", "#657477"), ("final_goal", "#965eaa"), ("short_goal", "#25815c")):
            outline = xy_at(vertices, np.array(row[key]))
            ax.fill(*outline.T, facecolor=color + "30", edgecolor=color, linewidth=1.1)
        ax.set(xlim=(0, 512), ylim=(512, 0), aspect="equal", xticks=[], yticks=[])
        for spine in ax.spines.values():
            spine.set_edgecolor("#ced9d7")
        ax.text(-.09, .52, row["id"].split("_")[-1] + "\n" + f'{row["final_distance"]:.0f} units',
                transform=ax.transAxes, ha="right", va="center", fontsize=10, color="#293844")
        if scene_idx == 0:
            ax.set_title("World (512 × 512)", fontsize=10)
        for c, (key, cfg) in enumerate(group, start=1):
            ax = fig.add_subplot(grid[r, c])
            values = scores[key]
            lo, hi = float(values.min()), float(values.max())
            norm = Normalize(lo, hi) if scene_scale else Normalize(0, 1)
            if scene_scale and hi == lo:
                norm = Normalize(lo - .5, hi + .5)
            outer, inner = cells[:, 0], cells[:, 3]
            ax.fill(*outer.T, facecolor="#f2f1f4", edgecolor="none")
            ax.add_collection(PolyCollection(cells, array=values, cmap=SCORE_CMAP, norm=norm,
                                             edgecolors="none", antialiaseds=False))
            for contour in (outer, inner):
                ax.plot(*np.vstack((contour, contour[0])).T, color="#514958", lw=.38)
            ax.set(xlim=(-69, 69), ylim=(89, -50), aspect="equal")
            ax.axis("off")
            ax.text(.5, -.055, f"{lo:.3f} – {hi:.3f}", transform=ax.transAxes,
                    ha="center", va="top", fontsize=9, color="#423b43")
            if scene_idx == 0:
                label = {"identity": "Identity", "power": f"Power {cfg.get('gamma', '')}",
                         "logit": f"T {cfg.get('T', 0):.2f}  c {cfg.get('c', 0):.2f}"}[cfg["kind"]]
                ax.set_title(label, fontsize=10)
    title = "Contact scores  /  within-scene contrast" if scene_scale else "Contact scores  /  absolute scale"
    legend = ("Colors span each panel’s own minimum and maximum." if scene_scale else
              "All panels use the same 0–1 color scale.")
    fig.suptitle(title, x=.025, y=1 - .10 / height, ha="left", va="top", fontsize=17)
    fig.text(.025, 1 - .54 / height, legend + "  Values below each T are measured min–max scores.",
             ha="left", fontsize=10, color="#41555a")
    fig.text(.025, .09 / height, "World view: gray = start, purple = final goal / path, green = first-step target.",
             ha="left", fontsize=9, color="#41555a")
    cax = fig.add_axes([.80, 1 - .42 / height, .16, .12 / height])
    bar = fig.colorbar(matplotlib.cm.ScalarMappable(norm=Normalize(0, 1), cmap=SCORE_CMAP),
                       cax=cax, orientation="horizontal", ticks=[0, .5, 1])
    bar.set_ticklabels(["min", "mid", "max"] if scene_scale else ["0", "0.5", "1"])
    bar.ax.tick_params(labelsize=8, length=2)
    fig.savefig(out / ("heatmaps.png" if scene_scale else "heatmaps_absolute.png"), dpi=150)
    plt.close(fig)


def batch_heatmaps(out, plots, name, scene_scale):
    base = "heatmaps" if scene_scale else "heatmaps_absolute"
    for offset in range(0, len(plots), 100):
        group = plots[offset:offset + 100]
        cols = min(10, len(group))
        rows = (len(group) + cols - 1) // cols
        w, h = max(6, 1.30 * cols), 1.52 * rows + 1.0
        fig, axes = plt.subplots(rows, cols, figsize=(w, h), squeeze=False)
        fig.subplots_adjust(left=.012, right=.988, top=1-.85/h, bottom=.18/h, wspace=.04, hspace=.24)
        for ax in axes.flat:
            ax.axis("off")
        for ax, (row, cells, scores, _, _) in zip(axes.flat, group):
            values = scores[name]
            norm = Normalize(float(values.min()), float(values.max())) if scene_scale else Normalize(0, 1)
            ax.fill(*cells[:, 0].T, facecolor="#efedf1", edgecolor="none")
            ax.add_collection(PolyCollection(cells, array=values, cmap=SCORE_CMAP, norm=norm,
                                             edgecolors="none", antialiaseds=False))
            ax.set(xlim=(-67, 67), ylim=(87, -48), aspect="equal")
            ax.set_title(f'{row["id"][7:]}   {values.min():.2f} – {values.max():.2f}', fontsize=8, pad=1)
        title = "Within-scene contrast" if scene_scale else "Shared 0–1 scale"
        fig.suptitle(f"Contact scores   /   {title}", x=.02, y=1-.06/h, ha="left", fontsize=16)
        fig.text(.02, 1-.47/h, f"{name}     |     Scene ID and measured score range above each T", fontsize=9)
        cax = fig.add_axes([.77, 1-.29/h, .19, .10/h])
        bar = fig.colorbar(matplotlib.cm.ScalarMappable(norm=Normalize(0, 1), cmap=SCORE_CMAP),
                           cax=cax, orientation="horizontal", ticks=[0, .5, 1])
        bar.set_ticklabels(["min", "mid", "max"] if scene_scale else ["0", "0.5", "1"])
        bar.ax.tick_params(labelsize=8, length=2)
        suffix = "" if offset == 0 else f"_{offset:03d}"
        fig.savefig(out / f"{base}{suffix}.png", dpi=145)
        plt.close(fig)


def batch_pose_pairs(out, rows, vertices, planner_center):
    center = np.asarray(planner_center)[None, :]
    vertices = np.asarray(vertices)
    blue, orange = "#12608a", "#b64c10"
    poses = np.array([[row["start"], row["final_goal"]] for row in rows])
    centers = xy_at(center, poses)[:, :, 0, :]
    fig, axes = plt.subplots(1, 3, figsize=(11.7, 4.4), sharex=True, sharey=True, layout="constrained")
    fig.suptitle(f"Start and final goal positions   /   {len(rows)} scenes", x=.02, ha="left", weight="bold")
    axes[2].add_collection(LineCollection(centers, colors="#617180", linewidths=.65, alpha=.32))
    for idx, (title, color, marker) in enumerate((("Start", blue, "o"), ("Final goal", orange, "D"))):
        xy = centers[:, idx]
        axes[idx].scatter(*xy.T, marker=marker, s=24, alpha=.8, c=color, linewidths=.35, edgecolors="white")
        axes[idx].set_title(title, loc="left", color=color)
        axes[2].scatter(*xy.T, marker=marker, s=11, c=color, linewidths=.25, edgecolors="white")
    axes[2].set_title("Paired centers", loc="left")
    for ax in axes:
        ax.set(aspect="equal", xlim=(0, 512), ylim=(512, 0), xlabel="World x",
               xticks=[0, 128, 256, 384, 512], yticks=[0, 128, 256, 384, 512])
        ax.set_axisbelow(True)
        ax.grid(color="#dde3e8", lw=.65)
    axes[0].set_ylabel("World y")
    fig.savefig(out / "pose_positions.png", dpi=170)
    plt.close(fig)
    for offset in range(0, len(rows), 100):
        group = rows[offset:offset + 100]
        cols = min(10, len(group))
        nrows = (len(group) + cols - 1) // cols
        w, h = max(9, 1.5 * cols), 1.7 * nrows + 1.1
        fig, axes = plt.subplots(nrows, cols, figsize=(w, h), squeeze=False)
        fig.subplots_adjust(left=.025, right=.975, top=1-1.02/h, bottom=.22/h, wspace=.12, hspace=.26)
        fig.text(.025, 1-.10/h, "PushT    /    Start and final goal poses", va="top", fontsize=20, weight="bold")
        fig.text(.025, 1-.54/h, "Start   ●", color=blue, fontsize=12, weight="bold")
        fig.text(.132, 1-.54/h, "Final goal   ◆", color=orange, fontsize=12, weight="bold")
        fig.text(.285, 1-.54/h, "Same 512 × 512 table in every panel. Arrows join planner centers. Labels give scene ID and center distance.", fontsize=10)
        for ax, row in zip(axes.flat, group):
            poses = np.array([row["start"], row["final_goal"]])
            start, goal = xy_at(center, poses)[:, 0]
            distance = np.linalg.norm(goal - start)
            np.testing.assert_allclose(distance, row["final_distance"], rtol=0, atol=1e-8)
            start_poly, goal_poly = xy_at(vertices, poses)
            ax.fill(*start_poly.T, facecolor="#a7d4eb", edgecolor=blue, linewidth=.9)
            ax.fill(*goal_poly.T, facecolor="#f1aa6860", edgecolor=orange, linewidth=1.0)
            ax.annotate("", xy=goal, xytext=start,
                        arrowprops=dict(arrowstyle="-|>", color="#435363", lw=.85,
                                        mutation_scale=8, shrinkA=2, shrinkB=3))
            ax.plot(*start, "o", color=blue, ms=2.7)
            ax.plot(*goal, "D", color=orange, ms=2.7)
            ax.set(xlim=(0, 512), ylim=(512, 0), aspect="equal", xticks=[], yticks=[])
            for spine in ax.spines.values():
                spine.set_edgecolor("#bcc8cf")
                spine.set_linewidth(.7)
            ax.set_title(f'{row["id"].split("_")[-1]}   ·   {distance:.1f}', loc="left", fontsize=8.5, pad=3)
        for ax in list(axes.flat)[len(group):]:
            ax.set_visible(False)
        suffix = "" if offset == 0 else f"_{offset:03d}"
        fig.savefig(out / f"pose_pairs{suffix}.png", dpi=175)
        plt.close(fig)


def batch_distribution(out, plots, name, pooled, center):
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.1), constrained_layout=True)
    s = pooled[name]
    proportion = np.array(s["bins"]) / sum(s["bins"])
    ax = axes[0]
    ax.bar(np.arange(10)/10, proportion*100, align="edge", width=.094, color="#266b82")
    for i, v in enumerate(proportion):
        ax.text((i+.47)/10, v*100+.4, f"{100*v:.0f}", ha="center", fontsize=8)
    ax.axhline(10, ls="--", color="#8c4761", lw=1)
    ax.set(title="Contact score", xlabel="g(q)", ylabel="Points (%)", xlim=(0, 1), ylim=(0, proportion.max()*112))
    ax = axes[1]
    ax.hist([r["final_distance"] for r, *_ in plots], bins=np.arange(0, 651, 25), color="#527875")
    ax.set(title="Start to final goal", xlabel="Planner-center distance (Gym units)", ylabel="Scenes")
    ax = axes[2]
    for key, color, marker in (("start", "#407c89", "o"), ("final_goal", "#9d5585", "x")):
        xy = xy_at(np.array([center]), np.array([r[key] for r, *_ in plots]))[:, 0]
        ax.scatter(*xy.T, s=16, marker=marker, alpha=.65, label=key.replace("_", " "), color=color)
    ax.set(title="Random pose pairs", xlim=(0, 512), ylim=(512, 0), aspect="equal", xlabel="World x", ylabel="World y")
    ax.legend(loc="upper right", fontsize=8)
    fig.savefig(out / "score_uniformity.png", dpi=150)
    plt.close(fig)


def batch_stats(out, rows, name):
    keys = ("final_distance", "step_distance", "step_yaw_delta", "local_direction_deg",
            "raw_q_max", "score_min", "score_median", "score_max")
    result = {key: dict(zip(("min", "p10", "median", "p90", "max"),
                            np.quantile([r[key] for r in rows], [0, .1, .5, .9, 1]).tolist()))
              for key in keys}
    for key in ("pose_proposals", "planner_rejections", "points_hit", "baseline_peak_points",
                "occluded_points", "peak_exceeds_end_001", "score_ge_080", "score_ge_090"):
        result[key] = sum(r[key] for r in rows)
    result["scenes_at_step_length_cap"] = sum(abs(r["step_distance"] - 17) < 1e-7 for r in rows)
    result["scenes_at_step_yaw_cap"] = sum(abs(abs(r["step_yaw_delta"]) - .21) < 1e-7 for r in rows)
    result["scenes_with_score_ge_090"] = sum(r["score_ge_090"] > 0 for r in rows)
    result["distance_bins_0_64_192_300_inf"] = np.histogram([r["final_distance"] for r in rows],
                                                              [0, 64, 192, 300, np.inf])[0].tolist()
    result["local_direction_octants_from_minus180"] = np.histogram([r["local_direction_deg"] for r in rows],
                                                                   np.linspace(-180, 180, 9))[0].tolist()
    with (out / "scenes.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    with zipfile.ZipFile(out / "training.zip", "w") as z:
        for row in rows:
            scene = row["id"]
            z.write(out / scene / f"{name}.npz", arcname=f"{scene}.npz")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    out = parser.parse_args().data
    manifest = json.loads((out / "manifest.json").read_text())
    configs = manifest["score_configs"]
    cards, plots, errors, audits = [], [], [], {}
    single = len(configs) == 1
    shared_geometry = {}
    statistics = []
    for row in manifest["samples"]:
        path = out / row["id"]
        with np.load(path / "physics.npz", allow_pickle=False) as t, np.load(path / f"{next(iter(configs))}.npz") as fields:
            scores, error, audit = validate(path, t, configs, manifest["planner_center"])
            for key in ("final_distance", "step_distance", "remaining_distance", "final_yaw_delta", "step_yaw_delta"):
                if key in row:
                    np.testing.assert_allclose(row[key], audit[key], atol=1e-8, rtol=0)
            row = {**row, **audit}
            audits[row["id"]] = audit
            errors.append(error)
            pts = fields["points_local"]
            cells = boundary_cells(t["vertices"] - t["centroid"], pts)
            plots.append((row, cells, scores, t["vertices"], t["path"]))
            # Pack trace arrays to keep the standalone page small. The downloaded
            # physics.npz retains full double precision.
            frames = np.concatenate((t["block_pose"], t["tip_xy"], t["coverage"][..., None]), axis=2)
            hits = [xy.tolist() if k >= 0 else None for k, xy in zip(t["first_hit_k"], t["first_hit_xy"])]
            card = dict(row=row, points=pts.tolist(), cells=cells.tolist(),
                              distribution={key: distribution(val) for key, val in scores.items()}, normals=fields["normals_local"].tolist(),
                              flow=fields["flow_ref"].round(6).tolist(), K=frames.shape[1] - 1,
                              vertices=t["vertices"].tolist(), peak=t["peak_k"].tolist(), hit=hits,
                              first=t["first_hit_k"].tolist(), offset=t["tangent_offset"].tolist(),
                              path=t["path"].tolist(), scores={name: val.tolist() for name, val in scores.items()})
            if single:
                card["raw"] = t["raw_q"].tolist()
                start, step = t["start"], t["short_goal"]
                centers = xy_at(np.array([manifest["planner_center"]]), np.stack((start, step)))[:, 0]
                delta = centers[1] - centers[0]
                local_angle = (np.arctan2(delta[1], delta[0]) - start[2] + np.pi) % (2*np.pi) - np.pi
                values = scores[next(iter(configs))]
                summary_keys = ("id", "seed", "pose_proposals", "planner_rejections", "final_distance",
                                "step_distance", "step_yaw_delta", "path_nodes", "points_hit", "occluded_points",
                                "peak_exceeds_end_001", "best_id", "q0")
                statistics.append(dict({k: row[k] for k in summary_keys},
                                       local_direction_deg=float(np.rad2deg(local_angle)),
                                       raw_q_max=float(t["raw_q"].max()),
                                       baseline_peak_points=int((np.abs(t["raw_q"] - t["coverage"][:, 0]) <= 1e-8).sum()),
                                       score_min=float(values.min()), score_median=float(np.median(values)),
                                       score_max=float(values.max()), score_ge_080=int((values >= .80).sum()),
                                       score_ge_090=int((values >= .90).sum())))
                card["frame_file"] = f'{row["id"]}/replay.js'
                (path / "replay.js").write_text('document.currentScript.dataset.frames="' + encoded(frames) + '";\n')
                for key in ("points", "cells", "normals", "vertices", "offset"):
                    value = card.pop(key)
                    if key in shared_geometry and value != shared_geometry[key]:
                        raise ValueError(f"Unexpected geometry change in {row['id']}: {key}")
                    shared_geometry[key] = value
            else:
                card["frames"] = encoded(frames)
            cards.append(card)
    for scene_scale in (True, False):
        if single:
            batch_heatmaps(out, plots, next(iter(configs)), scene_scale)
        else:
            heatmaps(out, plots, configs, manifest["planner_center"], scene_scale=scene_scale)
    pooled = {name: distribution(np.concatenate([scores[name] for _, _, scores, _, _ in plots]))
              for name in configs}
    if single:
        batch_pose_pairs(out, manifest["samples"], shared_geometry["vertices"], manifest["planner_center"])
        batch_distribution(out, plots, next(iter(configs)), pooled, manifest["planner_center"])
    else:
        distribution_plot(out, pooled, configs)
    result = dict(samples=len(plots), training_files=len(plots) * len(configs),
                  distinct_pushes=len(plots) * 256, coverage_values=sum(256 * (c["K"] + 1) for c in cards),
                  max_abs_coverage_error=max(errors), first_step_checks=audits, score_distribution=pooled)
    if single:
        result["random_batch"] = batch_stats(out, statistics, next(iter(configs)))
    (out / "validation.json").write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    # Fixed palette for the interactive view and the exported comparison figure.
    palette = [matplotlib.colors.to_hex(matplotlib.colormaps[SCORE_CMAP](x)) for x in np.linspace(0, 1, 256)]
    study_path = out / "score_study.json"
    study = None
    if study_path.is_file():
        scan = json.loads(study_path.read_text())
        if scan.get("design") == "fixed parameter table" and set(scan["results"]) == set(configs):
            study = {"candidate_count": scan["candidate_count"]}
    content = json.dumps(dict(study=study, samples=cards, configs=configs, shared_geometry=shared_geometry, distribution=pooled, palette=palette, planner_center=manifest["planner_center"]), ensure_ascii=False,
                         separators=(",", ":"), allow_nan=False)
    template = Path(__file__).with_name("viewer.html").read_text()
    (out / "demo.html").write_text(template.replace("__PAYLOAD__", content))
    print(json.dumps({k: v for k, v in result.items() if k not in ("score_distribution", "first_step_checks")}))


if __name__ == "__main__":
    main()
