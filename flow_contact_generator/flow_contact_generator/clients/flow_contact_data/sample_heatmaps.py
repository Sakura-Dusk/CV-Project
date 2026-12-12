"""Sample ten production training NPZs and render their measured contact labels."""
import argparse
import json
import os
from pathlib import Path

from demo import SCORE_CMAP, boundary_cells
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
import numpy as np


def cells_from_training(points, normals):
    # Intersect adjacent face lines at each change of outward normal.
    corners = np.flatnonzero((normals != np.roll(normals, 1, axis=0)).any(axis=1))
    outline = []
    for i in corners:
        face = [i - 1, i]
        n = normals[face]
        outline.append(np.linalg.solve(n, (n * points[face]).sum(axis=1)))
    return boundary_cells(np.asarray(outline), points, half_width=4.0)


def poster(path, cells, scenes, population, seed):
    fig, axes = plt.subplots(2, 5, figsize=(13, 7.35), facecolor="white")
    fig.subplots_adjust(top=.82, bottom=.09, left=.035, right=.975, hspace=.42, wspace=.22)
    norm = mpl.colors.Normalize(0, 1)
    fig.text(.04, .94, "Contact scores on the PushT boundary", fontsize=20, weight="bold", color="#182c37")
    fig.text(.04, .89, f"10 of {population:,} scenes   ·   random seed {seed}   ·   Logit T = 0.4, c = 0.9",
             fontsize=11, color="#445968")
    bar = fig.colorbar(mpl.cm.ScalarMappable(norm=norm, cmap=SCORE_CMAP),
                       cax=fig.add_axes([.77, .916, .2, .018]), orientation="horizontal",
                       ticks=[0, .25, .5, .75, 1])
    bar.ax.tick_params(labelsize=9, length=2)
    bar.outline.set_linewidth(.5)
    fig.text(.77, .948, "Contact score", fontsize=10, color="#445968")
    for ax, scene in zip(axes.flat, scenes):
        values = np.asarray(scene["scores"])
        ax.fill(*cells[:, 0].T, facecolor="#efeff2", edgecolor="none")
        ax.add_collection(PolyCollection(cells, array=values, cmap=SCORE_CMAP, norm=norm,
                                         edgecolors="none", antialiaseds=False))
        for contour in (cells[:, 0], cells[:, 3]):
            ax.plot(*np.vstack([contour, contour[:1]]).T, lw=.45, c="#45414b")
        ax.set(xlim=(-70, 70), ylim=(87, -48), aspect="equal")
        ax.axis("off")
        ax.set_title(scene["id"], fontsize=12, color="#203640", weight="bold", pad=6)
        ax.text(.5, -.025, f'{values.min():.4f} – {values.max():.4f}', ha="center", va="top",
                transform=ax.transAxes, fontsize=11, color="#3c4851")
    fig.text(.04, .024, "Each boundary contains 256 scored material points. Values below each shape give its minimum and maximum.", fontsize=10, color="#445968")
    fig.savefig(path, dpi=175)
    plt.close(fig)


def render(training, out, seed):
    files = sorted(training.glob("sample_*.npz"), key=lambda f: int(f.stem.split("_")[1]))
    chosen = sorted(np.random.default_rng(seed).choice(len(files), 10, replace=False))
    out.mkdir(parents=True, exist_ok=True)
    scenes = []
    for j in chosen:
        path = files[j]
        with np.load(path, allow_pickle=False) as z:
            if not scenes:
                points, normals = (z[k].astype(float) for k in ("points_local", "normals_local"))
                cells = cells_from_training(points, normals)
            np.testing.assert_array_equal(z["points_local"], points)
            np.testing.assert_array_equal(z["normals_local"], normals)
            scenes.append(dict(id=path.stem, path=os.path.relpath(path, out), scores=z["contact_score"].tolist(),
                               flow=z["flow_ref"].tolist()))
    palette = [mpl.colors.to_hex(mpl.colormaps[SCORE_CMAP](v)) for v in np.linspace(0, 1, 256)]
    data = dict(population=len(files), seed=seed, points=points.tolist(), cells=cells.tolist(),
                normals=normals.tolist(), scenes=scenes, palette=palette)
    template = Path(__file__).with_name("sample_heatmaps.html").read_text()
    (out / "demo.html").write_text(template.replace("__DATA__", json.dumps(data, separators=(",", ":"), allow_nan=False)))
    poster(out / "heatmaps.png", cells, scenes, len(files), seed)
    print(" ".join(s["id"] for s in scenes))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("training", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--seed", default=42, type=int)
    args = parser.parse_args()
    render(args.training, args.out, args.seed)
