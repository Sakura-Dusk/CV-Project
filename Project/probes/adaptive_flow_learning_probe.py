"""CPU sanity check: learn ideal prefix scores on two shapes, evaluate on the third."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from adaptive_flow_probe import (H, SHAPES, distances, errors, evaluate_tool, frechet,
                                 get_asset, recommend)


def features(points, normals, ref):
    # Construct the cumulative material Flow, then recover translation and
    # rotation from it. No access to physics, tool masks, or the response bank.
    c, s = np.cos(ref[:, 2]), np.sin(ref[:, 2])
    rotation = np.stack([c, s, -s, c], -1).reshape(-1, 2, 2)
    flow = points @ rotation + ref[:, None, :2] - points
    relative = points - points.mean(0)
    xy = flow + points
    centered = xy - xy.mean(1, keepdims=True)
    den = (relative**2).sum()
    cosine = (relative * centered).sum((1, 2)) / den
    sine = (relative[:, 0]*centered[:, :, 1] - relative[:, 1]*centered[:, :, 0]).sum(1) / den
    rot = np.stack([cosine, sine, -sine, cosine], -1).reshape(-1, 2, 2)
    move = (xy - points @ rot).mean(1)
    d = -normals
    tangent = np.stack([-d[:, 1], d[:, 0]], axis=1)
    arm = -(points*tangent).sum(1)
    # Orientation-invariant features in each candidate's local normal/tangent frame.
    fields = [move@d.T/8, move@tangent.T/8, sine[:, None]*5, arm/50,
              (points*d).sum(1)/50, (flow*d).sum(2)/8, (flow*tangent).sum(2)/8,
              np.full_like(arm, np.sqrt(den/len(points))/50)]
    return np.stack(np.broadcast_arrays(*fields), axis=-1).astype(np.float32)


def train_data(bank, seed):
    rng = np.random.default_rng(seed)
    pts, n, sim = bank["points"], bank["normals"], bank["ideal"]
    samples, labels = [], []
    u = np.linspace(0., 1., H+1)
    for j in range(96):
        if j % 2 == 0:
            # New motion directions and magnitudes, independent of evaluation goals.
            delta = rng.normal(size=3)
            delta[2] /= 45.
            delta *= rng.uniform(13, 19)/distances(pts, delta, np.zeros((1, 3)))[0]
            ref = u[:, None]*delta
        else:
            motion = sim[rng.integers(256)]
            last = rng.uniform(13, 19)/distances(pts, motion[1], motion[:1])[0]
            ref = motion[np.rint(u*last).astype(int)]
            ref += u[:, None]*rng.normal(size=3)*[.7, .7, .014]
        if j % 4 in (1, 2):
            ref[:, :2] += np.maximum(0, 1-np.abs(u-.7)/.3)[:, None]*rng.normal(size=2)*2.
        dist = distances(pts, sim, ref)
        err = errors(dist, frechet(dist))
        samples.append(features(pts, n, ref[1:]))
        labels.append(np.exp(-.5*err**2))
    x = torch.from_numpy(np.stack(samples)).transpose(1, 2)
    y = torch.from_numpy(np.stack(labels)).float().transpose(1, 2)
    return x, y


class TinyGRU(nn.Module):
    def __init__(self):
        super().__init__()
        self.gru = nn.GRU(8, 32, batch_first=True)
        self.head = nn.Sequential(nn.Linear(32, 32), nn.SiLU(), nn.Linear(32, 1), nn.Sigmoid())

    def forward(self, x):
        return self.head(self.gru(x)[0]).squeeze(-1)


def fit(folds):
    torch.manual_seed(42)
    x, y = (torch.cat(b).flatten(0, 1) for b in zip(*folds))
    net = TinyGRU()
    opt = torch.optim.AdamW(net.parameters(), lr=.005)
    for epoch in range(24):
        if epoch == 18:
            opt.param_groups[0]["lr"] = .001
        for ids in torch.randperm(len(x)).split(1024):
            loss = (net(x[ids]) - y[ids]).square().mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
    return net.eval()


@torch.no_grad()
def check(net, bank, rows, asset, ids, real):
    points, normals, sim = bank["points"], bank["normals"], bank["ideal"]
    results = []
    for q in rows:
        ref = np.asarray(q["reference"])
        x = torch.from_numpy(features(points, normals, ref[1:])).transpose(0, 1)
        pred = net(x).T.numpy()
        d = distances(points, sim, ref)
        truth = errors(d, frechet(d))
        y = np.exp(-.5*truth**2)
        # Convert sigmoid scores to the normalized errors used by both policies.
        predicted_error = np.sqrt(-2*np.log(np.maximum(pred, 1e-12)))
        h, i = recommend(predicted_error)
        actual = evaluate_tool(asset, ids, real, points, ref, predicted_error)
        assert recommend(truth)[0] == q["h"]
        results.append(dict(h=h, target=q["h"], contact=i, mse=float(((pred-y)**2).mean()),
                            zero_mse=float((y**2).mean()), ok=bool(h and truth[h-1, i] <= 1),
                            feasible=bool(q["h"]), tool=actual))
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    root = parser.parse_args().run
    torch.set_num_threads(2)
    rows = json.loads((root/"paths.json").read_text())
    banks, train, answer, seen = {}, {}, {}, {}
    for seed, shape in enumerate(SHAPES):
        with np.load(root/f"{shape}-ideal.npz") as archive:
            banks[shape] = dict(archive)
        train[shape] = train_data(banks[shape], seed+20261215)
        print("generated training labels", shape, flush=True)
    for index, held in enumerate(SHAPES):
        net = fit([train[s] for s in SHAPES if s != held])
        # One known-shape control per fold. Each shape is assessed once in each group.
        for shape, group in ((held, answer), (SHAPES[(index+1) % len(SHAPES)], seen)):
            test = [q for q in rows if q["source"] is None and q["shape"] == shape]
            with np.load(root/f"{shape}-r15.npz") as real:
                group[shape] = check(net, banks[shape], test, get_asset(shape), real["ids"], real["real"])
        print("evaluated fold holding out", held, flush=True)
    report = dict(summary=metrics(answer), folds=answer, seen_summary=metrics(seen), seen_folds=seen)
    print(report["summary"], report["seen_summary"])
    (root/"learning.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")


def metrics(folds):
    results = [row for group in folds.values() for row in group]
    tools = [r["tool"] for r in results]
    summary = dict(n=len(results), mse=np.mean([r["mse"] for r in results]),
                   zero_mse=np.mean([r["zero_mse"] for r in results]),
                   exact_h=sum(r["h"] == r["target"] for r in results),
                   mae=np.mean([abs(r["h"] - r["target"]) for r in results]),
                   proposals=sum(r["h"] > 0 for r in results),
                   feasible=sum(r["feasible"] for r in results),
                   hits=sum(r["ok"] for r in results),
                   multistep=sum(r["h"] > 1 for r in results),
                   multistep_hits=sum(r["ok"] and r["h"] > 1 for r in results),
                   overlong=sum(r["h"] > r["target"] for r in results),
                   tool_proposals=sum(t["h"] > 0 for t in tools),
                   tool_success=sum(t["stop_ok"] for t in tools),
                   tool_multistep=sum(t["h"] > 1 for t in tools),
                   tool_multistep_success=sum(t["h"] > 1 and t["stop_ok"] for t in tools),
                   tool_overlong=sum(t["h"] > t["oracle"] for t in tools),
                   tool_executed_steps=sum(t["h"] for t in tools if t["stop_ok"]))
    return summary


if __name__ == "__main__":
    main()
