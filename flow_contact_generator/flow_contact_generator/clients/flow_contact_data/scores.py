"""Fixed, pointwise transforms for the measured maximum-coverage label."""
import numpy as np
from scipy.special import expit, logit

SCORE_CONFIGS = {"identity": {"kind": "identity"}}
for temperature in (.95, .90):
    for center in (.50, .90):
        SCORE_CONFIGS[f"logit_T{temperature:.2f}_c{center:.2f}"] = dict(kind="logit", T=temperature, c=center)
for gamma in (.5, 1.5, 2, 2.5, 3, 3.5, 4):
    SCORE_CONFIGS[f"power_{gamma}"] = dict(kind="power", gamma=gamma)

# Regular factorial comparison, chosen independently of the measured scores.
for temperature in (.2, .4, .6, .8):
    for center in (.5, .7, .9):
        SCORE_CONFIGS[f"logit_T{temperature:.2f}_c{center:.2f}"] = dict(kind="logit", T=temperature, c=center)


def score_transform(q, config):
    if config["kind"] == "identity":
        return q.copy()
    if config["kind"] == "power":
        return q ** config["gamma"]
    out = q.copy()
    interior = (q > 0) & (q < 1)
    center = logit(config["c"])
    out[interior] = expit(center + (logit(q[interior]) - center) / config["T"])
    return out


def uniformity(sorted_scores):
    """Exact W2 to U[0,1] and total variation for ten equal-width bins."""
    y = np.asarray(sorted_scores, dtype=np.float64)
    n = len(y)
    midpoints = (np.arange(n) + .5) / n
    w2 = np.sqrt(np.mean((y - midpoints) ** 2) + 1 / (12 * n**2))
    boundaries = y.searchsorted(np.arange(1, 10) / 10, side="left")
    bins = np.diff(np.r_[0, boundaries, n])
    return dict(w2=float(w2), tv10=float(np.abs(10 * bins - n).sum() / (20 * n)),
                bins=bins.tolist(), occupied=int(np.count_nonzero(bins)))
