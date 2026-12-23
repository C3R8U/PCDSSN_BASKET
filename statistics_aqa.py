"""Five-seed ordinal summaries and the eight paired comparisons."""

import numpy as np
from data import SKILLS


def measures(y, p):
    # Confusion rows are true levels in the original label convention.
    if y.shape != p.shape or y.shape[1] != 20 or not len(y):
        raise ValueError("Invalid prediction dimensions")
    if not all(np.isin(x, range(5)).all() for x in (y, p)):
        raise ValueError("Invalid level")
    c = np.stack(
        [np.bincount(a * 5 + b, minlength=25).reshape(5, 5) for a, b in zip(y.T, p.T)]
    )
    e = c.sum(2)[:, :, None] * c.sum(1)[:, None, :] / len(y)
    w = np.subtract.outer(np.arange(5), np.arange(5)) ** 2 / 16
    den = (e * w).sum((1, 2))
    k = 1 - np.divide((c * w).sum((1, 2)), den, out=np.full(20, np.nan), where=den > 0)
    d = np.abs(y - p)
    v = np.stack([(d == 0).mean(0) * 100, d.mean(0), (d <= 1).mean(0) * 100, k], 1)
    return v, c


def summary(v):
    a = np.asarray(v)
    return dict(mean=a.mean(0).tolist(), sd=a.std(0, ddof=1).tolist())


def aggregate(y, ps):
    stats, c = zip(*(measures(y, p) for p in ps))
    a = np.stack(stats)
    return dict(
        columns=["accuracy", "mae", "within_one", "qwk"],
        skills=SKILLS,
        overall=summary(a.mean(1)),
        per_skill=summary(a),
        groups=summary(
            np.stack([g.mean(1) for g in np.split(a, [5, 8, 12, 15], axis=1)], 1)
        ),
        confusion=np.sum(c, 0).tolist(),
        pooled=np.sum(c, (0, 1)).tolist(),
    )


def bootstrap(domains):
    # Each column is a paired video difference after averaging seeds and skills.
    rng = np.random.default_rng(42)
    estimates = []
    samples = []
    for domain, pairs in [
        ("in", [("full", "VideoMamba"), ("full", "Uni-FineParser")]),
        (
            "league",
            [
                ("full", "VideoMamba"),
                ("full", "Uni-FineParser"),
                ("full", "no_shift"),
                ("no_shift", "no_both"),
                ("full", "equal"),
            ],
        ),
    ]:
        players, y, models = domains[domain]
        scores = {name: (p == y[None]).mean((0, 2)) * 100 for name, p in models.items()}
        v = np.stack([scores[a] - scores[b] for a, b in pairs], 1)
        _, ids = np.unique(players, return_inverse=True)
        n = np.bincount(ids)
        s = np.zeros((len(n), len(pairs)))
        np.add.at(s, ids, v)
        draws = []
        for _ in range(100):
            j = rng.integers(len(n), size=(100, len(n)))
            draws.append(s[j].sum(1) / n[j].sum(1)[:, None])
        samples.append(np.concatenate(draws))
        estimates.extend(v.mean(0))
    b = np.column_stack([*samples, samples[1][:, 0] - samples[0][:, 0]])
    theta = np.array(estimates + [estimates[2] - estimates[0]])
    raw = (1 + (abs(b - theta) >= abs(theta)).sum(0)) / 10001
    order = raw.argsort()
    adjusted = np.empty(8)
    adjusted[order] = np.minimum(
        1, np.maximum.accumulate(raw[order] * np.arange(8, 0, -1))
    )
    return dict(
        order=[
            "in_vm",
            "in_uni",
            "league_vm",
            "league_uni",
            "league_shift",
            "conditional_projection",
            "league_equal",
            "gap_vm_minus_full",
        ],
        difference=theta.tolist(),
        ci95=np.percentile(b, [2.5, 97.5], axis=0).T.tolist(),
        p=raw.tolist(),
        holm=adjusted.tolist(),
    )
