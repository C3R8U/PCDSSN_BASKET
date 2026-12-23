"""Aggregate named prediction runs with exact video alignment."""

import argparse, numpy as np, torch
from pathlib import Path
from data import index, check, audit, SEEDS, Dataset
from train import save, move, DEVICE, evaluate
from statistics_aqa import bootstrap, summary, aggregate
from model import PCDSSN
from torch.utils.data import DataLoader


def compare(rows, run):
    domains = {}
    for k in ["in", "league"]:
        paths, players, _, y = zip(*rows[k])
        models = {}
        names = ["full", "VideoMamba", "Uni-FineParser"]
        if k == "league":
            names += ["no_shift", "no_both", "equal"]
        for name in names:
            preds = []
            for seed in SEEDS:
                with np.load(run / name / str(seed) / (k + ".npz")) as f:
                    if not np.array_equal(paths, f["path"]):
                        raise ValueError("Video order mismatch")
                    preds.append(f["pred"])
            models[name] = np.stack(preds)
            save(run / name / (k + "_ordinal.json"), aggregate(np.array(y), preds))
        domains[k] = (players, np.array(y), models)
    save(run / "paired.json", bootstrap(domains))


@torch.no_grad()
def remove(ds, net, seed):
    # Nested rankings keep smaller removals inside larger ones.
    rng = torch.Generator().manual_seed(seed)
    hits = np.zeros((3, 5))
    count = 0
    for b in DataLoader(ds, batch_size=8):
        b = move(b)
        mem, s, *_ = net.encode(b)
        count += b["y"].numel()
        for i, priority in enumerate(
            [s, -s, torch.rand(s.shape, generator=rng).to(DEVICE)]
        ):
            order = priority.argsort(-1, descending=True)
            for j, n in enumerate(range(0, 17, 4)):
                z = s.clone().scatter_(-1, order[:, :, :n], -torch.inf)
                hits[i, j] += int((net.decode(mem, z, b["y"])[0] == b["y"]).sum())
    return hits * 100 / count


def sensitivity(rows, cache, run):
    for k in ["in", "league"]:
        ds = Dataset(rows[k], cache, {})
        for variant in ["full", "no_shift"]:
            curves = []
            ab = []
            for seed in SEEDS:
                net = PCDSSN(variant).to(DEVICE)
                net.load_state_dict(
                    torch.load(
                        run / variant / str(seed) / "best.pt",
                        map_location=DEVICE,
                        weights_only=True,
                    )
                )
                net.eval()
                y = np.array([r[3] for r in rows[k]])
                curves.append(
                    [
                        100 * (evaluate(net, ds, m / 10, seed)[0] == y).mean()
                        for m in range(6)
                    ]
                )
                if variant == "full":
                    ab.append(remove(ds, net, seed))
            save(run / f"{k}_{variant}_missing.json", summary(curves))
            if ab:
                a = np.array(ab)
                drops = a[:, :, :1] - a
                high, rand = drops[:, 0, 1:], drops[:, 2, 1:]
                with np.errstate(divide="ignore", invalid="ignore"):
                    ratio = high.mean(0) / rand.mean(0)
                    sd = (high - ratio * rand).std(0, ddof=1) / abs(rand.mean(0))
                save(
                    run / f"{k}_removal.json",
                    dict(
                        order=["high", "low", "random"],
                        accuracy=summary(a),
                        drop=summary(drops),
                        ratio=ratio.tolist(),
                        ratio_sd=sd.tolist(),
                    ),
                )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("cache", type=Path)
    p.add_argument("run", type=Path)
    p.add_argument("action", choices=["compare", "sensitivity"])
    a = p.parse_args()
    rows = index(a.root)
    check(audit(rows))
    if a.action == "compare":
        compare(rows, a.run)
    else:
        sensitivity(rows, a.cache, a.run)
