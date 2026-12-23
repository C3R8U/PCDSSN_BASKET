"""Fit on source players and keep one checkpoint per seed."""

from pathlib import Path
import argparse, random, json, time, platform
import torch, numpy as np
from torch.utils.data import DataLoader
from model import PCDSSN, init
from data import Dataset, index, audit, check, batches, SEEDS, SPLITS
from statistics_aqa import aggregate, summary, measures

VARIANTS = [
    "full",
    "no_pose",
    "no_coupling",
    "no_shift",
    "no_both",
    "equal",
    "categorical",
]
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def save(file, obj):
    # Undefined kappa is represented by null when the expected disagreement is zero.
    def clean(x):
        if isinstance(x, dict):
            return {k: clean(v) for k, v in x.items()}
        if isinstance(x, list):
            return [clean(v) for v in x]
        return None if isinstance(x, float) and not np.isfinite(x) else x

    Path(file).write_text(json.dumps(clean(obj), allow_nan=False, indent=2))


def move(b):
    return {k: v.to(DEVICE) for k, v in b.items()}


@torch.no_grad()
def evaluate(net, ds, missing=0, seed=42):
    net.eval()
    pred = []
    fallback = []
    gen = torch.Generator().manual_seed(seed)
    for b in DataLoader(ds, batch_size=8):
        if missing:
            # A missing frame loses all joint confidence scores.
            b["joints"][torch.rand(b["mask"].shape, generator=gen) < missing] = 0
        pred.append(net(move(b))[0].cpu())
        fallback.extend(b["fallback"].tolist())
    return torch.cat(pred).numpy(), np.array(fallback, bool)


def probe(net, ds, seed):
    # Fit a fresh linear head per direction on frozen source training features.
    net.eval()

    def states(part):
        xs = []
        ys = []
        with torch.no_grad():
            for b in DataLoader(ds[part], batch_size=8):
                xs.append(net.encode(move(b))[-1].cpu())
                ys.append(b["league"])
        return torch.cat(xs), torch.cat(ys)

    x, y = states("train")
    v, z = states("in")
    if len(z.unique()) != 17 or z.min() < 0:
        raise ValueError("Expected 17 source leagues")
    scores = []
    for direction in range(2):
        torch.manual_seed(seed)
        head = torch.nn.Linear(64, 17)
        init(head)
        opt = torch.optim.AdamW(head.parameters(), lr=0.0003, weight_decay=0.01)
        for epoch in range(30):
            for j in batches(ds["train"].rows, seed + epoch):
                opt.zero_grad()
                torch.nn.functional.cross_entropy(
                    head(x[j, direction]), y[j]
                ).backward()
                opt.step()
        hit = head(v[:, direction]).argmax(1) == z
        scores.append(
            float(
                torch.stack([hit[z == l].float().mean() for l in range(17)]).mean()
                * 100
            )
        )
    return sum(scores) / 2


def fit(ds, out, seed, variant, r, strength, make_probe):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    net = PCDSSN(variant, r, strength).to(DEVICE)
    opt = torch.optim.AdamW(net.parameters(), lr=0.0003, weight_decay=0.01)
    out.mkdir(parents=True, exist_ok=False)
    config = dict(
        seed=seed,
        variant=variant,
        rank=r,
        strength=strength,
        device=DEVICE,
        torch=str(torch.__version__),
        hardware=torch.cuda.get_device_name()
        if DEVICE == "cuda"
        else platform.machine(),
        epochs=30,
        batch=8,
        learning_rate=0.0003,
        weight_decay=0.01,
        clip=1,
        intervention="detached_sample_mean_shift",
    )
    save(out / "config.json", config)
    best = -1
    y = np.array([a[3] for a in ds["val"].rows])
    with (out / "train.jsonl").open("w") as log:
        for epoch in range(30):
            net.train()
            start = time.perf_counter()
            for i, b in enumerate(
                DataLoader(
                    ds["train"], batch_sampler=batches(ds["train"].rows, seed + epoch)
                )
            ):
                opt.zero_grad()
                _, loss = net(move(b))
                loss.backward()
                norm = torch.nn.utils.clip_grad_norm_(
                    net.parameters(), 1, error_if_nonfinite=True
                )
                opt.step()
                print(
                    json.dumps(
                        dict(
                            epoch=epoch + 1,
                            step=i + 1,
                            loss=loss.item(),
                            gradient=float(norm),
                        )
                    ),
                    file=log,
                    flush=True,
                )
            score = float((evaluate(net, ds["val"])[0] == y).mean() * 100)
            if score > best:
                best = score
                torch.save(net.state_dict(), out / "best.pt")
            print(
                json.dumps(
                    dict(
                        epoch=epoch + 1,
                        validation=score,
                        best=best,
                        seconds=time.perf_counter() - start,
                    )
                ),
                file=log,
                flush=True,
            )
    net.load_state_dict(
        torch.load(out / "best.pt", weights_only=True, map_location=DEVICE)
    )
    if make_probe:
        save(out / "probe.json", probe(net, ds, seed))
    return net


def run(rows, cache, out, variant, r=4, strength=0.5, make_probe=False):
    ids = {l: i for i, l in enumerate(sorted(set(a[2] for a in rows["train"])))}
    if len(ids) != 17:
        raise ValueError("Invalid source league count")
    ds = {k: Dataset(rs, cache, ids) for k, rs in rows.items()}
    preds = {k: [] for k in SPLITS[2:]}
    groups = {}
    for seed in SEEDS:
        folder = out / str(seed)
        net = fit(ds, folder, seed, variant, r, strength, make_probe)
        for k in preds:
            p, groups[k] = evaluate(net, ds[k])
            preds[k].append(p)
            np.savez_compressed(
                folder / (k + ".npz"), path=[a[0] for a in rows[k]], pred=p
            )
    result = {}
    acc = {}
    for k, ps in preds.items():
        y = np.array([a[3] for a in rows[k]])
        result[k] = aggregate(y, ps)
        acc[k] = (np.stack(ps) == y).mean((1, 2)) * 100
        for flag, name in [(True, "fallback"), (False, "matched")]:
            idx = groups[k] == flag
            if idx.any():
                result[k][name] = aggregate(y[idx], np.stack(ps)[:, idx])
    result["gap_pp"] = summary(acc["in"] - acc["league"])
    result["skill_gap_pp"] = summary(
        (
            (np.stack(preds["in"]) == np.array([a[3] for a in rows["in"]])).mean(1)
            - (
                np.stack(preds["league"]) == np.array([a[3] for a in rows["league"]])
            ).mean(1)
        )
        * 100
    )
    if make_probe:
        result["probe"] = summary(
            [json.loads((out / str(s) / "probe.json").read_text()) for s in SEEDS]
        )
    save(out / "summary.json", result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("cache", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("action", choices=["main", "grid", "threshold", "length"])
    a = p.parse_args()
    rows = index(a.root)
    info = audit(rows)
    a.out.mkdir(exist_ok=True, parents=True)
    save(a.out / "audit.json", info)
    check(info)
    for k in SPLITS[2:]:
        y = np.array([r[3] for r in rows[k]])
        v, c = measures(y, np.tile(info["mode"], (len(y), 1)))
        save(
            a.out / (k + "_majority.json"),
            dict(
                per_skill=v.tolist(),
                mean=v.mean(0).tolist(),
                confusion=c.tolist(),
                uniform_accuracy=20,
            ),
        )
    if a.action == "main":
        for name in VARIANTS:
            run(
                rows,
                a.cache,
                a.out / name,
                name,
                make_probe=name in ("full", "no_shift", "no_both"),
            )
    elif a.action == "grid":
        for r in [1, 2, 3, 4, 6, 8]:
            for s in [0, 0.25, 0.5, 0.75, 1]:
                run(rows, a.cache, a.out / f"r{r}_s{s:.2f}", "full", r, s)
    else:
        # Each threshold and duration has a separately extracted feature cache.
        for tag in (
            ["0.55", "0.60", "0.65", "0.70", "0.75"]
            if a.action == "threshold"
            else [str(i) for i in range(4, 33, 4)]
        ):
            run(rows, a.cache / tag, a.out / tag, "full")
