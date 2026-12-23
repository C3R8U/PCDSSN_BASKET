"""Track-level sampling for two independent reviewers and adjudication."""

import argparse, csv, random
from pathlib import Path
from collections import defaultdict
import torch
from data import index, cache_path
from train import save


def sample(rows, cache, out):
    strata = defaultdict(list)
    counts = [0] * 4
    fallback = videos = 0
    for domain in ["in", "league"]:
        for path, player, l, y in rows[domain]:
            d = torch.load(cache_path(cache, path), weights_only=True)
            fallback += int(d["full_frame_fallback"])
            videos += 1
            for i, (det, tr, match) in enumerate(
                zip(d["detected"], d["tracked"], d["matched"])
            ):
                counts[0] += 1
                counts[1] += det
                counts[2] += tr
                counts[3] += match is not None
                if match is not None:
                    strata[l, path.split("/")[0]].append([path, i, match])
    save(
        out / "pipeline.json",
        dict(
            counts=counts,
            cumulative=[x / counts[0] for x in counts[1:]],
            conditional=[b / a if a else None for a, b in zip(counts, counts[1:])],
            fallback=fallback,
            videos=videos,
        ),
    )
    if counts[3] < 1000:
        raise ValueError("Insufficient matched tracks")
    sizes = {k: 1000 * len(v) / counts[3] for k, v in strata.items()}
    quota = {k: int(v) for k, v in sizes.items()}
    for k in sorted(sizes, key=lambda k: sizes[k] - quota[k], reverse=True)[
        : 1000 - sum(quota.values())
    ]:
        quota[k] += 1
    rng = random.Random(42)
    selected = [r for k, v in strata.items() for r in rng.sample(v, quota[k])]
    for name in ["first", "second", "adjudicator"]:
        with (out / (name + ".csv")).open("x", newline="") as f:
            w = csv.writer(f)
            w.writerow(["path", "clip", "track", "wrong"])
            for r in selected:
                w.writerow(r + [""])


def review(out):
    # Enter 1 for an incorrect identity, 0 for a correct match.
    def read(key):
        with (out / (key + ".csv")).open() as f:
            return {
                (r["path"], r["clip"], r["track"]): r["wrong"]
                for r in csv.DictReader(f)
            }

    a, b, c = map(read, ["first", "second", "adjudicator"])
    if len(a) != 1000 or a.keys() != b.keys() or a.keys() != c.keys():
        raise ValueError("Check review coverage")
    if not set(a.values()).union(b.values()) <= {"0", "1"}:
        raise ValueError("Complete both reviews")
    decisions = [a[k] if a[k] == b[k] else c[k] for k in a]
    if not set(decisions) <= {"0", "1"}:
        raise ValueError("Resolve disagreements")
    save(
        out / "identity.json",
        dict(
            reviewed=len(a),
            errors=decisions.count("1"),
            rate=decisions.count("1") / len(a),
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("cache", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--review", action="store_true")
    a = p.parse_args()
    a.out.mkdir(exist_ok=True, parents=True)
    if a.review:
        review(a.out)
    else:
        sample(index(a.root), a.cache, a.out)
