"""BASKET data access and player-level protocol checks."""

import csv, hashlib, json, random, math
from collections import defaultdict
from pathlib import Path
import torch
import numpy as np

URL = "https://huggingface.co/datasets/yulupan/BASKET"
SEEDS = (42, 123, 2024, 3407, 2026)
SKILLS = "free_throw two_point three_point contested_shots overall_shooting rebounds defensive_rebounds offensive_rebounds steals fouls points_allowed defensive_consistency assists passing_accuracy turnovers contribution offensive_consistency teamwork impact efficiency".split()
SPLITS = ["train", "val", "in", "season", "league", "joint"]
TARGET = {43, 71, 115, 229}


def download(root, videos=False):
    from huggingface_hub import snapshot_download

    snapshot_download(
        "yulupan/BASKET",
        repo_type="dataset",
        token=True,
        local_dir=root,
        allow_patterns=["BASKET_annotation/*.csv", "BASKET_annotation/**/*.csv"]
        + (["**/*.mp4"] if videos else []),
    )


def index(root):
    # Use the fixed player manifest when supplied. Each row maps path,player,split.
    root = Path(root)
    ann = root / "BASKET_annotation"
    mapping = (
        json.loads((root / "columns.json").read_text())
        if (root / "columns.json").exists()
        else {}
    )
    files = [ann / f"{k}.csv" for k in ("train", "val", "test")] + [
        ann / "generalization_test" / k / "test.csv"
        for k in ("unseen_season", "unseen_league", "unseen_season_unseen_league")
    ]
    manifest = {}
    if (root / "players.csv").exists():
        with (root / "players.csv").open(encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                if r["path"] in manifest:
                    raise ValueError("Repeated path")
                manifest[r["path"]] = (r["player"], r["split"])
    rows = {k: [] for k in SPLITS}
    players = {}
    seen = set()
    for name, file in zip(SPLITS, files):
        with file.open(encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                path = "/".join(
                    row[reader.fieldnames[0]].replace(chr(92), "/").split("/")[-3:]
                )
                season, league, video = path.split("/")
                l = int(league.split("_")[0])
                player, part = (
                    manifest[path] if manifest else (video.split("_")[0], name)
                )
                if (
                    not player
                    or path in seen
                    or players.setdefault(player, part) != part
                ):
                    raise ValueError(f"Check player isolation: {path}")
                seen.add(path)
                domain = (
                    ("joint" if l in TARGET else "season")
                    if season == "17-18"
                    else ("league" if l in TARGET else "source")
                )
                if domain != (part if part in SPLITS[3:] else "source"):
                    raise ValueError(f"Invalid holdout: {path}")
                y = [int(row[mapping.get(k, k)]) for k in SKILLS]
                if not 0 <= min(y) <= max(y) <= 4:
                    raise ValueError(path)
                rows[part].append((path, player, l, y))
    if manifest and set(manifest) != seen:
        raise ValueError("Incomplete annotation coverage")
    return rows


def audit(rows):
    stats = {}
    for k, rs in rows.items():
        cells = defaultdict(list)
        for path, player, l, y in rs:
            cells[str(l) + "/" + path.split("/")[0]].append(player)
        stats[k] = dict(
            videos=len(rs),
            players=len(set(r[1] for r in rs)),
            labels=20 * len(rs),
            cells={a: [len(set(v)), len(v)] for a, v in cells.items()},
        )
    counts = np.array(
        [np.bincount(y, minlength=5) for y in np.array([r[3] for r in rows["train"]]).T]
    )
    stats["counts"] = counts.tolist()
    stats["mode"] = counts.argmax(1).tolist()
    return stats


def check(stats):
    # An audit mismatch must never silently change the analysis population.
    expected = [
        (14700, 19600),
        (2100, 2800),
        (4200, 5600),
        (1400, 1400),
        (1800, 2400),
        (432, 432),
    ]
    if [(stats[k]["players"], stats[k]["videos"]) for k in SPLITS] != expected:
        raise ValueError(
            "Supply the fixed players.csv with path,player,split and check the audit"
        )


def cache_path(root, path):
    return Path(root) / (hashlib.sha256(path.encode()).hexdigest() + ".pt")


class Dataset:
    def __init__(self, rows, cache, ids):
        self.rows, self.cache, self.ids = rows, cache, ids

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        path, player, l, y = self.rows[i]
        d = torch.load(
            cache_path(self.cache, path), map_location="cpu", weights_only=True
        )
        if d["path"] != path:
            raise ValueError(path)
        return dict(
            x=d["x"].float(),
            g=d["g"].float(),
            joints=d["joints"].float(),
            height=d["height"].float(),
            mask=d["mask"].bool(),
            league=self.ids.get(l, -1),
            y=torch.tensor(y),
            fallback=d["full_frame_fallback"],
        )


def batches(rows, seed):
    # Draw four distinct videos from each of two different source leagues.
    rng = random.Random(seed)
    pools = defaultdict(list)
    for i, r in enumerate(rows):
        pools[r[2]].append(i)
    return [
        sum([rng.sample(pools[l], 4) for l in rng.sample(sorted(pools), 2)], [])
        for _ in range(math.ceil(len(rows) / 8))
    ]


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description=URL)
    p.add_argument("root", type=Path)
    p.add_argument("--fetch", choices=["labels", "videos"])
    a = p.parse_args()
    if a.fetch:
        download(a.root, a.fetch == "videos")
    info = audit(index(a.root))
    print(json.dumps(info, indent=2))
    check(info)
