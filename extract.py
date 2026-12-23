"""Use the VideoMamba videomamba.py module on PYTHONPATH and a separate AlphaPose checkout."""

import argparse, os, sys, subprocess, json, tempfile, time
from pathlib import Path
import cv2, numpy as np, torch
import torch.nn.functional as F
from data import index, cache_path
from train import DEVICE


def clips(path, n):
    # Cut detection precedes edge padding so each sample stays inside one shot.
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(5)
    total = int(cap.get(7))
    if total <= 0 or fps <= 0:
        raise ValueError(path)
    try:
        for k in range(n):
            idx = np.rint(
                (k + 0.5) * total / n + (np.arange(32) - 16) * fps / 8
            ).astype(int)
            valid = (idx >= 0) & (idx < total)
            idx = idx.clip(0, total - 1)
            cap.set(1, int(idx[0]))
            images = {}
            for j in range(idx[0], idx[-1] + 1):
                ok, im = cap.read()
                if not ok:
                    raise IOError(path)
                if j in idx:
                    images[j] = im
            frames = [images[j] for j in idx]
            cut = (
                np.abs(
                    np.diff(
                        np.array([cv2.resize(i, (32, 32)) for i in frames], dtype=float)
                        / 255,
                        axis=0,
                    )
                ).mean((1, 2, 3))
                > 0.2
            )
            l = h = 16
            while l and valid[l - 1] and not cut[l - 1]:
                l -= 1
            while h < 31 and valid[h + 1] and not cut[h]:
                h += 1
            yield (
                [frames[min(h, max(l, i))] for i in range(32)],
                torch.tensor([l <= i <= h for i in range(32)]),
            )
    finally:
        cap.release()


def encoder(weights):
    from videomamba import videomamba_middle

    net = videomamba_middle(num_frames=32, kernel_size=1, num_classes=400)
    d = torch.load(weights, map_location="cpu", weights_only=True)
    d = d.get("model", d)
    k = "temporal_pos_embedding"
    d[k] = F.interpolate(
        d[k].transpose(1, 2), size=32, mode="linear", align_corners=False
    ).transpose(1, 2)
    net.load_state_dict(d)
    return net.eval().requires_grad_(False).to(DEVICE)


def visual(net, frames):
    x = (
        torch.tensor(
            np.stack([cv2.resize(f, (224, 224))[:, :, ::-1] for f in frames]),
            device=DEVICE,
        ).float()
        / 255
    )
    x = (x - x.new_tensor([0.485, 0.456, 0.406])) / x.new_tensor([0.229, 0.224, 0.225])
    x = net.patch_embed(x.permute(3, 0, 1, 2)[None]).flatten(3).permute(0, 2, 3, 1)
    x = x + net.pos_embed[:, None, 1:] + net.temporal_pos_embedding[:, :, None]
    x = torch.cat([net.cls_token + net.pos_embed[:, :1], x.flatten(1, 2)], 1)
    residual = None
    for block in net.layers[:31]:
        x, residual = block(x, residual)
    return (x + residual)[:, 1:].reshape(32, 14, 14, 576).cpu()


def tracks(frames, mask, reid):
    # PoseFlow state is reset by starting a separate process for each clip.
    env = os.environ
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp).resolve()
        inputs = root / "frames"
        inputs.mkdir()
        for i in mask.nonzero().flatten().tolist():
            cv2.imwrite(str(inputs / f"{i}.jpg"), frames[i])
        subprocess.run(
            [
                env.get("ALPHA_PYTHON", sys.executable),
                "scripts/demo_inference.py",
                "--cfg",
                env["POSE_CONFIG"],
                "--checkpoint",
                env["POSE_WEIGHTS"],
                "--indir",
                str(inputs),
                "--outdir",
                str(root / "out"),
                "--pose_flow",
                "--sp",
            ],
            cwd=env["ALPHAPOSE_ROOT"],
            check=True,
        )
        rows = json.loads((root / "out/alphapose-results.json").read_text())
    history = {}
    ds = [[] for _ in frames]
    for row in rows:
        t = int(Path(str(row["image_id"])).stem)
        frame = frames[t]
        H, W = frame.shape[:2]
        x, y, w, h = map(float, row["box"])
        gx = (np.arange(14) + 0.5) * W / 14
        gy = (np.arange(14) + 0.5) * H / 14
        area = ((gx >= x) & (gx < x + w))[None] & ((gy >= y) & (gy < y + h))[:, None]
        key = row.get("idx")
        if isinstance(key, list):
            key = key[0] if key else None
        ds[t].append((key, area, torch.tensor(row["keypoints"]).reshape(17, 3), h))
        crop = frame[
            max(0, int(y)) : max(0, int(y + h)), max(0, int(x)) : max(0, int(x + w))
        ]
        if key is None or not crop.size:
            continue
        rgb = cv2.cvtColor(cv2.resize(crop, (128, 256)), cv2.COLOR_BGR2RGB)
        z = torch.tensor(rgb, device=DEVICE).float() / 255
        z = (z - z.new_tensor([0.485, 0.456, 0.406])) / z.new_tensor(
            [0.229, 0.224, 0.225]
        )
        history.setdefault(key, []).append(reid(z.permute(2, 0, 1)[None])[0].cpu())
    return ds, {
        k: F.normalize(torch.stack(v).mean(0), dim=0) for k, v in history.items()
    }


@torch.no_grad()
def process(path, net, reid, n, tau):
    masks = []
    tracks_all = []
    items = []
    elapsed = 0
    detected = []
    for frames, mask in clips(path, n):
        masks.append(mask)
        start = time.perf_counter()
        ds, emb = tracks(frames, mask, reid)
        elapsed += time.perf_counter() - start
        tracks_all.append(emb)
        detected.append(any(ds))
        grid = visual(net, frames)
        clip = []
        for g, people in zip(grid, ds):
            whole = g.mean((0, 1))
            bg = np.ones((14, 14), bool)
            pool = {}
            for key, area, q, h in people:
                bg &= ~area
                if key in emb:
                    pool[key] = (g[area].mean(0) if area.any() else whole, q, h)
            clip.append((whole, g[bg].mean(0) if bg.any() else whole, pool))
        items.append(clip)
    # Select the reference by summed nonnegative best cosine similarity.
    candidates = [v for group in tracks_all for v in group.values()]
    if candidates:
        E = torch.stack(candidates)
        score = sum(
            (E @ torch.stack(list(g.values())).T).amax(1).clamp_min(0)
            for g in tracks_all
            if g
        )
        ref = E[score.argmax()]
    matched = []
    for group in tracks_all:
        k = max(group, key=lambda k: float(ref @ group[k])) if group else None
        matched.append(k if k is not None and float(ref @ group[k]) >= tau else None)
    fallback = sum(k is not None for k in matched) < 3
    x = torch.empty(n, 32, 576)
    g = torch.empty_like(x)
    q = torch.zeros(n, 32, 17, 3)
    h = torch.ones(n, 32)
    for i, clip in enumerate(items):
        for j, (whole, bg, pool) in enumerate(clip):
            x[i, j] = whole
            g[i, j] = whole if fallback else bg
            if not fallback and matched[i] in pool:
                x[i, j], q[i, j], h[i, j] = pool[matched[i]]
    return dict(
        x=x,
        g=g,
        joints=q,
        height=h,
        mask=torch.stack(masks),
        detected=detected,
        tracked=list(map(bool, tracks_all)),
        matched=matched,
        threshold=tau,
        full_frame_fallback=fallback,
        pose_seconds=elapsed,
    )


if __name__ == "__main__":
    import torchreid, yaml

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("cache", type=Path)
    p.add_argument("--clips", type=int, default=32)
    p.add_argument("--threshold", type=float, default=0.65)
    a = p.parse_args()
    a.cache.mkdir(exist_ok=True, parents=True)
    cfg = yaml.safe_load(Path(os.environ["POSE_CONFIG"]).read_text())
    if (
        cfg["MODEL"]["TYPE"],
        cfg["MODEL"]["NUM_LAYERS"],
        cfg["DATA_PRESET"]["IMAGE_SIZE"],
        cfg["DATA_PRESET"]["NUM_JOINTS"],
    ) != ("FastPose", 50, [256, 192], 17):
        raise ValueError("Use FastPose ResNet50 COCO")
    net = encoder(os.environ["VIDEO_WEIGHTS"])
    reid = torchreid.models.build_model(
        name="osnet_x1_0", num_classes=751, pretrained=False
    )
    w = torch.load(os.environ["REID_WEIGHTS"], map_location="cpu", weights_only=True)
    reid.load_state_dict(
        {k.removeprefix("module."): v for k, v in w.get("state_dict", w).items()}
    )
    reid.eval().requires_grad_(False).to(DEVICE)
    for rs in index(a.root).values():
        for path, *_ in rs:
            dest = cache_path(a.cache, path)
            if dest.exists():
                old = torch.load(dest, weights_only=True)
                if old["threshold"] != a.threshold or len(old["x"]) != a.clips:
                    raise ValueError("Use a separate cache")
                continue
            f = a.root / path
            if not f.exists():
                f = a.root / "generalization_test" / path
            rec = process(f, net, reid, a.clips, a.threshold)
            torch.save(dict(rec, path=path), dest.with_suffix(".tmp"))
            dest.with_suffix(".tmp").replace(dest)
