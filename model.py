"""Dual-stream skill estimation from frozen visual features and joint tracks."""

import torch
from torch import nn
import torch.nn.functional as F
from math import sqrt


def reverse_label(y):
    z = y.clone()
    z[:, 11] = 4 - y[:, 11]
    return z


def pose(q, height, m):
    # Time is the third axis. Compute motion again when the clip runs backwards.
    j, k = torch.triu_indices(17, 17, 1, device=q.device)
    ok = (q[..., 2] >= 0.3) & m[..., None]
    valid = ok[..., j] & ok[..., k]
    r = (
        (q[..., j, :2] - q[..., k, :2])
        * valid[..., None]
        / height.clamp_min(1)[..., None, None]
    )
    d = r.diff(dim=2) * (valid[:, :, 1:] & valid[:, :, :-1])[..., None]
    return torch.cat(
        [r, torch.cat([torch.zeros_like(r[:, :, :1]), d], 2), valid[..., None]], -1
    ).flatten(-2)


def project(h, v):
    vv = v.square().sum(-1, keepdim=True)
    return h - v * torch.where(
        vv > 1e-12, (h * v).sum(-1, keepdim=True) / vv.clamp_min(1e-12), 0.0
    )


def drift(avg, other, strength):
    # One detached translation per sample, shared by every valid frame.
    return strength * (avg[other] - avg).detach()[:, None, :]


def init(layer):
    if isinstance(layer, nn.Linear):
        nn.init.xavier_uniform_(layer.weight)
        if layer.bias is not None:
            nn.init.zeros_(layer.bias)


class PCDSSN(nn.Module):
    def __init__(self, variant="full", rank=4, strength=0.5):
        super().__init__()
        self.variant, self.rank, self.strength = variant, rank, strength
        L = nn.Linear
        self.pose = L(680, 64, False)
        self.U, self.V = [L(64, 64 * rank, False) for _ in range(2)]
        self.damp = L(64, 64)
        self.step = L(640, 1)
        self.gate, self.drive = [L(640, 64, False) for _ in range(2)]
        self.visual = L(576, 64, False)
        self.rho = nn.Parameter(torch.zeros(64))
        self.domain = L(64, 17)
        self.memory = L(128, 64, False)
        self.key = L(64, 64, False)
        self.query = nn.Parameter(nn.init.xavier_uniform_(torch.empty(20, 64)))
        self.head = nn.ModuleList(
            [L(64, 5 if variant == "categorical" else 1) for _ in range(20)]
        )
        self.threshold = nn.Parameter(torch.zeros(20, 4))
        self.apply(init)

    def system(self, p, dt):
        # The symmetric part is bounded below by (1 + 0.05 * dt) I.
        mat = torch.diag_embed(1 + dt * (0.05 + self.damp(p).sigmoid()))
        if self.variant == "no_coupling":
            return mat
        u, v = [f(p).tanh().unflatten(-1, (64, self.rank)) for f in (self.U, self.V)]
        a = u @ v.mT
        return mat - dt[..., None] * (a - a.mT) / sqrt(self.rank)

    def scan(self, x, g, q, height, m, league, other):
        b, n, t = m.shape
        p = self.pose(pose(q, height, m)).tanh()
        if self.variant == "no_pose":
            p = torch.zeros_like(p)
        z = torch.cat([x, p], -1)
        dt = 0.05 + 0.45 * self.step(z).sigmoid()
        drive = dt * self.gate(z).sigmoid() * self.drive(z).tanh()
        bg = self.visual(g).tanh()
        rho = self.rho.sigmoid()
        v = x.new_zeros(b, n, 64)
        seq = []
        for i in range(t):
            keep = m[:, :, i, None]
            v = torch.where(keep, rho * v + (1 - rho) * bg[:, :, i], v)
            seq.append(v * keep)
        count = m.sum((1, 2))[:, None]
        avg = torch.stack(seq, 2).sum((1, 2)) / count
        dom = (
            F.cross_entropy(self.domain(avg), league)
            if self.training
            else x.new_zeros(())
        )
        shift = drift(avg, other, self.strength) if other is not None else None
        h = x.new_zeros(b, n, 1 if shift is None else 2, 64)
        history = []
        for i in range(t):
            # Both trajectories share a factorization but keep distinct previous states.
            a = self.system(p[:, :, i], dt[:, :, i])
            y = torch.linalg.solve(a, (h + drive[:, :, i, None]).mT).mT
            if self.variant != "no_both":
                v = seq[i]
                y = project(
                    y,
                    v[:, :, None] if shift is None else torch.stack([v, v + shift], 2),
                )
            valid = m[:, :, i, None, None]
            h = torch.where(valid, y, h)
            history.append(h * valid)
        paths = torch.stack(history, 2)
        factual = paths[:, :, :, 0]
        cf = x.new_zeros(())
        if shift is not None:
            ref = factual.detach()
            cf = (
                (paths[:, :, :, 1] - ref).square().sum((1, 2, 3))
                / (ref.square().sum((1, 2, 3)) + 1e-6)
            ).mean()
        return factual, dom, cf, factual.sum((1, 2)) / count

    def encode(self, b):
        args = [b[k] for k in ("x", "g", "joints", "height", "mask")]
        m = args[-1]
        if not m.any((1, 2)).all():
            raise ValueError("Empty sample")
        other = None
        league = b["league"]
        if (
            self.training
            and self.variant not in ("no_shift", "no_both")
            and self.strength
        ):
            other = torch.multinomial(
                (league[:, None] != league[None]).float(), 1
            ).flatten()
        a, d, c, l = self.scan(*args, league, other)
        z, e, f, r = self.scan(*(v.flip(2) for v in args), league, other)
        mem = self.memory(
            torch.cat([a, z.flip(2)], -1).sum(2) / m.sum(2, keepdim=True).clamp_min(1)
        ).tanh()
        score = self.query @ self.key(mem).mT / 8
        if self.variant == "equal":
            score = torch.zeros_like(score)
        return (
            mem,
            score.masked_fill(~m.any(2)[:, None], -torch.inf),
            (d + e) / 2,
            (c + f) / 2,
            torch.stack([l, r], 1),
        )

    def decode(self, mem, score, y):
        f = score.softmax(-1) @ mem
        s = torch.stack([layer(f[:, i]) for i, layer in enumerate(self.head)], 1)
        y = reverse_label(y)
        if self.variant == "categorical":
            return reverse_label(s.argmax(-1)), F.cross_entropy(
                s.flatten(0, 1), y.flatten()
            )
        th = self.threshold[:, :1] + F.pad(
            F.softplus(self.threshold[:, 1:]).cumsum(-1), (1, 0)
        )
        logits = s - th
        q = logits.sigmoid()
        prob = F.pad(q, (1, 0), value=1) - F.pad(q, (0, 1))
        target = y[..., None] >= torch.arange(1, 5, device=y.device)
        return reverse_label(prob.argmax(-1)), F.binary_cross_entropy_with_logits(
            logits, target.float()
        )

    def forward(self, b):
        mem, s, d, c, _ = self.encode(b)
        pred, task = self.decode(mem, s, b["y"])
        return pred, task + 0.1 * d + 0.5 * c
