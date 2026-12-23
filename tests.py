"""Numerical checks on temporary tensors only."""

import torch, numpy as np
from train import VARIANTS
from model import PCDSSN, project, drift
from statistics_aqa import measures

torch.manual_seed(42)
a = torch.randn(2, 64, requires_grad=True)
offset = drift(a, [1, 0], 0.5)
assert not offset.requires_grad
v = torch.randn(2, 5, 64)
assert torch.allclose((v + offset).diff(dim=1), v.diff(dim=1), atol=1e-6)
for name in VARIANTS:
    net = PCDSSN(name)
    b = dict(
        x=torch.randn(8, 3, 4, 576),
        g=torch.randn(8, 3, 4, 576),
        joints=torch.rand(8, 3, 4, 17, 3),
        height=torch.ones(8, 3, 4),
        mask=torch.ones(8, 3, 4, dtype=torch.bool),
        league=torch.arange(8) // 4,
        y=torch.randint(5, (8, 20)),
    )
    pred, loss = net(b)
    loss.backward()
    assert torch.isfinite(loss) and pred.shape == (8, 20)
    net.eval()
    assert net.encode(b)[3] == 0
    print("PASS", name)
# Time-varying contraction on valid steps with identical forcing.
e = torch.randn(4, 64)
for t in range(32):
    dt = 0.05 + 0.45 * torch.rand(4, 1)
    A = net.system(torch.randn_like(e), dt)
    z = project(torch.linalg.solve(A, e.unsqueeze(-1)).squeeze(-1), torch.randn_like(e))
    assert (z.norm(dim=-1) <= e.norm(dim=-1) / 1.0025 + 1e-5).all()
    e = z.detach()
y = np.tile(np.arange(5)[:, None], (1, 20))
assert np.allclose(measures(y, y)[0], [100, 0, 100, 1])
print("PASS time-varying bound, mean shift and ordinal metrics")
