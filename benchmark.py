"""Time a complete model callback with online visual encoding on one A100."""

import time, torch
from data import SEEDS
from statistics_aqa import summary


def measure(model, feed, training):
    # feed returns device-resident inputs. The model returns predictions and scalar loss.
    gpu = torch.cuda.get_device_properties(0)
    if "A100" not in gpu.name or gpu.total_memory < 75 * 2**30:
        raise RuntimeError("Use an A100 80 GB")
    batch = 8 if training else 1
    model.train(training)
    opt = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=0.0003, weight_decay=0.01
    )
    scaler = torch.amp.GradScaler("cuda", enabled=training)
    elapsed = 0
    for i in range(120):
        b = feed(batch)
        torch.cuda.synchronize()
        start = time.perf_counter()
        with (
            torch.set_grad_enabled(training),
            torch.autocast("cuda", dtype=torch.float16),
        ):
            if training:
                opt.zero_grad()
            _, loss = model(b)
        if training:
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
        torch.cuda.synchronize()
        if i >= 20:
            elapsed += time.perf_counter() - start
    return elapsed / (100 * batch)


def profile(factory, feed):
    # Include all frozen encoder parameters in the supplied module.
    report = {}
    for training in [False, True]:
        times = []
        for seed in SEEDS:
            torch.manual_seed(seed)
            net = factory(seed).cuda()
            report["parameters"] = sum(p.numel() for p in net.parameters())
            times.append(measure(net, feed, training))
            del net
        report["train_seconds" if training else "inference_seconds"] = summary(times)
    return report


def solve_flops(valid_steps=1024, d=64):
    # Leading LU factorization and two triangular substitutions per direction.
    return 2 * valid_steps * (2 * d**3 / 3 + 2 * d**2)
