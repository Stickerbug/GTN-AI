"""Time a real cached training batch without creating or changing a checkpoint."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from .features import FORMAT
from .model import Network, batch, device_for


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--cache", required=True, type=Path)
    cli.add_argument("--device", required=True)
    cli.add_argument("--batch-size", type=int, default=128)
    cli.add_argument("--steps", type=int, default=20)
    args = cli.parse_args()
    if min(args.steps, args.batch_size) < 1:
        cli.error("positive steps and batch size required")
    target = device_for(args.device)
    info = json.loads((args.cache / "manifest.json").read_text(encoding="utf-8"))
    if info["format"] != FORMAT:
        raise ValueError("incompatible cache")
    data = torch.load(args.cache / "000000.pt", map_location="cpu", weights_only=True)
    index = torch.arange(min(args.batch_size, len(data["chosen"])))
    torch.manual_seed(17)
    net = Network()
    with torch.no_grad():
        expected = net(*batch(data, "cpu", index))
    net.to(target)
    x = batch(data, target, index)
    with torch.no_grad():
        for actual, reference in zip(net(*x), expected, strict=True):
            torch.testing.assert_close(actual.cpu(), reference, rtol=1e-3, atol=1e-4)
    chosen = data["chosen"][index].to(target)
    outcome = data["labels"][index, 0].to(target)
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.001)
    for step in range(args.steps + 2):
        if step == 2:
            float(loss.detach())  # finish warm-up before timing asynchronous devices
            start = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        logits, value = net(*x)
        loss = torch.nn.functional.cross_entropy(logits, chosen) + .25 * (value - outcome).square().mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        optimizer.step()
    final = float(loss.detach())
    # Synchronize the last optimizer update too.
    if not torch.isfinite(net.value[0].weight).all().item() or not torch.isfinite(loss).item():
        raise ValueError("nonfinite output")
    result = dict(device=str(target), torch=str(torch.__version__), batch=len(index),
                  cached_decisions_per_second=round(len(index)*args.steps/(time.perf_counter()-start)),
                  steps=args.steps, loss=final, fingerprint=info["fingerprint"])
    if target.type == "cuda":
        result.update(name=torch.cuda.get_device_name(target),
                      peak_allocated_mib=round(torch.cuda.max_memory_allocated(target) / 2**20))
    print(json.dumps(result))


if __name__ == "__main__":
    main()
