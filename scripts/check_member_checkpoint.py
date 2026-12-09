#!/usr/bin/env python3
"""Does recomputing each member's forward (XBRIS_CHECKPOINT_MEMBERS=1) change anything?

    scripts/check_member_checkpoint.py ~/bris-models/controlfft2000/controlfft2000-step002000_inference.ckpt

The check evaluation/rollout4_plan.json asks for before any probe. The model
from the checkpoint runs one forward and backward pass in training mode on a
fixed input with two ensemble members, three times. The first two runs store
activations as anemoi does (A and A'), the third recomputes each member's
forward in the backward pass (B). Every run starts from the same RNG state.

GPU scatter-adds are not deterministic, so A and A' already differ a little.
That difference is the floor: B passes if its loss and every gradient differ
from A by no more than the plan's tolerance (loss 1e-6, gradients 1e-4,
relative, as the largest absolute difference over the largest absolute value
of the tensor) or no more than A' differs from A. The input is random in the
normalised space the model works in; whether recomputation is exact is a
property of the computation, not of the weather.

Peak memory of each run is printed as well.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import _venv  # noqa: E402

_venv.ensure("torch", "anemoi")

import torch  # noqa: E402

from xbris.patches import ensemble_members_one_at_a_time  # noqa: E402

LOSS_TOL, GRAD_TOL = 1e-6, 1e-4


def run(model, x, y, recompute: bool) -> tuple[float, dict, float]:
    os.environ["XBRIS_CHECKPOINT_MEMBERS"] = "1" if recompute else "0"
    model.zero_grad(set_to_none=True)
    torch.manual_seed(20261209)
    torch.cuda.manual_seed_all(20261209)
    torch.cuda.reset_peak_memory_stats()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        out = model(x, fcstep=0)
        loss = ((out.float() - y) ** 2).mean()
    loss.backward()
    grads = {n: p.grad.detach().float().cpu().clone() for n, p in model.named_parameters() if p.grad is not None}
    return float(loss), grads, torch.cuda.max_memory_allocated() / 2**30


def worst(a: dict, b: dict) -> tuple[float, str]:
    w, name = 0.0, ""
    for n in a:
        scale = a[n].abs().max().item() or 1.0
        d = (a[n] - b[n]).abs().max().item() / scale
        if d > w:
            w, name = d, n
    return w, name


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("checkpoint", type=Path)
    ap.add_argument("--members", type=int, default=2)
    args = ap.parse_args()

    print(ensemble_members_one_at_a_time())
    interface = torch.load(args.checkpoint.expanduser(), map_location="cpu", weights_only=False)
    model = interface.model.cuda().train()
    graph = model._graph_data[model._graph_name_data]
    grid = int(graph.num_nodes if getattr(graph, "num_nodes", None) else graph.x.shape[0])
    n_in = len(model.data_indices.data.input.full)
    steps = int(getattr(model, "multi_step", None) or getattr(interface, "multi_step", None) or 2)
    print(f"grid {grid:,}, input variables {n_in}, input steps {steps}, members {args.members}")
    g = torch.Generator(device="cpu").manual_seed(1)
    x = torch.randn(1, steps, args.members, grid, n_in, generator=g).cuda()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        shape = model(x, fcstep=0).shape
    y = torch.randn(*shape, generator=g).cuda()

    la, ga, ma = run(model, x, y, recompute=False)
    la2, ga2, ma2 = run(model, x, y, recompute=False)
    lb, gb, mb = run(model, x, y, recompute=True)
    if set(ga) != set(gb):
        print(f"FAIL: different parameters got gradients ({len(ga)} against {len(gb)})")
        return 1

    floor_loss = abs(la2 - la) / abs(la)
    floor_grad, floor_name = worst(ga, ga2)
    d_loss = abs(lb - la) / abs(la)
    d_grad, d_name = worst(ga, gb)
    print(f"loss       A {la:.8f}  A' {la2:.8f}  B {lb:.8f}")
    print(f"loss diff  A' vs A {floor_loss:.2e}   B vs A {d_loss:.2e}   (tolerance {LOSS_TOL:g})")
    print(f"grad diff  A' vs A {floor_grad:.2e} ({floor_name})")
    print(f"           B  vs A {d_grad:.2e} ({d_name})   (tolerance {GRAD_TOL:g}), {len(ga)} parameters")
    print(f"peak GiB   A {ma:.1f}  A' {ma2:.1f}  B {mb:.1f}")
    ok = (d_loss <= max(LOSS_TOL, floor_loss)) and (d_grad <= max(GRAD_TOL, floor_grad))
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
