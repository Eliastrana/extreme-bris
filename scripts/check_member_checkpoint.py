#!/usr/bin/env python3
"""Does recomputing each member's forward (XBRIS_CHECKPOINT_MEMBERS=1) change anything?

    scripts/check_member_checkpoint.py ~/bris-models/controlfft2000/controlfft2000-step002000_inference.ckpt

The check evaluation/rollout4_plan.json asks for before any probe. The model
from the checkpoint runs one forward and backward pass in training mode on a
fixed input with two ensemble members, five times without recomputation (A1
to A5, activations stored as anemoi does) and five times with each member's
forward recomputed in the backward pass (B1 to B5). Every run starts from the
same RNG state. --deterministic switches on deterministic algorithms, which
run out of memory on an H200 for this model (amendment 2).

GPU scatter-adds in bf16 are not deterministic, so any two runs differ a
little. Each pair of runs gets a loss difference (relative) and a gradient
difference (L2 norm of the difference over the L2 norm of the gradient, all
parameters together). If recomputation changes nothing, an A and a B run are
no further apart than two runs of the same arm. The statistic is the mean
A-B difference minus the mean same-arm difference, against all ways of
splitting the ten runs into two groups of five (a permutation test). The
patch fails if, for the loss or the gradient, that test gives p < 0.05 and
the mean A-B difference is above the tolerance (1e-6 loss, 1e-4 gradient).
This is amendment 2 to the check in evaluation/rollout4_plan.json.
The input is random in the
normalised space the model works in; whether recomputation is exact is a
property of the computation, not of the weather.

Peak memory of each run is printed as well.
"""

from __future__ import annotations

import argparse
import itertools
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
    value = float(loss)
    grads = {n: p.grad.detach().float().cpu().clone() for n, p in model.named_parameters() if p.grad is not None}
    peak = torch.cuda.max_memory_allocated() / 2**30
    del out, loss
    model.zero_grad(set_to_none=True)
    torch.cuda.empty_cache()
    return value, grads, peak


def grad_diff(a: dict, b: dict) -> tuple[float, float, str]:
    """Global relative L2 difference, and the worst per-tensor one (for information)."""
    num = den = 0.0
    worst, name = 0.0, ""
    for n in a:
        d2 = (a[n] - b[n]).double().pow(2).sum().item()
        g2 = a[n].double().pow(2).sum().item()
        num, den = num + d2, den + g2
        r = (d2 / g2) ** 0.5 if g2 > 0 else (0.0 if d2 == 0 else float("inf"))
        if r > worst:
            worst, name = r, n
    return (num / den) ** 0.5 if den > 0 else 0.0, worst, name


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("checkpoint", type=Path)
    ap.add_argument("--members", type=int, default=2)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--deterministic", action="store_true")
    args = ap.parse_args()

    if args.deterministic:
        torch.use_deterministic_algorithms(True, warn_only=True)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    print(ensemble_members_one_at_a_time())
    print(f"deterministic algorithms: {args.deterministic}, "
          f"CUBLAS_WORKSPACE_CONFIG={os.environ.get('CUBLAS_WORKSPACE_CONFIG')}")
    interface = torch.load(args.checkpoint.expanduser(), map_location="cpu", weights_only=False)
    model = interface.model.cuda().train()
    graph = model._graph_data[model._graph_name_data]
    grid = int(graph.num_nodes if getattr(graph, "num_nodes", None) else graph.x.shape[0])
    n_in = len(model.data_indices.data.input.full)
    steps = int(getattr(model, "multi_step", None) or getattr(interface, "multi_step", None) or 2)
    print(f"grid {grid:,}, input variables {n_in}, input steps {steps}, members {args.members}, "
          f"repeats {args.repeats} per arm")
    g = torch.Generator(device="cpu").manual_seed(1)
    x = torch.randn(1, steps, args.members, grid, n_in, generator=g).cuda()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        shape = model(x, fcstep=0).shape
    y = torch.randn(*shape, generator=g).cuda()

    runs = {}
    for arm, recompute in (("A", False), ("B", True)):
        for i in range(1, args.repeats + 1):
            runs[f"{arm}{i}"] = run(model, x, y, recompute=recompute)
            l, _, m = runs[f"{arm}{i}"]
            print(f"{arm}{i}  loss {l:.8f}  peak {m:.1f} GiB", flush=True)

    names = list(runs)
    if any(set(runs[n][1]) != set(runs[names[0]][1]) for n in names):
        print("FAIL: different parameters got gradients")
        return 1

    n = len(names)
    dist = {"loss": [[0.0] * n for _ in range(n)], "grad": [[0.0] * n for _ in range(n)]}
    worst_info = (0.0, "")
    for i in range(n):
        for j in range(i + 1, n):
            li, gi, _ = runs[names[i]]
            lj, gj, _ = runs[names[j]]
            dl = abs(lj - li) / abs(li)
            dg, wt, wn = grad_diff(gi, gj)
            dist["loss"][i][j] = dist["loss"][j][i] = dl
            dist["grad"][i][j] = dist["grad"][j][i] = dg
            if names[i][0] != names[j][0] and wt > worst_info[0]:
                worst_info = (wt, wn)
            print(f"{names[i]} vs {names[j]}  loss {dl:.2e}  grad {dg:.2e}")

    def stat(d, group_a):
        within, across = [], []
        for i in range(n):
            for j in range(i + 1, n):
                ((within if (i in group_a) == (j in group_a) else across)).append(d[i][j])
        return sum(across) / len(across), sum(within) / len(within)

    observed = set(range(args.repeats))
    splits = [set(c) for c in itertools.combinations(range(n), args.repeats)]
    ok = True
    for key, tol in (("loss", LOSS_TOL), ("grad", GRAD_TOL)):
        across, within = stat(dist[key], observed)
        t_obs = across - within
        p = sum((lambda a, w: a - w)(*stat(dist[key], s)) >= t_obs - 1e-15 for s in splits) / len(splits)
        detectable = p < 0.05
        too_big = across > tol
        verdict = "differs" if (detectable and too_big) else "same"
        ok = ok and verdict == "same"
        print(f"{key}: mean A vs B {across:.2e}, mean within arm {within:.2e}, "
              f"permutation p {p:.3f} over {len(splits)} splits, tolerance {tol:g} -> {verdict}")
    print(f"worst tensor A vs B (information only): {worst_info[0]:.2e} {worst_info[1]}")
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
