#!/usr/bin/env python3
"""Murphy decomposition of the raw Brier score, per model, on six-hour cases. Exploratory.

    BS = reliability - resolution + uncertainty

With m members the forecast probability takes only m + 1 values, so the
decomposition is exact when the cases are binned on those values. Reliability
is what calibration removes (it is zero for a perfectly calibrated forecast);
resolution is what calibration cannot add. A model that ranks better but is
less reliable can lose raw and win calibrated, and this shows by how much.

Each bin's forecast probability, observed frequency and count are kept for a
reliability diagram. Intervals come from the same seven-day block bootstrap
over initialisation dates as seed_contrast.py, on the pair means of the
reliability and resolution differences.

    python scripts/brier_decomposition.py --obs-dir ~/bris-runs/observations \\
        --cases ~/bris-runs/half-dose/*.npz --pair tailCfft2000:controlfft2000 ... --out decomposition.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _venv  # noqa: E402

_venv.ensure("numpy", "xarray")

import numpy as np  # noqa: E402

from seed_contrast import six_hour_cases  # noqa: E402

THRESHOLDS = [1, 5, 10, 20]


def decompose(p: np.ndarray, event: np.ndarray, levels: np.ndarray) -> dict:
    base = event.mean()
    rel = res = 0.0
    bins = []
    n = p.size
    for lv in levels:
        s = np.isclose(p, lv)
        k = int(s.sum())
        if not k:
            continue
        o = event[s].mean()
        rel += k * (lv - o) ** 2
        res += k * (o - base) ** 2
        bins.append({"forecast": float(lv), "observed": float(o), "count": k})
    return {"brier": float(((p - event) ** 2).mean()), "reliability": rel / n, "resolution": res / n,
            "uncertainty": float(base * (1 - base)), "bins": bins}


def case_terms(p: np.ndarray, event: np.ndarray, levels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-case contributions whose means are reliability and resolution, for the bootstrap."""
    base = event.mean()
    rel = np.zeros(p.size)
    res = np.zeros(p.size)
    for lv in levels:
        s = np.isclose(p, lv)
        if s.any():
            o = event[s].mean()
            rel[s] = (lv - o) ** 2
            res[s] = (o - base) ** 2
    return rel, res


def main() -> int:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from xbris.evaluation import paired_block_bootstrap

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cases", nargs="+", required=True)
    ap.add_argument("--obs-dir", type=Path, required=True)
    ap.add_argument("--pair", action="append", default=[], metavar="A:B")
    ap.add_argument("--members", type=int, default=None, help="use only this many members per model")
    ap.add_argument("--first", type=int, default=0, help="the first member used with --members")
    ap.add_argument("--replicates", type=int, default=2000)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    ens, obs, dates, lead = six_hour_cases(args.cases, args.obs_dir)
    if args.members:
        ens = {l: e[:, args.first:args.first + args.members] for l, e in ens.items()}
        if any(e.shape[1] != args.members for e in ens.values()):
            raise SystemExit(f"not {args.members} members from member {args.first} in every model")
    m = next(iter(ens.values())).shape[1]
    levels = np.arange(m + 1) / m
    pairs = [tuple(p.split(":", 1)) for p in args.pair]
    out = {"exploratory": True, "cases": int(obs.size), "members": int(m), "first_member": args.first, "thresholds": {}}
    for t in THRESHOLDS:
        event = (obs > t).astype("float64")
        row = {"observed_frequency": float(event.mean()), "models": {}, "pairs": {}}
        probs = {l: (e > t).mean(axis=1) for l, e in ens.items()}
        print(f"\n===== > {t} mm per 6 h, observed frequency {event.mean():.5f}")
        print(f"  {'model':18s} {'brier':>9s} {'reliab':>9s} {'resol':>9s} {'uncert':>9s}  rel/BS  res/unc")
        for l in sorted(ens):
            d = decompose(probs[l], event, levels)
            row["models"][l] = d
            print(f"  {l:18s} {d['brier']:.6f} {d['reliability']:.6f} {d['resolution']:.6f} {d['uncertainty']:.6f}"
                  f"  {d['reliability'] / d['brier']:5.1%}  {d['resolution'] / d['uncertainty']:5.1%}")
        if pairs:
            terms = {l: case_terms(probs[l], event, levels) for l in sorted({x for p in pairs for x in p})}
            for name, k in (("reliability", 0), ("resolution", 1)):
                diff = np.mean([terms[a][k] - terms[b][k] for a, b in pairs], axis=0)
                base = float(np.mean([terms[b][k].mean() for _, b in pairs]))
                bt = paired_block_bootstrap(diff, dates, block_days=7, replicates=args.replicates)
                row["pairs"][name] = {"difference": bt["mean_difference"], "ci": [bt["ci_lower"], bt["ci_upper"]],
                                      "percent": 100 * bt["mean_difference"] / base}
                print(f"  mean over pairs, {name:11s} {bt['mean_difference']:+.6f} [{bt['ci_lower']:+.6f}, {bt['ci_upper']:+.6f}]"
                      f"  {100 * bt['mean_difference'] / base:+.1f} % of the second model's")
        out["thresholds"][str(t)] = row
    args.out.expanduser().write_text(json.dumps(out, indent=1) + "\n")
    print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
