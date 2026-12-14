#!/usr/bin/env python3
"""How much calibration recovers per model, and whether that is reliability. Exploratory.

    # six-hour cases, leads 6 to 36 h pooled
    python scripts/calibration_gap.py --six-hour ~/bris-runs/calibration-gap/*.npz \\
        --obs-dir ~/bris-runs/observations --reference baseline \\
        --group control=controlfft2000,controlfft2000s2,controlfft2000s3 ... --out six-hour.json
    # daily cases at +30 h, from a hits_and_calibration.py cache
    python scripts/calibration_gap.py --daily ~/bris-runs/calibration-gap/daily-cases.npz ... --out daily.json

evaluation/calibration_gap_plan.json, steps 5 and 1. Per model and threshold:

- raw Brier, and Brier after isotonic calibration fitted three ways: on all the
  cases themselves (in-sample, the most calibration can do), month-out and
  week-out (each block calibrated with a map fitted on the other blocks). The
  gain of each is raw minus calibrated.
- the Murphy decomposition on the m + 1 probability levels, BS = reliability -
  resolution + uncertainty, and the ROC area.

Contrasts against the reference (plain Bris): for each group of seeds, the
mean over its models minus the reference, per case, with a paired seven-day
block bootstrap over initialisation dates, for reliability, resolution, raw
Brier, month-out Brier and the gap (raw minus month-out).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import _venv  # noqa: E402

_venv.ensure("numpy", "xarray")

import numpy as np  # noqa: E402

from brier_decomposition import case_terms, decompose  # noqa: E402
from hits_and_calibration import calibrated_cv, isotonic, apply_map, roc_area  # noqa: E402
from xbris.evaluation import paired_block_bootstrap  # noqa: E402

SIX_HOUR_THRESHOLDS = [1, 5, 10, 20]
DAILY_THRESHOLDS = [10, 20, 50]


def load_daily(path: Path) -> tuple[dict, np.ndarray, np.ndarray]:
    with np.load(path.expanduser(), allow_pickle=False) as z:
        lead = 30
        obs = z[f"obs_{lead}"]
        dates = z[f"dates_{lead}"].astype("datetime64[D]")
        ens = {k[len("model_"):-len(f"_{lead}")]: z[k] for k in z.files if k.startswith("model_")}
    return ens, obs, dates


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--six-hour", nargs="+", metavar="NPZ", help="paper_figures.py collect caches")
    src.add_argument("--daily", type=Path, metavar="NPZ", help="hits_and_calibration.py cache")
    ap.add_argument("--obs-dir", type=Path, help="gauges, for --six-hour")
    ap.add_argument("--reference", required=True)
    ap.add_argument("--group", action="append", default=[], metavar="NAME=A,B,C")
    ap.add_argument("--members", type=int, default=None, help="use only this many members per model")
    ap.add_argument("--first", type=int, default=0, help="the first member used with --members")
    ap.add_argument("--replicates", type=int, default=5000)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    if args.six_hour:
        if not args.obs_dir:
            raise SystemExit("--six-hour needs --obs-dir")
        from seed_contrast import six_hour_cases
        ens, obs, dates, _ = six_hour_cases(args.six_hour, args.obs_dir)
        dates = np.asarray(dates).astype("datetime64[D]")
        thresholds, kind = SIX_HOUR_THRESHOLDS, "six_hour"
    else:
        ens, obs, dates = load_daily(args.daily)
        thresholds, kind = DAILY_THRESHOLDS, "daily"

    if args.members:
        ens = {l: e[:, args.first:args.first + args.members] for l, e in ens.items()}
        if any(e.shape[1] != args.members for e in ens.values()):
            raise SystemExit(f"not {args.members} members from member {args.first} in every model")
    groups = {}
    for g in args.group:
        name, members = g.split("=", 1)
        groups[name] = members.split(",")
    labels = sorted(ens)
    for l in [args.reference, *(x for g in groups.values() for x in g)]:
        if l not in ens:
            raise SystemExit(f"{l} not in the cases ({', '.join(labels)})")
    m = ens[labels[0]].shape[1]
    levels = np.arange(m + 1) / m
    month = dates.astype("datetime64[M]").astype(int)
    week = (dates - dates.min()).astype(int) // 7
    print(f"{kind}: {obs.size:,} cases, {m} members, {len(labels)} models, "
          f"{np.unique(dates).size} initialisation dates")

    out = {"exploratory": True, "plan": "evaluation/calibration_gap_plan.json", "kind": kind,
           "cases": int(obs.size), "members": int(m), "first_member": args.first, "reference": args.reference, "groups": groups,
           "thresholds": {}}
    for t in thresholds:
        event = (obs > t).astype("float64")
        row = {"observed_frequency": float(event.mean()), "events": int(event.sum()), "models": {}, "contrasts": {}}
        per_case = {}
        print(f"\n===== > {t:g} mm ({kind}), observed frequency {event.mean():.5f}, {int(event.sum()):,} events")
        print(f"  {'model':18s} {'raw':>9s} {'in-samp':>8s} {'month':>8s} {'week':>8s}   "
              f"{'reliab':>9s} {'resol':>9s} {'ROC':>6s}  gap/rel")
        for l in labels:
            p = (ens[l] > t).mean(axis=1)
            raw = (p - event) ** 2
            cal_in = apply_map(isotonic(p, event), p)
            cal_month = calibrated_cv(p, event, month)
            cal_week = calibrated_cv(p, event, week)
            d = decompose(p, event, levels)
            rel, res = case_terms(p, event, levels)
            bs = {"raw": float(raw.mean()),
                  "in_sample": float(((cal_in - event) ** 2).mean()),
                  "month_out": float(((cal_month - event) ** 2).mean()),
                  "week_out": float(((cal_week - event) ** 2).mean())}
            gain = {k: 100 * (bs["raw"] - v) / bs["raw"] for k, v in bs.items() if k != "raw"}
            gap = bs["raw"] - bs["month_out"]
            row["models"][l] = {"brier": bs, "gain_percent_of_raw": gain,
                                "reliability": d["reliability"], "resolution": d["resolution"],
                                "uncertainty": d["uncertainty"], "roc_area": roc_area(p, event),
                                "forecast_frequency": float(p.mean()),
                                "gap_over_reliability": gap / d["reliability"] if d["reliability"] else float("nan"),
                                "bins": d["bins"]}
            per_case[l] = {"reliability": rel, "minus_resolution": -res, "raw": raw,
                           "month_out": (cal_month - event) ** 2, "gap": raw - (cal_month - event) ** 2}
            print(f"  {l:18s} {bs['raw']:.6f} {gain['in_sample']:+7.1f}% {gain['month_out']:+7.1f}% "
                  f"{gain['week_out']:+7.1f}%   {d['reliability']:.6f} {d['resolution']:.6f} "
                  f"{row['models'][l]['roc_area']:.3f}  {row['models'][l]['gap_over_reliability']:.2f}")
        ref = per_case[args.reference]
        for name, members in groups.items():
            row["contrasts"][name] = {}
            line = []
            for term in ("reliability", "minus_resolution", "raw", "month_out", "gap"):
                diff = np.mean([per_case[x][term] for x in members], axis=0) - ref[term]
                bt = paired_block_bootstrap(diff, dates, block_days=7, replicates=args.replicates)
                base = float(ref[term].mean())
                row["contrasts"][name][term] = {
                    "difference": bt["mean_difference"], "ci": [bt["ci_lower"], bt["ci_upper"]],
                    "reference_value": base,
                    "percent_of_reference": 100 * bt["mean_difference"] / abs(base) if base else float("nan")}
                line.append(f"{term} {bt['mean_difference']:+.6f} [{bt['ci_lower']:+.6f}, {bt['ci_upper']:+.6f}]")
            print(f"  {name} minus {args.reference}:\n    " + "\n    ".join(line))
        out["thresholds"][f"{t:g}"] = row
    args.out.expanduser().write_text(json.dumps(out, indent=1) + "\n")
    print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
