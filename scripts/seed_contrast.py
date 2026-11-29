#!/usr/bin/env python3
"""The primary endpoint of evaluation/seed_spectral_plan.json: the mean over seed pairs of tail minus control.

Each pair is a tail model and the control arm trained on the same seed, so
the two share sample order and ensemble noise and differ by the tail term
alone. For every station-day the calibrated Brier difference of each pair is
taken, and the pairs are averaged day by day before the bootstrap, so the
interval carries the spread between pairs as well as the spread between days:

    d(case) = mean over pairs of [ BS_cal(tail_i, case) - BS_cal(control_i, case) ]

Calibration is month-out isotonic regression per model, exactly as
scripts/hits_and_calibration.py --cv month does it (calibrated_cv is
imported from there). The cases are the cache that script writes, so every
model is on the same strict common station-days, MEPS included.

Also reported, as the plan lists them: each pair on its own at 10, 20 and
50 mm, the spread of the per-pair contrasts and of the tail models' own
calibrated Brier, how many pairs fall below zero, and raw Brier and
frequency bias for each model.

    python scripts/seed_contrast.py --cache ~/bris-runs/seed-spectral/testyear-cases.npz \\
        --pair tailCfft2000:controlfft2000 --pair tailCfft2000s2:controlfft2000s2 \\
        --pair tailCfft2000s3:controlfft2000s3 --out ~/bris-runs/seed-spectral/primary.json

SIX-HOUR RAW MODE, for evaluation/half_dose_plan.json. The cases are the
nearest-cell caches of scripts/paper_figures.py collect, one per model, put on
the strict common cases of every model given (station, initialisation, lead),
with the six-hour gauge sums recomputed after the hourly QC exactly as
paper_figures.py combine does it. Leads 6 to 36 h are pooled. No calibration:
the score is the raw Brier of the share of members over the threshold.

    d(case) = mean over pairs of [ BS_raw(a_i, case) - BS_raw(b_i, case) ]

The bootstrap resamples seven-day blocks of initialisation dates, so every
station and lead from a date stays together. --pair gives the primary pairs
(half dose : control), --secondary-pair the key secondary ones (half dose :
full dose); both are reported at 0.5, 1, 2, 5, 10, 15 and 20 mm per 6 h, with
the frequency bias of every model, and the verdict is taken at 20 mm.

    python scripts/seed_contrast.py --six-hour --obs-dir ~/bris-runs/observations \\
        --cases ~/bris-runs/half-dose/*.npz \\
        --pair tailCfft2000h:controlfft2000 --pair tailCfft2000hs2:controlfft2000s2 \\
        --pair tailCfft2000hs3:controlfft2000s3 \\
        --secondary-pair tailCfft2000h:tailCfft2000 --secondary-pair tailCfft2000hs2:tailCfft2000s2 \\
        --secondary-pair tailCfft2000hs3:tailCfft2000s3 --out ~/bris-runs/half-dose/primary.json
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

from hits_and_calibration import calibrated_cv  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from xbris.evaluation import paired_block_bootstrap  # noqa: E402

LEAD = 30
THRESHOLDS = [10, 20, 50]
PRIMARY = 20


def interval(diff: np.ndarray, dates: np.ndarray, base: float, replicates: int) -> dict:
    bt = paired_block_bootstrap(diff, dates, block_days=7, replicates=replicates)
    return {"difference": bt["mean_difference"], "ci_lower": bt["ci_lower"], "ci_upper": bt["ci_upper"],
            "percent": 100 * bt["mean_difference"] / base,
            "percent_ci": [100 * bt["ci_lower"] / base, 100 * bt["ci_upper"] / base]}


def verdict(ci: dict) -> str:
    if ci["ci_upper"] < 0:
        return "positive"
    if ci["ci_lower"] > 0:
        return "negative"
    return "inconclusive"


SIX_HOUR_THRESHOLDS = [0.5, 1, 2, 5, 10, 15, 20]
SIX_HOUR_PRIMARY = 20


def six_hour_cases(patterns: list[str], obs_dir: Path) -> tuple[dict, np.ndarray, np.ndarray, np.ndarray]:
    """Members per model on the strict common cases, the QC'd six-hour sums, init dates and leads."""
    import glob

    from paper_figures import LEADS, key, load_obs

    files = sorted({f for p in patterns for f in glob.glob(str(Path(p).expanduser()))})
    if not files:
        raise SystemExit(f"no cases match {patterns}")
    sets = {}
    for f in files:
        with np.load(f, allow_pickle=False) as z:
            sets[str(z["label"])] = {k: z[f"precipitation_{k}"] for k in ("init", "lead", "station", "ens")}
    keys = {lab: key(s["init"], s["lead"], s["station"]) for lab, s in sets.items()}
    common = None
    for k in keys.values():
        common = k if common is None else np.intersect1d(common, k)
    aligned = {}
    for lab, s in sets.items():
        order = np.argsort(keys[lab])
        p = order[np.searchsorted(keys[lab], common, sorter=order)]
        if not np.array_equal(keys[lab][p], common):
            raise SystemExit(f"{lab}: duplicate or missing keys after alignment")
        aligned[lab] = {k: v[p] for k, v in s.items()}
    ref = next(iter(aligned.values()))
    init, lead, station = ref["init"].astype("datetime64[D]"), ref["lead"], ref["station"]
    # the six hourly gauge values ending at the valid hour, after the QC, as in paper_figures.py combine
    o = load_obs(obs_dir.expanduser(), "precipitation")
    valid = init.astype("datetime64[h]") + lead.astype("timedelta64[h]")
    tix = np.array([o["index"].get(v, -1) for v in valid])
    obs = np.full(common.shape, np.nan)
    okt = tix >= 5
    blocks = np.stack([o["values"][station[okt], tix[okt] - k] for k in range(6)], axis=1)
    obs[okt] = np.where(np.isfinite(blocks).all(axis=1), blocks.sum(axis=1), np.nan)
    keep = np.isfinite(obs) & np.isin(lead, LEADS)
    print(f"{len(files)} models, {common.size:,} common cases, {int((~keep).sum()):,} dropped by QC or lead")
    ens = {lab: a["ens"][keep] for lab, a in aligned.items()}
    return ens, obs[keep], init[keep], lead[keep]


def six_hour(args: argparse.Namespace) -> int:
    pairs = [tuple(p.split(":", 1)) for p in args.pair]
    secondary = [tuple(p.split(":", 1)) for p in (args.secondary_pair or [])]
    ens, obs, dates, lead = six_hour_cases(args.cases, args.obs_dir)
    labels = sorted({l for p in pairs + secondary for l in p})
    missing = [l for l in labels if l not in ens]
    if missing:
        raise SystemExit(f"no cases for {missing}")
    members = {l: int(ens[l].shape[1]) for l in ens}
    if len(set(members.values())) != 1:
        raise SystemExit(f"members differ between models: {members}")
    print(f"{obs.size:,} cases, {np.unique(dates).size} initialisations, leads {sorted(set(lead.tolist()))},"
          f" {members[labels[0]]} members, {len(pairs)} primary and {len(secondary)} secondary pairs")

    report = {"plan": "evaluation/half_dose_plan.json", "mode": "six-hour raw", "leads_hours": sorted(set(lead.tolist())),
              "cases": int(obs.size), "initialisations": int(np.unique(dates).size), "members": members[labels[0]],
              "models": sorted(ens), "pairs": [f"{a} - {b}" for a, b in pairs],
              "secondary_pairs": [f"{a} - {b}" for a, b in secondary], "replicates": args.replicates,
              "note": "differences are first minus second in raw Brier of the share of members over the threshold; "
                      "negative favours the first; percent is of the mean raw Brier of the second models of the pairs",
              "thresholds": {}}

    def contrast(group: list[tuple[str, str]], bs: dict) -> dict:
        per = {f"{a} - {b}": interval(bs[a] - bs[b], dates, bs[b].mean(), args.replicates) for a, b in group}
        base = float(np.mean([bs[b].mean() for _, b in group]))
        mean_ci = interval(np.mean([bs[a] - bs[b] for a, b in group], axis=0), dates, base, args.replicates)
        diffs = np.array([d["difference"] for d in per.values()])
        return {"per_pair": per, "mean_over_pairs": mean_ci, "pairs_below_zero": int((diffs < 0).sum())}

    for t in SIX_HOUR_THRESHOLDS:
        event = (obs > t).astype("float64")
        bs, models = {}, {}
        for l in sorted(ens):
            p = (ens[l] > t).mean(axis=1)
            bs[l] = (p - event) ** 2
            models[l] = {"brier": float(bs[l].mean()), "frequency_bias": float(p.mean() / event.mean())}
        row = {"events": int(event.sum()), "observed_frequency": float(event.mean()), "models": models,
               "primary": contrast(pairs, bs)}
        if secondary:
            row["secondary"] = contrast(secondary, bs)
        if t == SIX_HOUR_PRIMARY:
            row["primary_verdict"] = verdict(row["primary"]["mean_over_pairs"])
            if secondary:
                row["secondary_verdict"] = verdict(row["secondary"]["mean_over_pairs"])
                bias_ok = [models[a]["frequency_bias"] < models[b]["frequency_bias"]
                           and 0.9 <= models[a]["frequency_bias"] <= 1.1 for a, b in secondary]
                row["registered_expectation_met"] = bool(all(bias_ok) and row["primary_verdict"] == "positive")
        report["thresholds"][str(t)] = row

        print(f"\n===== > {t:g} mm per 6 h: {row['events']:,} cases over, observed frequency {event.mean():.5f}")
        for l, m in models.items():
            print(f"  {l:18s} raw {m['brier']:.6f}  bias {m['frequency_bias']:.2f}")
        for name, group in (("primary", pairs), ("secondary", secondary)):
            if not group:
                continue
            for pn, d in row[name]["per_pair"].items():
                print(f"  {pn:36s} {d['percent']:+.1f} % [{d['percent_ci'][0]:+.1f}, {d['percent_ci'][1]:+.1f}]")
            m = row[name]["mean_over_pairs"]
            print(f"  {('MEAN ' + name.upper()):36s} {m['percent']:+.1f} % [{m['percent_ci'][0]:+.1f}, {m['percent_ci'][1]:+.1f}]"
                  f"  ({row[name]['pairs_below_zero']} of {len(group)} pairs below zero)")
        if t == SIX_HOUR_PRIMARY:
            print(f"  PRIMARY: {row['primary_verdict']}" + (f"; secondary: {row['secondary_verdict']};"
                  f" registered expectation met: {row['registered_expectation_met']}" if secondary else ""))

    out = args.out.expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1) + "\n")
    print(f"\nwrote {out}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache", type=Path, help="daily cases from hits_and_calibration.py (the seed plan)")
    ap.add_argument("--six-hour", action="store_true", help="raw six-hour mode for the half-dose plan")
    ap.add_argument("--cases", nargs="+", help="six-hour mode: paper_figures.py collect caches, one per model")
    ap.add_argument("--obs-dir", type=Path, help="six-hour mode: the observation directory")
    ap.add_argument("--pair", action="append", required=True, metavar="A:B")
    ap.add_argument("--secondary-pair", action="append", metavar="A:B", help="six-hour mode: key secondary pairs")
    ap.add_argument("--replicates", type=int, default=5000)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if args.six_hour:
        if not args.cases or not args.obs_dir:
            ap.error("--six-hour needs --cases and --obs-dir")
        return six_hour(args)
    if not args.cache:
        ap.error("--cache is required without --six-hour")

    pairs = [tuple(p.split(":", 1)) for p in args.pair]
    with np.load(args.cache.expanduser(), allow_pickle=False) as z:
        obs = z[f"obs_{LEAD}"].astype("float64")
        dates = z[f"dates_{LEAD}"].astype("datetime64[D]")
        labels = sorted({l for p in pairs for l in p})
        missing = [l for l in labels if f"model_{l}_{LEAD}" not in z.files]
        if missing:
            raise SystemExit(f"{args.cache} has no cases for {missing}")
        ens = {l: z[f"model_{l}_{LEAD}"] for l in labels}
    month = dates.astype("datetime64[M]").astype(int)
    print(f"{obs.size:,} station-days, {ens[labels[0]].shape[1]} members, +{LEAD} h, {len(pairs)} pairs")

    report = {"plan": "evaluation/seed_spectral_plan.json", "lead_hours": LEAD, "station_days": int(obs.size),
              "pairs": [f"{t} - {c}" for t, c in pairs], "replicates": args.replicates,
              "note": "differences are tail minus control in calibrated Brier; negative favours the tail model; "
                      "percent is of the mean calibrated Brier of the control arms in the pairs",
              "thresholds": {}}
    for t in THRESHOLDS:
        event = (obs > t).astype("float64")
        cal, models = {}, {}
        for l in labels:
            p = (ens[l] > t).mean(axis=1)
            c = calibrated_cv(p, event, month)
            cal[l] = (c - event) ** 2
            models[l] = {"brier_calibrated_cv": float(cal[l].mean()), "brier": float(((p - event) ** 2).mean()),
                         "frequency_bias": float(p.mean() / event.mean())}
        per_pair = {}
        for tail, ctl in pairs:
            ci = interval(cal[tail] - cal[ctl], dates, cal[ctl].mean(), args.replicates)
            per_pair[f"{tail} - {ctl}"] = ci
        base = float(np.mean([cal[c].mean() for _, c in pairs]))
        mean_diff = np.mean([cal[tl] - cal[c] for tl, c in pairs], axis=0)
        mean_ci = interval(mean_diff, dates, base, args.replicates)
        contrasts = np.array([d["difference"] for d in per_pair.values()])
        tails = np.array([models[tl]["brier_calibrated_cv"] for tl, _ in pairs])
        row = {"events": int(event.sum()), "models": models, "per_pair": per_pair, "mean_over_pairs": mean_ci,
               "pairs_below_zero": int((contrasts < 0).sum()),
               "spread_of_contrasts": {"sd": float(contrasts.std(ddof=1)) if contrasts.size > 1 else None,
                                       "range": float(contrasts.max() - contrasts.min())},
               "spread_of_tail_models": {"sd": float(tails.std(ddof=1)) if tails.size > 1 else None,
                                         "range": float(tails.max() - tails.min())}}
        if t == PRIMARY:
            row["primary_verdict"] = verdict(mean_ci)
            row["registered_expectation_met"] = bool(
                (contrasts < 0).all() and contrasts.std(ddof=1) < abs(contrasts.mean()))
        report["thresholds"][str(t)] = row

        print(f"\n===== {t} mm: {row['events']:,} station-days over")
        for l, m in models.items():
            print(f"  {l:18s} calibrated {m['brier_calibrated_cv']:.5f}  raw {m['brier']:.5f}  bias {m['frequency_bias']:.2f}")
        for name, d in per_pair.items():
            print(f"  {name:36s} {d['difference']:+.5f} [{d['ci_lower']:+.5f}, {d['ci_upper']:+.5f}]"
                  f"  {d['percent']:+.1f} % [{d['percent_ci'][0]:+.1f}, {d['percent_ci'][1]:+.1f}]")
        m = mean_ci
        print(f"  {'MEAN OVER PAIRS':36s} {m['difference']:+.5f} [{m['ci_lower']:+.5f}, {m['ci_upper']:+.5f}]"
              f"  {m['percent']:+.1f} % [{m['percent_ci'][0]:+.1f}, {m['percent_ci'][1]:+.1f}]")
        print(f"  pairs below zero {row['pairs_below_zero']} of {len(pairs)};"
              f" sd of contrasts {row['spread_of_contrasts']['sd']:.5f}; sd of tail models {row['spread_of_tail_models']['sd']:.5f}")
        if t == PRIMARY:
            print(f"  PRIMARY: {row['primary_verdict']}; registered expectation met: {row['registered_expectation_met']}")

    out = args.out.expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1) + "\n")
    print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
