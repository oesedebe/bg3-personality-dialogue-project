"""
Scenario-level bootstrap: how much would the condition comparisons change if the 12 scenarios had
been a different draw? the jackknife resampling mentioned in the presentation is one of the modes here

    python -m src.personality-classifier.bootstrap_compare \
        --run control=results/generations/control-s8_<timestamp>.jsonl \
        --run b=results/generations/b-s8_<timestamp>.jsonl \
        --run a=results/generations/a-s8_<timestamp>.jsonl \
        --run c=results/generations/c-s8_<timestamp>.jsonl \
        --calibration results/personality_k96_dev/calibration_dev_aleph_big5.json \
        --scorer aleph_big5 --mode (jackknife or perline)

notes
  1. Each generation run has 12 scenarios x 8 samples. The 8 samples of one scenario are not
     independent, why is why we resample the scenario, not the line
  2. Each resample draws 12 scenarios WITH replacement (some twice, some not at all). The SAME draw is
     applied to every condition, because every condition answers the same scenarios.
  3. For each condition and resample, the lines of the drawn scenarios are pooled and scored the same
     way score_generations.py scores a run
  4. It will reports each condition's score with a 95% interval for every trait.
     for every comparison there's:
     (each condition minus the baseline, and each pair of conditions) the difference, 
     a 95% interval,
     whether the interval excludes 0,
     and the share of resamples with the difference above 0.

Modes
  pooled   (default) matches the reported scores exactly
  perline  scores each line once, then resamples the mean of the per-line scores
  jackknife  leave one scenario out at a time (12 pooled texts of 88 lines per condition) and measure how
           much the result moves

"""
import argparse
import json
import time
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

from src.preprocess import preprocess

from .scorer import TRAITS, get_scorer


# two-sided 95% t critical values by degrees of freedom (for the jackknife interval)
T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262,
        10: 2.228, 11: 2.201, 12: 2.179, 13: 2.160, 14: 2.145, 15: 2.131, 16: 2.120, 17: 2.110,
        18: 2.101, 19: 2.093, 20: 2.086}


def load_run(path):
    """Lines in file order, with the scenario each belongs to (outputs go through preprocess())."""
    recs = [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]
    order = [preprocess(r["output"]) for r in recs]
    sid_of = [int(r["scenario_id"]) for r in recs]
    groups = {}
    for t, s in zip(order, sid_of):
        groups.setdefault(s, []).append(t)
    return dict(order=order, sid_of=sid_of, groups=groups, path=str(path))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="append", required=True, metavar="LABEL=PATH",
                    help="repeat for each condition, e.g. --run control=results/generations/x.jsonl")
    ap.add_argument("--calibration", required=True)
    ap.add_argument("--scorer", required=True)
    ap.add_argument("--baseline", default="control", help="label the others are compared against")
    ap.add_argument("--mode", choices=["pooled", "perline", "jackknife"], default="pooled")
    ap.add_argument("--n-boot", type=int, default=None, help="default 200 (pooled) or 5000 (perline)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--all-traits", action="store_true", help="print non-diagnostic traits too")
    ap.add_argument("--out-dir", default="results/personality")
    args = ap.parse_args()
    B = 0 if args.mode == "jackknife" else (args.n_boot or (200 if args.mode == "pooled" else 5000))

    cal = json.loads(Path(args.calibration).read_text(encoding="utf-8"))
    assert cal["scorer"] == args.scorer, "calibration was made with a different scorer"
    cal_t = {t["trait"]: t for t in cal["table"]}
    assert list(cal_t) == TRAITS, "calibration traits are not in the expected order"

    runs = {}
    for spec in args.run:
        label, path = spec.split("=", 1)
        runs[label] = load_run(path)
    assert args.baseline in runs, f"baseline '{args.baseline}' is not among the runs {list(runs)}"
    sids = sorted(runs[args.baseline]["groups"])
    S = len(sids)
    for lab, r in runs.items():
        assert sorted(r["groups"]) == sids, f"{lab}: scenario ids differ from the baseline's"
        counts = {len(v) for v in r["groups"].values()}
        n = len(r["order"])
        print(f"{lab:10s} {n} lines, {S} scenarios, {sorted(counts)} lines per scenario")
        if args.mode == "pooled" and n != cal["k"]:
            print(f"  WARNING: {lab} has {n} lines but calibration windows have k={cal['k']}")

    rng = np.random.default_rng(args.seed)
    draws = rng.integers(0, S, size=(B, S))          # importantly, the same scenario draws for every condition
    score = get_scorer(args.scorer)
    labels = list(runs)
    boot = {lab: np.zeros((B, 5)) for lab in labels}

    if args.mode == "pooled":
        point = {lab: np.asarray(score([" ".join(r["order"])]), dtype=float)[0] for lab, r in runs.items()}
        t0 = time.time()
        for b in range(B):
            for lab, r in runs.items():
                texts = [t for i in draws[b] for t in r["groups"][sids[i]]]
                boot[lab][b] = np.asarray(score([" ".join(texts)]), dtype=float)[0]
            if b == 0:
                per = time.time() - t0
                print(f"\none resample ({len(labels)} conditions) took {per:.1f}s; "
                      f"{B} resamples is about {per * B / 60:.0f} min")
            elif (b + 1) % 20 == 0:
                print(f"  {b + 1}/{B} resamples done", flush=True)
    elif args.mode == "jackknife":
        point = {lab: np.asarray(score([" ".join(r["order"])]), dtype=float)[0] for lab, r in runs.items()}
        loo = {lab: np.zeros((S, 5)) for lab in labels}
        t0 = time.time()
        for i in range(S):
            for lab, r in runs.items():
                texts = [t for j in range(S) if j != i for t in r["groups"][sids[j]]]
                loo[lab][i] = np.asarray(score([" ".join(texts)]), dtype=float)[0]
            if i == 0:
                per = time.time() - t0
                print(f"\none leave-one-out round ({len(labels)} conditions) took {per:.1f}s; "
                      f"{S} rounds is about {per * S / 60:.0f} min")
    else:
        sums, cnts, point = {}, {}, {}
        for lab, r in runs.items():
            per_line = np.asarray(score(r["order"]), dtype=float)          # (n_lines, 5)
            sid_arr = np.asarray(r["sid_of"])
            sums[lab] = np.stack([per_line[sid_arr == s].sum(axis=0) for s in sids])
            cnts[lab] = np.array([(sid_arr == s).sum() for s in sids], dtype=float)
            point[lab] = per_line.mean(axis=0)
            boot[lab] = sums[lab][draws].sum(axis=1) / cnts[lab][draws].sum(axis=1)[:, None]

    ci = lambda a: np.percentile(a, [2.5, 97.5], axis=0)
    rows_cond, rows_cmp = [], []
    pairs = [(lab, args.baseline) for lab in labels if lab != args.baseline]
    pairs += [(a, b) for a, b in combinations([l for l in labels if l != args.baseline], 2)]
    if args.mode == "jackknife":
        tc = T975.get(S - 1, 1.96)
        jk_se = lambda a: np.sqrt((S - 1) / S * ((a - a.mean(axis=0)) ** 2).sum(axis=0))
        for lab in labels:
            se = jk_se(loo[lab])
            for j, tr in enumerate(TRAITS):
                rows_cond.append(dict(condition=lab, trait=tr, diagnostic=cal_t[tr]["diagnostic"],
                                      score=point[lab][j], se=se[j], lo=point[lab][j] - tc * se[j],
                                      hi=point[lab][j] + tc * se[j]))
        for a, b in pairs:
            d_point, d_loo = point[a] - point[b], loo[a] - loo[b]
            se = jk_se(d_loo)
            infl = np.abs(d_loo - d_point).argmax(axis=0)
            for j, tr in enumerate(TRAITS):
                gap = cal_t[tr]["mean_astarion"] - cal_t[tr]["mean_other"]
                lo, hi = d_point[j] - tc * se[j], d_point[j] + tc * se[j]
                rows_cmp.append(dict(comparison=f"{a} - {b}", trait=tr, diagnostic=cal_t[tr]["diagnostic"],
                                     diff=d_point[j], se=se[j], lo=lo, hi=hi, excludes_0=bool(lo > 0 or hi < 0),
                                     min_loo=d_loo[:, j].min(), max_loo=d_loo[:, j].max(),
                                     most_influential_scenario=sids[infl[j]],
                                     fraction_of_real_gap=(d_point[j] / gap) if gap else None))
    for lab in ([] if args.mode == "jackknife" else labels):
        lo, hi = ci(boot[lab])
        for j, tr in enumerate(TRAITS):
            rows_cond.append(dict(condition=lab, trait=tr, diagnostic=cal_t[tr]["diagnostic"],
                                  score=point[lab][j], lo=lo[j], hi=hi[j]))
    for a, b in ([] if args.mode == "jackknife" else pairs):
        d_point = point[a] - point[b]
        d_boot = boot[a] - boot[b]
        lo, hi = ci(d_boot)
        for j, tr in enumerate(TRAITS):
            gap = cal_t[tr]["mean_astarion"] - cal_t[tr]["mean_other"]
            rows_cmp.append(dict(comparison=f"{a} - {b}", trait=tr, diagnostic=cal_t[tr]["diagnostic"],
                                 diff=d_point[j], lo=lo[j], hi=hi[j],
                                 excludes_0=bool(lo[j] > 0 or hi[j] < 0),
                                 share_diff_above_0=float((d_boot[:, j] > 0).mean()),
                                 fraction_of_real_gap=(d_point[j] / gap) if gap else None))
    cond, cmp_ = pd.DataFrame(rows_cond), pd.DataFrame(rows_cmp)
    show = (lambda d: d) if args.all_traits else (lambda d: d[d["diagnostic"]])

    if args.mode == "jackknife":
        print(f"\n=== jackknife, leaving out each of {S} scenarios (approximate 95% interval = estimate +/- "
              f"{T975.get(S - 1, 1.96)} x SE) ===")
    else:
        print(f"\n=== {args.mode} bootstrap, {B} resamples of {S} scenarios (95% percentile intervals) ===")
    print("\nCONDITION SCORES")
    print(show(cond).round(3).to_string(index=False))
    print("\nCOMPARISONS (fraction_of_real_gap: 1.0 = moved as far as real Astarion differs from Other;"
          " negative means it moved the wrong way)")
    print(show(cmp_).round(3).to_string(index=False))

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    base = out_dir / (f"jackknife_{stamp}" if args.mode == "jackknife" else f"bootstrap_{args.mode}_{stamp}")
    cmp_.to_csv(f"{base}_comparisons.csv", index=False)
    cond.to_csv(f"{base}_conditions.csv", index=False)
    Path(f"{base}.json").write_text(json.dumps(dict(
        mode=args.mode, n_boot=B, seed=args.seed, n_scenarios=S, scorer=args.scorer,
        calibration=args.calibration, baseline=args.baseline, runs={l: r["path"] for l, r in runs.items()},
        conditions=rows_cond, comparisons=rows_cmp), indent=2, default=float), encoding="utf-8")
    print(f"\nwrote {base}.json and the two .csv tables")


if __name__ == "__main__":
    main()